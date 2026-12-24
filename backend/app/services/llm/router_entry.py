"""Which router pod a conversation enters at, when there are several.

Router pods don't share their memory of who holds which prefix, so all calls of an
agent turn must meet the same one. The proxy in front can't arrange that: the
conversation is inside the JSON body. This client knows it, so it chooses itself,
among the addresses behind a headless Kubernetes Service.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import socket
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

REFRESH_S = 5.0
LOOKUP_S = 1.0  # a DNS server that hangs must not use up the user's time
AVOID_S = 10.0  # DNS still lists a dead pod until its readiness probe fails


async def lookup(name: str) -> list[str]:
    host, _, port = name.rpartition(":")
    found = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM, family=socket.AF_INET)
    return sorted({f"http://{address[0]}:{address[1]}" for *_, address in found})


def conversation_key(messages: list[dict[str, Any]]) -> bytes:
    """The same for all calls of one agent turn: everything up to the first question."""
    end = next((n for n, m in enumerate(messages, 1) if m.get("role") == "user"), len(messages))
    return json.dumps(messages[:end], sort_keys=True).encode()


@dataclass
class RouterEntry:
    name: str  # "host:port" of the headless Service
    find: Callable[[str], Awaitable[list[str]]] = lookup
    clock: Callable[[], float] = time.monotonic
    pods: list[str] = field(default_factory=list)
    _looked_at: float = float("-inf")
    _avoid: dict[str, float] = field(default_factory=dict)
    _looking: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def pick(self, key: bytes) -> str | None:
        """None: no pod is known, use the normal address."""
        # One call looks; the others use the known pods, or wait if there are none yet.
        if self._due() and not (self.pods and self._looking.locked()):
            async with self._looking:
                if self._due():
                    try:
                        self.pods = await asyncio.wait_for(self.find(self.name), LOOKUP_S) or self.pods
                    except (OSError, TimeoutError):  # keep the pods that worked
                        pass
                    self._looked_at = self.clock()
        now = self.clock()
        self._avoid = {pod: until for pod, until in self._avoid.items() if until > now}
        pods = [pod for pod in self.pods if pod not in self._avoid] or self.pods
        # Rendezvous hashing: when a pod leaves, only its own conversations move.
        return max(pods, key=lambda pod: hashlib.blake2b(pod.encode() + b"\0" + key).digest(), default=None)

    def _due(self) -> bool:
        return self.clock() - self._looked_at >= REFRESH_S

    def failed(self, pod: str) -> None:
        """Nothing listens there. Not for a connection that broke later: that also
        happens when an engine behind a healthy router dies."""
        self._avoid[pod] = self.clock() + AVOID_S
