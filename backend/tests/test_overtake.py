from collections import deque
from types import SimpleNamespace

import pytest

from serving.overtake import LIMIT, WINDOW, Overtaking


class Queue(deque):
    prepend_request = deque.appendleft
    remove_request = deque.remove


class Base:
    """The part of vLLM's scheduler that matters here: admit in order until one doesn't fit."""

    def __init__(self, free: int) -> None:
        self.free, self.running, self.max_num_running_reqs = free, [], 100
        self.waiting, self.skipped_waiting = Queue(), Queue()

    def _is_blocked_waiting_status(self, status: str) -> bool:
        return status == "grammar"

    def schedule(self) -> list[str]:
        admitted = []
        while queue := self.skipped_waiting or self.waiting:
            if queue[0].status == "grammar" or queue[0].need > self.free:
                break
            request = queue.popleft()
            self.free -= request.need
            self.running.append(request)
            admitted.append(request.name)
        return admitted


class Scheduler(Overtaking, Base):
    def _fits(self, request) -> bool:
        return request.need <= self.free


def ask(name: str, need: int, status: str = "waiting") -> SimpleNamespace:
    return SimpleNamespace(name=name, need=need, status=status)


def test_a_small_request_passes_one_that_does_not_fit() -> None:
    scheduler = Scheduler(free=10)
    scheduler.waiting.extend([ask("big", 50), ask("large", 20), ask("small", 2)])
    assert scheduler.schedule() == ["small"] and [r.name for r in scheduler.waiting] == ["big", "large"]


def test_order_is_kept_while_the_first_fits() -> None:
    scheduler = Scheduler(free=10)
    scheduler.waiting.extend([ask("a", 5), ask("b", 1)])
    assert scheduler.schedule() == ["a", "b"] and not hasattr(scheduler, "overtakes")


def test_nobody_is_overtaken_more_often_than_the_limit() -> None:
    scheduler = Scheduler(free=1000)
    scheduler.waiting.append(ask("big", 5000))
    scheduler.waiting.extend(ask(str(n), 1) for n in range(LIMIT + 5))
    admitted = [name for _ in range(LIMIT + 5) for name in scheduler.schedule()]
    assert admitted == [str(n) for n in range(LIMIT)]
    scheduler.free = 6000
    assert scheduler.schedule()[0] == "big"


@pytest.mark.parametrize("blocked", ["head", "candidate"])
def test_a_request_without_its_grammar_neither_moves_nor_counts(blocked) -> None:
    scheduler = Scheduler(free=10)
    scheduler.skipped_waiting.append(ask("first", 50, "grammar" if blocked == "head" else "waiting"))
    scheduler.waiting.append(ask("second", 1, "grammar" if blocked == "candidate" else "waiting"))
    assert scheduler.schedule() == []


def test_it_moves_between_the_two_queues_and_looks_only_so_far() -> None:
    scheduler = Scheduler(free=10)
    scheduler.skipped_waiting.append(ask("big", 50))
    scheduler.waiting.extend([*(ask("large", 20) for _ in range(WINDOW - 1)), ask("small", 2)])
    assert scheduler.schedule() == ["small"]
    scheduler.waiting.extend([ask("large", 20), ask("small", 2)])
    assert scheduler.schedule() == []
