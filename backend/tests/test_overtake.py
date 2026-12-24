from collections import deque
from types import SimpleNamespace

from serving.overtake import LIMIT, WINDOW, Overtaking


WAITING = SimpleNamespace(name="WAITING")
GRAMMAR = SimpleNamespace(name="WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR")


class Queue(deque):
    prepend_request = deque.appendleft
    remove_request = deque.remove


class Base:
    """The part of vLLM's scheduler that matters here: admit in order until one doesn't fit."""

    def __init__(self, free: int) -> None:
        self.free, self.running, self.max_num_running_reqs = free, [], 100
        self.waiting, self.skipped_waiting = Queue(), Queue()

    def _is_blocked_waiting_status(self, status) -> bool:
        return status is GRAMMAR

    def schedule(self) -> list[str]:
        admitted, stepped_over = [], []
        while queue := self.skipped_waiting or self.waiting:
            request = queue[0]
            if request.status is GRAMMAR and not request.structured_output_request.grammar:
                stepped_over.append(queue.popleft())
                continue
            request.status = WAITING
            if request.need > self.free:
                break
            queue.popleft()
            self.free -= request.need
            self.running.append(request)
            admitted.append(request.name)
        self.skipped_waiting.extendleft(reversed(stepped_over))
        return admitted


class Scheduler(Overtaking, Base):
    def _fits(self, request) -> bool:
        return request.need <= self.free


def ask(name: str, need: int, grammar: str | None = None) -> SimpleNamespace:
    """``grammar``: "ready" or "compiling"; the status is the same until schedule() looks."""
    return SimpleNamespace(
        name=name, need=need, status=GRAMMAR if grammar else WAITING, structured_output_request=SimpleNamespace(grammar=grammar == "ready"),
    )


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


def test_every_request_that_is_passed_counts_not_only_the_first() -> None:
    scheduler = Scheduler(free=1000)
    scheduler.waiting.extend([ask("big", 5000), ask("large", 2000)])
    scheduler.waiting.extend(ask(str(n), 1) for n in range(3 * LIMIT))
    for _ in range(LIMIT + 2):
        scheduler.schedule()
    scheduler.waiting.popleft()  # big is gone; large was passed as often and must not wait again
    assert [name for _ in range(5) for name in scheduler.schedule()] == [] and scheduler.waiting[0].name == "large"


def test_a_compiling_grammar_blocks_nobody_and_does_not_count() -> None:
    scheduler = Scheduler(free=10)
    compiling = ask("compiling", 50, "compiling")
    scheduler.skipped_waiting.append(compiling)
    scheduler.waiting.extend([ask("big", 50), ask("also compiling", 1, "compiling"), ask("small", 1)])
    assert scheduler.schedule() == ["small"] and not hasattr(compiling, "times_overtaken")


def test_a_ready_grammar_can_pass_and_be_passed() -> None:
    scheduler = Scheduler(free=10)
    scheduler.skipped_waiting.extend([ask("first", 50, "ready"), ask("second", 1, "ready")])
    assert scheduler.schedule() == ["second"]
    scheduler.waiting.append(ask("follow-up", 1))
    assert scheduler.schedule() == ["follow-up"]


def test_it_moves_between_the_two_queues_and_looks_only_so_far() -> None:
    scheduler = Scheduler(free=10)
    scheduler.skipped_waiting.append(ask("big", 50))
    scheduler.waiting.extend([*(ask("large", 20) for _ in range(WINDOW - 1)), ask("small", 2)])
    assert scheduler.schedule() == ["small"]
    scheduler.waiting.extend([ask("large", 20), ask("small", 2)])
    assert scheduler.schedule() == []
