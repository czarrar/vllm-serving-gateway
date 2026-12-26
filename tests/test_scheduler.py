"""The priority queue, with fixed clocks and worker numbers. No servers."""

import asyncio
import time

import anyio
import pytest

from control import admission, routing, scheduler
from control.admission import TenantBudget, WorkerState
from control.scheduler import BATCH, INTERACTIVE, MAX_SKIPS, Scheduler

NOW = 1_000.0
pytestmark = pytest.mark.anyio


def worker(name="w", **state) -> routing.Worker:
    return routing.Worker(name, f"http://{name}", WorkerState(100_000, NOW, **state))


def at(now, *workers):
    """Pretend /metrics was just read at `now`, so the numbers stay fresh."""
    for w in workers:
        w.state.measured_at = now
    return now


def line(*workers, **kw) -> Scheduler:
    return Scheduler(list(workers), TenantBudget(1_000_000), **kw)


def submit(s, priority=BATCH, prompt=100, out=100, now=NOW, tenant="t"):
    """What the gateway does: spend the tenant's tokens (admit()), then join the line."""
    s.budget.spend(tenant, prompt + out, now)
    return s.submit(tenant=tenant, priority=priority, prompt_tokens=prompt, max_tokens=out, now=now)


def sent_to(ticket):
    return ticket.result.result() if ticket.result.done() else None


def dropped(ticket):
    outcome = sent_to(ticket)
    return outcome.reason if isinstance(outcome, admission.Decision) else None


async def test_idle_worker_gets_the_request_at_once():
    w = worker()
    s = line(w)
    t = submit(s)
    assert sent_to(t) is w and w.in_flight == 1 and s.waiting == []
    assert t.queue_ms == 0


async def test_full_worker_holds_the_request_until_a_slot_frees():
    w = worker()
    s = line(w, max_in_flight=1)
    submit(s)
    t = submit(s)
    assert sent_to(t) is None and s.waiting == [t]
    s.release(w, now=at(NOW + 0.25, w))
    assert sent_to(t) is w and w.in_flight == 1
    assert t.queue_ms == 250


async def test_interactive_goes_ahead_of_earlier_batch():
    w = worker()
    s = line(w, max_in_flight=1)
    submit(s)
    batch = submit(s, BATCH, now=NOW)                    # deadline NOW + 30
    chat = submit(s, INTERACTIVE, now=at(NOW + 1, w))    # deadline NOW + 11
    s.release(w, now=at(NOW + 2, w))
    assert sent_to(chat) is w and sent_to(batch) is None


async def test_batch_that_has_waited_goes_ahead_of_new_interactive():
    w = worker()
    s = line(w, max_in_flight=1)
    submit(s)
    batch = submit(s, BATCH, now=NOW)                    # deadline NOW + 30
    chat = submit(s, INTERACTIVE, now=at(NOW + 25, w))   # deadline NOW + 35
    s.release(w, now=at(NOW + 26, w))
    assert sent_to(batch) is w and sent_to(chat) is None


async def test_equal_deadlines_go_in_arrival_order():
    w = worker()
    s = line(w, max_in_flight=1)
    submit(s)
    first, second = submit(s), submit(s)
    s.release(w, now=NOW)
    assert sent_to(first) is w and sent_to(second) is None


async def test_request_that_can_no_longer_finish_is_dropped_not_sent():
    w = worker()
    s = line(w, max_in_flight=1)
    submit(s)
    slow = submit(s, out=1_000)      # about 8 s of output, deadline NOW + 30
    after = submit(s)
    left = s.budget.left("t", NOW)
    s.release(w, now=at(NOW + 23, w))  # 7 s left: too late for slow, fine for the next one
    assert dropped(slow) == "queue_timeout"
    assert sent_to(slow).status == 503
    assert sent_to(after) is w
    assert s.budget.left("t", NOW + 23) >= left + 1_100  # slow's tokens came back


async def test_request_over_its_whole_budget_is_deadline_unmeetable():
    s = line(worker())
    t = submit(s, INTERACTIVE, out=1_500)  # about 12 s of output against a 10 s budget
    assert dropped(t) == "deadline_unmeetable"
    assert sent_to(t).status == 429


async def test_without_numbers_requests_wait_then_drop_at_deadline():
    w = worker()
    s = line(w, max_in_flight=1)
    submit(s)
    t = submit(s)
    w.state = None
    s.release(w, now=NOW + 5)
    assert sent_to(t) is None
    s.dispatch(NOW + 30)
    assert dropped(t) == "no_signal"


async def test_big_request_is_skipped_then_held():
    w = routing.Worker("w", "http://w", WorkerState(10_000, NOW, kv_usage=0.81))  # 1,900 free
    s = line(w)
    big = submit(s, prompt=1_500, out=500)  # needs 2,000: waits
    small = [submit(s) for _ in range(MAX_SKIPS + 1)]
    assert sent_to(big) is None and big.skips == MAX_SKIPS
    assert all(sent_to(t) is w for t in small[:MAX_SKIPS])
    assert sent_to(small[-1]) is None  # held behind big now
    w.state.kv_usage = 0.0
    s.dispatch(NOW)
    assert sent_to(big) is w and sent_to(small[-1]) is w


async def test_held_line_still_drops_requests_that_ran_out_of_time():
    w = routing.Worker("w", "http://w", WorkerState(10_000, NOW, kv_usage=0.81))
    s = line(w)
    submit(s, prompt=1_500, out=500)
    for _ in range(MAX_SKIPS):
        submit(s)
    stuck = submit(s, out=1_000)  # held behind big; needs about 8 s
    s.dispatch(at(NOW + 23, w))
    assert dropped(stuck) == "queue_timeout"


async def test_full_line_refuses_new_batch_and_refunds():
    w = worker()
    s = line(w, max_in_flight=1, max_queue=2)
    submit(s)
    submit(s), submit(s)
    left = s.budget.left("t", NOW)
    refused = submit(s)
    assert isinstance(refused, admission.Decision)
    assert (refused.status, refused.reason) == (503, "queue_full")
    assert s.budget.left("t", NOW) == left


async def test_interactive_pushes_out_the_newest_batch_when_full():
    w = worker()
    s = line(w, max_in_flight=1, max_queue=2)
    submit(s)
    older, newer = submit(s), submit(s)
    chat = submit(s, INTERACTIVE)
    assert dropped(newer) == "queue_full"
    assert s.waiting == [older, chat]


async def test_client_that_leaves_is_taken_out_and_refunded(monkeypatch):
    monkeypatch.setattr(scheduler, "DISCONNECT_CHECK_S", 0.01)
    w = worker()
    s = line(w, max_in_flight=1)
    submit(s)
    t = submit(s)
    left = s.budget.left("t", NOW)

    async def gone():
        return True

    with anyio.fail_after(2):
        assert await s.wait(t, gone) is None
    assert s.waiting == [] and t.result.cancelled()
    assert s.budget.left("t", NOW) >= left + 200


async def test_cancelled_after_getting_a_worker_gives_the_slot_back():
    w = worker()
    s = line(w, max_in_flight=1)
    submit(s)
    t = submit(s)
    task = asyncio.create_task(s.wait(t))
    await asyncio.sleep(0)       # the task is now waiting on t.result
    s.release(w, now=NOW)        # t gets the slot...
    task.cancel()                # ...but its caller is cancelled before it sees that
    with pytest.raises(asyncio.CancelledError):
        await task
    assert w.in_flight == 0


async def test_slots_are_per_worker_and_routing_still_picks():
    a, b = worker("a"), worker("b", kv_usage=0.5)
    s = line(a, b, max_in_flight=1)
    first, second, third = submit(s), submit(s), submit(s)
    assert (sent_to(first), sent_to(second), sent_to(third)) == (a, b, None)


async def test_run_loop_drops_expired_requests_with_no_traffic(monkeypatch):
    monkeypatch.setattr(scheduler, "TICK_S", 0.01)
    now = time.time()
    w = routing.Worker("w", "http://w", WorkerState(100_000, now + 60))  # fresh for the whole test
    s = Scheduler([w], TenantBudget(1_000_000), max_in_flight=1, budget_s={BATCH: 0.2, INTERACTIVE: 0.1})
    submit(s, out=1, now=now)
    t = submit(s, out=1, now=now)  # about 33 ms of work, 200 ms budget
    task = asyncio.create_task(s.run())
    try:
        with anyio.fail_after(2):
            await t.result
    finally:
        task.cancel()
    assert dropped(t) == "queue_timeout"


async def test_skip_cap_holds_even_when_one_pass_sends_many():
    """Ten small requests are ready in the same pass; only MAX_SKIPS may pass the big one."""
    w = routing.Worker("w", "http://w", WorkerState(10_000, NOW, kv_usage=0.81))
    s = line(w, max_in_flight=0)  # nothing can be sent while we line them up
    big = submit(s, prompt=1_500, out=500)
    small = [submit(s) for _ in range(10)]
    s.max_in_flight = 100
    s.dispatch(NOW)
    assert big.skips == MAX_SKIPS
    assert sum(sent_to(t) is w for t in small) == MAX_SKIPS


async def test_drop_caused_by_load_is_503_not_429():
    # 100 + 1,100 tokens is about 8.8 s on an idle worker, under the 10 s budget;
    # 8 waiting in vLLM adds 1.6 s, so it can't make it now. That's our load: 503.
    s = line(worker(waiting=8))
    t = submit(s, INTERACTIVE, prompt=100, out=1_100)
    assert dropped(t) == "queue_timeout"
    assert sent_to(t).status == 503


async def test_cancelled_while_waiting_is_removed_and_refunded():
    w = worker()
    s = line(w, max_in_flight=1)
    submit(s)
    t = submit(s)
    left = s.budget.left("t", NOW)
    task = asyncio.create_task(s.wait(t))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert s.waiting == [] and w.in_flight == 1
    assert s.budget.left("t", NOW) >= left + 200


async def test_cancelled_after_getting_a_worker_is_refunded():
    w = worker()
    s = line(w, max_in_flight=1)
    submit(s)
    t = submit(s)
    task = asyncio.create_task(s.wait(t))
    await asyncio.sleep(0)
    s.release(w, now=NOW)
    left = s.budget.left("t", NOW)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert s.budget.left("t", NOW) >= left + 200


async def test_failing_disconnect_check_still_cleans_up(monkeypatch):
    monkeypatch.setattr(scheduler, "DISCONNECT_CHECK_S", 0.01)
    w = worker()
    s = line(w, max_in_flight=1)
    submit(s)
    t = submit(s)

    async def broken():
        raise RuntimeError("receive failed")

    with pytest.raises(RuntimeError):
        await s.wait(t, broken)
    assert s.waiting == []


async def test_waiter_gives_up_if_the_line_check_stops(monkeypatch):
    """Backstop: no run() loop and no traffic, yet the waiter still ends."""
    monkeypatch.setattr(scheduler, "DISCONNECT_CHECK_S", 0.01)
    monkeypatch.setattr(scheduler, "OVERDUE_S", 0.0)
    now = time.time()
    w = routing.Worker("w", "http://w", WorkerState(100_000, now + 60))
    s = Scheduler([w], TenantBudget(1_000_000), max_in_flight=1, budget_s={BATCH: 0.05, INTERACTIVE: 0.05})
    submit(s, out=1, now=now)
    t = submit(s, out=1, now=now)
    with anyio.fail_after(2):
        outcome = await s.wait(t)
    assert outcome.reason == "queue_timeout" and s.waiting == []


async def test_run_loop_survives_an_error(monkeypatch, caplog):
    monkeypatch.setattr(scheduler, "TICK_S", 0.01)
    s = line(worker())
    calls = []

    def flaky(now):
        calls.append(now)
        if len(calls) == 1:
            raise RuntimeError("bad")

    monkeypatch.setattr(s, "dispatch", flaky)
    task = asyncio.create_task(s.run())
    with anyio.fail_after(2):
        while len(calls) < 3:
            await asyncio.sleep(0.01)
    task.cancel()
    assert "priority line check failed" in caplog.text


def dropped_reason(ticket):
    outcome = ticket.result.result()
    return outcome.reason if isinstance(outcome, admission.Decision) else None


async def test_early_leave_after_patience_when_allowed(monkeypatch):
    monkeypatch.setattr(scheduler, "DISCONNECT_CHECK_S", 0.01)
    now = time.time()
    w = routing.Worker("w", "http://w", WorkerState(100_000, now + 60))
    s = Scheduler([w], TenantBudget(10_000), max_in_flight=1)  # slow refill, so the refund shows
    submit(s, now=now)
    t = submit(s, INTERACTIVE, now=now, tenant="chat")
    left = s.budget.left("chat", time.time())
    answers = iter([False, True])  # not yet, then yes
    with anyio.fail_after(2):
        outcome = await s.wait(t, leave_after_s=0.05, may_leave=lambda: next(answers))
    assert outcome.reason == "queue_wait" and outcome.status == 503
    assert time.time() - now >= 0.05
    assert s.waiting == [] and w.in_flight == 1
    assert left < s.budget.capacity - 150  # it was charged 200...
    assert s.budget.left("chat", time.time()) == s.budget.capacity  # ...and got them back


async def test_no_early_leave_once_a_worker_is_given():
    w = worker()
    s = line(w, max_in_flight=1)
    submit(s)
    t = submit(s)
    s.release(w, now=NOW)  # t gets the slot before its wait() runs
    asked = []
    outcome = await s.wait(t, leave_after_s=0.0, may_leave=lambda: asked.append(1) or True)
    assert outcome is w and asked == []


async def test_patience_zero_asks_at_once():
    w = worker()
    s = line(w, max_in_flight=1)
    submit(s)
    t = submit(s, now=time.time())
    with anyio.fail_after(0.3):  # well under DISCONNECT_CHECK_S
        outcome = await s.wait(t, leave_after_s=0.0, may_leave=lambda: True)
    assert outcome.reason == "queue_wait"


async def test_gone_client_is_never_offered_the_early_leave():
    w = worker()
    s = line(w, max_in_flight=1)
    submit(s)
    t = submit(s, now=time.time())
    asked = []

    async def gone():
        return True

    outcome = await s.wait(t, gone, leave_after_s=0.0, may_leave=lambda: asked.append(1) or True)
    assert outcome is None and asked == [] and s.waiting == []
