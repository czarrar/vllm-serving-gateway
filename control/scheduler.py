"""Priority queue: hold admitted requests and send them out, most urgent first.

Every admitted request waits here, even if only for a moment, and leaves when
a worker can take it. Order is earliest deadline first (EDF): each request's
deadline is its arrival time plus its class's budget, 10 s for interactive
tenants and 30 s for batch. A tighter budget puts interactive requests ahead,
and a batch request's deadline gets closer the longer it waits, so it
reaches the front in the end instead of starving. Equal deadlines go in
arrival order.

Why the gateway holds the line instead of vLLM: vLLM serves its own waiting
requests first come, first served, so anything we forward loses its place
in our order. Each worker gets at most MAX_IN_FLIGHT requests at a time
(fewer while control/ramp.py ramps it up after it returns), so the waiting
happens here, where the order is ours.

Three guards on plain EDF:
- Can it still make it? Under overload, EDF always serves the request
  closest to its deadline, which is often too late to finish, so the worker
  spends its time on a request that fails and the next one goes the same way.
  Before sending a request we compare its time left with admission's time
  estimate on the best worker; if no worker can finish it in time, it is
  dropped (queue_timeout, 503) and the next one goes. A request that couldn't
  finish within its whole budget even on an idle worker never could have made
  it (deadline_unmeetable, 429).
- Head-of-line blocking. A large request that fits on no worker right now
  (not enough free KV, for example) is skipped so smaller ones behind it can
  go. Each time a request behind it is sent, its skip count goes up; once it
  reaches MAX_SKIPS nothing more may pass it, so it goes next or times out.
- Full line. At MAX_QUEUE waiting requests a new batch request is refused
  (queue_full, 503). A new interactive request instead pushes out the newest
  batch request.

A request that leaves without reaching a worker (dropped, pushed out, client
gone) gets its tokens back from the tenant budget.

From the instructor's Class 6 gateway (class6/gateway/admission.py,
_queue_gate(); class6/gateway/signals.py): dropping requests whose deadline
has passed, and deadline = arrival + timeout. Changes from hers:
- hers records each request and caps the count at max(32, arrivals per
  second x 1 s), then places it right away, so nothing waits; ours is a real
  line that requests wait in
- hers reads a `priority` field but never uses it, and its aging formula
  (effective_deadline()) is never called; ours orders by deadline, which ages
  waiting requests on its own
- class comes from the tenant (INTERACTIVE_TENANTS), not from a field the
  client sets, so a client can't claim to be interactive
- fixed MAX_QUEUE instead of her arrival-rate bound: deadlines and the
  "can it still make it" drop already keep the line short; the cap only
  stops it growing without limit
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from control import admission, routing
from control.admission import Decision, TenantBudget

INTERACTIVE = "interactive"
BATCH = "batch"
# Seconds from arrival to finished answer. Interactive is 10 s, not 5: with her
# placeholder speed (8 ms per output token) a default 512-token answer alone
# takes about 4 s, so 5 s would leave under a second to wait.
BUDGET_S = {INTERACTIVE: 10.0, BATCH: admission.DEFAULT_TIMEOUT_S}
MAX_IN_FLIGHT = 16         # requests sent to one worker and not yet answered
MAX_QUEUE = 64             # requests waiting here
MAX_SKIPS = 3              # times a request can be passed by ones behind it
TICK_S = 0.05              # how often the line is checked when nothing happens
DISCONNECT_CHECK_S = 0.5   # how often a waiting request checks its client is still there
OVERDUE_S = 1.0            # a waiter gives up this long past its deadline if nothing answered
log = logging.getLogger(__name__)


@dataclass(eq=False)
class Ticket:
    """One request waiting in line."""
    tenant: str
    priority: str
    prompt_tokens: int
    max_tokens: int
    arrived: float
    deadline: float
    seq: int                   # arrival order, breaks deadline ties
    result: asyncio.Future     # set to a Worker (go) or a Decision (dropped)
    skips: int = 0
    sent_at: float | None = None

    @property
    def cost(self) -> int:
        return self.prompt_tokens + self.max_tokens

    @property
    def queue_ms(self) -> int:
        return int(((self.sent_at or self.arrived) - self.arrived) * 1000)


@dataclass
class Scheduler:
    workers: list[routing.Worker]
    budget: TenantBudget
    max_in_flight: int = MAX_IN_FLIGHT
    max_queue: int = MAX_QUEUE
    budget_s: dict[str, float] = field(default_factory=lambda: dict(BUDGET_S))
    waiting: list[Ticket] = field(default_factory=list)
    _seq: int = field(default=0, init=False)

    def submit(
        self, *, tenant: str, priority: str, prompt_tokens: int, max_tokens: int,
        now: float | None = None,
    ) -> Ticket | Decision:
        """Put an admitted request in line (its tokens are already spent), then
        try to send it at once. A Decision means it was refused: line full."""
        now = time.time() if now is None else now
        if len(self.waiting) >= self.max_queue:
            batch = [t for t in self.waiting if t.priority == BATCH]
            if priority == BATCH or not batch:
                self.budget.refund(tenant, prompt_tokens + max_tokens, now)
                return admission.shed("queue_full")
            self._drop(max(batch, key=lambda t: t.seq), "queue_full", now)
        self._seq += 1
        ticket = Ticket(
            tenant, priority, prompt_tokens, max_tokens, arrived=now,
            deadline=now + self.budget_s[priority], seq=self._seq,
            result=asyncio.get_running_loop().create_future(),
        )
        self.waiting.append(ticket)
        self.dispatch(now)
        return ticket

    async def wait(
        self, ticket: Ticket, client_gone: Callable[[], Awaitable[bool]] | None = None,
        *, leave_after_s: float | None = None, may_leave: Callable[[], bool] | None = None,
    ) -> routing.Worker | Decision | None:
        """Wait for a worker (go) or a Decision (dropped). None if the client left;
        the request is then out of line and its tokens refunded.

        Early leave (overflow, control/overflow.py): once the request has waited
        leave_after_s and is still in line, call may_leave(); if it returns True
        the request leaves with 503 queue_wait. may_leave() is synchronous and
        runs with no await between it and the leave, so a worker can't be given
        in between. If it returns False, it is asked again every
        DISCONNECT_CHECK_S. A client that has gone is noticed first, so it
        never takes a fallback call."""
        ask_at = None if leave_after_s is None or may_leave is None else ticket.arrived + leave_after_s
        try:
            while True:
                timeout = DISCONNECT_CHECK_S
                if ask_at is not None:
                    timeout = max(0.0, min(timeout, ask_at - time.time()))
                done, _ = await asyncio.wait({ticket.result}, timeout=timeout)
                if done:
                    return ticket.result.result()
                if client_gone is not None and await client_gone():
                    self._leave(ticket)
                    return None
                now = time.time()
                if ask_at is not None and now >= ask_at and ticket in self.waiting:
                    if may_leave():  # no await from here to the drop
                        self._drop(ticket, "queue_wait", now)
                        return ticket.result.result()
                    ask_at = now + DISCONNECT_CHECK_S
                if time.time() > ticket.deadline + OVERDUE_S and ticket in self.waiting:
                    # Backstop: the line should have dropped it by now (is run() alive?).
                    self._drop(ticket, "queue_timeout", time.time())
        except BaseException:  # cancelled, or client_gone() itself failed
            self._leave(ticket)
            raise

    def release(self, worker: routing.Worker, now: float | None = None) -> None:
        """A request sent to `worker` is answered: free its slot, send the next one."""
        worker.in_flight -= 1
        self.dispatch(time.time() if now is None else now)

    def dispatch(self, now: float) -> None:
        """One pass over the line, most urgent first: drop what can't make it,
        send what a worker can take now, skip what has to wait."""
        ready = routing.ready(self.workers, now)  # fresh numbers and warm
        no_worker = "no_signal" if not routing.fresh(self.workers, now) else "warming_up"
        blocked: list[Ticket] = []  # still waiting, in front of the one being looked at
        held = False  # a request has been passed MAX_SKIPS times: send nothing past it
        for ticket in sorted(self.waiting, key=lambda t: (t.deadline, t.seq)):
            if not ready:  # no ready worker: wait, unless the deadline is gone
                if now >= ticket.deadline:
                    self._drop(ticket, no_worker, now)
                else:
                    blocked.append(ticket)
                continue
            best = min(
                admission.estimate_seconds(w.state, ticket.prompt_tokens, ticket.max_tokens)
                for w in ready
            )
            if best > ticket.deadline - now:
                # 429 only if it couldn't fit its budget even with nothing waiting;
                # a drop caused by load is our problem, so 503.
                idle = admission.estimate_seconds(
                    dataclasses.replace(ready[0].state, waiting=0),
                    ticket.prompt_tokens, ticket.max_tokens,
                )
                never = idle > ticket.deadline - ticket.arrived
                self._drop(ticket, "deadline_unmeetable" if never else "queue_timeout", now)
                continue
            if held:
                continue  # still checked for drops above, but not sent
            worker = self._worker_for(ticket, now)
            if worker is None:
                blocked.append(ticket)
                held = ticket.skips >= MAX_SKIPS
                continue
            for t in blocked:
                t.skips += 1
            held = any(t.skips >= MAX_SKIPS for t in blocked)
            self.waiting.remove(ticket)
            worker.in_flight += 1
            worker.peak_in_flight = max(worker.peak_in_flight, worker.in_flight)
            ticket.sent_at = now
            ticket.result.set_result(worker)

    async def run(self) -> None:
        """Re-check the line every TICK_S, so deadlines and new /metrics
        readings take effect even when no request arrives or finishes."""
        while True:
            try:
                self.dispatch(time.time())
            except Exception:  # keep the loop alive; waiters also have a backstop
                log.exception("priority line check failed")
            await asyncio.sleep(TICK_S)

    def slots(self, worker: routing.Worker) -> int:
        """Requests this worker may have at once: max_in_flight, or fewer while it ramps."""
        return self.max_in_flight if worker.slots is None else min(worker.slots, self.max_in_flight)

    def _worker_for(self, ticket: Ticket, now: float) -> routing.Worker | None:
        """A worker with a free slot that passes admission's worker rules, or None."""
        open_slots = [w for w in self.workers if w.in_flight < self.slots(w)]
        time_left = ticket.deadline - now
        worker = routing.pick(
            open_slots, prompt_tokens=ticket.prompt_tokens, max_tokens=ticket.max_tokens,
            timeout_s=time_left, now=now,
        )
        if worker is None or not admission.check_worker(
            worker.state, ticket.prompt_tokens, ticket.max_tokens, timeout_s=time_left, now=now,
        ).ok:
            return None
        return worker

    def _drop(self, ticket: Ticket, reason: str, now: float) -> None:
        self.waiting.remove(ticket)
        self.budget.refund(ticket.tenant, ticket.cost, now)
        ticket.result.set_result(admission.shed(reason))

    def _leave(self, ticket: Ticket) -> None:
        """The client is gone. Out of line with tokens back; if it already
        has a worker, give that slot back."""
        if ticket.result.done() and not ticket.result.cancelled():
            outcome = ticket.result.result()
            if isinstance(outcome, routing.Worker):  # given a worker, never forwarded
                self.budget.refund(ticket.tenant, ticket.cost, time.time())
                self.release(outcome)
            return
        if ticket in self.waiting:
            self.waiting.remove(ticket)
            self.budget.refund(ticket.tenant, ticket.cost, time.time())
        ticket.result.cancel()
