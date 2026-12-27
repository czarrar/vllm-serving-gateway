"""Admission: can we take this request right now?

Two halves. admit() runs after the guard and checks the request itself:
fits the model, tenant has budget, some worker has numbers. Then the
request joins the priority queue (control/scheduler.py), which runs
check_worker() on a worker before sending the request there: KV pressure,
vLLM's queue, free KV, time to finish. Rules, their order and the reason -> HTTP
status table follow the instructor's Class 6 gateway
(class6/gateway/signals.py: should_shed(), estimate_total(), SHED_HTTP;
class6/gateway/admission.py: Gateway.handle()). Changes from hers:
- rules check the one worker the router picked; hers checks the fleet as a
  whole (highest KV usage, total waiting, headroom summed over replicas)
- worker numbers come from vLLM's /metrics, read once a second, and are not
  adjusted for requests sent since (hers aren't either), so a burst between
  two reads can pass the headroom and queue rules on one worker. Queue wait
  and time per token are still her placeholder constants (hers switch to
  measured values when vLLM reports them)
- free KV is counted in tokens the cache can hold (vLLM prints this at
  startup), not her free fraction x max_model_len
- a worker with no numbers (unreachable, or not read yet) is `no_signal`,
  the same as stale numbers
- new first rule: too_long_for_model, prompt + max_tokens over the model's
  context window, which vLLM would reject anyway
- a tenant is charged when its request joins the line (hers charges even
  if a later rule sheds it) and refunded if it never reaches a worker;
  budgets live in memory, not in her store
- the error `type` is our reason code, like the guard's; hers is an OpenAI
  error class (rate_limit_error, server_is_overloaded), so her third
  SHED_HTTP column is dropped, and so is `estimate_s` in the error body
- a worker that fails a rule makes the request wait in line, not fail; the
  line drops it later (queue_timeout, no_signal, deadline_unmeetable) if no
  worker frees up
"""

from __future__ import annotations

import time
from dataclasses import dataclass

TOKENS_PER_MIN = 10_000        # each tenant's budget of prompt + max_tokens, as in hers
STALE_S = 5.0                  # worker numbers older than this are not trusted
KV_PRESSURE = 0.90             # shed when the worker's KV cache is over 90% full
WAITING_CEILING = 8            # shed when more than this many requests wait inside vLLM
DEFAULT_TIMEOUT_S = 30.0       # how long a caller is willing to wait
MAX_MODEL_LEN = 2048           # TinyLlama's context window (prompt + output)

# Her placeholder speeds. We replace them with numbers measured on the GPU.
PREFILL_TOKENS_PER_S = 4000.0  # how fast the worker reads a prompt
INTER_TOKEN_S = 0.008          # time per output token
QUEUE_WAIT_PER_REQUEST_S = 0.2 # wait added by each request ahead of us

# reason -> (HTTP status, Retry-After seconds or None), from her SHED_HTTP.
# 429 means "you asked for too much", 503 means "we are too busy right now".
# 503s (and 502 worker_unreachable) may go to the fallback model (control/overflow.py).
SHED_HTTP: dict[str, tuple[int, int | None]] = {
    "too_long_for_model": (400, None),
    "tenant_tokens": (429, 2),
    "deadline_unmeetable": (429, None),
    "no_signal": (503, 1),
    "kv_pressure": (503, 5),
    "queue_depth": (503, 5),
    "no_headroom": (503, 5),
    "queue_timeout": (503, 2),
    "queue_full": (503, 2),
    "queue_wait": (503, 2),
    "warming_up": (503, 5),
}

MESSAGES = {
    "too_long_for_model": f"prompt + max_tokens is over the model's {MAX_MODEL_LEN}-token window",
    "tenant_tokens": "tenant is over its tokens-per-minute budget",
    "deadline_unmeetable": "request would not finish before its timeout",
    "no_signal": "worker load is unknown (no fresh numbers from any worker)",
    "kv_pressure": "worker KV cache is nearly full",
    "queue_depth": "too many requests are already waiting",
    "no_headroom": "not enough free KV cache for this request",
    "queue_timeout": "waited in line until it could no longer finish before its deadline",
    "queue_full": "the gateway's line is full",
    "queue_wait": "left the line for the fallback model, which could not answer",
    "warming_up": "no worker is warm yet (control/warmup.py)",
}


@dataclass
class WorkerState:
    """What we know about the worker's load at one moment."""
    kv_capacity_tokens: int  # tokens the whole KV cache holds
    measured_at: float       # when these numbers were read (time.time())
    kv_usage: float = 0.0    # fraction of the cache in use, 0 to 1
    waiting: int = 0         # requests queued inside vLLM
    running: int = 0         # requests in vLLM's current batch

    def free_tokens(self) -> int:
        return int((1.0 - self.kv_usage) * self.kv_capacity_tokens)


@dataclass(frozen=True)
class Decision:
    ok: bool
    reason: str = "ok"
    status: int = 200
    retry_after_s: int | None = None
    estimate_s: float | None = None

    @property
    def message(self) -> str:
        return MESSAGES.get(self.reason, "")


class TenantBudget:
    """Token bucket per tenant: holds up to tokens_per_min and refills continuously."""

    def __init__(self, tokens_per_min: int = TOKENS_PER_MIN) -> None:
        self.capacity = float(tokens_per_min)
        self.refill_per_s = tokens_per_min / 60.0
        self._buckets: dict[str, tuple[float, float]] = {}  # tenant -> (tokens left, when)

    def left(self, tenant: str, now: float) -> float:
        tokens, when = self._buckets.get(tenant, (self.capacity, now))
        return min(self.capacity, tokens + max(0.0, now - when) * self.refill_per_s)

    def spend(self, tenant: str, cost: int, now: float) -> None:
        self._buckets[tenant] = (self.left(tenant, now) - cost, now)

    def refund(self, tenant: str, cost: int, now: float) -> None:
        """Give back tokens for a request that never reached a worker."""
        self.spend(tenant, -cost, now)


def estimate_seconds(state: WorkerState, prompt_tokens: int, max_tokens: int) -> float:
    """Rough time to finish: wait in line, read the prompt, then write every output token."""
    wait = state.waiting * QUEUE_WAIT_PER_REQUEST_S
    return wait + prompt_tokens / PREFILL_TOKENS_PER_S + max_tokens * INTER_TOKEN_S


def check_worker(
    state: WorkerState | None,
    prompt_tokens: int,
    max_tokens: int,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    now: float,
) -> Decision:
    """The rules about one worker's load. The router also uses this to skip
    a worker that can't take the request."""
    if state is None or now - state.measured_at > STALE_S:
        return shed("no_signal")
    if state.kv_usage > KV_PRESSURE:
        return shed("kv_pressure")
    if state.waiting > WAITING_CEILING:
        return shed("queue_depth")
    if state.free_tokens() < prompt_tokens + max_tokens:
        return shed("no_headroom")
    estimate = estimate_seconds(state, prompt_tokens, max_tokens)
    if estimate > timeout_s:
        return shed("deadline_unmeetable", estimate)
    return Decision(True, estimate_s=estimate)


def admit(
    budget: TenantBudget,
    *,
    tenant: str,
    prompt_tokens: int,
    max_tokens: int,
    have_signal: bool,
    have_warm: bool = True,
    now: float | None = None,
) -> Decision:
    """The rules about the request itself, checked in order before it joins the
    line; the first that fails decides. `have_signal` is whether any worker
    has fresh numbers; `have_warm`, whether one of those is warm. The worker
    rules (check_worker()) run when the queue tries to send it
    (control/scheduler.py)."""
    now = time.time() if now is None else now
    need = prompt_tokens + max_tokens  # KV tokens the request holds at its longest

    if need > MAX_MODEL_LEN:
        return shed("too_long_for_model")
    if budget.left(tenant, now) < need:
        return shed("tenant_tokens")
    if not have_signal:  # fail now rather than wait in line for a worker we can't see
        return shed("no_signal")
    if not have_warm:  # numbers, but every worker is still warming up
        return shed("warming_up")
    budget.spend(tenant, need, now)
    return Decision(True)


def shed(reason: str, estimate: float | None = None) -> Decision:
    status, retry = SHED_HTTP[reason]
    return Decision(False, reason, status, retry, estimate)
