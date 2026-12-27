"""Overflow: send a request we would refuse for load to a fallback model.

When the gateway is too busy to serve a request, or the worker it picked
can't be reached, the request can go to a second OpenAI-compatible endpoint
instead (the instructor's example: Superlinked serving Qwen3.5 4B). The
answer carries `X-Via: overflow`; every other answer is `X-Via: local`.

Which refusals leave (LEAVE_REASONS):
- 503 no_signal, queue_full, queue_timeout, warming_up: we are busy, can't see
  any worker, or no worker is warm yet
- 503 queue_wait: an interactive request waited OVERFLOW_PATIENCE_S in line
  while overflow could take it (Scheduler.wait(), with reserve() as the check)
- 502 worker_unreachable: we never connected, so nothing ran twice
Everything else stays local: 400s (the fallback would refuse them too), 429s
(the tenant asked for too much; overflow would let it skip its budget), and
worker_error / worker_timeout (the worker may already have generated).

Spend limits, checked before each send:
- off: no OVERFLOW_BASE_URL
- total_cap: OVERFLOW_MAX_REQS requests since start (default 20, from her
  .env.example; her code has no cap when it is unset)
- minute_cap: OVERFLOW_PER_MIN requests in the last 60 s
- paused: OVERFLOW_ERRORS_TO_PAUSE failures in a row pause it for OVERFLOW_PAUSE_S
A request that can't go, or whose fallback call fails, gets the local
refusal it would have had, with an `X-Overflow` header saying why.

Adapted from the instructor's Class 6 router (class6/router/overflow.py,
Overflow.send(), _clamp_max_tokens(), _backup_http(); class6/.env.example).
Same env names, 64-token cap, 20-request cap, and the rule that 503s leave
and 429s stay. Changes from hers:
- she wraps the whole local path and looks at its status; ours is called at
  each place the gateway refuses, by reason, so it can tell a 502 that never
  connected from one that may have run
- she retries a local 500 once; we don't retry locally
- she sends only model, messages and max_tokens, with the request's own
  timeout; we pass the other guarded fields through (temperature, for
  example), force n=1, drop NOT_SENT, and use OVERFLOW_TIMEOUT_S
- caps can't be negative (she treats a negative OVERFLOW_MAX_REQS as no cap);
  OVERFLOW_MAX_TOKENS and OVERFLOW_ERRORS_TO_PAUSE must be at least 1
- new: per-minute cap, pause after repeated failures, early leave for
  interactive requests, and a local refusal (not her backend's error) when
  the fallback fails
- async httpx instead of the OpenAI client or urllib
- like hers, this module knows nothing about admission, routing or the
  queue; the gateway decides when to call it
"""

from __future__ import annotations

import os
import time
from collections import Counter, deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import httpx
from fastapi.responses import Response

LEAVE_REASONS = frozenset(
    {"no_signal", "queue_full", "queue_timeout", "queue_wait", "warming_up", "worker_unreachable"}
)
VIA_HEADER = "X-Via"                  # every answer: local or overflow
REASON_HEADER = "X-Overflow-Reason"   # overflow answers: the local refusal it replaced
SKIP_HEADER = "X-Overflow"            # local refusals that could have left: why they didn't
WINDOW_S = 60.0                       # the per-minute cap's window
# Fields that would get past the token cap: OpenAI-style servers read
# max_completion_tokens before max_tokens, and n asks for several answers.
NOT_SENT = frozenset({"max_completion_tokens", "best_of"})


@dataclass(frozen=True)
class Settings:
    base_url: str = ""         # e.g. https://api.superlinked.com/v1; empty turns overflow off
    api_key: str = ""
    model: str = ""            # the fallback's model name, sent in place of ours
    max_tokens: int = 64       # output cap on the fallback, to bound spend
    max_requests: int = 20     # total since the gateway started
    per_minute: int = 10
    errors_to_pause: int = 3   # failures in a row before pausing
    pause_s: float = 30.0
    timeout_s: float = 20.0    # one fallback call, connect to last byte
    patience_s: float = 2.0    # an interactive request's longest wait in line while overflow is open

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "Settings":
        def get(name: str, default: str) -> str:
            return env.get(name, "").strip() or default

        settings = cls(
            base_url=get("OVERFLOW_BASE_URL", "").rstrip("/"),
            api_key=get("OVERFLOW_API_KEY", ""),
            model=get("OVERFLOW_MODEL", ""),
            max_tokens=int(get("OVERFLOW_MAX_TOKENS", "64")),
            max_requests=int(get("OVERFLOW_MAX_REQS", "20")),
            per_minute=int(get("OVERFLOW_PER_MIN", "10")),
            errors_to_pause=int(get("OVERFLOW_ERRORS_TO_PAUSE", "3")),
            pause_s=float(get("OVERFLOW_PAUSE_S", "30")),
            timeout_s=float(get("OVERFLOW_TIMEOUT_S", "20")),
            patience_s=float(get("OVERFLOW_PATIENCE_S", "2")),
        )
        if settings.base_url and not settings.model:
            raise ValueError("OVERFLOW_MODEL must be set when OVERFLOW_BASE_URL is")
        if settings.max_tokens < 1 or settings.errors_to_pause < 1:
            raise ValueError("OVERFLOW_MAX_TOKENS and OVERFLOW_ERRORS_TO_PAUSE must be at least 1")
        if min(settings.max_requests, settings.per_minute, settings.pause_s, settings.patience_s) < 0:
            raise ValueError("OVERFLOW_MAX_REQS, _PER_MIN, _PAUSE_S and _PATIENCE_S can't be negative")
        if settings.timeout_s <= 0:
            raise ValueError("OVERFLOW_TIMEOUT_S must be above 0")
        return settings


@dataclass(frozen=True)
class Result:
    answer: Response | None  # the fallback's answer, or None if it didn't go or failed
    note: str                # "ok", "error", or why it didn't go (off, paused, total_cap, minute_cap)


class Overflow:
    def __init__(
        self, settings: Settings, client: httpx.AsyncClient,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.settings = settings
        self.client = client
        self.clock = clock
        self.sent = 0                     # calls made, counted against max_requests
        self.recent: deque[float] = deque()  # when each call in the last WINDOW_S was made
        self.errors_in_row = 0
        self.paused_until = 0.0
        self.ok = 0
        self.errors = 0
        self.by_reason: Counter[str] = Counter()  # calls made, by the local refusal they replaced
        self.skipped: Counter[str] = Counter()    # requests that could have left but didn't, by why

    @property
    def enabled(self) -> bool:
        return bool(self.settings.base_url)

    def blocked(self) -> str | None:
        """Why the fallback can't take a request right now, or None if it can."""
        now = self.clock()
        if not self.enabled:
            return "off"
        if now < self.paused_until:
            return "paused"
        if self.sent >= self.settings.max_requests:
            return "total_cap"
        while self.recent and now - self.recent[0] >= WINDOW_S:
            self.recent.popleft()
        if len(self.recent) >= self.settings.per_minute:
            return "minute_cap"
        return None

    def reserve(self, reason: str) -> str | None:
        """Take one call under the caps now, for a call made shortly after.
        Returns None if taken, or why not. Synchronous, so requests arriving
        together can't all pass the same cap."""
        why = self.blocked()
        if why is not None:
            return why
        self.sent += 1
        self.recent.append(self.clock())
        self.by_reason[reason] += 1
        return None

    async def send(self, payload: dict, reason: str, *, reserved: bool = False) -> Result:
        """Send a guarded request to the fallback. `reason` is the local refusal
        it replaces; the caller has already checked it is in LEAVE_REASONS.
        `reserved`: the caller already took this call with reserve()."""
        if not reserved:
            why = self.reserve(reason)
            if why is not None:
                self.skipped[why] += 1
                return Result(None, why)

        s = self.settings
        body = {k: v for k, v in payload.items() if k not in NOT_SENT}
        body.update(model=s.model, max_tokens=min(int(payload["max_tokens"]), s.max_tokens), n=1)
        headers = {"Authorization": f"Bearer {s.api_key}"} if s.api_key else {}
        try:
            resp = await self.client.post(
                f"{s.base_url}/chat/completions", json=body, headers=headers, timeout=s.timeout_s,
            )
            good = resp.status_code == 200 and isinstance(resp.json(), dict)
        except (httpx.HTTPError, ValueError):  # ValueError: the body isn't JSON
            good = False
        if not good:
            self.errors += 1
            self.errors_in_row += 1
            if self.errors_in_row >= s.errors_to_pause:
                self.paused_until = self.clock() + s.pause_s
                self.errors_in_row = 0
            return Result(None, "error")
        self.ok += 1
        self.errors_in_row = 0
        answer = Response(
            content=resp.content, status_code=200,
            media_type=resp.headers.get("content-type", "application/json"),
        )
        answer.headers[VIA_HEADER] = "overflow"
        answer.headers[REASON_HEADER] = reason
        return Result(answer, "ok")

    def stats(self) -> dict:
        return {
            "enabled": self.enabled,
            "model": self.settings.model,
            "sent": self.sent,
            "ok": self.ok,
            "errors": self.errors,
            "by_reason": dict(self.by_reason),
            "skipped": dict(self.skipped),
            "total_left": max(0, self.settings.max_requests - self.sent),
            "paused_for_s": round(max(0.0, self.paused_until - self.clock()), 1),
        }
