"""Warmup: declare a worker warm only once its time to first token has settled.

A worker can answer /metrics and still be slow on its first real requests:
shapes it hasn't run yet, an empty prefix cache, lazy setup in the engine.
So the gateway never sends user traffic to a worker until warmup passes:

1. Cold. Every worker starts cold. A warm worker goes cold again after
   COLD_AFTER_S (10 s) without fresh /metrics numbers. A vLLM restart takes
   far longer than that, while one missed read (2 s timeout) does not count.
2. Warming. Once a cold worker has fresh numbers, the gateway sends it the
   practice set (practice()) directly: no guard, admission or line, and no
   tenant is charged. Each request streams, so we time the first token.
3. Rounds. The set runs in rounds. A round's score is its slowest time to
   first token. From round MIN_ROUNDS (2) on, the worker is warm once a
   round's score is within SETTLE (20%) of the round before, or within
   SETTLE_FLOOR_MS (5 ms) for tiny numbers. After MAX_ROUNDS (5) it is
   declared warm anyway, flagged `settled: false` in /stats.
4. Failure. A practice request that fails (an error status, an error inside
   the stream, no tokens, over WARMUP_TIMEOUT_S in total) ends the attempt
   and cancels the rest of its group; the worker stays cold and is tried
   again after RETRY_S (5 s). So does a worker whose /metrics went quiet
   while it was warming.

routing.ready() is the list of fresh, warm workers; admission and the line
use it. When some worker has numbers but none is warm, admission refuses
with 503 warming_up, which may go to the fallback.

Adapted from the instructor's Class 6 router/warmup.py, which models the
cost of warming (allocate, dummy forward, CUDA graph buckets, compile cache,
prefix seed) with fixed timings and never sends a request. Changes from hers:
- real practice requests to the real worker; the timings are measured
- "warm" is decided by measured time to first token settling, not by
  finishing a fixed plan within a time budget
- vLLM already allocates the KV cache, compiles and captures CUDA graphs
  before it answers, so ours covers what is left: shapes (a short prompt,
  a long one, four at once) and the app's shared system prompt in the
  prefix cache (her prefix seed, done by sending it instead of recording it)
- both workers warm at the same time (her parallel_slices)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import httpx

from control import admission, guard, routing

MIN_ROUNDS = 2
SETTLE = 0.20            # a round within 20% of the one before counts as settled
SETTLE_FLOOR_MS = 5.0    # or within 5 ms, so tiny numbers don't flap
RETRY_S = 5.0            # wait before warming a worker again after a failure
CHECK_S = 0.5            # how often the loop looks at every worker
PRACTICE_MAX_TOKENS = 16 # enough to run decode a few steps
AT_ONCE = 4              # practice requests sent together, for batch sizes above 1

# Placeholder for the RAG app's system prompt, so the prefix cache holds it
# before the first user asks. Replaced by the app's own once it exists.
APP_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question using only the passages "
    "below. If the passages do not contain the answer, say so."
)
# About 1,350 TinyLlama tokens with the chat template: a large prefill that still leaves room in the
# 2,048-token window for the answer.
LONG_TEXT = "The quick brown fox jumps over the lazy dog. " * 110

log = logging.getLogger(__name__)

COLD, WARMING, WARM = "cold", "warming", "warm"


def ask(content: str, system: str | None = None) -> dict:
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": content})
    return {"model": guard.served_model(), "messages": messages,
            "max_tokens": PRACTICE_MAX_TOKENS, "temperature": 0}


def practice(round_no: int, attempt: int = 1) -> list[list[dict]]:
    """One round: each group runs after the one before; requests in a group
    run together. The long prompt starts with the attempt and round number,
    so vLLM's prefix cache can't serve it from an earlier round and make the
    round look settled when the engine isn't. The system prompt stays the
    same on purpose: having it in the prefix cache is part of being warm."""
    return [
        [ask("Say hello.")],
        [ask(f"Attempt {attempt}, round {round_no}. Summarize this text in one line:\n" + LONG_TEXT)],
        [ask("What is prefill?", system=APP_SYSTEM_PROMPT)],
        [ask(f"Give me a word that starts with {c}.") for c in "ABCD"[:AT_ONCE]],
    ]


@dataclass(frozen=True)
class Settings:
    enabled: bool = True
    max_rounds: int = 5
    timeout_s: float = 30.0      # one practice request
    cold_after_s: float = 10.0   # no fresh numbers this long: cold again

    @classmethod
    def from_env(cls, env: dict | None = None) -> "Settings":
        env = os.environ if env is None else env
        s = cls(
            enabled=env.get("WARMUP", "1").strip().lower() not in ("0", "false", "no", "off"),
            max_rounds=int(env.get("WARMUP_MAX_ROUNDS") or 5),
            timeout_s=float(env.get("WARMUP_TIMEOUT_S") or 30.0),
            cold_after_s=float(env.get("WARMUP_COLD_AFTER_S") or 10.0),
        )
        if s.max_rounds < MIN_ROUNDS:
            raise ValueError(f"WARMUP_MAX_ROUNDS must be at least {MIN_ROUNDS}")
        if s.timeout_s <= 0:
            raise ValueError("WARMUP_TIMEOUT_S must be above 0")
        if s.cold_after_s < admission.STALE_S:
            raise ValueError(f"WARMUP_COLD_AFTER_S must be at least {admission.STALE_S} (STALE_S)")
        return s


class WarmupError(Exception):
    pass


def settled(before_ms: float, now_ms: float) -> bool:
    """A round's slowest time to first token is close enough to the round before."""
    gap = abs(now_ms - before_ms)
    return gap <= SETTLE_FLOOR_MS or gap <= SETTLE * before_ms


async def first_token_ms(client: httpx.AsyncClient, worker: routing.Worker,
                         payload: dict, timeout_s: float) -> float:
    """Send one streamed request; return milliseconds until the first chunk.
    Reads the rest of the answer too, so decode runs. vLLM sends its first
    chunk once the engine has produced the first token. The time includes
    opening the connection, which makes round 1 look a little slower; that
    can only delay "warm", never hurry it. timeout_s covers the whole request."""
    start = time.perf_counter()
    first = None
    async with asyncio.timeout(timeout_s):
        async with client.stream("POST", f"{worker.url}/v1/chat/completions",
                                 json={**payload, "stream": True}) as resp:
            if resp.status_code != 200:
                raise WarmupError(f"status {resp.status_code}")
            async for line in resp.aiter_lines():
                data = line[5:].strip() if line.startswith("data:") else ""
                if not data or data == "[DONE]":
                    continue
                chunk = json.loads(data)
                # vLLM reports an error after the stream has started as a
                # data line with "error", under status 200.
                if "error" in chunk or "choices" not in chunk:
                    raise WarmupError(f"error in stream: {str(chunk.get('error', chunk))[:200]}")
                if first is None:
                    first = (time.perf_counter() - start) * 1000
    if first is None:
        raise WarmupError("no tokens in the answer")
    return first


Measure = Callable[[routing.Worker, dict], Awaitable[float]]


@dataclass
class Record:
    """One worker's warmup, for /stats."""
    state: str = COLD
    rounds: list[list[float]] = field(default_factory=list)  # last attempt: ms per request
    settled: bool | None = None
    warmed_at: float | None = None
    times_warmed: int = 0
    error: str | None = None
    retry_at: float = 0.0
    seen_at: float | None = None  # last time it had fresh numbers
    attempts: int = 0

    def view(self) -> dict:
        return {
            "state": self.state,
            "slowest_ms_by_round": [round(max(r), 1) for r in self.rounds],
            "settled": self.settled,
            "warmed_at": self.warmed_at,
            "times_warmed": self.times_warmed,
            "error": self.error,
        }


class Warmup:
    def __init__(self, settings: Settings, workers: list[routing.Worker],
                 client: httpx.AsyncClient | None = None, measure: Measure | None = None,
                 clock: Callable[[], float] = time.time) -> None:
        self.settings = settings
        self.workers = workers
        self.client = client
        self.measure = measure or (lambda w, p: first_token_ms(self.client, w, p, settings.timeout_s))
        self.clock = clock
        self.records = {w.name: Record() for w in workers}
        self.tasks: dict[str, asyncio.Task] = {}
        for w in workers:  # off: everyone counts as warm, as before warmup existed
            w.warm = not settings.enabled
            if not settings.enabled:
                self.records[w.name].state = WARM

    def check(self) -> None:
        """One look at every worker: cool down the ones gone quiet, start
        warming the cold ones that have numbers."""
        if not self.settings.enabled:
            return
        now = self.clock()
        for w in self.workers:
            rec = self.records[w.name]
            is_fresh = bool(routing.fresh([w], now))
            if is_fresh:
                rec.seen_at = now
            quiet = self.quiet(rec, now)
            if rec.state == WARM and quiet:
                w.warm = False
                rec.state = COLD
                log.warning("%s went cold: no fresh numbers for %.0f s", w.name, self.settings.cold_after_s)
            if rec.state == COLD and is_fresh and now >= rec.retry_at:
                rec.state = WARMING
                self.tasks[w.name] = asyncio.create_task(self.warm(w))

    def quiet(self, rec: Record, now: float) -> bool:
        return rec.seen_at is None or now - rec.seen_at > self.settings.cold_after_s

    async def warm(self, worker: routing.Worker) -> None:
        """Run rounds until the slowest time to first token settles."""
        rec = self.records[worker.name]
        rec.rounds, rec.settled, rec.error = [], None, None
        attempt = rec.attempts = rec.attempts + 1
        try:
            for n in range(1, self.settings.max_rounds + 1):
                rec.rounds.append(await self.round(worker, n, attempt))
                slowest = [max(r) for r in rec.rounds]
                log.info("%s warmup round %d: slowest first token %.1f ms", worker.name, n, slowest[-1])
                if n >= MIN_ROUNDS and settled(slowest[-2], slowest[-1]):
                    rec.settled = True
                    break
            else:
                rec.settled = False
                log.warning("%s warm after %d rounds without settling", worker.name, self.settings.max_rounds)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # stays cold; tried again after RETRY_S
            rec.state, rec.error = COLD, f"{type(exc).__name__}: {exc}"
            rec.retry_at = self.clock() + RETRY_S
            log.warning("%s warmup failed: %s", worker.name, rec.error)
            return
        now = self.clock()
        if self.quiet(rec, now):  # its /metrics went quiet while warming: start again later
            rec.state, rec.error = COLD, "no fresh numbers while warming"
            return
        rec.state, rec.warmed_at = WARM, now
        rec.times_warmed += 1
        worker.warm = True

    async def round(self, worker: routing.Worker, round_no: int, attempt: int = 1) -> list[float]:
        times: list[float] = []
        for group in practice(round_no, attempt):
            try:
                # A TaskGroup cancels the rest of the group if one request fails.
                async with asyncio.TaskGroup() as tg:
                    tasks = [tg.create_task(self.measure(worker, p)) for p in group]
            except* Exception as group_error:
                raise group_error.exceptions[0] from None
            times += [t.result() for t in tasks]
        return times

    async def run(self) -> None:
        while True:
            try:
                self.check()
            except Exception:
                log.exception("warmup check failed")
            await asyncio.sleep(CHECK_S)

    async def stop(self) -> None:
        for task in self.tasks.values():
            task.cancel()
        for task in self.tasks.values():
            with contextlib.suppress(asyncio.CancelledError):
                await task

    def stats(self) -> dict:
        return {"enabled": self.settings.enabled,
                "workers": {name: rec.view() for name, rec in self.records.items()}}
