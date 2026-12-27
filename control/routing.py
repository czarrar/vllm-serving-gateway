"""Routing: which worker gets the request.

Policy: least-loaded. The load score is the instructor's Class 6
score_load() (class6/gateway/signals.py): (waiting + running) / max_num_seqs
+ KV usage, lower is better. Reading vLLM's /metrics is adapted from her
parse_vllm_metrics() (class6/router/pools.py).

Near ties go to a random worker: any worker whose score is within
TIE_MARGIN (0.01, about one point of KV usage or 2-3 requests) of the best
is equally likely. KV usage is up to a second old and moves by a point or
two between reads, so a smaller gap than that says nothing about which
worker is really less busy; always taking the first one would send every
such request to worker-0. The cost: during a burst the two workers can
drift up to TIE_MARGIN apart (2-3 requests) before in_flight forces the
next request to the other one.

Why not her power of two choices (sample two workers at random, take the
better one)? With exactly two workers it samples both every time, so it is
least-loaded. Its other benefit, stopping many router copies that read the
same stale numbers from herding onto one worker, doesn't apply: we run one
gateway. Prefix-aware routing (her level 3) needs to know what each worker
has cached; we decide on it after measuring the RAG app's prompts.

Staleness: /metrics is read once a second, and requests arrive faster than
that. So the gateway also counts requests it has sent to each worker and not
yet heard back from (in_flight), and the score uses whichever is larger,
vLLM's waiting + running or in_flight. Each one adds only 1/256 to the score,
while KV usage stays frozen until the next read, so this spreads a burst
only when the two workers' scores are close: a worker reading 3% less KV
still takes about the first 6 requests of a burst (until the gap is inside
TIE_MARGIN; after that the picks are random between the two). Admission has the same
gap: its headroom and queue rules also use the last reading.

Each reading also keeps the bucket counts of vLLM's time-to-first-token
histogram and its sum (Worker.ttft) for control/ramp.py; routing doesn't use them.

Changes from hers:
- reads only the three gauges routing and admission use (plus the histogram
  above, for the ramp)
- adds up waiting and running over all series and keeps the highest KV usage
  (vLLM writes one series per engine); hers keeps the first series
- no gpu_cache_usage_perc fallback or percent rescaling: vLLM 0.13, the
  version on our box, only exports kv_cache_usage_perc, as a 0-1 fraction
- skips a worker that fails an admission rule when the other can take the
  request; hers drops "saturating" workers (KV more than 80% used)
- near ties are broken at random; hers takes the first worker listed
- a worker whose /metrics read fails, or that refuses a connection, has no
  numbers until the next good read, so it gets no traffic (hers marks it
  unhealthy)
"""

from __future__ import annotations

import asyncio
import logging
import math
import random
import re
import time
from dataclasses import dataclass

import httpx

from control import admission
from control.admission import WorkerState

# vLLM 0.13's default batch limit on GPUs under 70 GB, such as our A10G.
# Change it if we start vLLM with --max-num-seqs.
# Hers is 8 (her lab's --max-num-seqs).
MAX_NUM_SEQS = 256
SCRAPE_INTERVAL_S = 1.0  # how often we read each worker's /metrics, as in hers
TIE_MARGIN = 0.01        # scores closer than this count as a tie
RNG = random.Random()    # tests swap this for a fixed choice
SCRAPE_TIMEOUT_S = 2.0

# vLLM metric name -> our field
GAUGES = {
    "vllm:num_requests_waiting": "waiting",
    "vllm:num_requests_running": "running",
    "vllm:kv_cache_usage_perc": "kv_usage",
}
TTFT = "vllm:time_to_first_token_seconds"  # histogram, for control/ramp.py
LE = re.compile(r'[{,]le="([^"]+)"')
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Histogram:
    """A Prometheus histogram, added up over series (vLLM writes one per engine)."""
    buckets: dict[float, float]  # cumulative count per upper bound in seconds, +Inf included
    sum: float | None = None     # total seconds; None if _sum isn't exported

    @property
    def count(self) -> float:
        return self.buckets[math.inf]


@dataclass
class Worker:
    name: str
    url: str
    state: WorkerState | None = None  # last /metrics reading; None = no numbers
    in_flight: int = 0                # requests sent here, answer not back yet
    warm: bool = True                 # set by control/warmup.py; False = no user traffic
    slots: int | None = None          # set by control/ramp.py; None = the line's full limit
    peak_in_flight: int = 0           # most in_flight since the ramp last looked
    ttft: Histogram | None = None     # vLLM's time to first token at the last reading

    def requests(self) -> int:
        reported = 0 if self.state is None else self.state.waiting + self.state.running
        return max(reported, self.in_flight)


def load(worker: Worker) -> float:
    """Her score_load(): share of the batch in use plus share of the KV cache in use."""
    kv_usage = 0.0 if worker.state is None else worker.state.kv_usage
    return worker.requests() / MAX_NUM_SEQS + kv_usage


def fresh(workers: list[Worker], now: float) -> list[Worker]:
    """Workers whose numbers are recent enough to trust."""
    return [
        w for w in workers
        if w.state is not None and now - w.state.measured_at <= admission.STALE_S
    ]


def ready(workers: list[Worker], now: float) -> list[Worker]:
    """Workers that may get user traffic: fresh numbers and warm."""
    return [w for w in fresh(workers, now) if w.warm]


def pick(
    workers: list[Worker],
    *,
    prompt_tokens: int,
    max_tokens: int,
    timeout_s: float = admission.DEFAULT_TIMEOUT_S,
    now: float,
) -> Worker | None:
    """The least-loaded worker that passes admission's worker rules; a random
    one among those within TIE_MARGIN of the best.

    If none passes, the least-loaded one anyway, so the caller can report why.
    None if no worker is ready (fresh numbers and warm).
    """
    ranked = sorted(ready(workers, now), key=load)
    if not ranked:
        return None
    passing = [
        w for w in ranked
        if admission.check_worker(
            w.state, prompt_tokens, max_tokens, timeout_s=timeout_s, now=now
        ).ok
    ]
    if not passing:
        return ranked[0]
    best = load(passing[0])
    return RNG.choice([w for w in passing if load(w) - best <= TIE_MARGIN])


def parse_metrics(text: str) -> dict[str, float]:
    """Pull our three gauges out of vLLM's Prometheus text."""
    out: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(None, 1)[0]
        field = GAUGES.get(name)
        if field is None:
            continue
        # After the name and {labels} come the value and an optional timestamp.
        rest = line[line.rindex("}") + 1:] if "}" in line else line[len(name):]
        try:
            value = float(rest.split()[0])
        except (IndexError, ValueError):
            continue
        if not math.isfinite(value):  # Prometheus allows NaN and +Inf
            continue
        if field == "kv_usage":
            out[field] = max(out.get(field, 0.0), value)
        else:
            out[field] = out.get(field, 0.0) + value
    return out


def parse_histogram(text: str, name: str = TTFT) -> Histogram | None:
    """A histogram's bucket counts and sum, added up over series. None if it
    isn't there (no +Inf bucket)."""
    buckets: dict[float, float] = {}
    total: float | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith(name + "_bucket{"):
            le = LE.search(line)
            try:
                bound = float(le.group(1))  # "+Inf" parses as infinity
                count = float(line[line.rindex("}") + 1:].split()[0])
            except (AttributeError, IndexError, ValueError):
                continue
            if not math.isnan(bound) and math.isfinite(count):
                buckets[bound] = buckets.get(bound, 0.0) + count
        elif line.startswith(name + "_sum"):
            rest = line[line.rindex("}") + 1:] if "}" in line else line[len(name) + 4:]
            try:
                value = float(rest.split()[0])
            except (IndexError, ValueError):
                continue
            if math.isfinite(value):
                total = (total or 0.0) + value
    return Histogram(buckets, total) if math.inf in buckets else None


async def scrape(client: httpx.AsyncClient, worker: Worker, kv_capacity_tokens: int) -> None:
    """Read one worker's /metrics into worker.state; None if the read fails.
    Never raises (except on cancel), so one bad read can't stop poll()."""
    try:
        await _read(client, worker, kv_capacity_tokens)
    except httpx.HTTPError:
        worker.state = worker.ttft = None
    except Exception:
        log.exception("reading %s /metrics failed", worker.name)
        worker.state = worker.ttft = None


async def _read(client: httpx.AsyncClient, worker: Worker, kv_capacity_tokens: int) -> None:
    resp = await client.get(f"{worker.url}/metrics", timeout=SCRAPE_TIMEOUT_S)
    resp.raise_for_status()
    found = parse_metrics(resp.text)
    worker.ttft = parse_histogram(resp.text)
    if not set(GAUGES.values()) <= found.keys():  # still starting, or not vLLM
        worker.state = None
        return
    worker.state = WorkerState(
        kv_capacity_tokens=kv_capacity_tokens,
        measured_at=time.time(),
        kv_usage=found["kv_usage"],
        waiting=int(found["waiting"]),
        running=int(found["running"]),
    )


async def poll(
    client: httpx.AsyncClient,
    workers: list[Worker],
    kv_capacity_tokens: int,
    interval_s: float = SCRAPE_INTERVAL_S,
) -> None:
    """Read every worker's /metrics, wait, repeat. Runs until cancelled."""
    while True:
        await asyncio.gather(*(scrape(client, w, kv_capacity_tokens) for w in workers))
        await asyncio.sleep(interval_s)
