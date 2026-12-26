"""Routing: reading vLLM's /metrics and picking a worker. No servers."""

import asyncio
from contextlib import suppress

import httpx
import pytest

from control import admission, routing
from control.admission import WorkerState

NOW = 1_000.0

# Shaped like vLLM 0.13's /metrics: HELP/TYPE comments, labels, one series per
# engine, other metrics mixed in. Two engines here to check the adding up.
VLLM_METRICS = """\
# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="texttinyllama"} 3.0
vllm:num_requests_running{engine="1",model_name="texttinyllama"} 2.0
# HELP vllm:num_requests_waiting Number of requests waiting to be processed.
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="texttinyllama"} 1.0
vllm:num_requests_waiting{engine="1",model_name="texttinyllama"} 0.0
vllm:num_requests_waiting_by_reason{engine="0",model_name="texttinyllama",reason="capacity"} 7.0
# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="texttinyllama"} 0.25
vllm:kv_cache_usage_perc{engine="1",model_name="texttinyllama"} 0.4 1700000000000
vllm:generation_tokens_total{engine="0",model_name="texttinyllama"} 12345.0
"""


def worker(name="w", in_flight=0, **state) -> routing.Worker:
    return routing.Worker(name, f"http://{name}", WorkerState(10_000, NOW, **state), in_flight)


def pick(workers, prompt_tokens=100, max_tokens=100):
    return routing.pick(workers, prompt_tokens=prompt_tokens, max_tokens=max_tokens, now=NOW)


def test_parse_metrics_adds_counts_and_keeps_highest_kv():
    assert routing.parse_metrics(VLLM_METRICS) == {"running": 5.0, "waiting": 1.0, "kv_usage": 0.4}


def test_parse_metrics_skips_junk_lines():
    text = "vllm:num_requests_running{broken\nvllm:num_requests_waiting not-a-number\nvllm:kv_cache_usage_perc 0.5\n"
    assert routing.parse_metrics(text) == {"kv_usage": 0.5}


def test_load_is_her_score_load():
    w = worker(waiting=2, running=6, kv_usage=0.3)
    assert routing.load(w) == pytest.approx(8 / routing.MAX_NUM_SEQS + 0.3)


def test_in_flight_counts_when_higher_than_reported():
    assert worker(running=1, in_flight=5).requests() == 5
    assert worker(running=7, in_flight=5).requests() == 7


def test_picks_least_loaded():
    busy, quiet = worker("busy", kv_usage=0.5), worker("quiet", kv_usage=0.1)
    assert pick([busy, quiet]) is quiet


def test_near_tie_is_a_random_choice(fixed_tie_break):
    # 0.005 apart is inside TIE_MARGIN: both are offered, least-loaded first.
    a, b = worker("a", kv_usage=0.305), worker("b", kv_usage=0.30)
    pick([a, b])
    assert fixed_tie_break.offered == [[b, a]]


def test_clear_gap_is_not_a_tie(fixed_tie_break):
    a, b = worker("a", kv_usage=0.32), worker("b", kv_usage=0.30)
    assert pick([a, b]) is b
    assert fixed_tie_break.offered == [[b]]


def test_near_tie_really_picks_both(monkeypatch):
    import random
    monkeypatch.setattr(routing, "RNG", random.Random(7))
    a, b = worker("a"), worker("b")
    assert {pick([a, b]).name for _ in range(50)} == {"a", "b"}


def test_tie_only_among_workers_that_pass_the_rules(fixed_tie_break):
    full = worker("full", kv_usage=admission.KV_PRESSURE + 0.005)
    ok = worker("ok", kv_usage=admission.KV_PRESSURE - 0.004)
    assert pick([full, ok]) is ok
    assert fixed_tie_break.offered == [[ok]]


def test_in_flight_separates_workers_beyond_the_margin():
    # 3 requests in flight is 3/256 = 0.0117, more than TIE_MARGIN.
    a, b = worker("a", in_flight=3), worker("b")
    assert pick([a, b]) is b


def test_fresh_drops_missing_and_stale_numbers():
    gone = routing.Worker("gone", "http://gone")
    stale = routing.Worker("stale", "http://stale", WorkerState(10_000, NOW - admission.STALE_S - 1))
    ok = worker("ok")
    assert routing.fresh([gone, stale, ok], NOW) == [ok]


def test_skips_workers_without_fresh_numbers():
    gone = routing.Worker("gone", "http://gone")
    stale = routing.Worker("stale", "http://stale", WorkerState(10_000, NOW - admission.STALE_S - 1))
    ok = worker("ok", kv_usage=0.8)
    assert pick([gone, stale, ok]) is ok
    assert pick([gone, stale]) is None


def test_skips_least_loaded_worker_when_it_fails_a_rule():
    # Lower score (9 requests is 0.035 of the batch) but its queue is over the ceiling.
    long_queue = worker("long_queue", waiting=admission.WAITING_CEILING + 1)
    half_full = worker("half_full", kv_usage=0.5)
    assert pick([long_queue, half_full]) is half_full


def test_when_no_worker_can_take_it_returns_least_loaded_for_the_reason():
    a = worker("a", kv_usage=0.95)
    b = worker("b", kv_usage=0.97)
    chosen = pick([a, b])
    assert chosen is a
    assert admission.check_worker(chosen.state, 100, 100, now=NOW).reason == "kv_pressure"


@pytest.mark.parametrize(
    "answer, expect_state",
    [
        (httpx.Response(200, text=VLLM_METRICS), True),
        (httpx.Response(500, text="boom"), False),
        (httpx.Response(200, text="vllm:kv_cache_usage_perc 0.1\n"), False),  # missing gauges
    ],
)
@pytest.mark.anyio
async def test_scrape(answer, expect_state):
    w = routing.Worker("w", "http://w", WorkerState(1, 0.0))
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: answer)) as client:
        await routing.scrape(client, w, kv_capacity_tokens=50_000)
    if expect_state:
        assert (w.state.waiting, w.state.running, w.state.kv_usage) == (1, 5, 0.4)
        assert w.state.kv_capacity_tokens == 50_000
    else:
        assert w.state is None


@pytest.mark.anyio
async def test_scrape_unreachable_worker_has_no_numbers():
    def refuse(req):
        raise httpx.ConnectError("refused", request=req)

    w = routing.Worker("w", "http://w", WorkerState(1, 0.0))
    async with httpx.AsyncClient(transport=httpx.MockTransport(refuse)) as client:
        await routing.scrape(client, w, kv_capacity_tokens=1)
    assert w.state is None


@pytest.mark.anyio
async def test_poll_reads_every_worker():
    workers = [routing.Worker("a", "http://a"), routing.Worker("b", "http://b")]
    transport = httpx.MockTransport(lambda req: httpx.Response(200, text=VLLM_METRICS))
    async with httpx.AsyncClient(transport=transport) as client:
        task = asyncio.create_task(routing.poll(client, workers, 1, interval_s=60))
        for _ in range(50):
            if all(w.state for w in workers):
                break
            await asyncio.sleep(0.01)
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
    assert all(w.state is not None for w in workers)


def test_parse_metrics_skips_nan_and_inf():
    text = "vllm:num_requests_running NaN\nvllm:num_requests_waiting +Inf\nvllm:kv_cache_usage_perc 0.5\n"
    assert routing.parse_metrics(text) == {"kv_usage": 0.5}


@pytest.mark.anyio
async def test_nan_gauge_leaves_no_numbers_and_poll_keeps_going():
    nan_metrics = VLLM_METRICS.replace("} 3.0\n", "} NaN\n").replace("} 2.0\n", "} NaN\n")
    reads = []

    def answer(req):
        reads.append(req.url.host)
        return httpx.Response(200, text=nan_metrics if len(reads) == 1 else VLLM_METRICS)

    w = routing.Worker("w", "http://w", WorkerState(1, 0.0))
    async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
        await routing.scrape(client, w, kv_capacity_tokens=1)
        assert w.state is None
        task = asyncio.create_task(routing.poll(client, [w], 1, interval_s=0.01))
        for _ in range(50):
            if len(reads) >= 3:
                break
            await asyncio.sleep(0.01)
        assert not task.done()
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
    assert w.state is not None


@pytest.mark.anyio
async def test_unexpected_error_in_a_read_is_logged_not_raised(monkeypatch, caplog):
    async def boom(*args):
        raise RuntimeError("bad")

    monkeypatch.setattr(routing, "_read", boom)
    w = routing.Worker("w", "http://w", WorkerState(1, 0.0))
    async with httpx.AsyncClient() as client:
        await routing.scrape(client, w, kv_capacity_tokens=1)
    assert w.state is None
    assert "reading w /metrics failed" in caplog.text
