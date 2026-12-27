"""The gateway's /metrics: every answer counted once by stage and reason, and
the live gauges read from the line, the workers, warmup, ramp and overflow."""

import asyncio
import re
from pathlib import Path

import httpx
import pytest
from prometheus_client.parser import text_string_to_metric_families

from control import admission, gateway, metrics, ramp
from test_gateway import FRESH, GOOD, call_gateway, recorder, wait_until
from test_overflow import ON, STALE, blocked_worker, fallback


LABELS = ("stage", "reason", "code", "via", "priority", "worker")


async def scrape(gw: httpx.AsyncClient) -> dict:
    """{(sample name, frozenset of labels): value} from GET /metrics. Also checks
    that every answer counted so far was on a series made at zero at start."""
    r = await gw.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    samples = {
        (s.name, frozenset(s.labels.items())): s.value
        for family in text_string_to_metric_families(r.text) for s in family.samples
    }
    known = {frozenset(zip(LABELS, k)) for k in metrics.known_answers([w.name for w in gateway.app.state.workers])}
    for (name, labels), v in samples.items():
        if name == "gateway_answers_total" and not dict(labels)["reason"].startswith("http_"):
            assert labels in known, dict(labels)
    return samples


def value(samples: dict, name: str, **labels) -> float | None:
    return samples.get((name, frozenset(labels.items())))


def answers(samples: dict, **labels) -> float:
    """Sum of gateway_answers_total over series matching `labels`."""
    want = set(labels.items())
    return sum(v for (n, ls), v in samples.items() if n == "gateway_answers_total" and want <= ls)


@pytest.mark.anyio
async def test_good_answer_counted_at_worker_with_its_times():
    async with call_gateway(recorder([])) as gw:
        r = await gw.post("/v1/chat/completions", json=GOOD)
        m = await scrape(gw)
    assert r.status_code == 200 and "X-Reason" not in r.headers
    assert value(m, "gateway_answers_total", stage="worker", reason="ok", code="200", via="local",
                 priority="batch", worker="worker-0") == 1
    assert value(m, "gateway_request_seconds_count", priority="batch", via="local") == 1
    assert value(m, "gateway_queue_seconds_count", priority="batch", left="sent") == 1


@pytest.mark.anyio
@pytest.mark.parametrize("body, reason", [
    ({**GOOD, "model": "gpt-5"}, "model_not_allowed"),
    ({**GOOD, "n": 2}, "n_not_supported"),
    ([1, 2], "bad_json"),
])
async def test_guard_refusal_counted_at_guard(body, reason):
    async with call_gateway(recorder([])) as gw:
        r = await gw.post("/v1/chat/completions", json=body)
        m = await scrape(gw)
    assert (r.status_code, r.headers["X-Reason"]) == (400, reason)
    assert answers(m) == 1
    assert value(m, "gateway_answers_total", stage="guard", reason=reason, code="400", via="local",
                 priority="batch", worker="none") == 1
    assert value(m, "gateway_request_seconds_count", priority="batch", via="local") == 0


@pytest.mark.anyio
async def test_tenant_budget_counted_at_admit_by_priority():
    async with call_gateway(recorder([]), tokens_per_min=100) as gw:
        r = await gw.post("/v1/chat/completions", json=GOOD, headers={"X-Tenant": "chat"})
        m = await scrape(gw)
    assert (r.status_code, r.headers["X-Reason"]) == (429, "tenant_tokens")
    assert answers(m, stage="admit", reason="tenant_tokens", code="429", priority="interactive") == 1


@pytest.mark.anyio
async def test_full_line_counted_at_queue_and_depth_shows_waiting():
    transport, gate = blocked_worker()
    async with call_gateway(transport, states=(FRESH,), max_in_flight=1) as gw:
        line = gateway.app.state.scheduler
        line.max_queue = 1
        held = [asyncio.create_task(gw.post("/v1/chat/completions", json=GOOD)) for _ in range(2)]
        await wait_until(lambda: len(line.waiting) == 1)
        r = await gw.post("/v1/chat/completions", json=GOOD)
        during = await scrape(gw)
        gate.set()
        await asyncio.gather(*held)
        after = await scrape(gw)
    assert r.status_code == 503
    assert answers(during, stage="queue", reason="queue_full", code="503", worker="none") == 1
    assert value(during, "gateway_queue_depth", priority="batch") == 1
    assert value(during, "gateway_queue_depth", priority="interactive") == 0
    assert value(during, "gateway_worker_in_flight", worker="worker-0") == 1
    assert value(during, "gateway_worker_slots", worker="worker-0") == 1
    assert value(after, "gateway_queue_depth", priority="batch") == 0
    assert answers(after, stage="worker", reason="ok", worker="worker-0") == 2
    assert value(after, "gateway_queue_seconds_count", priority="batch", left="sent") == 2


@pytest.mark.anyio
async def test_unreachable_worker_counted_at_worker_with_its_name():
    def fail(req):
        raise httpx.ConnectError("refused", request=req)

    async with call_gateway(httpx.MockTransport(fail), states=(FRESH,)) as gw:
        await gw.post("/v1/chat/completions", json=GOOD)
        m = await scrape(gw)
    assert value(m, "gateway_answers_total", stage="worker", reason="worker_unreachable", code="502",
                 via="local", priority="batch", worker="worker-0") == 1


@pytest.mark.anyio
async def test_worker_error_status_is_http_code_not_our_reason():
    async with call_gateway(httpx.MockTransport(lambda req: httpx.Response(500, json={}))) as gw:
        r = await gw.post("/v1/chat/completions", json=GOOD)
        m = await scrape(gw)
    assert r.status_code == 500 and "X-Reason" not in r.headers
    assert answers(m, stage="worker", reason="http_500", code="500") == 1


@pytest.mark.anyio
async def test_overflow_answer_counted_under_the_refusal_it_replaced():
    async with call_gateway(recorder([]), states=STALE, fallback=fallback()) as gw:
        r = await gw.post("/v1/chat/completions", json=GOOD)
        m = await scrape(gw)
    assert r.headers["X-Via"] == "overflow"
    assert value(m, "gateway_answers_total", stage="admit", reason="no_signal", code="200", via="overflow",
                 priority="batch", worker="none") == 1
    assert value(m, "gateway_request_seconds_count", priority="batch", via="overflow") == 1
    assert value(m, "gateway_overflow_sent_total") == 1
    assert value(m, "gateway_overflow_calls_left") == ON.max_requests - 1


@pytest.mark.anyio
async def test_overflow_over_its_cap_is_counted_as_skipped():
    from dataclasses import replace
    async with call_gateway(recorder([]), states=STALE, fallback=fallback(replace(ON, max_requests=0))) as gw:
        r = await gw.post("/v1/chat/completions", json=GOOD)
        m = await scrape(gw)
    assert (r.status_code, r.headers["X-Via"]) == (503, "local")
    assert answers(m, stage="admit", reason="no_signal", code="503", via="local") == 1
    assert value(m, "gateway_overflow_skipped_total", why="total_cap") == 1


@pytest.mark.anyio
async def test_worker_without_numbers_is_not_ready_and_has_no_age():
    async with call_gateway(recorder([]), states=(FRESH, None)) as gw:
        m = await scrape(gw)
    assert value(m, "gateway_worker_ready", worker="worker-0") == 1
    assert value(m, "gateway_worker_ready", worker="worker-1") == 0
    assert value(m, "gateway_worker_reading_age_seconds", worker="worker-0") < 1
    assert value(m, "gateway_worker_reading_age_seconds", worker="worker-1") is None
    assert value(m, "gateway_worker_load", worker="worker-1") is None


@pytest.mark.anyio
async def test_warmup_and_ramp_state_one_series_per_state():
    async with call_gateway(recorder([])) as gw:
        state = gateway.app.state
        state.ramp = ramp.Ramp(ramp.Settings(enabled=True), state.workers, full=16)
        m = await scrape(gw)
    for w in ("worker-0", "worker-1"):
        assert value(m, "gateway_warmup_state", worker=w, state="warm") == 1
        assert value(m, "gateway_warmup_state", worker=w, state="cold") == 0
        assert value(m, "gateway_ramp_state", worker=w, state="waiting") == 1
        assert sum(value(m, "gateway_ramp_state", worker=w, state=s) for s in
                   ("off", "waiting", "ramping", "full", "capped")) == 1
        assert value(m, "gateway_worker_slots", worker=w) == ramp.START_SLOTS
        assert value(m, "gateway_ramp_capped", worker=w) == 0


@pytest.mark.anyio
async def test_tenant_name_never_becomes_a_label():
    async with call_gateway(recorder([])) as gw:
        await gw.post("/v1/chat/completions", json=GOOD, headers={"X-Tenant": "tenant-zz9"})
        r = await gw.get("/metrics")
    assert "tenant-zz9" not in r.text


@pytest.mark.anyio
async def test_crash_is_counted_before_the_500():
    async with call_gateway(recorder([])) as gw:
        def broken(messages):
            raise RuntimeError("tokenizer broke")
        gateway.app.state.count_tokens = broken
        with pytest.raises(RuntimeError):
            await gw.post("/v1/chat/completions", json=GOOD)
        m = await scrape(gw)
    assert answers(m, reason="gateway_error", code="500") == 1


@pytest.mark.anyio
async def test_series_exist_at_zero_before_anything_happens():
    """So the first refusal of a kind shows in rate() and increase()."""
    async with call_gateway(recorder([])) as gw:
        m = await scrape(gw)
    assert answers(m) == 0
    for labels in [
        dict(stage="admit", reason="warming_up", code="503", via="local", priority="batch", worker="none"),
        dict(stage="admit", reason="warming_up", code="200", via="overflow", priority="interactive", worker="none"),
        dict(stage="worker", reason="ok", code="200", via="local", priority="batch", worker="worker-1"),
        dict(stage="worker", reason="worker_unreachable", code="200", via="overflow", priority="batch", worker="worker-0"),
        dict(stage="guard", reason="bad_json", code="400", via="local", priority="interactive", worker="none"),
    ]:
        assert value(m, "gateway_answers_total", **labels) == 0, labels
    assert value(m, "gateway_queue_seconds_count", priority="interactive", left="dropped") == 0
    for impossible in [
        dict(stage="guard", reason="bad_json", code="200", via="overflow", priority="batch", worker="none"),  # a 400 never overflows
        dict(stage="queue", reason="queue_wait", code="503", via="local", priority="batch", worker="none"),  # early leave is interactive only
    ]:
        assert value(m, "gateway_answers_total", **impossible) is None, impossible
    for why in ("off", "total_cap", "minute_cap", "paused"):
        assert value(m, "gateway_overflow_skipped_total", why=why) == 0


def test_guard_reasons_match_the_guard():
    source = (Path(__file__).parent.parent / "control" / "guard.py").read_text()
    in_guard = set(re.findall(r'Guard\(False, 400, "([a-z_]+)"', source))
    assert in_guard and in_guard | {"bad_json"} == set(metrics.GUARD_REASONS)


def test_every_refusal_has_a_status_and_a_stage():
    staged = {r for reasons in metrics.STAGE_REASONS.values() for r in reasons}
    assert staged <= set(metrics.STATUS)
    assert {r for r, (status, _) in admission.SHED_HTTP.items()} - staged == {"kv_pressure", "queue_depth", "no_headroom"}
