"""The Grafana dashboards: the JSON on disk is what monitoring/dashboards.py
writes, the panels fit the grid, and every metric a panel asks for exists."""

import json
import re

import pytest
from prometheus_client.parser import text_string_to_metric_families

from monitoring import dashboards
from test_gateway import GOOD, call_gateway, recorder

# vLLM 0.13's names as Prometheus sees them (vllm/v1/metrics/loggers.py),
# counters with _total and histograms with _bucket/_sum/_count.
VLLM_GAUGES = {"vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc"}
VLLM_COUNTERS = {"vllm:num_preemptions", "vllm:prompt_tokens", "vllm:generation_tokens",
                 "vllm:prefix_cache_hits", "vllm:prefix_cache_queries", "vllm:request_success"}
VLLM_HISTOGRAMS = {"vllm:time_to_first_token_seconds", "vllm:inter_token_latency_seconds",
                   "vllm:e2e_request_latency_seconds", "vllm:request_queue_time_seconds"}
VLLM = (VLLM_GAUGES | {c + "_total" for c in VLLM_COUNTERS}
        | {h + s for h in VLLM_HISTOGRAMS for s in ("_bucket", "_sum", "_count")})
NAME = re.compile(r"\b(?:gateway_|vllm:)[a-z0-9_:]+")


def exprs(dash: dict) -> list[str]:
    return [t["expr"] for p in dash["panels"] for t in p["targets"]]


@pytest.mark.parametrize("name", dashboards.DASHBOARDS)
def test_json_on_disk_is_what_the_script_writes(name):
    on_disk = (dashboards.OUT / f"{name}.json").read_text()
    assert on_disk == dashboards.render(name), "run: .venv/bin/python -m monitoring.dashboards"


@pytest.mark.parametrize("name", dashboards.DASHBOARDS)
def test_panels_fit_the_grid_without_overlap(name):
    dash = json.loads(dashboards.render(name))
    cells = set()
    for p in dash["panels"]:
        g = p["gridPos"]
        assert 0 <= g["x"] and g["x"] + g["w"] <= dashboards.WIDTH
        mine = {(x, y) for x in range(g["x"], g["x"] + g["w"]) for y in range(g["y"], g["y"] + g["h"])}
        assert not cells & mine, p["title"]
        cells |= mine
    assert len({p["id"] for p in dash["panels"]}) == len(dash["panels"])
    assert len({d()["uid"] for d in dashboards.DASHBOARDS.values()}) == len(dashboards.DASHBOARDS)


async def gateway_names() -> set[str]:
    """Every series name in the gateway's /metrics, after one good and one bad answer."""
    async with call_gateway(recorder([])) as gw:
        await gw.post("/v1/chat/completions", json=GOOD)
        await gw.post("/v1/chat/completions", json={**GOOD, "model": "gpt-5"})
        text = (await gw.get("/metrics")).text
    families = list(text_string_to_metric_families(text))
    # A labelled counter with nothing counted yet has no samples, only its name.
    return ({s.name for f in families for s in f.samples}
            | {f.name + "_total" for f in families if f.type == "counter"})


@pytest.mark.anyio
async def test_every_metric_in_a_panel_exists():
    ours = await gateway_names()
    used = {n for d in dashboards.DASHBOARDS.values() for e in exprs(d()) for n in NAME.findall(e)}
    assert {n for n in used if n.startswith("gateway_")} <= ours
    assert {n for n in used if n.startswith("vllm:")} <= VLLM
    assert any(n.startswith("vllm:") for n in used) and any(n.startswith("gateway_") for n in used)
