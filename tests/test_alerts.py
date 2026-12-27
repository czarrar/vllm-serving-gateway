"""The alert rules: four pages and a ticket, every metric and label value they
use exists, Prometheus loads the file, and promtool's unit tests pass
(monitoring/alerts_test.yml, run in the Prometheus image when Docker is up)."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from control import metrics, scheduler
from test_dashboards import NAME, gateway_names

MON = Path(__file__).parent.parent / "monitoring"
RULES = yaml.safe_load((MON / "alerts.yml").read_text())["groups"][0]["rules"]
BY_NAME = {r["alert"]: r for r in RULES}


def test_four_pages_and_one_ticket():
    pages = [r["alert"] for r in RULES if r["labels"]["severity"] == "page"]
    tickets = [r["alert"] for r in RULES if r["labels"]["severity"] == "ticket"]
    assert pages == ["GatewayDown", "WorkerNotReady", "InteractiveRefused", "InteractiveSlow"]
    assert tickets == ["RampCapped"]
    for r in RULES:
        assert r["for"] and r["annotations"]["summary"], r["alert"]


@pytest.mark.anyio
async def test_every_metric_in_a_rule_exists():
    used = {n for r in RULES for n in NAME.findall(r["expr"])}
    assert used and used <= await gateway_names()


def test_label_values_are_ones_the_gateway_uses():
    exprs = " ".join(r["expr"] for r in RULES)
    assert set(re.findall(r'priority="(\w+)"', exprs)) == {scheduler.INTERACTIVE}
    assert set(re.findall(r'reason!="(\w+)"', exprs)) == {"tenant_tokens"}
    # Every status the gateway gives is placed on purpose: 400 and 499 left
    # out, 429 split by reason, 5xx counted. A new status fails here until the
    # rule says which side it is on.
    assert set(metrics.STATUS.values()) - {400, 429, 499} <= set(range(500, 600))
    assert {r for r, s in metrics.STATUS.items() if s == 429} == {"tenant_tokens", "deadline_unmeetable"}


def test_slow_threshold_is_a_bucket_edge_under_the_budget():
    limit = float(re.search(r"\)\s*>\s*([\d.]+)", BY_NAME["InteractiveSlow"]["expr"]).group(1))
    assert limit in metrics.REQUEST_BUCKETS
    assert limit < scheduler.BUDGET_S[scheduler.INTERACTIVE]


def test_prometheus_loads_the_rules():
    prom = yaml.safe_load((MON / "prometheus.yml").read_text())
    assert prom["rule_files"] == ["alerts.yml"]
    assert "gateway" in {s["job_name"] for s in prom["scrape_configs"]}
    compose = yaml.safe_load((MON / "docker-compose.yml").read_text())
    assert "./alerts.yml:/etc/prometheus/alerts.yml:ro" in compose["services"]["prometheus"]["volumes"]


def promtool() -> list[str] | None:
    """promtool on PATH, else the one in the compose file's Prometheus image."""
    if shutil.which("promtool"):
        return ["promtool"]
    if shutil.which("docker") and subprocess.run(["docker", "info"], capture_output=True).returncode == 0:
        image = yaml.safe_load((MON / "docker-compose.yml").read_text())["services"]["prometheus"]["image"]
        return ["docker", "run", "--rm", "-v", f"{MON}:/m:ro", "-w", "/m", "--entrypoint", "promtool", image]
    return None


@pytest.mark.parametrize("args", [["check", "rules", "alerts.yml"], ["test", "rules", "alerts_test.yml"]])
def test_promtool(args):
    cmd = promtool()
    if cmd is None:
        pytest.skip("needs promtool or Docker")
    out = subprocess.run([*cmd, *args], capture_output=True, text=True, cwd=MON, timeout=120)
    assert out.returncode == 0, out.stdout + out.stderr
