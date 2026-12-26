"""One test per admission rule, with fixed clocks and worker numbers. No servers."""

import pytest

from control.admission import (
    KV_PRESSURE,
    MAX_MODEL_LEN,
    STALE_S,
    WAITING_CEILING,
    TenantBudget,
    WorkerState,
    admit,
)

NOW = 1_000.0


def idle_worker(**changes) -> WorkerState:
    return WorkerState(**{"kv_capacity_tokens": 10_000, "measured_at": NOW, **changes})


def ask(state=None, budget=None, **changes):
    args = dict(tenant="alice", prompt_tokens=100, max_tokens=100, now=NOW)
    return admit(state or idle_worker(), budget or TenantBudget(), **{**args, **changes})


def test_idle_worker_admits():
    d = ask()
    assert d.ok and d.estimate_s > 0


def test_tenant_over_budget_is_429_and_others_unaffected():
    budget = TenantBudget(tokens_per_min=300)
    assert ask(budget=budget).ok  # spends 200 of 300
    d = ask(budget=budget)
    assert (d.ok, d.status, d.reason, d.retry_after_s) == (False, 429, "tenant_tokens", 2)
    assert ask(budget=budget, tenant="bob").ok


def test_budget_refills_over_time():
    budget = TenantBudget(tokens_per_min=300)  # refills 5 tokens per second
    assert ask(budget=budget).ok
    later = NOW + 1
    assert not ask(idle_worker(measured_at=later), budget, now=later).ok   # 105 left, needs 200
    later = NOW + 20
    assert ask(idle_worker(measured_at=later), budget, now=later).ok       # 200 left


def test_shed_request_does_not_spend_budget():
    budget = TenantBudget(tokens_per_min=300)
    assert not ask(idle_worker(kv_usage=0.99), budget).ok
    assert budget.left("alice", NOW) == 300


def test_stale_numbers_are_503():
    d = ask(idle_worker(measured_at=NOW - STALE_S - 1))
    assert (d.status, d.reason) == (503, "no_signal")


def test_kv_pressure_is_503():
    d = ask(idle_worker(kv_usage=KV_PRESSURE + 0.01))
    assert (d.status, d.reason, d.retry_after_s) == (503, "kv_pressure", 5)


def test_too_many_waiting_is_503():
    d = ask(idle_worker(waiting=WAITING_CEILING + 1))
    assert (d.status, d.reason) == (503, "queue_depth")


def test_not_enough_free_kv_is_503():
    # 81% used of 10,000 tokens leaves 1,900; this request needs 2,000.
    d = ask(idle_worker(kv_usage=0.81), prompt_tokens=1_500, max_tokens=500)
    assert (d.status, d.reason) == (503, "no_headroom")


def test_unmeetable_deadline_is_429():
    d = ask(timeout_s=0.5)  # 100 output tokens at 8 ms each is already 0.8 s
    assert (d.status, d.reason) == (429, "deadline_unmeetable")
    assert d.estimate_s == pytest.approx(100 / 4000 + 100 * 0.008)


def test_longer_than_model_window_is_400():
    d = ask(prompt_tokens=MAX_MODEL_LEN - 100, max_tokens=101)
    assert (d.status, d.reason, d.retry_after_s) == (400, "too_long_for_model", None)


def test_no_worker_numbers_is_503_no_signal():
    d = admit(None, TenantBudget(), tenant="alice", prompt_tokens=100, max_tokens=100, now=NOW)
    assert (d.status, d.reason, d.retry_after_s) == (503, "no_signal", 1)


def test_tenant_rule_comes_before_worker_rules():
    d = admit(None, TenantBudget(tokens_per_min=100), tenant="alice", prompt_tokens=100, max_tokens=100, now=NOW)
    assert d.reason == "tenant_tokens"
