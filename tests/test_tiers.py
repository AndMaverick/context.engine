import pytest

from context_engine.memory import MemoryStore, TierRules
from context_engine.simulate import run_simulation

DAY = 86400.0


@pytest.fixture
def store(tmp_path):
    s = MemoryStore(tmp_path / "t.db")
    yield s
    s.close()


def tiers(s, tenant="t"):
    return {r.text: r.tier for r in s.visible(tenant)}


def test_aging_promotion_and_demotion_rules(store):
    now = 10 * DAY
    store.put("t", "fresh", now=now - 100)
    store.put("t", "old low", importance=1.0, now=now - 2 * DAY)
    store.put("t", "old high", importance=5.0, now=now - 2 * DAY)
    assert store.rebalance("t", now) == {"demoted": 0, "promoted": 0, "aged": 2}
    assert tiers(store) == {"fresh": "working", "old low": "episodic", "old high": "episodic"}
    assert store.rebalance("t", now) == {"demoted": 0, "promoted": 1, "aged": 0}  # one step per call
    assert tiers(store)["old high"] == "long_term"
    hid = next(r.id for r in store.visible("t") if r.text == "old high")
    store.adjust_importance("t", hid, -4.5)
    assert store.rebalance("t", now)["demoted"] == 1 and tiers(store)["old high"] == "episodic"
    assert store.rebalance("t", now) == {"demoted": 0, "promoted": 0, "aged": 0}  # stable at rest


def test_rebalance_is_tenant_scoped_and_skips_archived(store):
    now = 10 * DAY
    a = store.put("t", "a one", now=0.0)
    b = store.put("t", "b two", now=0.0)
    store.put("u", "other", now=0.0)
    store.compress("t", [a, b], lambda t: "ab", now=now)
    store.rebalance("t", now, TierRules())
    assert tiers(store, "u") == {"other": "working"}
    assert {r.tier for r in store.visible("t", include_archived=True) if r.archived} == {"working"}


def test_tier_half_lives_change_ranking(store):
    now = 100 * DAY
    old = store.put("t", "policy note", importance=5.0, now=now - 60 * DAY)
    new = store.put("t", "policy note", importance=1.0, now=now - DAY)
    assert store.search("t", "policy note", now=now, half_life=DAY)[0].record.id == new
    store._conn().execute("UPDATE memory SET tier='long_term' WHERE id=?", (old,))
    top = store.search("t", "policy note", now=now, half_life=DAY, tier_half_lives={"long_term": 365 * DAY})[0]
    assert top.record.id == old


def test_simulation_is_deterministic_and_tiers_help_important_recall():
    a = run_simulation(seed=4, facts=120, queries=60)
    assert a == run_simulation(seed=4, facts=120, queries=60)
    assert a["tiered_recall_important"] > a["flat_recall_important"]
