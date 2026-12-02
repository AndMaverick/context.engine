import random

import pytest

from context_engine.memory import MemoryStore, extractive_summary
from context_engine.window import Manifest, ReplayDrift, TenantPolicy, assemble_window, replay

NOW = 1_000_000.0


@pytest.fixture
def store(tmp_path):
    s = MemoryStore(tmp_path / "w.db")
    rng = random.Random(9)
    for i in range(25):
        body = " ".join(f"w{rng.randint(0, 15)}" for _ in range(rng.randint(6, 60)))
        s.put("acme", f"{body}. Closing sentence {i}.", importance=rng.random() * 4 + 0.5, now=NOW - rng.randint(0, 300000),
              session="s1" if i % 5 == 0 else None)
    s.put("globex", "w1 w2 globex secret", now=NOW)
    yield s
    s.close()


def test_assembly_is_deterministic_and_manifest_round_trips(store):
    p1, m1 = assemble_window(store, "acme", "w1 w2 w3", 120, session="s1", now=NOW)
    p2, m2 = assemble_window(store, "acme", "w1 w2 w3", 120, session="s1", now=NOW)
    assert p1 == p2 and m1.to_json() == m2.to_json()
    assert m1.tokens <= 120 and "globex" not in p1
    assert Manifest.from_json(m1.to_json()) == m1
    assert replay(store, Manifest.from_json(m1.to_json())) == p1
    reasons = {e["reason"] for e in m1.excluded}
    assert "not selected under the token budget" in reasons


def test_replay_detects_edits_deletions_and_scope_changes(store):
    p, m = assemble_window(store, "acme", "w1 w2", 100, now=NOW)
    rid = m.entries[0]["id"]
    ver = store.get("acme", rid).version
    store.update("acme", rid, expected_version=ver, text="entirely different text now")
    with pytest.raises(ReplayDrift):
        replay(store, m)
    other = Manifest.from_json(m.to_json())
    other.tenant = "globex"
    with pytest.raises(ReplayDrift):
        replay(store, other)


def test_replay_survives_later_compression_of_its_sources(store):
    _p, m = assemble_window(store, "acme", "w1 w2", 100, now=NOW)
    ids = [e["id"] for e in m.entries if e["id"]][:2]
    expected = replay(store, m)
    store.compress("acme", ids, extractive_summary)
    assert replay(store, m, strict=True) == expected  # archived sources are still readable, so the old prompt is reproducible


def test_policy_pinning_minimum_exclusion_and_reserve(store):
    first = store.visible("acme")[0].id
    _p, m = assemble_window(store, "acme", "w1", 200, now=NOW, policy=TenantPolicy(pinned=(first,), reserve_tokens=50))
    assert m.entries[0]["id"] == first and m.entries[0]["why"] == "pinned" and m.tokens <= 150
    _p, m = assemble_window(store, "acme", "w1", 500, now=NOW, policy=TenantPolicy(min_score=1e9))
    assert m.entries == [] and all("below policy minimum" in e["reason"] for e in m.excluded)
    _p, m = assemble_window(store, "acme", "w1", 500, now=NOW, policy=TenantPolicy(allow_stubs=False))
    assert all(e["rendering"] == "full" for e in m.entries)
    with pytest.raises(ValueError):
        assemble_window(store, "acme", "w1", 10, now=NOW, policy=TenantPolicy(reserve_tokens=11))
    with pytest.raises(PermissionError):
        assemble_window(store, "acme", "w1", 500, now=NOW, policy=TenantPolicy(pinned=(store.visible("globex")[0].id,)))


def test_summaries_carry_their_sources_in_the_manifest(store):
    ids = [r.id for r in store.visible("acme")][:3]
    sid = store.compress("acme", ids, extractive_summary)
    _p, m = assemble_window(store, "acme", "w1 w2 w3", 2000, now=NOW)
    entry = next(e for e in m.entries if e["id"] == sid)
    assert entry["sources"] == ids


def test_budget_never_exceeded_over_random_queries(store):
    rng = random.Random(1)
    for _ in range(40):
        q = " ".join(f"w{rng.randint(0, 15)}" for _ in range(3))
        b = rng.randint(0, 300)
        p, m = assemble_window(store, "acme", q, b, now=NOW)
        assert m.tokens <= b
        assert replay(store, m) == p
