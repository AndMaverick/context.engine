import random

import pytest

from context_engine.memory import IsolationError, MemoryStore, extractive_summary


@pytest.fixture
def store(tmp_path):
    s = MemoryStore(tmp_path / "r.db")
    yield s
    s.close()


def make(store, n=4, **kw):
    return [store.put("t", f"fact number {i}. detail {i}.", **kw) for i in range(n)]


def test_cascade_removes_summaries_and_restores_other_sources(store):
    ids = make(store, 3)
    sid = store.compress("t", ids, extractive_summary)
    rep = store.delete("t", ids[0])
    assert set(rep.deleted) == {ids[0], sid} and set(rep.restored) == {ids[1], ids[2]}
    assert {r.id for r in store.visible("t")} == {ids[1], ids[2]}
    assert store.check_integrity() == []


def test_cascade_through_nested_summaries(store):
    ids = make(store, 4)
    a, b = store.compress("t", ids[:2], extractive_summary), store.compress("t", ids[2:], extractive_summary)
    top = store.compress("t", [a, b], extractive_summary)
    rep = store.delete("t", ids[0])
    assert set(rep.deleted) == {ids[0], a, top}
    assert ids[1] in rep.restored
    assert {r.id for r in store.visible("t")} == {ids[1], b}  # b survives with its own sources archived
    assert store.check_integrity() == []


def test_non_cascading_delete_marks_the_summary_degraded(store):
    ids = make(store, 3)
    sid = store.compress("t", ids, extractive_summary)
    rep = store.delete("t", ids[1], cascade=False)
    assert rep.deleted == (ids[1],) and rep.degraded == (sid,)
    s = store.get("t", sid)
    assert s.lost_sources == 1 and s.version == 2
    assert [r.id for r in store.expand("t", sid)] == [ids[0], ids[2]]
    assert store.check_integrity() == []


def test_deleting_a_summary_restores_its_sources_only(store):
    ids = make(store, 3)
    sid = store.compress("t", ids, extractive_summary)
    rep = store.delete("t", sid)
    assert rep.deleted == (sid,) and set(rep.restored) == set(ids)
    assert [r.id for r in store.visible("t")] == ids and store.check_integrity() == []


def test_source_covered_by_another_summary_is_not_restored(store):
    ids = make(store, 3)
    s1 = store.compress("t", ids[:2], extractive_summary)
    # ids[1] is archived; build an overlapping summary by hand through the provenance table to model a second cover.
    store._conn().execute("INSERT INTO memory (tenant, text, importance, created, kind) VALUES ('t','other','1',0,'summary')")
    s2 = store._conn().execute("SELECT MAX(id) FROM memory").fetchone()[0]
    store._conn().execute("INSERT INTO provenance VALUES (?,?)", (s2, ids[1]))
    rep = store.delete("t", s1)
    assert ids[1] not in rep.restored and ids[0] in rep.restored
    assert store.get("t", ids[1]).archived


def test_isolation_on_delete(store):
    a = store.put("t", "mine")
    s = store.put("t", "session only", session="x")
    store.put("u", "theirs")
    with pytest.raises(IsolationError):
        store.delete("u", a)
    with pytest.raises(IsolationError):
        store.delete("t", s)  # not visible without the session
    with pytest.raises(IsolationError):
        store.delete("t", s, session="y")
    assert len(store.visible("t", session="x")) == 2
    store.delete("t", s, session="x")
    assert len(store.visible("t", session="x")) == 1 and len(store.visible("u")) == 1


def test_erase_session_and_purge_tenant(store):
    shared = store.put("t", "tenant level fact. more.")
    mine = store.put("t", "session note. detail.", session="x")
    other = store.put("t", "other session note.", session="y")
    sid = store.compress("t", [shared, mine], extractive_summary, session="x")
    rep = store.erase_session("t", "x")
    assert set(rep.deleted) == {mine, sid} and rep.restored == (shared,)
    assert {r.id for r in store.visible("t", session="y")} == {shared, other}
    assert store.check_integrity() == []
    store.put("u", "keep me")
    store.purge_tenant("t")
    assert store.visible("t") == [] and len(store.visible("u")) == 1
    assert store.check_integrity() == []


def test_fault_during_delete_rolls_back_entirely(tmp_path):
    def boom(p):
        if p == "after_provenance_delete":
            raise RuntimeError("fault")

    s = MemoryStore(tmp_path / "f.db", fault=boom)
    ids = make(s, 3)
    sid = s.compress("t", ids, extractive_summary)
    with pytest.raises(RuntimeError):
        s.delete("t", ids[0])
    assert s.check_integrity() == [] and len(s.expand("t", sid)) == 3
    s.close()


def test_randomised_deletions_never_break_integrity_or_leave_dangling_provenance(tmp_path):
    rng = random.Random(77)
    s = MemoryStore(tmp_path / "rand.db")
    for _round in range(25):
        live = [r.id for r in s.visible("t")]
        while len(live) < 6:
            live.append(s.put("t", f"fact {rng.randint(0, 99)}. and more."))
        if rng.random() < 0.6:
            pick = rng.sample([r.id for r in s.visible("t")], rng.randint(2, 4))
            s.compress("t", pick, extractive_summary)
        victim = rng.choice([r.id for r in s.visible("t", include_archived=True)])
        s.delete("t", victim, cascade=rng.random() < 0.7)
        assert s.check_integrity() == []
        dangling = s._conn().execute(
            "SELECT COUNT(*) FROM provenance p WHERE NOT EXISTS (SELECT 1 FROM memory WHERE id=p.summary_id) "
            "OR NOT EXISTS (SELECT 1 FROM memory WHERE id=p.source_id)").fetchone()[0]
        assert dangling == 0
    s.close()
