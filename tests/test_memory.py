import os
import random
import signal
import subprocess
import sys
import textwrap
import threading

import pytest

from context_engine.memory import ConflictError, IsolationError, MemoryStore, decay


@pytest.fixture
def store(tmp_path):
    s = MemoryStore(tmp_path / "m.db")
    yield s
    s.close()


def test_tenant_and_session_isolation_basic(store):
    a = store.put("acme", "acme tenant note")
    a1 = store.put("acme", "acme session one secret", session="s1")
    b = store.put("globex", "globex note")
    assert {r.id for r in store.visible("acme")} == {a}
    assert {r.id for r in store.visible("acme", session="s1")} == {a, a1}
    assert {r.id for r in store.visible("acme", session="s2")} == {a}
    for tenant, rid, session in [("globex", a, None), ("acme", a1, None), ("acme", a1, "s2"), ("acme", b, "s1")]:
        with pytest.raises(IsolationError):
            store.get(tenant, rid, session=session)
    with pytest.raises(IsolationError):
        store.update("globex", a, expected_version=1, text="hijack")
    assert store.get("acme", a).text == "acme tenant note"


def test_cross_tenant_missing_and_foreign_ids_are_indistinguishable(store):
    rid = store.put("acme", "x")
    with pytest.raises(IsolationError) as foreign:
        store.get("globex", rid)
    with pytest.raises(IsolationError) as missing:
        store.get("globex", 99999)
    assert str(foreign.value).replace(str(rid), "N") == str(missing.value).replace("99999", "N")


@pytest.mark.parametrize("bad", ["", "a\x00b", "x" * 201, None, 5])
def test_invalid_tenant_rejected(store, bad):
    with pytest.raises(ValueError):
        store.put(bad, "text")


def test_injection_strings_are_inert(store):
    evil = "' OR '1'='1"
    store.put("acme", "legit")
    store.put(evil, "evil tenant data")
    assert [r.text for r in store.visible("acme")] == ["legit"]
    assert [r.text for r in store.visible(evil)] == ["evil tenant data"]
    assert store.search("acme' --", "legit") == []


def test_randomised_operations_match_an_oracle_and_never_leak(tmp_path):
    rng = random.Random(2024)
    s = MemoryStore(tmp_path / "o.db")
    tenants, sessions = ["t1", "t2", "t3"], [None, "a", "b"]
    model: dict[int, tuple[str, str | None]] = {}
    for _ in range(400):
        t, ses = rng.choice(tenants), rng.choice(sessions)
        rid = s.put(t, f"word{rng.randint(0, 9)} filler", session=ses)
        model[rid] = (t, ses)
    for t in tenants:
        for ses in sessions:
            want = {i for i, (mt, ms) in model.items() if mt == t and (ms is None or ms == ses)}
            assert {r.id for r in s.visible(t, session=ses)} == want
            assert {h.record.id for h in s.search(t, "word3", session=ses, limit=1000)} == want
    for _ in range(300):
        rid = rng.choice(list(model))
        t, ses = rng.choice(tenants), rng.choice(sessions)
        mt, ms = model[rid]
        allowed = mt == t and (ms is None or ms == ses)
        try:
            s.get(t, rid, session=ses)
            assert allowed
        except IsolationError:
            assert not allowed
    s.close()


def test_compare_and_set_one_winner_among_racing_writers(store):
    rid = store.put("acme", "v0")
    wins, losses, barrier = [], [], threading.Barrier(8)

    def worker(i):
        barrier.wait()
        try:
            wins.append(store.update("acme", rid, expected_version=1, text=f"w{i}"))
        except ConflictError:
            losses.append(i)

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(wins) == 1 and len(losses) == 7
    assert store.get("acme", rid).version == 2


def test_atomic_adjust_loses_no_updates_under_concurrency(store):
    rid = store.put("acme", "counter", importance=0.0)

    def worker():
        for _ in range(50):
            store.adjust_importance("acme", rid, 1.0)

    ts = [threading.Thread(target=worker) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    rec = store.get("acme", rid)
    assert rec.importance == 400.0 and rec.version == 401


def test_concurrent_inserts_all_durable_and_ids_unique(tmp_path):
    s = MemoryStore(tmp_path / "c.db")
    ids, lock = [], threading.Lock()

    def worker(w):
        for i in range(40):
            rid = s.put(f"t{w % 2}", f"w{w} n{i}")
            with lock:
                ids.append(rid)

    ts = [threading.Thread(target=worker, args=(w,)) for w in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(ids) == len(set(ids)) == 240
    assert len(s.visible("t0")) + len(s.visible("t1")) == 240
    s.close()


def test_compress_keeps_provenance_and_archives_sources(store):
    ids = [store.put("acme", f"fact {i} about billing", session="s1", importance=i + 1.0) for i in range(3)]
    sid = store.compress("acme", ids, lambda texts: "billing facts: " + "; ".join(texts), session="s1")
    live = store.visible("acme", session="s1")
    assert [r.id for r in live] == [sid] and live[0].kind == "summary" and live[0].importance == 3.0
    assert [r.id for r in store.expand("acme", sid, session="s1")] == ids
    assert len(store.visible("acme", session="s1", include_archived=True)) == 4
    with pytest.raises(IsolationError):
        store.expand("acme", sid, session="other")
    with pytest.raises(IsolationError):
        store.compress("acme", ids, lambda t: "again", session="s1")  # already archived


def test_compress_of_summaries_expands_to_the_original_leaves(store):
    ids = [store.put("t", f"leaf {i}") for i in range(4)]
    s1 = store.compress("t", ids[:2], lambda t: "A")
    s2 = store.compress("t", ids[2:], lambda t: "B")
    top = store.compress("t", [s1, s2], lambda t: "AB")
    assert [r.id for r in store.expand("t", top)] == ids


def test_compress_cannot_cross_scopes(store):
    a = store.put("t", "tenant level")
    b = store.put("t", "session level", session="s1")
    with pytest.raises(IsolationError):
        store.compress("t", [a, b], lambda t: "x")  # no session given: b is invisible
    other = store.put("u", "other tenant")
    with pytest.raises(IsolationError):
        store.compress("t", [a, other], lambda t: "x")
    assert not store.get("t", a).archived


@pytest.mark.parametrize("point", ["after_summary_insert", "after_provenance"])
def test_crash_mid_compress_leaves_no_partial_state(tmp_path, point):
    def boom(p):
        if p == point:
            raise RuntimeError("injected fault")

    s = MemoryStore(tmp_path / "f.db", fault=boom)
    ids = [s.put("t", f"r{i}") for i in range(3)]
    with pytest.raises(RuntimeError):
        s.compress("t", ids, lambda t: "summary")
    assert [r.id for r in s.visible("t")] == ids and all(r.kind == "raw" for r in s.visible("t"))
    assert len(s.visible("t", include_archived=True)) == 3
    s.close()
    again = MemoryStore(tmp_path / "f.db")
    assert again.compress("t", ids, lambda t: "summary") > 0  # the store is usable after the fault
    again.close()


def test_sigkill_during_writes_loses_no_acknowledged_record(tmp_path):
    db = tmp_path / "k.db"
    ack = tmp_path / "ack.txt"
    script = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {os.getcwd()!r})
        from context_engine.memory import MemoryStore
        s = MemoryStore({str(db)!r})
        with open({str(ack)!r}, "a", buffering=1) as f:
            i = 0
            while True:
                rid = s.put("t", f"record {{i}}")
                f.write(f"{{rid}}\\n"); f.flush(); i += 1
    """)
    p = subprocess.Popen([sys.executable, "-I", "-c", script])
    import time
    deadline = time.time() + 20
    while time.time() < deadline and (not ack.exists() or len(ack.read_text().split()) < 25):
        time.sleep(0.05)
    os.kill(p.pid, signal.SIGKILL)
    p.wait()
    acked = {int(x) for x in ack.read_text().split()}
    assert len(acked) >= 25
    s = MemoryStore(db)
    present = {r.id for r in s.visible("t")}
    assert acked <= present  # every acknowledged write survived the kill
    assert s._conn().execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    s.put("t", "after recovery")
    s.close()


def test_temporal_decay_orders_equal_records_by_age(store):
    now = 1_000_000.0
    old = store.put("t", "deploy runbook steps", now=now - 7 * 86400)
    new = store.put("t", "deploy runbook steps", now=now - 3600)
    hits = store.search("t", "deploy runbook", now=now, half_life=86400)
    assert [h.record.id for h in hits] == [new, old]
    assert hits[1].decay == pytest.approx(0.5 ** 7)
    assert decay(86400, 86400) == pytest.approx(0.5) and decay(-5, 10) == 1.0
    with pytest.raises(ValueError):
        decay(1, 0)


def test_importance_can_outweigh_age(store):
    now = 1e6
    store.put("t", "pricing policy details", importance=1.0, now=now - 100)
    big = store.put("t", "pricing policy details", importance=100.0, now=now - 86400)
    assert store.search("t", "pricing policy", now=now, half_life=86400)[0].record.id == big


def test_build_context_fits_budget_and_exact_is_at_least_greedy(store):
    rng = random.Random(5)
    now = 5e5
    for i in range(30):
        words = " ".join(f"w{rng.randint(0, 20)}" for _ in range(rng.randint(5, 80)))
        store.put("t", f"{words}. Another sentence for record {i}. And a third one here.", importance=rng.random() * 5 + 0.5, now=now - rng.randint(0, 200000))
    for budget in (20, 60, 150, 400):
        ex = store.build_context("t", "w1 w2 w3", budget, now=now)
        gr = store.build_context("t", "w1 w2 w3", budget, now=now, exact=False)
        assert ex.tokens <= budget and gr.tokens <= budget
        assert ex.allocation.value >= gr.allocation.value - 1e-9
        assert ex.text() or budget < 5


def test_build_context_respects_isolation(store):
    store.put("a", "alpha confidential roadmap")
    store.put("b", "beta public notes roadmap")
    store.put("b", "beta session private roadmap", session="x")
    ctx = store.build_context("b", "roadmap", 1000)
    assert "alpha" not in ctx.text() and "session private" not in ctx.text()
    assert "session private" in store.build_context("b", "roadmap", 1000, session="x").text()


def test_cli_roundtrip_and_isolation_exit_code(tmp_path, capsys):
    from context_engine.cli import main

    db = str(tmp_path / "cli.db")
    assert main(["memory", "--db", db, "--tenant", "a", "put", "refund policy is thirty days"]) == 0
    first = int(capsys.readouterr().out.strip())
    assert main(["memory", "--db", db, "--tenant", "a", "put", "refund requests need an order id"]) == 0
    second = int(capsys.readouterr().out.strip())
    assert main(["memory", "--db", db, "--tenant", "a", "search", "refund policy"]) == 0
    assert "refund policy is thirty days" in capsys.readouterr().out
    assert main(["memory", "--db", db, "--tenant", "a", "context", "refund", "--budget", "50"]) == 0
    assert "tokens" in capsys.readouterr().out
    assert main(["memory", "--db", db, "--tenant", "a", "compress", str(first), str(second)]) == 0
    sid = int(capsys.readouterr().out.strip())
    assert main(["memory", "--db", db, "--tenant", "a", "show", str(sid)]) == 0
    assert f"source {first}" in capsys.readouterr().out
    assert main(["memory", "--db", db, "--tenant", "b", "show", str(sid)]) == 3


def test_extractive_summary_dedupes_and_respects_the_limit():
    from context_engine.memory import extractive_summary
    from context_engine.tokens import estimate_tokens

    out = extractive_summary(["Refunds take 30 days. Contact billing.", "refunds take 30 days. Include the order id."], max_tokens=1000)
    assert out == "Refunds take 30 days. Contact billing. Include the order id."
    assert estimate_tokens(extractive_summary(["One sentence here. Another one follows. A third one."] * 3, max_tokens=8)) <= 8
    assert extractive_summary([]) == ""


def test_integrity_check_passes_after_concurrent_compressions(tmp_path):
    s = MemoryStore(tmp_path / "i.db")
    from context_engine.memory import extractive_summary

    def worker(w):
        tenant = f"t{w % 3}"
        for round_ in range(6):
            ids = [s.put(tenant, f"fact {w} {round_} {i}. shared line.", session=f"s{w}") for i in range(3)]
            s.compress(tenant, ids, extractive_summary, session=f"s{w}")

    ts = [threading.Thread(target=worker, args=(w,)) for w in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert s.check_integrity() == []
    for w in range(6):
        live = s.visible(f"t{w % 3}", session=f"s{w}")
        assert len(live) == 6 and all(r.kind == "summary" for r in live)
        assert all(len(s.expand(f"t{w % 3}", r.id, session=f"s{w}")) == 3 for r in live)
    s.close()


def test_integrity_check_detects_planted_corruption(tmp_path):
    s = MemoryStore(tmp_path / "d.db")
    a, b = s.put("t", "one"), s.put("t", "two")
    s.compress("t", [a, b], lambda t: "x")
    assert s.check_integrity() == []
    s._conn().execute("DELETE FROM provenance")
    problems = s.check_integrity()
    assert any("archived record" in p for p in problems) and any("has no sources" in p for p in problems)
    s.close()


def test_multiprocess_writers_do_not_collide(tmp_path):
    db = tmp_path / "mp.db"
    MemoryStore(db).close()
    code = (f"import sys; sys.path.insert(0, {os.getcwd()!r})\nfrom context_engine.memory import MemoryStore\ns = MemoryStore({str(db)!r})\n"
            "for i in range(60): s.put('t', f'p{sys.argv[1]} r{i}')\n")
    procs = [subprocess.Popen([sys.executable, "-I", "-c", code, str(n)]) for n in range(4)]
    assert all(p.wait(timeout=120) == 0 for p in procs)
    s = MemoryStore(db)
    assert len(s.visible("t")) == 240 and s.check_integrity() == []
    s.close()


def _build_shipped_db(tmp_path):
    """Create a database with the code exactly as committed in ebde625, via git archive, in a separate directory."""
    old = tmp_path / "old_src"
    old.mkdir()
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tar = subprocess.run(["git", "-C", repo, "archive", "ebde625", "context_engine"], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(old)], input=tar, check=True)
    db = tmp_path / "legacy.db"
    code = (
        f"import sys; sys.path.insert(0, {str(old)!r})\n"
        "from context_engine.memory import MemoryStore\n"
        f"s = MemoryStore({str(db)!r})\n"
        "a = s.put('acme', 'tenant fact one', importance=2.0, now=100.0)\n"
        "b = s.put('acme', 'session fact two', session='s1', now=200.0)\n"
        "c = s.put('acme', 'session fact three', session='s1', now=300.0)\n"
        "s.compress('acme', [b, c], lambda t: 'merged ' + ' '.join(t), session='s1', now=400.0)\n"
        "s.put('globex', 'other tenant', now=500.0)\n"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True)
    return db


def test_upgrade_from_the_shipped_schema_preserves_data_and_isolation(tmp_path):
    import sqlite3

    db = _build_shipped_db(tmp_path)
    raw = sqlite3.connect(db)
    assert raw.execute("PRAGMA user_version").fetchone()[0] == 0
    assert "tier" not in [r[1] for r in raw.execute("PRAGMA table_info(memory)")]
    raw.close()
    s = MemoryStore(db)
    assert s.schema_version() >= 2
    assert [r.text for r in s.visible("acme")] == ["tenant fact one"]
    live = s.visible("acme", session="s1")
    assert [r.kind for r in live] == ["raw", "summary"] and live[1].text == "merged session fact two session fact three"
    assert [r.text for r in s.expand("acme", live[1].id, session="s1")] == ["session fact two", "session fact three"]
    assert all(r.tier == "working" for r in s.visible("acme", session="s1", include_archived=True))
    assert [r.text for r in s.visible("globex")] == ["other tenant"]
    assert s.check_integrity() == []
    s.put("acme", "written after upgrade")
    s.close()
    again = MemoryStore(db)  # reopening is a no-op
    assert again.schema_version() == s.schema_version() and len(again.visible("acme")) == 2
    again.close()


def test_newer_database_is_refused_and_concurrent_openers_migrate_once(tmp_path):
    import sqlite3

    db = _build_shipped_db(tmp_path)
    errors = []

    def opener():
        try:
            MemoryStore(db).close()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    ts = [threading.Thread(target=opener) for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert errors == []
    c = sqlite3.connect(db)
    c.execute("PRAGMA user_version=99")
    c.commit()
    c.close()
    with pytest.raises(RuntimeError):
        MemoryStore(db)
