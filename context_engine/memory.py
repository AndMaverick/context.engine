"""Durable, tenant-isolated hierarchical memory on SQLite (WAL).

Hierarchy: tenant > session > record. A record with session None belongs to the tenant and is visible to all of that
tenant's sessions; a session record is visible only inside its own session. Every query carries the tenant (and, where it
applies, the session) in its WHERE clause, so isolation does not depend on caller discipline. Nothing is ever read by bare id.

Updates use optimistic concurrency (a version column, compare-and-set). Compression writes a summary record plus provenance
rows and archives the sources in one transaction; sources are never deleted, so `expand` can always recover the originals.
Ranking multiplies importance by an exponential temporal decay and a lexical relevance term.
"""
from __future__ import annotations

import math
import sqlite3
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .allocate import Allocation, Item, Option, allocate_exact, allocate_greedy
from .similarity import overlap
from .text import truncate_to
from .tokens import estimate_tokens

SCHEMA_V1 = """
CREATE TABLE IF NOT EXISTS memory (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  tenant TEXT NOT NULL,
  session TEXT,
  text TEXT NOT NULL,
  importance REAL NOT NULL,
  created REAL NOT NULL,
  version INTEGER NOT NULL DEFAULT 1,
  kind TEXT NOT NULL DEFAULT 'raw',
  archived INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS memory_scope ON memory (tenant, session, archived);
CREATE TABLE IF NOT EXISTS provenance (
  summary_id INTEGER NOT NULL REFERENCES memory(id),
  source_id INTEGER NOT NULL REFERENCES memory(id),
  PRIMARY KEY (summary_id, source_id)
);
"""

# Each migration upgrades one version. Version 1 is the schema shipped in ebde625 (it did not set user_version).
MIGRATIONS: dict[int, str] = {
    2: """
ALTER TABLE memory ADD COLUMN tier TEXT NOT NULL DEFAULT 'working';
ALTER TABLE memory ADD COLUMN lost_sources INTEGER NOT NULL DEFAULT 0;
""",
}
SCHEMA_VERSION = max(MIGRATIONS)


class IsolationError(PermissionError):
    """A record was addressed from a scope that may not see it."""


class ConflictError(RuntimeError):
    """The record changed since the caller read it."""


@dataclass(frozen=True)
class Record:
    id: int
    tenant: str
    session: str | None
    text: str
    importance: float
    created: float
    version: int
    kind: str
    archived: bool
    tier: str = "working"
    lost_sources: int = 0  # sources of a summary that were deleted; the summary's text may still reflect them


@dataclass(frozen=True)
class DeleteReport:
    deleted: tuple[int, ...]  # records removed, including summaries removed by cascade
    restored: tuple[int, ...]  # archived sources made live again because their only summary was removed
    degraded: tuple[int, ...]  # surviving summaries that lost a source (cascade=False only)


TIERS = ("working", "episodic", "long_term")


@dataclass(frozen=True)
class TierRules:
    working_ttl: float = 86400.0  # a working record older than this moves to episodic
    promote_importance: float = 4.0  # an episodic record at or above this moves to long_term
    demote_importance: float = 1.0  # a long_term record below this moves back to episodic
    half_lives: tuple[tuple[str, float], ...] = (("working", 86400.0), ("episodic", 7 * 86400.0), ("long_term", 365 * 86400.0))


@dataclass(frozen=True)
class Hit:
    record: Record
    score: float
    decay: float
    relevance: float


def _check(name: str, value: str | None, optional: bool = False) -> None:
    if value is None and optional:
        return
    if not isinstance(value, str) or not value or len(value) > 200 or any(ord(c) < 32 for c in value):
        raise ValueError(f"invalid {name}: {value!r}")


def decay(age: float, half_life: float) -> float:
    """Exponential decay: 1.0 now, 0.5 after one half-life. Future-dated records count as age zero."""
    if half_life <= 0:
        raise ValueError("half_life must be positive")
    return math.exp(-math.log(2) * max(age, 0.0) / half_life)


class MemoryStore:
    def __init__(self, path: str | Path, *, fault: Callable[[str], None] | None = None) -> None:
        self.path = str(path)
        self._local = threading.local()
        self._fault = fault or (lambda point: None)  # fault-injection hook, called at named points inside transactions
        self._migrate()

    def schema_version(self) -> int:
        return int(self._conn().execute("PRAGMA user_version").fetchone()[0])

    def _migrate(self) -> None:
        c = self._conn()
        c.execute("BEGIN IMMEDIATE")  # serialises concurrent openers; the version is re-read inside the lock
        try:
            v = int(c.execute("PRAGMA user_version").fetchone()[0])
            if v > SCHEMA_VERSION:
                raise RuntimeError(f"database schema {v} is newer than this code supports ({SCHEMA_VERSION})")
            if v == 0:
                has = c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory'").fetchone()
                if not has:
                    for stmt in SCHEMA_V1.split(";"):
                        if stmt.strip():
                            c.execute(stmt)
                v = 1  # an unstamped database with the table is the shipped v1 schema
            for target in range(v + 1, SCHEMA_VERSION + 1):
                for stmt in MIGRATIONS[target].split(";"):
                    if stmt.strip():
                        c.execute(stmt)
            c.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            c.execute("COMMIT")
        except BaseException:
            c.execute("ROLLBACK")
            raise

    def _conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=FULL")
            c.execute("PRAGMA foreign_keys=ON")
            c.row_factory = sqlite3.Row
            self._local.conn = c
        return c

    def close(self) -> None:
        c = getattr(self._local, "conn", None)
        if c is not None:
            c.close()
            self._local.conn = None

    @staticmethod
    def _rec(r: sqlite3.Row) -> Record:
        return Record(r["id"], r["tenant"], r["session"], r["text"], r["importance"], r["created"], r["version"], r["kind"], bool(r["archived"]), r["tier"], r["lost_sources"])

    def _tx(self) -> sqlite3.Connection:
        c = self._conn()
        c.execute("BEGIN IMMEDIATE")
        return c

    # writes

    def put(self, tenant: str, text: str, *, session: str | None = None, importance: float = 1.0, now: float | None = None) -> int:
        _check("tenant", tenant)
        _check("session", session, optional=True)
        if not text or importance < 0:
            raise ValueError("text must be non-empty and importance non-negative")
        c = self._tx()
        try:
            cur = c.execute("INSERT INTO memory (tenant, session, text, importance, created) VALUES (?,?,?,?,?)",
                            (tenant, session, text, importance, time.time() if now is None else now))
            c.execute("COMMIT")
            return int(cur.lastrowid or 0)
        except BaseException:
            c.execute("ROLLBACK")
            raise

    def get(self, tenant: str, rid: int, *, session: str | None = None) -> Record:
        """Fetch one record. A session-scoped caller sees its own session's records and tenant-level ones, nothing else."""
        _check("tenant", tenant)
        row = self._conn().execute("SELECT * FROM memory WHERE id=? AND tenant=? AND (session IS NULL OR session IS ?)",
                                   (rid, tenant, session)).fetchone()
        if row is None:
            # Same error whether the id is missing or belongs to someone else: no existence oracle across tenants.
            raise IsolationError(f"no such record {rid} in this scope")
        return self._rec(row)

    def update(self, tenant: str, rid: int, *, expected_version: int, session: str | None = None,
               text: str | None = None, importance: float | None = None) -> int:
        """Compare-and-set update. Returns the new version or raises ConflictError."""
        self.get(tenant, rid, session=session)
        c = self._tx()
        try:
            cur = c.execute(
                "UPDATE memory SET text=COALESCE(?,text), importance=COALESCE(?,importance), version=version+1 "
                "WHERE id=? AND tenant=? AND (session IS NULL OR session IS ?) AND version=? AND archived=0",
                (text, importance, rid, tenant, session, expected_version))
            if cur.rowcount != 1:
                raise ConflictError(f"record {rid} is not at version {expected_version}")
            c.execute("COMMIT")
            return expected_version + 1
        except BaseException:
            c.execute("ROLLBACK")
            raise

    def adjust_importance(self, tenant: str, rid: int, delta: float, *, session: str | None = None) -> float:
        """Atomic read-modify-write in one statement; safe under any number of concurrent writers."""
        self.get(tenant, rid, session=session)
        c = self._tx()
        try:
            c.execute("UPDATE memory SET importance=MAX(0, importance+?), version=version+1 WHERE id=? AND tenant=? AND (session IS NULL OR session IS ?)",
                      (delta, rid, tenant, session))
            val = c.execute("SELECT importance FROM memory WHERE id=?", (rid,)).fetchone()[0]
            c.execute("COMMIT")
            return float(val)
        except BaseException:
            c.execute("ROLLBACK")
            raise

    def compress(self, tenant: str, ids: Sequence[int], summarize: Callable[[list[str]], str], *, session: str | None = None,
                 now: float | None = None) -> int:
        """Replace several records by one summary. Sources are archived, linked by provenance, and stay recoverable.

        The summary is inserted, linked and the sources archived in a single transaction: a crash leaves either all of it or none.
        """
        if len(set(ids)) < 2:
            raise ValueError("compress needs at least two distinct records")
        c = self._tx()
        try:
            rows = []
            for rid in ids:
                r = c.execute("SELECT * FROM memory WHERE id=? AND tenant=? AND (session IS NULL OR session IS ?) AND archived=0",
                              (rid, tenant, session)).fetchone()
                if r is None:
                    raise IsolationError(f"record {rid} is not compressible in this scope")
                rows.append(self._rec(r))
            # The summary lives at the narrowest scope that all its sources can be seen from.
            scope = None if all(r.session is None for r in rows) else session
            if scope is None and any(r.session is not None for r in rows):
                raise IsolationError("mixing session and tenant records needs a session")
            text = summarize([r.text for r in rows])
            if not text:
                raise ValueError("summarizer returned nothing")
            imp = max(r.importance for r in rows)
            cur = c.execute("INSERT INTO memory (tenant, session, text, importance, created, kind) VALUES (?,?,?,?,?,'summary')",
                            (tenant, scope, text, imp, time.time() if now is None else now))
            sid = int(cur.lastrowid or 0)
            self._fault("after_summary_insert")
            c.executemany("INSERT INTO provenance (summary_id, source_id) VALUES (?,?)", [(sid, r.id) for r in rows])
            self._fault("after_provenance")
            c.execute(f"UPDATE memory SET archived=1, version=version+1 WHERE id IN ({','.join('?' * len(rows))})", [r.id for r in rows])
            c.execute("COMMIT")
            return sid
        except BaseException:
            c.execute("ROLLBACK")
            raise

    def expand(self, tenant: str, rid: int, *, session: str | None = None) -> list[Record]:
        """The original (non-summary) records behind a summary, following provenance transitively."""
        top = self.get(tenant, rid, session=session)
        out: list[Record] = []
        stack = [top.id]
        seen: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            kids = self._conn().execute(
                "SELECT m.* FROM provenance p JOIN memory m ON m.id=p.source_id WHERE p.summary_id=? AND m.tenant=? ORDER BY m.id", (cur, tenant)).fetchall()
            if not kids:
                out.append(self._rec(self._conn().execute("SELECT * FROM memory WHERE id=? AND tenant=?", (cur, tenant)).fetchone()))
            stack.extend(k["id"] for k in reversed(kids))
        return sorted(out, key=lambda r: r.id)

    def delete(self, tenant: str, rid: int, *, session: str | None = None, cascade: bool = True) -> DeleteReport:
        """Remove one record, with provenance-safe semantics.

        cascade=True (erasure): every summary derived from the record, at any depth, is removed too, because it may embed the
        erased content. Their other sources become live again unless another surviving summary still covers them.
        cascade=False: summaries derived from the record survive, the provenance link is dropped, and each is counted in
        `lost_sources` so a reader can tell its text may reflect data that no longer exists. Deleting a summary itself removes
        only the summary and restores its sources. The record must be visible from (tenant, session); cascades may remove
        summaries in other sessions of the same tenant, never in another tenant.
        """
        self.get(tenant, rid, session=session)
        c = self._tx()
        try:
            report = self._delete_ids(c, tenant, {rid}, cascade)
            c.execute("COMMIT")
            return report
        except BaseException:
            c.execute("ROLLBACK")
            raise

    def erase_session(self, tenant: str, session: str) -> DeleteReport:
        """Remove every record of one session. Tenant level records and other sessions are untouched, except that tenant level
        sources archived by this session's summaries become live again."""
        _check("tenant", tenant)
        _check("session", session)
        c = self._tx()
        try:
            ids = {r[0] for r in c.execute("SELECT id FROM memory WHERE tenant=? AND session=?", (tenant, session))}
            report = self._delete_ids(c, tenant, ids, cascade=True)
            c.execute("COMMIT")
            return report
        except BaseException:
            c.execute("ROLLBACK")
            raise

    def purge_tenant(self, tenant: str) -> DeleteReport:
        _check("tenant", tenant)
        c = self._tx()
        try:
            ids = {r[0] for r in c.execute("SELECT id FROM memory WHERE tenant=?", (tenant,))}
            report = self._delete_ids(c, tenant, ids, cascade=True)
            c.execute("COMMIT")
            return report
        except BaseException:
            c.execute("ROLLBACK")
            raise

    def _delete_ids(self, c: sqlite3.Connection, tenant: str, ids: set[int], cascade: bool) -> DeleteReport:
        doomed = set(ids)
        degraded: set[int] = set()
        if cascade:
            frontier = set(doomed)
            while frontier:
                marks = ",".join("?" * len(frontier))
                up = {r[0] for r in c.execute(f"SELECT DISTINCT summary_id FROM provenance WHERE source_id IN ({marks})", list(frontier))}
                frontier = up - doomed
                doomed |= up
        else:
            marks = ",".join("?" * len(doomed))
            for sid, n in c.execute(f"SELECT summary_id, COUNT(*) FROM provenance WHERE source_id IN ({marks}) GROUP BY summary_id", list(doomed)).fetchall():
                if sid not in doomed:
                    c.execute("UPDATE memory SET lost_sources=lost_sources+?, version=version+1 WHERE id=?", (n, sid))
                    degraded.add(sid)
        if not doomed:
            return DeleteReport((), (), ())
        marks = ",".join("?" * len(doomed))
        args = list(doomed)
        # Every doomed row must belong to this tenant: provenance never crosses tenants, and this is checked, not assumed.
        foreign = c.execute(f"SELECT COUNT(*) FROM memory WHERE id IN ({marks}) AND tenant<>?", [*args, tenant]).fetchone()[0]
        if foreign:
            raise IsolationError("deletion would cross a tenant boundary")
        sources_of_doomed = {r[0] for r in c.execute(f"SELECT DISTINCT source_id FROM provenance WHERE summary_id IN ({marks})", args)} - doomed
        c.execute(f"DELETE FROM provenance WHERE summary_id IN ({marks}) OR source_id IN ({marks})", args + args)
        self._fault("after_provenance_delete")
        c.execute(f"DELETE FROM memory WHERE id IN ({marks})", args)
        restored = []
        for sid in sorted(sources_of_doomed):
            covered = c.execute("SELECT 1 FROM provenance WHERE source_id=?", (sid,)).fetchone()
            if not covered and c.execute("UPDATE memory SET archived=0, version=version+1 WHERE id=? AND archived=1", (sid,)).rowcount:
                restored.append(sid)
        return DeleteReport(tuple(sorted(doomed)), tuple(restored), tuple(sorted(degraded)))

    def rebalance(self, tenant: str, now: float, rules: TierRules | None = None) -> dict[str, int]:
        """Apply tier rules to a tenant's live records in one transaction. Returns counts of moves by kind.

        Order matters and is fixed: demote first, then promote, then age out working records, so a record moves at most one
        step per call. Archived records keep their tier.
        """
        _check("tenant", tenant)
        r = rules or TierRules()
        c = self._tx()
        try:
            def move(src: str, dst: str, cond: str, arg: float) -> int:
                return c.execute(f"UPDATE memory SET tier=?, version=version+1 WHERE tenant=? AND archived=0 AND tier=? AND {cond}",
                                 (dst, tenant, src, arg)).rowcount

            moves = {"demoted": move("long_term", "episodic", "importance < ?", r.demote_importance)}
            moves["promoted"] = move("episodic", "long_term", "importance >= ?", r.promote_importance)
            moves["aged"] = move("working", "episodic", "created < ?", now - r.working_ttl)
            c.execute("COMMIT")
            return moves
        except BaseException:
            c.execute("ROLLBACK")
            raise

    def check_integrity(self) -> list[str]:
        """Invariants that must hold after any interleaving or crash. Returns violations; empty means consistent."""
        q = self._conn().execute
        bad: list[str] = []
        for r in q("SELECT m.id FROM memory m WHERE m.archived=1 AND NOT EXISTS (SELECT 1 FROM provenance p WHERE p.source_id=m.id)"):
            bad.append(f"archived record {r[0]} has no summary")
        for r in q("SELECT m.id FROM memory m WHERE m.kind='summary' AND m.lost_sources=0 AND NOT EXISTS (SELECT 1 FROM provenance p WHERE p.summary_id=m.id)"):
            bad.append(f"summary {r[0]} has no sources")
        for r in q("SELECT p.summary_id, p.source_id FROM provenance p JOIN memory a ON a.id=p.summary_id JOIN memory b ON b.id=p.source_id "
                   "WHERE a.tenant<>b.tenant OR (b.session IS NOT NULL AND a.session IS NOT b.session)"):
            bad.append(f"provenance {r[0]}<-{r[1]} crosses a scope")
        for r in q("SELECT m.id FROM memory m WHERE m.kind='raw' AND EXISTS (SELECT 1 FROM provenance p WHERE p.summary_id=m.id)"):
            bad.append(f"raw record {r[0]} has sources")
        return bad

    # reads

    def visible(self, tenant: str, *, session: str | None = None, include_archived: bool = False) -> list[Record]:
        _check("tenant", tenant)
        rows = self._conn().execute(
            "SELECT * FROM memory WHERE tenant=? AND (session IS NULL OR session IS ?) AND (archived=0 OR ?) ORDER BY id",
            (tenant, session, 1 if include_archived else 0)).fetchall()
        return [self._rec(r) for r in rows]

    def search(self, tenant: str, query: str, *, session: str | None = None, now: float | None = None,
               half_life: float = 86400.0, limit: int = 10, tier_half_lives: dict[str, float] | None = None) -> list[Hit]:
        """Rank visible, live records by importance x temporal decay x (0.1 + lexical relevance)."""
        t = time.time() if now is None else now
        hits = []
        for r in self.visible(tenant, session=session):
            d = decay(t - r.created, (tier_half_lives or {}).get(r.tier, half_life))
            rel = overlap(query, r.text)
            hits.append(Hit(r, r.importance * d * (0.1 + rel), d, rel))
        hits.sort(key=lambda h: (-h.score, h.record.id))
        return hits[:limit]

    def build_context(self, tenant: str, query: str, budget: int, *, session: str | None = None, now: float | None = None,
                      half_life: float = 86400.0, candidates: int = 40, exact: bool = True) -> BuiltContext:
        """Choose which memories go into a prompt, and at what fidelity, to maximise ranked value under a token budget.

        Each candidate offers up to three renderings: full text, a head-truncated stub (a quarter of the full cost, at most
        half the value), and omission. The choice is solved as a multiple-choice knapsack (see allocate.py).
        """
        hits = self.search(tenant, query, session=session, now=now, half_life=half_life, limit=candidates)
        items = []
        for h in hits:
            full = estimate_tokens(h.record.text)
            opts = [Option("full", full, h.score)]
            stub_cap = max(1, full // 4)
            if full > 4:
                stub, _ = truncate_to(h.record.text, stub_cap, estimate_tokens)
                if stub:
                    opts.append(Option("stub", estimate_tokens(stub), h.score * 0.5))
            items.append(Item(str(h.record.id), tuple(opts)))
        alloc = (allocate_exact if exact else allocate_greedy)(items, budget)
        by_id = {str(h.record.id): h for h in hits}
        parts: list[tuple[Record, str, str]] = []
        for h in hits:
            o = alloc.choice.get(str(h.record.id))
            if o is None:
                continue
            text = h.record.text if o.label == "full" else truncate_to(h.record.text, max(1, estimate_tokens(h.record.text) // 4), estimate_tokens)[0]
            parts.append((h.record, o.label, text))
        return BuiltContext(parts, alloc, budget, len(by_id))


@dataclass
class BuiltContext:
    parts: list[tuple[Record, str, str]]  # record, fidelity label, rendered text
    allocation: Allocation
    budget: int
    considered: int

    @property
    def tokens(self) -> int:
        return self.allocation.tokens

    def text(self, separator: str = "\n\n") -> str:
        return separator.join(t for _r, _l, t in self.parts)


def extractive_summary(texts: Sequence[str], max_tokens: int = 120) -> str:
    """A deterministic summariser: unique sentences in first-seen order, cut at the token limit.

    It adds no words of its own, so every sentence in the summary can be traced to a source record, which `MemoryStore.compress`
    then links through the provenance table.
    """
    from .text import split_sentences

    seen: set[str] = set()
    out: list[str] = []
    used = 0
    for t in texts:
        for sentence in split_sentences(t):
            key = " ".join(sentence.lower().split()).rstrip(".!?")
            cost = estimate_tokens(sentence)
            if key in seen or used + cost > max_tokens:
                continue
            seen.add(key)
            out.append(sentence)
            used += cost
    return " ".join(out)
