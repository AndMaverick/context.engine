"""Deterministic context window assembly with a recorded manifest and replay.

`assemble_window` combines ranking (memory.search), allocation (allocate.allocate_exact), provenance and a per-tenant policy
into a prompt context, and returns a `Manifest` that records which memories were used, at which rendering, and why every other
candidate was left out. `replay` re-reads the same records and proves the same text results, or says exactly what drifted.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

from .allocate import Item, Option, allocate_exact
from .memory import MemoryStore, Record
from .text import truncate_to
from .tokens import estimate_tokens

SEP = "\n\n"


@dataclass(frozen=True)
class TenantPolicy:
    half_life: float = 86400.0
    min_score: float = 0.0  # candidates scoring below this are excluded outright
    allow_stubs: bool = True
    max_items: int = 40  # candidates considered
    pinned: tuple[int, ...] = ()  # always included in full, charged against the budget first
    exclude_kinds: tuple[str, ...] = ()
    reserve_tokens: int = 0  # kept free for the caller (instructions, the question)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _render(rec: Record, rendering: str) -> str:
    if rendering == "full":
        return rec.text
    return truncate_to(rec.text, max(1, estimate_tokens(rec.text) // 4), estimate_tokens)[0]


@dataclass
class Manifest:
    tenant: str
    session: str | None
    query: str
    budget: int
    now: float
    policy: dict[str, Any]
    schema_version: int
    entries: list[dict[str, Any]] = field(default_factory=list)  # in prompt order
    excluded: list[dict[str, Any]] = field(default_factory=list)
    tokens: int = 0
    text_sha256: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, indent=1)

    @classmethod
    def from_json(cls, raw: str) -> Manifest:
        return cls(**json.loads(raw))


class ReplayDrift(RuntimeError):
    """The records behind a manifest are no longer what they were."""


def assemble_window(store: MemoryStore, tenant: str, query: str, budget: int, *, session: str | None = None, now: float,
                    policy: TenantPolicy | None = None, tier_half_lives: dict[str, float] | None = None) -> tuple[str, Manifest]:
    pol = policy or TenantPolicy()
    hits = store.search(tenant, query, session=session, now=now, half_life=pol.half_life, limit=pol.max_items,
                        tier_half_lives=tier_half_lives)
    man = Manifest(tenant, session, query, budget, now, json.loads(json.dumps({**asdict(pol), "tier_half_lives": tier_half_lives})), store.schema_version())
    chosen: list[tuple[Record, str, str, float]] = []  # record, rendering, why, score
    free = budget - pol.reserve_tokens
    if free < 0:
        raise ValueError("reserve_tokens exceeds the budget")
    scores = {h.record.id: h.score for h in hits}
    for rid in pol.pinned:  # pinned records are looked up through the same scope check as any read
        rec = store.get(tenant, rid, session=session)
        cost = estimate_tokens(rec.text)
        if cost > free:
            raise ValueError(f"pinned record {rid} ({cost} tokens) does not fit in the {free} free tokens")
        free -= cost
        chosen.append((rec, "full", "pinned", scores.get(rid, 0.0)))
    items, by_id = [], {}
    for h in hits:
        r = h.record
        if r.id in pol.pinned:
            continue
        if r.kind in pol.exclude_kinds:
            man.excluded.append({"id": r.id, "reason": f"policy excludes kind {r.kind}"})
        elif h.score < pol.min_score:
            man.excluded.append({"id": r.id, "reason": f"score {h.score:.6f} below policy minimum"})
        else:
            full = estimate_tokens(r.text)
            opts = [Option("full", full, h.score)]
            if pol.allow_stubs and full > 4:
                stub = _render(r, "stub")
                if stub:
                    opts.append(Option("stub", estimate_tokens(stub), h.score * 0.5))
            items.append(Item(str(r.id), tuple(opts)))
            by_id[str(r.id)] = h
    alloc = allocate_exact(items, free)
    for iid, h in by_id.items():
        o = alloc.choice.get(iid)
        if o is None:
            man.excluded.append({"id": h.record.id, "reason": "not selected under the token budget", "score": h.score})
        else:
            why = "selected at full fidelity" if o.label == "full" else "selected as a stub to fit the budget"
            chosen.append((h.record, o.label, why, h.score))
    chosen.sort(key=lambda c: (-c[3], c[0].id))  # prompt order: pinned first (by their score, ties by id), then rank
    chosen.sort(key=lambda c: c[2] != "pinned")
    parts = []
    for rec, rendering, why, score in chosen:
        text = _render(rec, rendering)
        sources = [s.id for s in store.expand(tenant, rec.id, session=session)] if rec.kind == "summary" else []
        man.entries.append({"id": rec.id, "version": rec.version, "rendering": rendering, "why": why, "score": score,
                            "tokens": estimate_tokens(text), "text_sha256": _sha(text), "sources": sources})
        parts.append(text)
    prompt = SEP.join(parts)
    man.tokens = sum(e["tokens"] for e in man.entries)
    man.text_sha256 = _sha(prompt)
    return prompt, man


def replay(store: MemoryStore, manifest: Manifest, *, strict: bool = True) -> str:
    """Rebuild the prompt from a manifest. Raises ReplayDrift if a record changed, vanished, or the text hash differs."""
    parts = []
    for e in manifest.entries:
        try:
            rec = store.get(manifest.tenant, e["id"], session=manifest.session)
        except PermissionError as exc:
            raise ReplayDrift(f"record {e['id']} is gone or out of scope") from exc
        if strict and rec.version != e["version"] and not rec.archived:
            raise ReplayDrift(f"record {e['id']} is at version {rec.version}, manifest has {e['version']}")
        text = _render(rec, e["rendering"])
        if _sha(text) != e["text_sha256"]:
            raise ReplayDrift(f"record {e['id']} renders differently now")
        parts.append(text)
    prompt = SEP.join(parts)
    if _sha(prompt) != manifest.text_sha256:
        raise ReplayDrift("assembled text hash differs from the manifest")
    return prompt
