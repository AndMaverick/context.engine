"""Seeded simulation: recall at a fixed token budget for flat decay versus tiered memory.

Facts arrive over `days` days; each has a unique marker word and an importance (a minority are important). At the end, queries
ask for random facts by marker, and a fact is recalled if its record is in the assembled context under the budget. Every run is
deterministic in the seed; nothing here is a claim about real workloads.
"""
from __future__ import annotations

import random
import tempfile
from pathlib import Path

from .memory import MemoryStore, TierRules
from .window import Manifest, assemble_window

DAY = 86400.0


def run_simulation(seed: int = 1, facts: int = 300, days: int = 30, queries: int = 150, budget: int = 90, important_share: float = 0.2) -> dict[str, float]:
    rules = TierRules()
    out: dict[str, float] = {}
    for mode in ("flat", "tiered"):
        with tempfile.TemporaryDirectory() as d:
            s = MemoryStore(Path(d) / "sim.db")
            truth: dict[int, tuple[str, bool]] = {}
            r1 = random.Random(seed)
            for i in range(facts):
                important = r1.random() < important_share
                filler = " ".join(f"common{r1.randint(0, 30)}" for _ in range(r1.randint(4, 14)))
                marker = f"marker{i}"
                created = r1.uniform(0, days * DAY)
                rid = s.put("sim", f"{marker} {filler}.", importance=5.0 if important else r1.uniform(0.5, 2.0), now=created)
                truth[rid] = (marker, important)
            now = days * DAY
            hl = None
            if mode == "tiered":
                s.rebalance("sim", now - 3 * DAY, rules)  # an earlier maintenance pass...
                s.rebalance("sim", now - 2 * DAY, rules)
                s.rebalance("sim", now, rules)  # ...and the pass before the queries
                hl = dict(rules.half_lives)
            ids = sorted(truth)
            hit = {"all": 0, "important": 0}
            asked = {"all": 0, "important": 0}
            rq = random.Random(seed + 1000)
            for _ in range(queries):
                rid = rq.choice(ids)
                marker, important = truth[rid]
                _prompt, man = _assemble(s, marker, budget, now, hl)
                ok = any(e["id"] == rid for e in man.entries)
                for k in ("all", "important") if important else ("all",):
                    asked[k] += 1
                    hit[k] += ok
            s.close()
            out[f"{mode}_recall"] = hit["all"] / asked["all"]
            out[f"{mode}_recall_important"] = hit["important"] / max(asked["important"], 1)
    return out


def _assemble(s: MemoryStore, marker: str, budget: int, now: float, hl: dict[str, float] | None) -> tuple[str, Manifest]:
    # assemble_window ranks with one half-life; for the tiered mode, rank with per-tier half-lives through a thin policy hook.
    if hl is None:
        return assemble_window(s, "sim", marker, budget, now=now)
    return assemble_window(s, "sim", marker, budget, now=now, tier_half_lives=hl)


if __name__ == "__main__":
    import sys

    for seed in range(int(sys.argv[1]) if len(sys.argv) > 1 else 3):
        print(seed, {k: round(v, 3) for k, v in run_simulation(seed).items()})
