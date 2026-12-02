"""Exact versus greedy allocation: value gap, provable bound, and time. Seeded; every figure printed comes from this run."""
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from context_engine.allocate import Item, Option, allocate_exact, allocate_greedy, lp_bound  # noqa: E402


def instance(rng, n, budget_frac):
    items = []
    for i in range(n):
        full = rng.randint(20, 400)
        items.append(Item(str(i), (Option("full", full, rng.random() * full ** 0.7), Option("stub", full // 4, rng.random() * full ** 0.5))))
    return items, int(sum(o.tokens for it in items for o in it.options[:1]) * budget_frac)


def main():
    print(f"loadavg {os.getloadavg()}")
    rng = random.Random(42)
    for n, frac in [(20, 0.2), (20, 0.5), (40, 0.3), (40, 0.6), (80, 0.3)]:
        gaps, bound_gaps, te, tg = [], [], [], []
        worse = 0
        for _ in range(30):
            items, budget = instance(rng, n, frac)
            t = time.perf_counter()
            e = allocate_exact(items, budget)
            te.append(time.perf_counter() - t)
            t = time.perf_counter()
            g = allocate_greedy(items, budget)
            tg.append(time.perf_counter() - t)
            lp = lp_bound(items, budget)
            gaps.append((e.value - g.value) / e.value if e.value else 0.0)
            bound_gaps.append((lp - e.value) / lp if lp else 0.0)
            worse += g.value < e.value - 1e-9
        print(f"n={n:<3} budget={frac:.0%} of full | greedy below exact in {worse}/30, mean gap {statistics.mean(gaps):.4%}, max gap {max(gaps):.4%} | "
              f"LP bound above exact by mean {statistics.mean(bound_gaps):.4%} | exact {statistics.mean(te) * 1000:.1f} ms, greedy {statistics.mean(tg) * 1000:.2f} ms")


main()
