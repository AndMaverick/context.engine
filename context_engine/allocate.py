"""Context window allocation as a multiple-choice knapsack.

Each item (a memory) offers several renderings at different token costs and values: the full text, a summary, a stub, or
nothing. Choose at most one rendering per item so that total tokens stay within the budget and total value is maximal.

`allocate_exact` is dynamic programming over integer tokens: O(items x budget x options), exact. `allocate_greedy` is the
usual density heuristic with an upgrade pass; `lp_bound` is the fractional relaxation, an upper bound on any feasible
answer, so the optimality gap of any result is provable without knowing the optimum.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Option:
    label: str
    tokens: int
    value: float


@dataclass(frozen=True)
class Item:
    id: str
    options: tuple[Option, ...]


@dataclass(frozen=True)
class Allocation:
    choice: dict[str, Option]  # item id -> chosen option (items left out are absent)
    tokens: int
    value: float


def _validate(items: Sequence[Item], budget: int) -> None:
    if budget < 0:
        raise ValueError("budget must be non-negative")
    seen: set[str] = set()
    for it in items:
        if it.id in seen:
            raise ValueError(f"duplicate item id {it.id!r}")
        seen.add(it.id)
        for o in it.options:
            if o.tokens < 0 or o.value < 0:
                raise ValueError(f"negative tokens or value in item {it.id!r}")


def _total(choice: dict[str, Option]) -> Allocation:
    return Allocation(choice, sum(o.tokens for o in choice.values()), sum(o.value for o in choice.values()))


def allocate_exact(items: Sequence[Item], budget: int) -> Allocation:
    """Optimal: maximise total value with at most one option per item and total tokens <= budget."""
    _validate(items, budget)
    n = len(items)
    # best[i][b]: best value using the first i items with at most b tokens. Kept in full to reconstruct the choice.
    best = [[0.0] * (budget + 1) for _ in range(n + 1)]
    pick: list[list[int]] = [[-1] * (budget + 1) for _ in range(n + 1)]
    for i, it in enumerate(items, 1):
        prev, cur, pk = best[i - 1], best[i], pick[i]
        for b in range(budget + 1):
            v, p = prev[b], -1
            for k, o in enumerate(it.options):
                if o.tokens <= b:
                    cand = prev[b - o.tokens] + o.value
                    if cand > v:
                        v, p = cand, k
            cur[b], pk[b] = v, p
    choice: dict[str, Option] = {}
    b = budget
    for i in range(n, 0, -1):
        k = pick[i][b]
        if k >= 0:
            o = items[i - 1].options[k]
            choice[items[i - 1].id] = o
            b -= o.tokens
    return _total(choice)


def _frontier(it: Item) -> list[Option]:
    """Options on the upper convex hull of (tokens, value), cheapest first, dominated ones removed."""
    opts = sorted({(o.tokens, o.value): o for o in it.options}.values(), key=lambda o: (o.tokens, -o.value))
    pareto: list[Option] = [Option("", 0, 0.0)]  # omission is always available and anchors the hull at the origin
    for o in opts:
        if not pareto or o.value > pareto[-1].value:
            pareto.append(o)
    hull: list[Option] = []
    for o in pareto:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            if (b.value - a.value) * (o.tokens - b.tokens) <= (o.value - b.value) * (b.tokens - a.tokens):
                hull.pop()
            else:
                break
        hull.append(o)
    return hull[1:]  # drop the origin anchor; upgrades below are measured from it


def _upgrades(items: Sequence[Item]) -> list[tuple[float, str, Option, Option | None]]:
    ups = []
    for it in items:
        prev: Option | None = None
        for o in _frontier(it):
            dt = o.tokens - (prev.tokens if prev else 0)
            dv = o.value - (prev.value if prev else 0.0)
            if dv > 0:
                ups.append((dv / dt if dt > 0 else float("inf"), it.id, o, prev))
            prev = o
    ups.sort(key=lambda u: -u[0])
    return ups


def lp_bound(items: Sequence[Item], budget: int) -> float:
    """Upper bound on the optimum from the fractional relaxation (greedy over convex-hull upgrades, last one fractional)."""
    _validate(items, budget)
    left, total = float(budget), 0.0
    for _density, _id, o, prev in _upgrades(items):
        dt = o.tokens - (prev.tokens if prev else 0)
        dv = o.value - (prev.value if prev else 0.0)
        if dt <= left:
            left -= dt
            total += dv
        else:
            total += dv * (left / dt)
            break
    return total


def allocate_greedy(items: Sequence[Item], budget: int) -> Allocation:
    """Density heuristic: take upgrades in order of value per extra token while they fit, then try every leftover upgrade."""
    _validate(items, budget)
    choice: dict[str, Option] = {}
    left = budget
    for _d, iid, o, prev in _upgrades(items):
        cur = choice.get(iid)
        if (cur is None) != (prev is None) or (cur is not None and prev is not None and cur != prev):
            continue  # upgrades must be applied in order along each item's hull
        dt = o.tokens - (prev.tokens if prev else 0)
        if dt <= left:
            choice[iid] = o
            left -= dt
    return _total(choice)
