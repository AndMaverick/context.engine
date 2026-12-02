import itertools
import random

import pytest

from context_engine.allocate import Item, Option, allocate_exact, allocate_greedy, lp_bound


def brute(items, budget):
    best = 0.0
    for combo in itertools.product(*[(None, *it.options) for it in items]):
        if sum(o.tokens for o in combo if o) <= budget:
            best = max(best, sum(o.value for o in combo if o))
    return best


def rand_items(rng, n, maxtok=9, maxopt=3):
    return [Item(f"i{i}", tuple(Option(f"o{k}", rng.randint(0, maxtok), float(rng.randint(0, 20))) for k in range(rng.randint(1, maxopt)))) for i in range(n)]


def test_exact_matches_brute_force_on_random_instances():
    rng = random.Random(7)
    for _ in range(300):
        items = rand_items(rng, rng.randint(1, 5))
        budget = rng.randint(0, 25)
        a = allocate_exact(items, budget)
        assert a.value == pytest.approx(brute(items, budget))
        assert a.tokens <= budget
        assert a.tokens == sum(o.tokens for o in a.choice.values())


def test_greedy_is_feasible_never_beats_exact_and_exact_never_beats_lp_bound():
    rng = random.Random(11)
    for _ in range(300):
        items = rand_items(rng, rng.randint(1, 12), maxtok=30)
        budget = rng.randint(0, 120)
        e, g = allocate_exact(items, budget), allocate_greedy(items, budget)
        assert g.tokens <= budget
        assert g.value <= e.value + 1e-9
        assert e.value <= lp_bound(items, budget) + 1e-9


def test_greedy_can_be_strictly_worse_and_exact_finds_the_better_packing():
    # Density greedy takes the dense 6-token item and then cannot fit either 5-token item; two 5s are worth more.
    items = [Item("a", (Option("x", 6, 7.0),)), Item("b", (Option("x", 5, 5.0),)), Item("c", (Option("x", 5, 5.0),))]
    assert allocate_greedy(items, 10).value == 7.0
    assert allocate_exact(items, 10).value == 10.0


def test_at_most_one_option_per_item_and_zero_budget():
    items = [Item("a", (Option("full", 10, 10.0), Option("stub", 2, 6.0)))]
    assert allocate_exact(items, 9).choice["a"].label == "stub"
    assert allocate_exact(items, 10).choice["a"].label == "full"
    assert allocate_exact(items, 1).choice == {}
    assert allocate_exact(items, 0).value == 0.0


def test_free_options_are_taken():
    items = [Item("a", (Option("free", 0, 3.0),))]
    assert allocate_exact(items, 0).value == 3.0
    assert allocate_greedy(items, 0).value == 3.0


def test_validation():
    with pytest.raises(ValueError):
        allocate_exact([], -1)
    with pytest.raises(ValueError):
        allocate_exact([Item("a", ()), Item("a", ())], 5)
    with pytest.raises(ValueError):
        allocate_exact([Item("a", (Option("x", -1, 1.0),))], 5)


def test_greedy_hull_includes_omission_so_a_poor_stub_does_not_block_a_good_full():
    # Regression: the hull started at the cheapest option, not at "omit". A stub with a low density followed by a full
    # option with a high marginal density was applied out of order and skipped, leaving the budget unused.
    items = [Item("a", (Option("stub", 10, 1.0), Option("full", 20, 10.0)))]
    assert allocate_greedy(items, 20).choice["a"].label == "full"
    assert allocate_greedy(items, 20).value == 10.0
    assert lp_bound(items, 20) == pytest.approx(10.0)


def test_greedy_stays_close_to_the_lp_bound_on_many_small_items():
    rng = random.Random(3)
    for _ in range(50):
        items = rand_items(rng, 60, maxtok=40)
        budget = 400
        g, lp = allocate_greedy(items, budget), lp_bound(items, budget)
        biggest = max((o.value for it in items for o in it.options), default=0.0)
        assert lp - g.value <= 2 * biggest + 1e-9  # standard bound: at most the fractional item plus one leftover
