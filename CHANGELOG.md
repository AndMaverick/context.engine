# Changelog

Entries follow the commits in this repository.

## Unreleased

* 3ab90b2: `memory.py` (tenant and session isolated SQLite WAL memory, compare and set updates, provenance preserving compression, decayed ranking, budgeted context), `allocate.py` (exact multiple choice knapsack, greedy, LP bound), `memory` CLI subcommand.
* aa5d408: `check_integrity`, `extractive_summary`, concurrent compression and multi process writer tests.
* b4d1707: fix, greedy allocation hull now anchored at omission (defect introduced in 3ab90b2); allocation benchmark and recorded results.
* 4b4bef1: `examples/memory_demo.sh`.
* 737971c: schema versioning (`PRAGMA user_version`, ordered migrations, newer schemas refused); upgrade test from the schema shipped in ebde625, built with `git archive`.
* 57dd4be: `window.py`: deterministic window assembly with per tenant policy, manifest, and replay with drift detection.
* 28ea872: retention API: `delete` (cascading or degrading), `erase_session`, `purge_tenant`.
* 2d77608: memory tiers (`rebalance`, `TierRules`, per tier half lives) and `simulate.py`.

## 0.2.0 (4d0378b, 2026-11-19)

Strategies, pluggable counters and similarity, dedupe, quotas, truncation, ordering, whole prompt assembly, explained decisions, CLI with gates.
