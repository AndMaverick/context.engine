# Evolution of context.engine

Developed for and owned by AndMaverick LLC.

## 1. History

Baseline (from `git log`):

| Commit | Date | Change |
| --- | --- | --- |
| b496391 .. 89f0cbd | 2026-11-08 | initial files: README, tests, package, LICENSE, pyproject, CI, .gitignore |
| 4d0378b | 2026-11-19 | 0.2.0: strategies (greedy, density, exact knapsack), counters, similarity, dedupe, quotas, truncation, ordering, assembly, explain, CLI |
| 29b89b4, c175a6e (merges a5da906, 26af195) | 2026-11-20 | README edits |

New work (all dated 2026-12-02):

| Commit | Change |
| --- | --- |
| 3ab90b2 | memory store, allocator, CLI subcommand, tests |
| aa5d408 | integrity invariants, extractive summariser, concurrency tests |
| b4d1707 | greedy hull fix, benchmark |
| 4b4bef1 | worked example |
| 737971c | schema versioning and upgrade test |
| 57dd4be | window assembly, manifest, replay |
| 28ea872 | retention API |
| 2d77608 | memory tiers and recall simulation |

The documentation commit that adds this file follows 2d77608; its hash is in the final report because a commit cannot name itself.

## 2. Defects and corrections

One genuine defect, in code added in this round, not in the baseline. `allocate._frontier` built the convex hull starting at the cheapest option rather than at omission, so a low density stub followed by a high marginal density full option was applied out of order and the full option was skipped, wasting budget. It shipped in 3ab90b2. The benchmark in `examples/bench_allocate.py` showed greedy 12 to 33 percent below exact while the LP bound was within 2 to 7 percent of exact, which is impossible for a correct greedy. The regression test `test_greedy_hull_includes_omission_so_a_poor_stub_does_not_block_a_good_full` was written and failed first, then the fix in b4d1707 passed it. After the fix the mean gap fell to 0.1 to 1.8 percent. No defects were found in the baseline modules; they were not audited beyond running their tests.

No further defects were found in the later work (schema versioning, assembly, retention, tiers); the first run of the tier tests did fail, because `rebalance` promoted a record in the same call that aged it, contradicting the documented one step per call. The order of the three updates was changed before commit, so it never shipped.

## 3. Architectural decisions and tradeoffs

* SQLite WAL, `synchronous=FULL`, one connection per thread, `BEGIN IMMEDIATE` for writes. Durable and simple, but a single writer at a time.
* Isolation is enforced in SQL predicates, not by application convention. Missing and foreign ids raise the same error so ids are not an existence oracle across tenants.
* Compression archives rather than deletes, so provenance is lossless and compression is reversible in principle. Cost: the table grows.
* Allocation is exact DP over integer tokens, time and memory O(items x budget x options). Fine for tens of candidates and budgets in the thousands; not for very large budgets (see section 5).
* Fidelity levels are two (full, stub) plus omission, with the stub valued at half. That ratio is a modelling choice, not a measurement.

## 4. Distinctive subsystems

* Isolated, versioned memory: `memory.MemoryStore.put/get/update/adjust_importance/visible/search`. Tests: `test_tenant_and_session_isolation_basic`, `test_randomised_operations_match_an_oracle_and_never_leak` (seeded oracle over 3 tenants and 3 sessions), `test_injection_strings_are_inert`, `test_compare_and_set_one_winner_among_racing_writers`, `test_atomic_adjust_loses_no_updates_under_concurrency`.
* Provenance preserving compression: `MemoryStore.compress/expand`, `extractive_summary`, `check_integrity`. Tests: `test_compress_*`, `test_crash_mid_compress_leaves_no_partial_state` (fault injection at two points), `test_integrity_check_passes_after_concurrent_compressions`, `test_integrity_check_detects_planted_corruption`.
* Crash recovery: `test_sigkill_during_writes_loses_no_acknowledged_record` kills a writing process with SIGKILL and checks every acknowledged id is present and `PRAGMA integrity_check` is ok. `test_multiprocess_writers_do_not_collide`.
* Budget allocation: `allocate.allocate_exact/allocate_greedy/lp_bound`, `MemoryStore.build_context`. Tests in `tests/test_allocate.py` compare the DP to brute force on 300 random instances, check greedy <= exact <= LP bound on 300 more, and include a constructed case where greedy is strictly worse.
* Temporal decay ranking: `memory.decay`, `MemoryStore.search`. Tests: `test_temporal_decay_orders_equal_records_by_age`, `test_importance_can_outweigh_age`.

* Schema versioning: `memory.MIGRATIONS`, `MemoryStore._migrate`. An unstamped database that has the `memory` table is treated as version 1, the schema shipped in ebde625. Tests: `test_upgrade_from_the_shipped_schema_preserves_data_and_isolation` (builds a database with the ebde625 code via `git archive`, opens it with the current code), `test_newer_database_is_refused_and_concurrent_openers_migrate_once`.
* Window assembly: `window.assemble_window`, `Manifest`, `replay`, `TenantPolicy` (pinning, minimum score, kind exclusion, reserve, stubs). Output is deterministic; the manifest records each entry's version, rendering, reason, token cost, text hash and provenance sources, and excluded candidates with a reason. Replay raises `ReplayDrift` on edits, deletions or hash mismatch, and still reproduces a prompt after its sources are archived by compression. Tests in `tests/test_window.py`.
* Retention: `MemoryStore.delete/erase_session/purge_tenant`. With cascade, summaries derived from a deleted record are removed at any depth and sibling sources are restored unless another summary covers them; without cascade the summary survives marked by `lost_sources`. Cascades may remove same tenant summaries in other sessions. Tests in `tests/test_retention.py`, including a seeded randomised workload and a fault injected rollback.
* Tiers and simulation: `MemoryStore.rebalance`, `TierRules`, `search(tier_half_lives=...)`, `simulate.run_simulation`. Tests in `tests/test_tiers.py`.

## 5. Unresolved challenges kept on purpose

* The exact DP is pseudo polynomial; a budget of hundreds of thousands of tokens would need a different method or coarser units.
* Relevance is word overlap (Jaccard). There are no embeddings; a better similarity can be plugged in later but is not wired into `search`.
* Token counts use the package estimator, not a model tokenizer.
* The summariser shipped is extractive; abstractive summaries can be supplied as a callable but are untested here.
* Replay of a manifest is exact only while record versions are unchanged; edits are detected, not undone. Retention has no time based expiry, and the manifest and retention operations have no CLI. Tier rules are fixed thresholds on importance and age, with no access tracking.
* One writer at a time. No retention policy, no deletion API, no encryption at rest, no authentication: tenant is an argument the caller must get right.
* Coverage does not include the subprocess tests, so the SIGKILL and multi process paths are exercised but not counted.

## 6. Reproduction

```bash
python -m pytest -q tests                     # see STATUS.md for the recorded result
python examples/bench_allocate.py             # results recorded in docs/bench_allocate.txt
bash examples/memory_demo.sh
```

Benchmark (seeded, 30 instances per row, load average about 1.3 to 1.6 on a shared 2 CPU host): greedy was below exact in 21 to 26 of 30 instances in every row; mean gap 0.10 to 1.79 percent, max 7.18 percent; the LP bound sat above the exact optimum by 0.09 to 1.63 percent on average; exact took 9.5 to 113.7 ms, greedy 0.09 to 0.45 ms. Full table in `docs/bench_allocate.txt`.

Tier simulation (`docs/sim_tiers.txt`, seeds 0 to 4, 300 facts over 30 days, 150 queries, 90 token budget, load about 1.4): recall of important facts was 0.13 to 0.30 with flat one day decay and 0.92 to 1.00 with tiered half lives; overall recall was 0.10 to 0.15 flat and 0.13 to 0.20 tiered, with no consistent winner (tiered was lower on seeds 1 and 2). The simulation is built so that important facts are the ones tiers protect, so the important recall gap is by construction and shows the mechanism works, not that it helps on real workloads.

## 7. Possible evaluation and training uses

* A harness for checking that a memory layer never leaks across tenants or sessions: the oracle test pattern generalises to any store.
* A ground truth for context selection: the exact optimum under a budget gives a score ceiling against which retrieval and packing policies can be measured.
* Provenance chains that let a reviewer check whether a summary in a prompt traces back to its originals.
* Decay and importance as controlled variables for studying how recency weighting changes what an agent is shown.
