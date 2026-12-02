# Status

Measured on 2026-12-02, Python 3.13, shared 2 CPU host.

* Application source (`git ls-files 'context_engine/*.py'`): 1814 physical lines, 1556 non blank.
* Test source (`git ls-files 'tests/*.py'`): 1316 physical lines, 1061 non blank.
* Tests: 132 passed, 0 failed, 66.66 s under coverage (load average 1.1 to 1.3; an earlier uninstrumented run took 16.80 s at load 1.44), `python -m pytest -q tests`. This includes the original baseline tests unchanged.
* Coverage (`coverage run --branch`): 95 percent total, `allocate.py` 99, `memory.py` 92, `window.py` 94, `simulate.py` 91. Subprocess based tests (SIGKILL, multi process writers, the upgrade fixture builder) are not counted.
* `ruff check .` clean, `mypy` clean (strict).
* Benchmark: `examples/bench_allocate.py`, results in `docs/bench_allocate.txt`, summarised in `docs/EVOLUTION.md` section 6.
* Tier simulation: `python -m context_engine.simulate 5`, results in `docs/sim_tiers.txt`.
* Worked example: `examples/memory_demo.sh`, run successfully.

Not run: the manifest and retention operations have no CLI subcommands; any test against a model tokenizer or real embeddings; load tests beyond the sizes in the suite; multi host or network filesystem behaviour of SQLite WAL; the CI workflow itself.

Known limitations: see `docs/EVOLUTION.md` section 5. One genuine defect was found in code added this round and fixed (section 2).
