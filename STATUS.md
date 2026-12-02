# Status

Measured on 2026-12-02, Python 3.13, shared 2 CPU host.

* Application source (`git ls-files 'context_engine/*.py'`): 1439 physical lines, 1229 non blank.
* Test source (`git ls-files 'tests/*.py'`): 971 physical lines, 782 non blank.
* Tests: 111 passed, 0 failed, 7.18 s, load average 1.69 at the end of the run (`python -m pytest -q tests`). This includes the original baseline tests unchanged.
* Coverage (`coverage run --branch`): 96 percent total, `allocate.py` 99, `memory.py` 92. Subprocess based tests (SIGKILL, multi process writers) are not counted by this measurement.
* `ruff check .` clean, `mypy` clean (strict).
* Benchmark: `examples/bench_allocate.py`, results in `docs/bench_allocate.txt`, summarised in `docs/EVOLUTION.md` section 6.
* Worked example: `examples/memory_demo.sh`, run successfully.

Not run: any test against a model tokenizer or real embeddings; load tests beyond the sizes in the suite; multi host or network filesystem behaviour of SQLite WAL; the CI workflow itself.

Known limitations: see `docs/EVOLUTION.md` section 5. One genuine defect was found in code added this round and fixed (section 2).
