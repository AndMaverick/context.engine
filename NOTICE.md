# Notice and provenance

## Ownership

All code in this repository was developed for and is owned by AndMaverick LLC (commit author AndMaverick). No third-party source is known to be included; no third-party code scan has been performed.

## What was public, and what was not

| Scope | Licence | How to identify it |
|---|---|---|
| The public baseline: the repository as published up to commit `26af195b703fca6df46a17af35efbc111a990138` (16 commits, 903 lines of package source, 552 lines of tests, Python files only) | MIT, as published (text in `LICENSE-MIT`, copyright AndMaverick LLC) | branch `public-baseline` |
| Everything committed after that point | Proprietary, all rights reserved (see `LICENSE`) | `git log 26af195..main` |

Some baseline files were extended rather than replaced. The baseline text of those files remains MIT; the additions and modifications made after the baseline are proprietary. `git diff 26af195..main -- <file>` shows exactly which lines are which.

Rights already granted under the MIT License to recipients of the baseline are not withdrawn by this notice.

## Third-party code

Runtime: none. The package imports only the Python standard library and SQLite through it. Development tools (pytest, coverage, ruff, mypy) are not shipped.
