# Contributing

## Development setup

The local environment mirrors **Microsoft Fabric Runtime 2.0**: Python 3.13, Apache Spark 4.1.1,
Delta Lake 4.2 and Java 21. The generator itself only needs numpy, pyarrow and deltalake (it runs
in pure-Python Fabric notebooks); Spark is used locally to check that the generated tables read
back correctly the way Fabric Spark would read them.

Prerequisites: Python 3.13 and a JDK 21 (for example Temurin 21).

```bash
scripts/setup-local-env.sh        # creates .venv/ in the repository root
source .venv/bin/activate
```

The script pins Spark-side versions from `ci/fabric-runtime-2.0-constraints.txt`. When Fabric moves
the runtime forward, update that file only. `ci/fabric-runtime-constraints.txt` tracks the Fabric
Python notebook kernel and is used by the pinned CI job.

Without Spark (faster, enough for most work):

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

## Tests

```bash
pytest                 # fast suite (default)
pytest -m slow         # long-running tests (nightly in CI)
pytest -m spark        # Spark + Delta read-back checks (local Runtime 2.0 environment)
pytest -m fabric       # needs a Fabric workspace
ruff check . && ruff format --check .
mypy
```

## Building the wheel

```bash
python -m build        # dist/brick_and_batch-<version>-py3-none-any.whl and the sdist
twine check dist/*
```

The wheel is the published format: it is self-contained (package data is loaded with
`importlib.resources`, never from the source tree) and is attached to every GitHub Release.

## Commit conventions

- Small commits with an imperative subject line (`Add posting engine`, `Fix DST shift`).
- Reference the backlog item in the body (`AB#1234`).
- Keep generated docs in sync (`brick-and-batch docs`); CI fails on drift.

## `WORLD_VERSION` rules

`WORLD_VERSION` (in `src/brick_and_batch/_version.py`) is part of every random stream key.

- Any change that alters generated data for the same seed and parameters — new columns with
  values, changed distributions, new processes that consume random numbers from existing streams,
  bug fixes in generation — **must** bump `WORLD_VERSION`.
- A change of the golden fingerprints in the test suite without a `WORLD_VERSION` bump is a bug.
- New processes should use their own named random streams so that adding them does not shift
  existing streams.
- Pure refactors, performance work and documentation keep `WORLD_VERSION` unchanged; the golden
  fingerprints prove it.

Existing installations refuse to upgrade across a `WORLD_VERSION` change unless the user resets
(`upgrade(reset=True)`).

## Releasing

1. Set `__version__` in `src/brick_and_batch/_version.py` (for example `0.1.0`) and rename the
   `[Unreleased]` section of `CHANGELOG.md` to `[0.1.0] - <date>`.
2. If generated data changed since the last release, `WORLD_VERSION` must have been bumped; the
   golden-fingerprint test (`tests/integration/test_golden.py`) fails otherwise. Regenerate the
   fingerprints after an intended change with `UPDATE_GOLDEN=1 pytest tests/integration/test_golden.py`.
3. Check that `tests/data/golden_fingerprints.json` has fingerprints for `linux-x86_64`; the release
   workflow fails without them. They can only be recorded on Linux: copy them from the
   `fingerprints-ubuntu-latest` artifact of the CI job `determinism`.
4. Update the wheel links in the README, `docs/getting-started.md` and the quickstart notebook to the
   new version (tested).
5. Commit, tag `v0.1.0` and push the tag. The release workflow builds and tests the wheel and the
   sdist and publishes a GitHub Release with the wheel, the sdist, the quickstart notebook and the
   changelog excerpt.
6. PyPI publishing will follow later via trusted publishing.
