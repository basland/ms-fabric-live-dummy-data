"""Repository hygiene: tracked text, paths and generated artefacts contain no blocked tokens."""

from __future__ import annotations

import importlib
import subprocess
from pathlib import Path

import pytest

from tests._digest import digest, hits, load_digests

ROOT = Path(__file__).resolve().parents[1]
DIGESTS = load_digests("token_digests.txt")


def _repo_files() -> list[Path]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT,
            capture_output=True,
            check=True,
        ).stdout.decode("utf-8")
        tracked = set(
            subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True)
            .stdout.decode("utf-8")
            .split("\0")
        )
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    files = []
    for rel in filter(None, out.split("\0")):
        first = rel.split("/", 1)[0]
        if rel not in tracked and "/" in rel and first.startswith(".") and first != ".github":
            continue  # untracked local tool folders are never committed
        if (ROOT / rel).is_file():
            files.append(Path(rel))
    return files


def _read_text(path: Path) -> str | None:
    data = (ROOT / path).read_bytes()
    if b"\0" in data[:4096]:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def test_digest_list_present():
    assert DIGESTS, "digest list is empty"


def test_paths_are_clean():
    bad = sorted({str(p) for p in _repo_files() if hits(p.parts, DIGESTS)})
    assert not bad, f"blocked token in path: {bad}"


def test_file_contents_are_clean():
    bad = []
    for path in _repo_files():
        text = _read_text(path)
        if text is not None and hits([text], DIGESTS):
            bad.append(str(path))
    assert not bad, f"blocked token in file contents: {bad}"


def test_package_metadata_is_clean():
    from importlib.metadata import metadata

    meta = metadata("brick-and-batch")
    text = "\n".join(f"{k}: {v}" for k, v in meta.items())
    assert not hits([text], DIGESTS), "blocked token in installed package metadata"


def test_runtime_strings_are_clean():
    texts = []
    for module, attr in [("brick_and_batch.fabric.rest", "USER_AGENT")]:
        try:
            texts.append(str(getattr(importlib.import_module(module), attr)))
        except (ImportError, AttributeError):
            continue
    try:
        from brick_and_batch.fabric.notebook_template import render_notebook

        texts.append(render_notebook(scale_factor=100))
    except ImportError:
        pass
    assert not hits(texts, DIGESTS), "blocked token in user agent or generated notebook"


def test_checker_catches_a_planted_token(tmp_path):
    # Self-test of the matching machinery with a neutral word.
    neutral = frozenset({digest("zebra")})
    planted = tmp_path / "planted.txt"
    planted.write_text("A ZebraCrossing, nothing else.", encoding="utf-8")
    assert hits([planted.read_text(encoding="utf-8")], neutral)
    assert hits(["some/zebra_dir/file.py"], neutral)
    assert not hits(["zebras are not zebra-like"[:6]], neutral)
