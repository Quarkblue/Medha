"""Cross-language source file discovery.

Combines a small hard-coded baseline of obviously-junk directories with the
repo's own `.gitignore` chain. The same function works for any language —
callers pass in the file extensions they want.
"""
from __future__ import annotations

import os
from pathlib import Path

import pathspec

# VCS metadata — always skipped, never indexable.
_VCS_DIRS: frozenset[str] = frozenset({".git", ".hg", ".svn"})

# Cross-language "obviously junk" — package installs, build artifacts, caches.
# Applied as the safety net even when no .gitignore exists. Intentionally
# small; the .gitignore is the real source of truth.
_BASELINE_SKIP_DIRS: frozenset[str] = frozenset({
    # python
    "__pycache__", ".venv", "venv", "env", ".env",
    ".tox", ".nox", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    "site-packages",
    # node / js / ts
    "node_modules", ".next", ".nuxt", ".turbo",
    # rust
    "target",
    # go / php / ruby
    "vendor",
    # jvm
    ".gradle", ".idea",
    # .net
    "bin", "obj",
    # ios / swift
    "Pods", "DerivedData", ".build",
    # general
    "build", "dist", "out", ".cache",
})

_ALWAYS_SKIP: frozenset[str] = _VCS_DIRS | _BASELINE_SKIP_DIRS


def _load_gitignore(root: Path) -> pathspec.PathSpec | None:
    """Load the root `.gitignore` if present. Returns None otherwise.

    Nested .gitignores aren't merged in this pass — most repos express their
    intent at the root, and adding nested-spec resolution is straightforward
    later if a real case demands it.
    """
    gitignore = root / ".gitignore"
    if not gitignore.exists():
        return None
    try:
        lines = gitignore.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    return pathspec.PathSpec.from_lines("gitwildmatch", lines)


def _build_exclude_spec(exclude_globs: list[str]) -> pathspec.PathSpec | None:
    if not exclude_globs:
        return None
    return pathspec.PathSpec.from_lines("gitwildmatch", exclude_globs)


def discover_source_files(
    root: Path,
    target: Path,
    extensions: list[str],
    exclude_globs: list[str] | None = None,
    respect_gitignore: bool = True,
) -> list[Path]:
    """Yield source files under `target`, filtered by repo conventions.

    Args:
        root: Repository root — used as the anchor for .gitignore matching.
        target: Where to start walking. Must be inside (or equal to) `root`.
        extensions: File extensions to keep, e.g. [".py"], [".ts", ".tsx"].
        exclude_globs: Extra gitignore-style patterns to apply on top.
        respect_gitignore: If True and `<root>/.gitignore` exists, honor it.
    """
    root = root.resolve()
    target = target.resolve()
    ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}

    if target.is_file():
        # Single-file targets bypass directory filtering entirely.
        return [target] if target.suffix.lower() in ext_set else []

    gitignore_spec = _load_gitignore(root) if respect_gitignore else None
    extra_spec = _build_exclude_spec(exclude_globs or [])

    def _is_excluded(path: Path, is_dir: bool) -> bool:
        try:
            rel = path.relative_to(root).as_posix()
        except ValueError:
            return False
        if is_dir:
            rel = rel + "/"
        if gitignore_spec is not None and gitignore_spec.match_file(rel):
            return True
        if extra_spec is not None and extra_spec.match_file(rel):
            return True
        return False

    matches: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(target):
        current = Path(dirpath)

        # Prune directories in place — os.walk respects mutations to dirnames.
        kept: list[str] = []
        for d in dirnames:
            if d in _ALWAYS_SKIP:
                continue
            if _is_excluded(current / d, is_dir=True):
                continue
            kept.append(d)
        dirnames[:] = kept

        for fname in filenames:
            fpath = current / fname
            if fpath.suffix.lower() not in ext_set:
                continue
            if _is_excluded(fpath, is_dir=False):
                continue
            matches.append(fpath)

    return matches
