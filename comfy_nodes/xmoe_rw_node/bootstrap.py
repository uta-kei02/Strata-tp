"""Locate the ``xmoe_rw`` package from inside a ComfyUI install.

ComfyUI loads a node pack from wherever the user dropped or symlinked it, so the
package must never bake in an absolute install path.  Resolution order:

1. an already importable ``xmoe_rw`` (``pip install -e`` / ``PYTHONPATH``),
2. ``XMOE_RW_SRC`` environment variable,
3. the repository layout next to this package (``<repo>/src``),
4. one directory up, to survive ``custom_nodes/xmoe_rw -> .../comfy_nodes/xmoe_rw_node``.

The experiment helpers (teacher space, firing-key stand-in) live in
``<repo>/experiments/comfy_bridge`` and are exposed on ``sys.path`` the same way.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_SRC_ENV = "XMOE_RW_SRC"
_EXPERIMENT_DIRNAME = Path("experiments") / "comfy_bridge"


def _candidate_roots() -> list[Path]:
    roots: list[Path] = [Path(_HERE)]
    env = os.environ.get(_SRC_ENV)
    if env:
        roots.append(Path(env))
    for up in range(1, 4):
        if len(_HERE.parents) >= up:
            roots.append(_HERE.parents[up])
    return roots


def _insert(path: Path) -> None:
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)


def ensure_paths() -> dict[str, Any]:
    """Make ``xmoe_rw`` plus the experiment helpers importable.

    Returns a small audit row: which route resolved and which directories were
    added to ``sys.path``.
    """
    before = list(sys.path)
    try:
        import xmoe_rw  # noqa: F401

        src_mode = "installed"
    except ImportError:
        src_mode = _resolve_src()
        import xmoe_rw  # noqa: F401
    experiment_dir: Path | None = None
    for root in _candidate_roots():
        candidate = root / _EXPERIMENT_DIRNAME
        if (candidate / "extract_teacher.py").is_file():
            experiment_dir = candidate
            break
    if experiment_dir is not None:
        _insert(experiment_dir)
    added = [entry for entry in sys.path if entry not in before]
    return {
        "src_mode": src_mode,
        "experiment_dir": str(experiment_dir) if experiment_dir else None,
        "added": added,
    }


def _resolve_src() -> str:
    """Insert the first ``src`` directory that actually holds ``xmoe_rw``."""
    env = os.environ.get(_SRC_ENV)
    if env and (Path(env) / "xmoe_rw").is_dir():
        _insert(Path(env))
        return _SRC_ENV
    for root in _candidate_roots():
        candidate = root if root.name == "src" else root / "src"
        if (candidate / "xmoe_rw").is_dir():
            _insert(candidate)
            return "repo-relative"
    raise ImportError("xmoe_rw is not importable; set XMOE_RW_SRC or pip install the project")


__all__ = ["ensure_paths"]
