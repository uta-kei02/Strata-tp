"""Command line entry point: header-only inspection, never a model load.

Every checkpoint path arrives as an argument or through an environment variable
(``JFL_SUBMODEL_PATH`` for the SDXL core, ``JFL_ANCHOR_GGUF`` for the anchor GGUF,
``JFL_GUEST_SAFETENSORS`` for a Dense / MoE safetensors guest, ``JFL_IF_LORA`` for
an interface file) so no local path is ever baked into the repository.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .loaders.sdxl_core import inspect_sdxl_checkpoint
from .loaders.gguf_slice import GgufError, GgufSlicer, read_header
from .loaders.safetensors_slice import SafetensorsError, SafetensorsSlicer

GIB = 1024**3


def _resolve(explicit: str | None, env: str, what: str) -> Path:
    raw = explicit or os.environ.get(env, "")
    if not raw:
        raise SystemExit(
            f"{what}: pass --checkpoint or set {env} (paths stay outside the repo on purpose)"
        )
    path = Path(raw)
    if not path.is_file():
        raise SystemExit(f"{what}: no such file: {path.name}")
    return path


def _emit(row: dict[str, Any], as_json: bool) -> int:
    if as_json:
        print(json.dumps(row, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    for key, value in row.items():
        _print_block(key, value)
    return 0


def _print_block(key: str, value: Any, indent: int = 0) -> None:
    pad = "  " * indent
    if isinstance(value, dict):
        if len(key) > 0:
            print(f"{pad}{key}:")
            for sub, sub_value in value.items():
                _print_block(str(sub), sub_value, indent + 1)
        else:
            for sub, sub_value in value.items():
                _print_block(str(sub), sub_value, indent)
        return
    if isinstance(value, list):
        print(f"{pad}{key}: [{len(value)}]")
        if indent < 2:
            for item in value[:12]:
                if isinstance(item, (dict, list)):
                    _print_block("-", item, indent + 1)
                else:
                    print(f"{pad}  - {item}")
        return
    print(f"{pad}{key}: {value}")


# --------------------------------------------------------------------------- #
# subcommands
# --------------------------------------------------------------------------- #
def cmd_inspect_sdxl(args: argparse.Namespace) -> int:
    path = _resolve(args.checkpoint, "JFL_SUBMODEL_PATH", "inspect-sdxl")
    row = inspect_sdxl_checkpoint(
        path,
        budget_gib=args.budget_gib,
        pixels=args.pixels * args.pixels,
        with_index=args.with_index,
    )
    return _emit(row, args.json)


def cmd_inspect_gguf(args: argparse.Namespace) -> int:
    path = _resolve(args.checkpoint, "JFL_ANCHOR_GGUF", "inspect-gguf")
    try:
        slicer = GgufSlicer(path)
    except GgufError as exc:
        raise SystemExit(f"inspect-gguf: {exc}") from None
    row = slicer.stats()
    if args.layer is not None:
        row["expert_plan"] = slicer.expert_plan(args.layer, args.expert or 0)
        if args.read:
            payload = slicer.read_expert(args.layer, args.expert or 0)
            row["expert_read"] = {
                "keys": sorted(payload),
                "bytes": sum(len(value) for value in payload.values()),
            }
    slicer.close()
    return _emit(row, args.json)


def cmd_inspect_safetensors(args: argparse.Namespace) -> int:
    path = _resolve(args.checkpoint, "JFL_GUEST_SAFETENSORS", "inspect-safetensors")
    try:
        slicer = SafetensorsSlicer(path)
    except SafetensorsError as exc:
        raise SystemExit(f"inspect-safetensors: {exc}") from None
    row = slicer.stats()
    if args.layer is not None:
        row["ffn_plan"] = slicer.ffn_plan(args.layer, args.expert or 0)
    slicer.close()
    return _emit(row, args.json)


def cmd_inspect_iflora(args: argparse.Namespace) -> int:
    path = _resolve(args.checkpoint, "JFL_IF_LORA", "inspect-iflora")
    from .interface_lora import BidirectionalInterfaceLoRA

    try:
        row = BidirectionalInterfaceLoRA.inspect(path)
    except Exception as exc:  # IncompatibleInterfaceError and friends
        raise SystemExit(f"inspect-iflora: {exc}") from None
    return _emit(row, args.json)


def cmd_doctor(args: argparse.Namespace) -> int:
    """Report the control-plane / tensor-plane split without touching a GPU."""
    row: dict[str, Any] = {"version": __version__, "python": sys.version.split()[0]}
    for name in ("torch", "safetensors", "numpy"):
        try:
            module = __import__(name)
            row[name] = getattr(module, "__version__", "unknown")
        except Exception:
            row[name] = "absent"
    row["control_plane_imports"] = "ok"
    return _emit(row, args.json)


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xmoe-rw",
        description=(
            "Cross-model self-evolving MoE engine: header-only inspection of "
            "anchor / guest checkpoints and interface-LoRA files."
        ),
    )
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    sub = parser.add_subparsers(dest="command", required=True)

    sdxl = sub.add_parser("inspect-sdxl", help="SDXL core index with CLIP excluded")
    sdxl.add_argument("--checkpoint", help="checkpoint path (or $JFL_SUBMODEL_PATH)")
    sdxl.add_argument("--budget-gib", type=float, default=9.0, help="usable free VRAM")
    sdxl.add_argument("--pixels", type=int, default=1024, help="square side, px")
    sdxl.add_argument("--with-index", action="store_true", help="include tensor names")
    sdxl.set_defaults(func=cmd_inspect_sdxl)

    gguf = sub.add_parser("inspect-gguf", help="GGUF index + expert byte ranges")
    gguf.add_argument("--checkpoint", help="GGUF path (or $JFL_ANCHOR_GGUF)")
    gguf.add_argument("--layer", type=int, help="report this layer's expert plan")
    gguf.add_argument("--expert", type=int, default=0, help="expert id (default 0)")
    gguf.add_argument("--read", action="store_true", help="pread the expert bytes")
    gguf.set_defaults(func=cmd_inspect_gguf)

    st = sub.add_parser("inspect-safetensors", help="HF index + FFN byte ranges")
    st.add_argument("--checkpoint", help="safetensors path (or $JFL_GUEST_SAFETENSORS)")
    st.add_argument("--layer", type=int, help="report this layer's FFN plan")
    st.add_argument("--expert", type=int, default=0, help="expert id (default 0)")
    st.set_defaults(func=cmd_inspect_safetensors)

    ifl = sub.add_parser("inspect-iflora", help="bidirectional interface-LoRA header")
    ifl.add_argument("--checkpoint", help="interface file (or $JFL_IF_LORA)")
    ifl.set_defaults(func=cmd_inspect_iflora)

    doctor = sub.add_parser("doctor", help="show control-plane / tensor-plane availability")
    doctor.set_defaults(func=cmd_doctor)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
