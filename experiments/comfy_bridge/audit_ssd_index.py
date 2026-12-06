#!/usr/bin/env python3
"""Read-only SSD model warehouse audit: header/index forensics, never a load.

One command sweeps every JFL candidate on the attached drives and answers, for
each container, the questions the RW engine needs before it promotes a slot:

``.safetensors``
    header JSON parses, tensor offsets are sorted / non-overlapping / inside the
    data region, the data region size matches the payload, the dtype histogram
    and per-component byte totals (UNet / VAE / CLIP-L / OpenCLIP / other) line
    up, and CLIP really is excluded from the core.  ``--stream-finite``
    optionally walks the tensor stream and proves the NaN/Inf count is zero.

``.gguf``
    magic, version, metadata KV table and tensor offset table are read and
    checked for overlap / alignment / out-of-range damage, and the architecture
    facts (``embedding_length``, ``block_count``, expert axis) a ``gpt-oss`` or
    ``Qwen`` cross-model slot needs are reported.

No weight tensor is materialised and no CUDA context is created, so this runs
next to a live production service.  Paths arrive only through CLI flags or the
checkpoint environment variable and the report stores basenames, so a host
absolute path can never leak into a committed artifact.

Exit codes: ``0`` clean, ``2`` bad arguments / no targets, ``5`` audit findings.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from xmoe_rw.audit import REFERENCE_SDXL_CORE, audit_many  # noqa: E402

TOOL = "audit_ssd_index"
CHECKPOINT_ENV = "JFL_SUBMODEL_PATH"
EXIT_OK = 0
EXIT_ARGS = 2
EXIT_FINDINGS = 5

_SUMMARY_KEYS = (
    "format",
    "path",
    "ok",
    "problems",
    "file_size_bytes",
    "file_size_gib",
    "n_tensors",
    "dtypes",
    "components",
    "core",
    "architecture",
    "key_dims",
    "moe_shape",
    "quant_types",
    "stream_finite",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL,
        description="Read-only header/index audit of SSD model assets.",
    )
    parser.add_argument(
        "--checkpoint",
        default="",
        help=(
            "primary SDXL .safetensors to audit; falls back to the "
            f"{CHECKPOINT_ENV} environment variable"
        ),
    )
    parser.add_argument(
        "--extra-models",
        action="append",
        default=[],
        metavar="PATH",
        help="additional .safetensors / .gguf asset (repeatable)",
    )
    parser.add_argument(
        "--no-expect-sdxl",
        action="store_true",
        help="do not compare UNet/VAE tensor counts against the Experiment #1 layout",
    )
    parser.add_argument(
        "--expect-unet",
        type=int,
        default=REFERENCE_SDXL_CORE["unet"],
        help=f"expected UNet tensor count (default {REFERENCE_SDXL_CORE['unet']})",
    )
    parser.add_argument(
        "--expect-vae",
        type=int,
        default=REFERENCE_SDXL_CORE["vae"],
        help=f"expected VAE tensor count (default {REFERENCE_SDXL_CORE['vae']})",
    )
    parser.add_argument(
        "--stream-finite",
        action="store_true",
        help="also stream tensor bytes and prove there is no NaN/Inf",
    )
    parser.add_argument(
        "--stream-finite-limit-gib",
        type=float,
        default=None,
        help="cap how many GiB the finite scan may read per file",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="audit synthetic fixtures instead of real files (no local path needed)",
    )
    parser.add_argument("--json-out", default="", help="also write the JSON report here")
    return parser


def _slim(entry: Dict[str, Any]) -> Dict[str, Any]:
    row: Dict[str, Any] = {}
    for key in _SUMMARY_KEYS:
        if key in entry:
            row[key] = entry[key]
    return row


def _totals(entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    safetensors = [e for e in entries if e.get("format") == "safetensors"]
    gguf = [e for e in entries if e.get("format") == "gguf"]
    core_bytes = sum(int((e.get("core") or {}).get("core_bytes") or 0) for e in safetensors)
    clip_bytes = 0
    for entry in safetensors:
        comps = entry.get("components") or {}
        for label in ("clip_l", "clip_open_clip"):
            clip_bytes += int((comps.get(label) or {}).get("bytes") or 0)
    return {
        "n_targets": len(entries),
        "n_ok": sum(1 for e in entries if e.get("ok")),
        "n_failed": sum(1 for e in entries if not e.get("ok")),
        "n_safetensors": len(safetensors),
        "n_gguf": len(gguf),
        "total_gib": round(
            sum(int(e.get("file_size_bytes") or 0) for e in entries) / 1024**3, 4
        ),
        "core_gib": round(core_bytes / 1024**3, 4),
        "clip_gib_excluded": round(clip_bytes / 1024**3, 4),
    }


def _synthetic_gguf(path: Path) -> None:
    """A tiny MoE GGUF carrying both MoE name families the engine maps.

    Layer 0 uses the Qwen packed layout (``blk.0.ffn_{gate,up,down}_exps``) and
    layer 1 the gpt-oss layout (``model.layers.1.mlp.experts.*``), so the audit
    proves the expert axis resolves for either guest family.
    """
    from xmoe_rw.loaders.gguf_slice import GGML_TYPES, write_gguf

    type_ids = {name: gid for gid, (name, _, _) in GGML_TYPES.items()}
    f32 = type_ids["F32"]
    embedding, vocab, n_expert, inner = 64, 96, 4, 32
    ones = lambda count: b"\x3f\x80\x00\x00" * int(count)  # noqa: E731 - 1.0f
    meta: Dict[str, Any] = {
        "general.architecture": "qwen2moe",
        "general.name": "xmoe synthetic moe",
        "general.quantization_version": 1,
        "qwen2moe.embedding_length": embedding,
        "qwen2moe.block_count": 2,
        "qwen2moe.expert_count": n_expert,
        "qwen2moe.expert_feed_length": inner,
        "tokenizer.ggml.tokens": ["a", "b", "c"],
    }
    rows: List[tuple[str, tuple[int, ...], int, bytes]] = [
        ("token_embd.weight", (vocab, embedding), f32, ones(vocab * embedding))
    ]
    for proj in ("gate", "up", "down"):
        shape = (n_expert, inner, embedding) if proj != "down" else (n_expert, embedding, inner)
        rows.append((f"blk.0.ffn_{proj}_exps.weight", shape, f32, ones(n_expert * inner * embedding)))
    rows.append(
        (
            "model.layers.1.mlp.experts.gate_up_proj.weight",
            (n_expert, 2 * inner, embedding),
            f32,
            ones(n_expert * 2 * inner * embedding),
        )
    )
    rows.append(
        (
            "model.layers.1.mlp.experts.down_proj.weight",
            (n_expert, embedding, inner),
            f32,
            ones(n_expert * embedding * inner),
        )
    )
    write_gguf(path, meta, rows)


def _fixtures(tmp: Path) -> List[Path]:
    targets: List[Path] = []
    try:
        from xmoe_rw.loaders.sdxl_runtime import write_synthetic_sdxl

        sdxl = tmp / "synthetic_sdxl.safetensors"
        write_synthetic_sdxl(sdxl)
        targets.append(sdxl)
    except Exception as exc:  # pragma: no cover - only without diffusers
        print(f"[{TOOL}] synthetic SDXL fixture skipped: {exc}", file=sys.stderr)
    try:
        gguf = tmp / "synthetic_moe.gguf"
        _synthetic_gguf(gguf)
        targets.append(gguf)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[{TOOL}] synthetic GGUF fixture skipped: {exc}", file=sys.stderr)
    return targets


def _requested_paths(args: argparse.Namespace) -> List[Path]:
    raw: List[str] = []
    primary = args.checkpoint or os.environ.get(CHECKPOINT_ENV, "")
    if primary.strip():
        raw.append(primary.strip())
    for extra in args.extra_models:
        if extra.strip():
            raw.append(extra.strip())
    seen: List[str] = []
    unique: List[Path] = []
    for item in raw:
        if item in seen:
            continue
        seen.append(item)
        unique.append(Path(item))
    return unique


def run(args: argparse.Namespace) -> Dict[str, Any]:
    mode = "dry-run" if args.dry_run else "live"
    report: Dict[str, Any] = {
        "tool": TOOL,
        "mode": mode,
        "targets": [],
        "totals": _totals([]),
        "ok": False,
        "problems": [],
        "gpu_touched": False,
    }
    temp_root: Optional[tempfile.TemporaryDirectory] = None
    try:
        if args.dry_run:
            temp_root = tempfile.TemporaryDirectory(prefix="xmoe_audit_")
            targets = _fixtures(Path(temp_root.name))
        else:
            targets = _requested_paths(args)
        if not targets:
            report["problems"].append(
                "no target given: pass --checkpoint (or set the checkpoint "
                "environment variable) and/or --extra-models, or use --dry-run"
            )
            report["exit_code"] = EXIT_ARGS
            return report

        result = audit_many(
            targets,
            expect_sdxl_core=not args.no_expect_sdxl,
            expect_unet=int(args.expect_unet),
            expect_vae=int(args.expect_vae),
            stream_finite=bool(args.stream_finite),
            stream_finite_limit_gib=args.stream_finite_limit_gib,
        )
        entries = [_slim(row) for row in result["entries"]]
        problems: List[str] = []
        for entry in entries:
            if not entry.get("ok"):
                for problem in entry.get("problems") or ["failed"]:
                    problems.append(f"{entry['path']}: {problem}")
        totals = _totals(entries)
        totals["n_unique"] = len(targets)
        report["targets"] = entries
        report["totals"] = totals
        report["problems"] = problems
        report["ok"] = bool(result["ok"])
        report["exit_code"] = EXIT_OK if report["ok"] else EXIT_FINDINGS
        return report
    finally:
        if temp_root is not None:
            temp_root.cleanup()
            shutil.rmtree(temp_root.name, ignore_errors=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    report = run(args)
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    return int(report.get("exit_code", EXIT_OK))


if __name__ == "__main__":
    raise SystemExit(main())
