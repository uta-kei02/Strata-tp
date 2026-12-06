"""Random-access partial extractors (SSD -> RAM -> RW-VRAM, never a full load).

``gguf_slice``   : GGUF index + ``(layer, expert_id)`` pread for MoE guests.
``safetensors_slice``: HF index + Dense FFN / per-expert / packed-expert pread.
``sdxl_core``    : SDXL index with CLIP-L / OpenCLIP-bigG excluded 100 %.
``sdxl_runtime`` : tensor plane -- header-driven rebuild / ``attn2`` subset / VAE
                   mapping / mmap stream verify (needs torch, resolved lazily).
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from . import gguf_slice, safetensors_slice, sdxl_core

#: torch-backed submodules are resolved on first access, so ``import
#: xmoe_rw.loaders`` stays usable on a machine with no torch installed.
_LAZY = {"sdxl_runtime": "sdxl_runtime"}

__all__ = ["gguf_slice", "safetensors_slice", "sdxl_core", "sdxl_runtime"]


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f".{target}", __name__)
    globals()[name] = module
    return module
