"""Random-access partial extractors (SSD -> RAM -> RW-VRAM, never a full load).

``gguf_slice``   : GGUF index + ``(layer, expert_id)`` pread for MoE guests.
``safetensors_slice``: HF index + Dense FFN / per-expert / packed-expert pread.
``sdxl_core``    : SDXL index with CLIP-L / OpenCLIP-bigG excluded 100 %.
"""

from __future__ import annotations

from . import gguf_slice, safetensors_slice, sdxl_core

__all__ = ["gguf_slice", "safetensors_slice", "sdxl_core"]
