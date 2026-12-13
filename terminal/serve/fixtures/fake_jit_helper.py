"""The shared half of the synthesis stand-in (serve/fixtures/fake_jit_worker.py).

It exists so the stand-in has a sibling to reach by relative import, exactly like the real worker
(xmoe_rw/src/xmoe_rw/workers/jit_image_worker.py, which does `from ..jit_synthesis import ...`).  A file started by
path cannot answer that import at all - python stops it with "attempted relative import with no known parent
package" - so a checkout built from these two files only starts the way xmoe_rw's really starts: as a module, with
<checkout>/src on PYTHONPATH.

serve reads nothing here; the worker reads it from inside its own package.
"""
import hashlib
import struct
import zlib

# the figures a grown turn reports.  serve reads them off the "done" row and shows them beside the picture
FIGURES = {"mode": "evolve", "clip_skipped": False, "teacher_blend": 0.35, "eval_cos": 0.9123, "rw_version": 3,
           "cold_slots_used": 4, "stage_a1_sec": 1.23456, "stage_a2_sec": 0.54321, "stage_b_sec": 2.5,
           "overlapped_with_think": True, "encoder_skipped": False, "graduation_mode": "threshold",
           "applied_from_first": False, "cutoff_reason": "gated", "best_cos_at_cutoff": 0.91234,
           "best_pooled_at_cutoff": 0.88765, "train_elapsed_s": 12.341}


def png(w: int, h: int, seed: int, text: str) -> bytes:
    """The same 4x4 seed-coded picture the other drawing stand-ins write."""
    digest = hashlib.sha256(f"{seed}|{w}x{h}|{text}".encode()).digest()
    row = b"\x00" + digest[:3] * 4
    raw = row * 4

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0))
            + chunk(b"tEXt", f"parameters\x00{text}, Seed: {seed}, Size: {w}x{h}".encode("latin-1", "replace"))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
