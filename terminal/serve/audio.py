"""serve/audio.py - Opt-in: an audio turn walks the tier two banks at a time, as an AUDIO_CORE_RO tenant
(FNX_AUDIO_WINDOW=1).

An audio model is a picture turn in another shape.  An encoder's blocks and a decoder's blocks are tens of GiB of
weights that a single utterance reads straight through, once, and that are worth nothing on the card afterwards -
the same profile a CLIP teacher pass has, and the same profile a 2.8 GiB synthesis phase has when it asks the tier
for 22.4 banks at once (xmoe_rw/src/xmoe_rw/jit_synthesis.py:128, and docs/step1_unified_128m_bank_design.md 1.8).
An audio turn that asks for its own model whole takes the arena the same way and costs the LLM the hit rate C33's
window exists to protect.

So an audio turn borrows the window: FNX_AUDIO_WINDOW_BANKS banks (2 by default, ceiling FNX_IMG_WINDOW_MAX, 4),
one block slice at a time, and hands those banks back before the next block asks.  It borrows under its own name,
`audio_core`, whose payload class is AUDIO_CORE_RO - the tier's dictionary at
engine/src/split/src/l2_bank_class.hpp:45, its name at :96, the ledger that carries the name
(same header :245-258) and the pick that orders banks by the class (:52-63).  The bytes come from a 128 MiB asset:
the split tool cuts an audio model with payload_class AUDIO_CORE_RO and format_tag AUDIO_FRAME
(engine/src/split/src/bank_split.hpp:371, :1142-1149), which is the same contract the trunk's GGUF rows travel on.

Nothing speaks yet.  serve has no TTS/ASR worker of its own today (no audio route, no audio worker: a search of
terminal/serve for a speech path answers with vendor javascript only), so this module is the tenant's half of the
contract - the knobs, the block plan, the walk, the room arithmetic, the name - and the worker that reads an
utterance through it is the next thing to stand on it.  Off, which is how every box starts, no ask goes out.

    python -m unittest serve.test_audio_window -v
"""
from __future__ import annotations

import os

from serve import l2_window

MIB = 1024 * 1024

DEFAULT_AUDIO_WINDOW_BANKS = 2       # banks held while one block slice computes (FNX_AUDIO_WINDOW_BANKS)
AUDIO_TENANT = l2_window.AUDIO_TENANT
# the class the tenant name claims.  Read from the table rather than typed twice, so a worker's name and its
# payload class cannot drift apart inside this file; "" would mean the engine has no such class.
AUDIO_CLASS = l2_window.klass_of(AUDIO_TENANT)


def enabled(env=None) -> bool:
    """FNX_AUDIO_WINDOW: off until somebody says 1, exactly like the picture window (serve/l2_window.py:39)."""
    env = os.environ if env is None else env
    return str(env.get("FNX_AUDIO_WINDOW", "") or "").strip().lower() in ("1", "true", "yes", "on")


def window_banks(env=None) -> int:
    """Banks one block slice may hold.  FNX_AUDIO_WINDOW_BANKS, 1..the window's ceiling, default 2.

    The ceiling stays the tier's one ceiling (FNX_IMG_WINDOW_MAX, 4 by default): a second ceiling would be a second
    opinion about how much of the arena one lease may take, and the tenant's whole promise is that it does not."""
    env = os.environ if env is None else env
    ceiling = l2_window.max_banks(env)
    # the default goes through the ceiling too: `count` hands back an unset knob unclamped, and a walk wider than
    # the tier's one ceiling would be this file's bug rather than the operator's
    return l2_window.count(env, "FNX_AUDIO_WINDOW_BANKS", min(DEFAULT_AUDIO_WINDOW_BANKS, ceiling), 1, ceiling)


def normalize_blocks(blocks) -> list[tuple[str, int]]:
    """Blocks as `(name, bytes)`, whether the caller named them or not.

    A caller may hand sizes alone - a block table read off a checkpoint is often just the sizes - and gets names
    `block0`, `block1`, ... in the order it handed them.  A negative size is a refusal rather than an empty block:
    the sizes here become byte offsets in the walk, and a negative one would put a slice before the asset."""
    out: list[tuple[str, int]] = []
    for k, item in enumerate(blocks or ()):
        if isinstance(item, (tuple, list)):
            if len(item) != 2:
                raise ValueError(f"block {k} is not a (name, bytes) pair: {item!r}")
            name, size = item
        else:
            name, size = f"block{k}", item
        size = int(size)
        if size < 0:
            raise ValueError(f"block {name} is {size} bytes")
        out.append((str(name), size))
    return out


def plan_blocks(blocks, banks=None, bank_mib=None) -> list[tuple[int, str, int, int]]:
    """The asset cut into window-sized pieces, one block at a time: `(index, name, offset, size)`.

    Every block is cut by the window's own arithmetic (serve/l2_window.py:73 plan_slices) and every byte of every
    block appears in exactly one slice.  Block boundaries are never merged: a slice that ran from the end of one
    encoder block into the start of the next would be two weights in one lease, and the lease that hands back hands
    back the wrong thing half way through.  An empty block streams nothing."""
    want = int(banks) if banks else window_banks()
    mib = int(bank_mib) if bank_mib else l2_window.BANK_MIB
    out: list[tuple[int, str, int, int]] = []
    for index, (name, size) in enumerate(normalize_blocks(blocks)):
        for off, piece in l2_window.plan_slices(size, want, mib):
            out.append((index, name, off, piece))
    return out


class AudioWalk:
    """One audio turn's sliding window: the picture window under the name audio_core.

    `door` says how much room the card has and moves it (serve/l2_window.py:214 WindowDoor, or a desk's fake).  The
    window is reused for every block of the turn, so the peak it reports is the turn's peak and not one block's, and
    every way out of a slice - a return, a throw, a walk that runs out of room - hands the banks home before the
    next slice knocks (l2_window.py:161 walk).
    """

    def __init__(self, door, banks=None, ceiling=None, bank_mib=None, say=None, tenant=None):
        self.win = l2_window.Window(door, tenant or AUDIO_TENANT,
                                    banks=int(banks) if banks else window_banks(),
                                    ceiling=int(ceiling) if ceiling else l2_window.max_banks(),
                                    bank_mib=bank_mib, say=say)
        self.blocks_run = 0
        self.slices_run = 0
        self.bytes_run = 0

    @property
    def tenant(self) -> str:
        return self.win.tenant

    @property
    def peak_banks(self) -> int:
        return self.win.peak

    @property
    def holding(self) -> int:
        """Banks this turn is standing in right now.  Anything but 0 between blocks is a lease that somebody
        forgot to hand back."""
        return self.win.down

    def close(self) -> int:
        return self.win.hand_back()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.win.hand_back()
        return False

    def run(self, blocks, on_block) -> dict:
        """Walk the turn's blocks through the window; `on_block(index, name, offset, size, banks)` runs one slice.

        The report is the walk's own tally: blocks and slices that ran, bytes that ran, the peak the tier saw, and
        `short` plus `why` when it ran out of room part way - the same shape serve/l2_window.py:161 answers with, so
        a worker that already reads a picture walk's report reads this one."""
        report = {"tenant": self.win.tenant, "class": l2_window.klass_of(self.win.tenant),
                  "banks": self.win.banks, "ceiling": self.win.ceiling, "bank_mib": self.win.bank_mib,
                  "blocks": 0, "slices": 0, "bytes": 0, "peak_banks": 0, "peak_mib": 0,
                  "short": False, "why": ""}
        for index, (name, size) in enumerate(normalize_blocks(blocks)):
            if size <= 0:
                continue

            def one(off, piece, banks, index=index, name=name):
                on_block(index, name, off, piece, banks)

            rep = self.win.walk(size, one)
            report["slices"] += rep["slices"]
            report["bytes"] += rep["bytes"]
            if rep["slices"]:
                report["blocks"] += 1
            if rep["short"]:
                report["short"] = True
                report["why"] = f"{name} at {rep['bytes'] // MIB} of {size // MIB} MiB: {rep['why']}"
                break
        self.blocks_run += report["blocks"]
        self.slices_run += report["slices"]
        self.bytes_run += report["bytes"]
        report["peak_banks"] = self.win.peak
        report["peak_mib"] = self.win.peak * self.win.bank_mib
        report["lease_open"] = self.win.down
        return report

    def summary(self, report) -> str:
        """The one line a turn writes home: what ran, how much room it ever needed, and who was asked for it."""
        return (f"audio walk {report['tenant']} ({report['class'] or 'unclassed'}): "
                f"{report['blocks']} blocks in {report['slices']} slices, "
                f"{report['bytes'] // MIB} MiB through {report['bank_mib']} MiB banks, "
                f"peak {report['peak_banks']} banks"
                + (f", short: {report['why']}" if report["short"] else ""))


def door_for(svc, owner=None, timeout_s=None):
    """The tier's HTTP half for an audio turn - the same door the picture window knocks on (l2_window.py:214)."""
    return l2_window.WindowDoor(svc, owner=owner, timeout_s=timeout_s)


def run_turn(door, blocks, on_block, say=None) -> dict:
    """The one call a worker makes.  Off (the default), it asks nothing at all and says so in the report.

    The switch belongs here and not inside AudioWalk because a desk builds a window on purpose - a test, a tool, a
    tier under construction - and a running serve loop decides by configuration.  `ran: false` is the caller's cue to
    ask the room it has always asked, un-named, exactly like serve/images.py:2110 does with FNX_IMG_WINDOW.
    """
    if not enabled():
        return {"ran": False, "tenant": AUDIO_TENANT, "class": AUDIO_CLASS, "blocks": 0, "slices": 0, "bytes": 0,
                "peak_banks": 0, "peak_mib": 0, "bank_mib": l2_window.BANK_MIB, "banks": 0, "ceiling":
                l2_window.max_banks(), "short": False, "lease_open": 0,
                "why": "FNX_AUDIO_WINDOW is off: the turn asks the room it always asked, under no name"}
    with AudioWalk(door, say=say) as walk:
        report = walk.run(blocks, on_block)
    report["ran"] = True
    if say:
        say(walk.summary(report))
    return report


def bulk_room(door, target_mib, ceiling=None, bank_mib=None) -> tuple[int, int, str]:
    """An audio turn's one bulk room ask, capped to the window's ceiling - l2_window.py:252, under audio's
    name."""
    return l2_window.bounded_room(door, int(target_mib or 0), ceiling=ceiling, bank_mib=bank_mib)


def asset_is_audio(leaf) -> tuple[bool, str]:
    """Does a catalog leaf describe an audio asset?  `(ok, why)`, and the why is what the worker logs.

    The two fields a leaf carries are the class and the tag (engine/src/split/src/tier_catalog.hpp:503-517), and the
    engine has already refused any value outside its dictionaries - so this is not validation, it is the check that
    a walk is being pointed at the right leaf before banks are moved for it.  A trunk GGUF (GGUF_ROW / L2_COLD) is
    not an audio asset, and an audio core parked under another tenant's class would be evicted in the wrong order
    (l2_bank_class.hpp:52-63)."""
    cls = str((leaf or {}).get("payload_class", "") or "")
    tag = str((leaf or {}).get("format_tag", "") or "")
    if cls != AUDIO_CLASS:
        return False, f"its payload_class is {cls or 'unset'}, not {AUDIO_CLASS}"
    if tag not in ("AUDIO_FRAME", "SAFETENSORS_TENSOR", "RAW"):
        return False, (f"its format_tag is {tag or 'unset'}, and an audio core is cut as AUDIO_FRAME "
                         "or a plain tensor")
    return True, ""
