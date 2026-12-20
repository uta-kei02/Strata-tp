"""serve/l2_window.py - Opt-in: hold one or two banks of the spare card's L2 at a time, not twenty-two
(FNX_IMG_WINDOW=1).

A foreign core - a picture's UNet and VAE, a CLIP teacher pass, an audio model's encoder and decoder - wants
room on the card that answers the cold experts.  Today it asks for that room in one word (POST /v1/l2/demote,
serve/server.py:5785) and the word carries ONE estimate of ONE resident block: 2.8 GiB for a synthesis phase is
22.4 banks of 128 MiB, and the engine's demote
sends the coldest 22 of them down for as long as the draw stands there (docs/step1_unified_128m_bank_design.md
1.8).  The LLM keeps answering either way - over L1 plus L3 - but with 22 banks of the tier gone the hit rate that
survives is not the one the operator measured.

The tier has always handed room one bank at a time; what it never had was a caller that only ever needed two.  This
is that caller: a window that borrows `FNX_IMG_WINDOW_BANKS` banks (2 by default, ceiling `FNX_IMG_WINDOW_MAX`,
4), runs one slice of the asset inside them, and hands those banks back the moment the slice is through - before
the next slice asks for the room again.  The peak is the window, whatever the job's own estimate says, and a job
that estimates 32 banks borrows it twelve times over instead of once.

Each ask goes out under the worker's own name (`tenant=`, engine side src/l2_bank_class.hpp:245 and
src/l2_banks.cu:1308) so GET /v1/l2/status can say who is standing in the arena while it is standing there - which
is also how a pass that died mid-slice is found: its column stays open until somebody hands the banks home.

Off - which is how every box starts - nothing here runs: the picture draw asks exactly the room it always asked,
un-named, and the tier moves exactly the banks it always moved.
"""
from __future__ import annotations

import os

# the unit the tier hands room in.  Status.bank_mib (src/l2_banks.hpp:96) is the truth on a running box; this is the
# default for a desk, a test, and a tier that has not been asked yet.
BANK_MIB = 128
DEFAULT_WINDOW_BANKS = 2       # banks held while one slice computes (FNX_IMG_WINDOW_BANKS)
MAX_WINDOW_BANKS = 4           # the most one worker may hold at once (FNX_L2_FOREIGN_MAX_BANKS, design 2.4)
IMG_TENANT = "img_core"        # the name a picture draw borrows under (serve/images.py)
CLIP_TENANT = "clip"           # ... and the name a text-encoder pass borrows under
AUDIO_TENANT = "audio_core"    # ... and the name an audio turn borrows under (serve/audio.py)

# A name is one half of a tenant; the payload class is the other.  The ledger records the name
# (engine/src/split/src/l2_bank_class.hpp:245-258) while the pick orders the banks by the class
# (same header :41-49, its names at :94-101), so a worker that calls itself one thing and declares another is
# exactly the disagreement design 2.1 warns about.  The two are kept side by side, and a name here that is not
# one of the engine's eight classes is a bug in this file rather than a runtime surprise.
TENANT_CLASS = {
    IMG_TENANT: "IMG_CORE_RO",     # a picture's UNet and VAE core (engine :44)
    CLIP_TENANT: "TEACHER_RO",     # a text-encoder pass over a frozen teacher (engine :43)
    AUDIO_TENANT: "AUDIO_CORE_RO", # an audio model's encoder and decoder blocks (engine :45)
}


def klass_of(tenant) -> str:
    """The payload class a tenant name claims, or "" for a name the tier has no column for.

    An empty tenant asks room the way every ask did before C32 - un-named, no ledger entry, no class - and is
    not a mistake; an unknown *named* tenant is, and the caller sees "" rather than a guessed class."""
    return TENANT_CLASS.get(str(tenant or ""), "")

MIB = 1024 * 1024


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return env.get("FNX_IMG_WINDOW", "").strip().lower() in ("1", "true", "yes", "on")


def count(env, name, dflt, floor, ceil) -> int:
    """one of the two bank counts, clamped rather than guessed: a knob that asks for 400 banks is a typo, and the
    ceiling is the whole point of the window, so it is the clamp and not the suggestion."""
    raw = str(env.get(name, "") or "").strip()
    if not raw:
        return dflt
    try:
        got = int(float(raw))
    except ValueError:
        return dflt
    return max(floor, min(got, ceil))


def window_banks(env=None) -> int:
    """Banks one slice may hold.  FNX_IMG_WINDOW_BANKS, 1..FNX_IMG_WINDOW_MAX, default 2."""
    env = os.environ if env is None else env
    return count(env, "FNX_IMG_WINDOW_BANKS", DEFAULT_WINDOW_BANKS, 1, max_banks(env))


def max_banks(env=None) -> int:
    """The ceiling one worker may hold at once.  FNX_IMG_WINDOW_MAX, 1..64, default 4."""
    env = os.environ if env is None else env
    return count(env, "FNX_IMG_WINDOW_MAX", MAX_WINDOW_BANKS, 1, 64)


def ceil_div(numerator, denominator) -> int:
    return -(-int(numerator) // int(denominator))


def plan_slices(total_bytes, banks, bank_mib=BANK_MIB) -> list[tuple[int, int]]:
    """The asset cut into slices that each fit in `banks` banks: (offset, bytes), covering every byte exactly once.

    The last slice is whatever is left, so a 2.8 GiB walk through two banks is 12 slices and the twelfth carries
    the remainder rather than a whole bank's worth of nothing.  Nothing is streamed for an asset of no bytes."""
    room = max(0, int(banks)) * int(bank_mib) * MIB
    total = int(total_bytes)
    if room <= 0 or total <= 0:
        return []
    out: list[tuple[int, int]] = []
    off = 0
    while off < total:
        size = min(room, total - off)
        out.append((off, size))
        off += size
    return out


class WindowFull(RuntimeError):
    """The window was asked for a second room while it still stood in the first.

    Stacking is what turns a window back into a bulk borrow, so it is refused out loud rather than allowed to
    quietly double the peak: a worker that wants more at one instant wants a wider window, not two."""


class Window:
    """One worker's sliding window over the tier's banks.

    `door` is whoever can say how much room the card has and move it (WindowDoor below, or a desk's fake): three
    words, `free_mib()`, `ask_room(target_free_mib, tenant)` and `hand_back(mib, tenant)`.  `tenant` is this
    worker's name, carried on every ask so the tier's ledger can say whose banks are down (C32).

    A request wider than the ceiling narrows instead of failing - the design's rule, and the kind a draw needs:
    the asset does not get smaller because the card is busy, the walk just takes more, smaller steps."""

    def __init__(self, door, tenant, banks=None, ceiling=None, bank_mib=None, say=None):
        self.door = door
        self.tenant = str(tenant or "")
        self.bank_mib = int(bank_mib or getattr(door, "bank_mib", 0) or BANK_MIB)
        self.ceiling = int(ceiling) if ceiling else max_banks()
        want = int(banks) if banks else window_banks()
        self.banks = max(1, min(want, self.ceiling))
        self.down = 0                    # banks this window is standing in right now
        self.peak = 0                    # the most it ever stood in at one instant
        self.asks: list[dict] = []       # one row per knock on the door, newest last
        self._say = say

    def room_mib(self) -> int:
        return self.down * self.bank_mib

    def borrow(self, need_mib: int) -> int:
        """Stand in a window of at most `self.banks` banks for one slice; returns how many the card actually gave.

        The ask is bounded twice: by the window, and by the room the card has already (the tier's target is an
        absolute "be this much free", so the increment is what may not exceed the ceiling).  A card that gives back
        nothing is tried once with the window halved - a tier with one bank loose can still run a walk, slowly -
        and then answers 0, which is the caller's cue to stop rather than to knock harder."""
        if self.down:
            raise WindowFull(f"{self.tenant or 'a worker'} still holds {self.down} banks: hand them back first")
        want = max(1, min(self.banks, ceil_div(need_mib, self.bank_mib)))
        while True:
            free = int(self.door.free_mib())
            target = free + want * self.bank_mib
            out = self.door.ask_room(target, self.tenant) or {}
            gave = self._banks_open(out, free, target, want)
            self.asks.append({"asked_banks": want, "banks_held": gave, "free_before_mib": free,
                              "free_after_mib": int(out.get("free_after_mib") or free),
                              "ok": bool(out.get("ok", True)), "tenant": self.tenant})
            if gave > 0:
                self.down = gave
                self.peak = max(self.peak, gave)
                return gave
            if want <= 1:
                return 0
            want = max(1, want // 2)
            if self._say:
                self._say(f"the tier gave {self.tenant or 'the window'} no room for {want * 2} banks; trying {want}")

    def hand_back(self) -> int:
        """The slice is through: the banks go home.  Idempotent, because every way out of a slice calls it."""
        if not self.down:
            return 0
        mib = self.down * self.bank_mib
        self.door.hand_back(mib, self.tenant)
        gone = self.down
        self.down = 0
        return gone

    def walk(self, total_bytes, on_slice) -> dict:
        """Stream `total_bytes` through the window, one slice at a time: borrow, compute, hand back.

        `on_slice(offset, size, banks)` runs with exactly `banks` banks held and nothing else borrowed.  A slice
        that throws hands its banks back and the throw travels on - the walk does not decide a worker's error is
        someone else's.  `short` says the tier ran out of room part way: the bytes counted are the bytes that
        actually ran, and a caller that cannot draw on half an asset should say so."""
        report = {"banks": self.banks, "ceiling": self.ceiling, "bank_mib": self.bank_mib, "slices": 0,
                  "bytes": 0, "peak_banks": 0, "peak_mib": 0, "short": False, "why": ""}
        for off, size in plan_slices(total_bytes, self.banks, self.bank_mib):
            banks = self.borrow(ceil_div(size, MIB))
            if not banks:
                report["short"] = True
                report["why"] = (f"the tier has no room left for {self.tenant or 'a window'} at "
                                 f"{off // MIB} MiB of {total_bytes // MIB} MiB")
                break
            try:
                on_slice(off, size, banks)
            finally:
                self.hand_back()
            report["slices"] += 1
            report["bytes"] += size
        report["peak_banks"] = self.peak
        report["peak_mib"] = self.peak * self.bank_mib
        return report

    def close(self) -> int:
        return self.hand_back()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.hand_back()
        return False

    def _banks_open(self, out, free_before, target, want) -> int:
        """How many banks of the window the card can stand in, read off its own answer.

        The ask is absolute ("be this much free"), so a card that was already that free answered ok with nothing
        moved and the window is still full - counting only what the demote gave up would stop a walk on a card that
        had room.  Below the target, what it managed to give up is the window, and a bank that came 60 of 128 MiB
        free is no bank.  A door that reports no figures at all (a desk's fake, a tier that answers in words only)
        is taken at the window's word: it did make the room."""
        after = out.get("free_after_mib") if out else None
        if after is None:
            return want
        after = int(after)
        if after >= target:
            return want
        return max(0, after - int(free_before)) // self.bank_mib


class WindowDoor:
    """The tier's HTTP half, seen as the three words a window needs.

    `free_mib` is GET /v1/l2/status's `tier_free_mib` - a poll, never a move.  `ask_room` is one POST /v1/l2/demote
    for the window, under the worker's name; `hand_back` is one POST /v1/l2/promote for exactly the banks the
    window stood in, in "empty" mode (the slots, not the weights that stood on them: the engine's own scoring
    refills them from L3 with whatever is hot now, which is the answer for a pass that just streamed through).
    """

    def __init__(self, svc, owner=None, timeout_s=None, promote_mode="empty"):
        self.svc = svc
        self.owner = owner
        self.timeout_s = timeout_s
        self.promote_mode = promote_mode
        self._bank_mib = 0

    @property
    def bank_mib(self) -> int:
        if not self._bank_mib:
            self._bank_mib = int(self._status().get("bank_mib") or BANK_MIB)
        return self._bank_mib

    def _status(self) -> dict:
        return self.svc.l2_status()

    def free_mib(self) -> int:
        return int(self._status().get("tier_free_mib") or 0)

    def ask_room(self, target_free_mib: int, tenant: str) -> dict:
        kwargs = {"tenant": tenant} if tenant else {}
        return self.svc.l2_demote(int(target_free_mib), None, False, True, self.timeout_s, **kwargs)

    def hand_back(self, mib: int, tenant: str) -> dict:
        kwargs = {"tenant": tenant} if tenant else {}
        return self.svc.l2_promote(int(mib), False, self.timeout_s, mode=self.promote_mode, owner=self.owner,
                                   **kwargs)


def bounded_room(door, target_mib, ceiling=None, bank_mib=None) -> tuple[int, int, str]:
    """Cap one bulk room ask to what the ceiling can carry: the arithmetic design 1.8 calls the root of the
    22..32-bank borrow.

    Returns `(ask_mib, banks, why)`.  A target the card already satisfies is handed back unchanged - capping it
    would only make a demote that takes nothing look like a decision - and a target over the ceiling becomes
    `free + ceiling * bank_mib`, so the most any one demote can take is the ceiling's worth of banks.  The rest of
    what a draw needs is asked for slice by slice, by the window that walks it."""
    mib = int(bank_mib or getattr(door, "bank_mib", 0) or BANK_MIB)
    ceil_banks = int(ceiling) if ceiling else max_banks()
    want = int(target_mib or 0)
    if want <= 0:
        return 0, 0, ""
    free = int(door.free_mib())
    cap = free + ceil_banks * mib
    if want <= cap:
        return want, ceil_div(want, mib), ""
    return cap, ceil_banks, (f"{want} MiB is {ceil_div(want, mib)} banks and the window holds {ceil_banks}: "
                             f"asking for {cap} MiB free now, the rest a slice at a time")
