"""A stand-in for xmoe_rw's synthesis worker (serve/test_images_jit.py).  It speaks the same NDJSON - pre_evolve /
finalize_and_render / abort / status down stdin, one json event per line up, the same event names as
xmoe_rw/src/xmoe_rw/workers/jit_image_worker.py - and writes the same small PNG finalize asks for, so a test can
watch a whole Think-parallel synthesis turn without torch, a checkpoint or a card.  The test copies it to
<checkout>/src/xmoe_rw/workers/jit_image_worker.py, so it imports nothing but the standard library.

Every command it accepts carries the pid that accepted it, and STRATA_JIT_SPAWNS=<file> additionally records one
json per process started - its pid, its place in the order they started, and which form it was given ("request" or
"ndjson").  A turn is supposed to talk to one standing drawer over NDJSON and never to a one-shot `--request`
child: those two rows are how a test knows that, rather than guessing from a picture that happened to appear.

STRATA_JIT_CALLS=<file>: every command it accepted, one json per line, so a test can see what serve sent and when.
STRATA_JIT_MOCK=<json>, how the stand-in behaves:
  die_first         only the first process started exits before it read anything; the next one behaves (a drawer
                    that died, and the one serve had to start in its place)
  die_on_start      exits before it has said anything (a worker that never answers)
  die_after_pre     accepts pre_evolve and dies there (it died while it was growing)
  die_mid_render    takes the draw command and dies before the picture exists
  silent            accepts pre_evolve but never says it is ready (and stays alive)
  mute_status       answers every command except "status" (alive, but never able to say so - which is what serve's
                    own startup check has to catch, and the one thing waiting for a picture would not)
  no_png            finalize finishes without writing the picture
  sleep_pre=<s>     how long the grow takes, so a turn can be watched mid-Think
  metrics=<obj>     the self-evolution figures, over the defaults below"""
import hashlib
import json
import os
import select
import struct
import sys
import time
import zlib
from pathlib import Path

CALLS = "STRATA_JIT_CALLS"
SPAWNS = "STRATA_JIT_SPAWNS"
MOCK = "STRATA_JIT_MOCK"

# what this process has been asked to do so far, which is what a "status" answer reports: "new" until something was
# asked, then growing / grown / rendered.  The real worker answers the same question from its own session.
STATE = "new"

# the figures a grown turn reports.  serve reads them off the "done" row and shows them beside the picture
FIGURES = {"mode": "evolve", "clip_skipped": False, "teacher_blend": 0.35, "eval_cos": 0.9123, "rw_version": 3,
           "cold_slots_used": 4, "stage_a1_sec": 1.23456, "stage_a2_sec": 0.54321, "stage_b_sec": 2.5,
           "overlapped_with_think": True}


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


def settings() -> dict:
    """STRATA_JIT_MOCK as an object; something unreadable is simply no override at all."""
    try:
        got = json.loads(os.environ.get(MOCK) or "{}")
    except ValueError:
        return {}
    return got if isinstance(got, dict) else {}


def emit(row: dict) -> None:
    print(json.dumps(row, ensure_ascii=False), flush=True)


def record(row: dict) -> None:
    """Every accepted command, one line each, in the order it arrived."""
    where = os.environ.get(CALLS)
    if not where:
        return
    try:
        with open(where, "a", encoding="utf-8") as f:
            f.write(json.dumps({**row, "_pid": os.getpid()}, ensure_ascii=False) + "\n")
            f.flush()
    except OSError:
        pass


def spawn(argv: list) -> int:
    """That this process exists, which form it was started as, and which number it is.  The two forms are two
    different promises - a `--request` child answers one command and exits, a standing one is asked a whole turn
    over NDJSON - so "one drawer per turn, spoken to" is a fact read off these rows instead of guessed."""
    form = "request" if "--request" in argv else ("ndjson" if "--ndjson" in argv else "bare")
    where = os.environ.get(SPAWNS)
    if not where:
        return 1
    try:
        before = len(Path(where).read_text(encoding="utf-8", errors="replace").splitlines())
    except OSError:
        before = 0
    try:
        with open(where, "a", encoding="utf-8") as f:
            f.write(json.dumps({"pid": os.getpid(), "ordinal": before + 1, "form": form, "argv": list(argv)},
                               ensure_ascii=False) + "\n")
            f.flush()
    except OSError:
        pass
    return before + 1

def figures(mock: dict) -> dict:
    out = dict(FIGURES)
    over = mock.get("metrics")
    if isinstance(over, dict):
        out.update(over)
    return out


def there(value) -> bool:
    """Whether the file the request named really exists (a tap that never landed is worth reporting)."""
    return bool(value) and str(value) != "None" and Path(str(value)).is_file()


def paint(row: dict, mock: dict) -> bool:
    """finalize_and_render / oneshot: the picture at out_png, unless the mock says there is none.  -> landed?"""
    out = str(row.get("out_png") or "")
    if not out or out == "None" or mock.get("no_png"):
        return False
    try:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_bytes(png(int(row.get("width") or 1024), int(row.get("height") or 1024),
                                  int(row.get("seed") or 0), str(row.get("prompt") or "")))
        return True
    except (OSError, ValueError):
        return False


def flags_of(argv: list) -> dict:
    """--flag and --flag <value>, the way the real worker reads them; anything else is ignored."""
    out: dict = {}
    i = 0
    while i < len(argv):
        if argv[i].startswith("--"):
            if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                out[argv[i]] = argv[i + 1]
                i += 2
            else:
                out[argv[i]] = True
                i += 1
        else:
            i += 1
    return out


def one_shot(row: dict, mock: dict) -> int:
    """--request <file>: the whole turn inside one process that exits, which is what a synthesis turn that started
    nothing early falls back to."""
    emit({"event": "pre_evolve_accepted", "cmd": "oneshot", "mode": figures(mock)["mode"], "state": "growing",
          "clip_skipped": False, "sequence": 1, "decision": {}})
    emit({"event": "pre_evolve_ready", "cmd": "oneshot", **figures(mock)})
    ok = paint(row, mock)
    emit({"event": "done", "cmd": "oneshot", "ok": ok, **figures(mock)})
    return 0 if ok else 1


def handle(line: str, mock: dict) -> int | None:
    """One command line.  None means keep reading; a number is how the worker ends, which is what --idle-exit-s and
    a closed stdin would otherwise have had to wait for."""
    global STATE
    try:
        row = json.loads(line)
    except ValueError:
        emit({"event": "error", "error": "the command is not json"})
        return 1
    if not isinstance(row, dict):
        emit({"event": "error", "error": "the command is not an object"})
        return 1
    record(row)
    cmd = str(row.get("cmd") or "")
    if cmd == "status":
        # the real loop answers this without building or touching a session, which is why serve may ask it first
        if not mock.get("mute_status"):
            emit({"event": "status", "state": STATE})
    elif cmd == "pre_evolve":
        STATE = "growing"
        emit({"event": "pre_evolve_accepted", "cmd": cmd, "mode": figures(mock)["mode"], "state": "growing",
              "clip_skipped": False, "sequence": 1, "decision": {},
              "hidden_pre_exists": there(row.get("hidden_pre_path")),
              "cold_experts": row.get("cold_experts") or [], "threaded": bool(row.get("threaded")),
              "bootstrap_prompts": len(row.get("bootstrap_prompts") or [])})
        if mock.get("die_after_pre"):                     # it died mid-grow, before anything was ready
            return 0
        time.sleep(float(mock.get("sleep_pre") or 0))
        if not mock.get("silent"):
            STATE = "grown"
            emit({"event": "pre_evolve_ready", "cmd": cmd, **figures(mock)})
    elif cmd == "finalize_and_render":
        if mock.get("die_mid_render"):                    # it died between the ask and the picture
            return 0
        ok = paint(row, mock)
        STATE = "rendered"
        emit({"event": "done", "cmd": cmd, "ok": ok,
              "h_post_exists": there(row.get("h_post_path")), **figures(mock)})
        return 0 if ok else 1
    elif cmd == "abort":
        emit({"event": "aborted", "cmd": cmd, "reason": str(row.get("reason") or ""), **figures(mock)})
        return 0
    else:
        emit({"event": "error", "error": f"no such command: {cmd!r}"})
        return 1
    return None


def ndjson(mock: dict, idle: float = 0.0) -> int:
    """Commands until a terminal one, until stdin closes, or until `idle` seconds go by with nothing asked - the
    same three ways the real loop ends, and the reason it reads stdin by itself (select, then a raw read, then its
    own buffer) instead of through the text wrapper: only a reader that owns the wait can time out between
    commands and free the card without anybody telling it to."""
    global STATE
    if mock.get("die_on_start"):
        return 0
    buf, since = "", time.monotonic()
    while True:
        wait = 0.2
        if idle and idle > 0:
            left = idle - (time.monotonic() - since)
            if left <= 0:
                emit({"event": "idle_timeout", "state": STATE, "reason": f"idle for more than {idle:g} s"})
                return 0
            wait = min(wait, left)
        if not select.select([sys.stdin], [], [], wait)[0]:
            continue
        chunk = os.read(0, 65536)
        if not chunk:
            emit({"event": "eof", "state": STATE, "reason": "stdin closed before the turn was settled"})
            return 0
        buf += chunk.decode("utf-8", "replace")
        while "\n" in buf:
            line, _, buf = buf.partition("\n")
            if line.strip():
                since = time.monotonic()    # the real loop re-arms its idle timer on every command it reads
            code = handle(line, mock)
            if code is not None:
                return code


def main(argv: list) -> int:
    mock = settings()
    ordinal = spawn(argv)
    flags = flags_of(argv)
    if "--request" in flags:
        try:
            row = json.loads(Path(str(flags["--request"])).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            print(f"cannot read the request: {e}", file=sys.stderr, flush=True)
            return 2
        record(row)
        return one_shot(row if isinstance(row, dict) else {}, mock)
    if "--ndjson" not in flags:
        print(f"usage: {Path(sys.argv[0]).name} --ndjson [--idle-exit-s N] | --request <file>", file=sys.stderr)
        return 2
    if mock.get("die_first") and ordinal <= 1:
        # only the first drawer of a run walks away before it read a word; the one that replaces it behaves, so what
        # a test watches is whether serve noticed the first one was gone and asked the second the same questions
        return 0
    return ndjson(mock, float(flags.get("--idle-exit-s") or 0))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
