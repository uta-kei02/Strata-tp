"""A stand-in for terminal/serve/sdxl_worker.py (serve/test_images_browse.py): it takes the same two arguments
(--job <file> --out <dir>), reads the job JSON, prints progress the way the real worker does and writes one small
PNG per picture whose pixels encode seed, size and prompt - so a test can tell the images apart without torch.
FAKE_SDXL_FAIL=<code>: exits that code after one error line.  FAKE_SDXL_SLEEP=<s>: waits that long first (cancel).
FAKE_SDXL_JOB=<file>: writes the job it read there (JSON), so a test can check what serve handed over.
FAKE_SDXL_ENV=<file>: writes the environment it was started with, so a test can check the card and allocator."""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_sd_cli import png        # the same 4x4 seed-coded picture, so both fakes agree


def read_flags(argv):
    """--job <file> --out <dir> as a dict; anything else is ignored (the real worker is just as plain)."""
    a = {}
    i = 0
    while i < len(argv):
        if argv[i] in ("--job", "--out") and i + 1 < len(argv):
            a[argv[i]] = argv[i + 1]
            i += 2
        else:
            i += 1
    return a


def main(argv):
    a = read_flags(argv)
    if "--job" not in a or "--out" not in a:
        print(f"usage: {Path(sys.argv[0]).name} --job <file> --out <dir>", file=sys.stderr, flush=True)
        return 2
    try:
        job = json.loads(Path(a["--job"]).read_text(encoding="utf-8"))
    except OSError as e:
        print(f"cannot read the job: {e}", file=sys.stderr, flush=True)
        return 2
    except ValueError as e:
        print(f"the job is not JSON: {e}", file=sys.stderr, flush=True)
        return 2
    if os.environ.get("FAKE_SDXL_JOB"):
        Path(os.environ["FAKE_SDXL_JOB"]).write_text(json.dumps(job), encoding="utf-8")
    if os.environ.get("FAKE_SDXL_ENV"):
        Path(os.environ["FAKE_SDXL_ENV"]).write_text(json.dumps(dict(os.environ)), encoding="utf-8")
    time.sleep(float(os.environ.get("FAKE_SDXL_SLEEP") or 0))
    print(f"[worker] {Path(str(job.get('checkpoint'))).name}: drawing on cpu", flush=True)
    if os.environ.get("FAKE_SDXL_FAIL"):
        print("[worker] out of memory", file=sys.stderr, flush=True)
        return int(os.environ["FAKE_SDXL_FAIL"] or "1")
    steps = int(job.get("steps") or 20)
    for s in range(1, steps + 1):
        print(f"  |{'=' * s}| {s}/{steps} - 0.01s/it", flush=True)
    out = Path(a["--out"])
    seed = int(job.get("seed") or 0)
    prompt = str(job.get("prompt") or "")
    w, h = int(job.get("width") or 1024), int(job.get("height") or 1024)
    for k in range(int(job.get("n") or 1)):
        (out / f"img_{k}.png").write_bytes(png(w, h, seed + k, f"{prompt}|{job.get('negative_prompt') or ''}"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
