"""serve/sdxl_worker.py - one drawing job for a single-file checkpoint, written by serve/images.py.

A server that browses model folders picks a ".safetensors" / ".ckpt" file and asks for it; the request cannot
afford to keep the text engine's card busy, so the work happens in a child process with its own settings:

    python serve/sdxl_worker.py --job <job.json> --out <folder>        # writes img_0.png, img_1.png, ...

torch and diffusers are imported inside the functions, so a machine without them can still import this module
(the server reads its helpers in tests); the worker only needs them when a draw is actually asked for.
Everything comes from the job file - the checkpoint, the words, the size, the steps, the guidance, the seed - so
nothing here knows where anybody's models live.

The card it gets is the one serve/images.py put in CUDA_VISIBLE_DEVICES; it plans with the job's own figures and
offloads the pipeline to the host when the card is smaller than the draw, so a 5070 that only has room for part
of SDXL still answers (slower, but it answers).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# what each of the two half-width types is worth on a card; "auto" takes the better one the card supports
DTYPES = {"bf16": "bfloat16", "bfloat16": "bfloat16", "fp16": "float16", "f16": "float16", "half": "float16",
          "fp32": "float32", "float32": "float32"}
# the schedulers a request may name; anything else (or nothing) keeps whatever the checkpoint's card says
SCHEDULERS = {"euler": "EulerDiscreteScheduler", "euler_a": "EulerAncestralDiscreteScheduler",
              "euler-ancestral": "EulerAncestralDiscreteScheduler", "dpmpp": "DPMSolverMultistepScheduler",
              "dpmpp_2m": "DPMSolverMultistepScheduler", "ddim": "DDIMScheduler", "unipc": "UniPCMultistepScheduler"}
MIN_SIDE, MAX_SIDE, MIN_STEPS, MAX_STEPS = 64, 4096, 1, 150


def choose_dtype(requested, cuda: bool, bf16_supported: bool) -> str:
    """Which torch dtype name to draw with: the job's, or "auto" -> bfloat16 on a card that has it (its exponent is
    fp32's, which is what a full SDXL backward/forward wants), else float16, else float32 on a CPU-only run.
    A name the job asked for that this machine cannot do falls back the same way."""
    name = str(requested or "auto").strip().lower()
    if name == "auto":
        if not cuda:
            return "float32"
        return "bfloat16" if bf16_supported else "float16"
    want = DTYPES.get(name)
    if want is None:
        raise ValueError(f'job "dtype" must be one of auto, bf16, fp16, fp32, not {requested!r}')
    if want == "bfloat16" and cuda and not bf16_supported:
        return "float16"
    if want == "float16" and not cuda:
        return "float32"                     # half on a CPU is slower than single, not faster
    return want


def need_mib(job: dict) -> int:
    """The VRAM a draw like this is planned with: the checkpoint's own bytes plus the working buffers (2 GiB plus
    4 GiB per megapixel).  The same arithmetic serve/images.py uses for its GPU policies, kept here so the worker
    answers for itself; the job's "need_mib" overrides it."""
    if job.get("need_mib"):
        return int(job["need_mib"])
    try:
        files = Path(str(job.get("checkpoint") or "")).stat().st_size >> 20
    except (OSError, TypeError):
        files = 0
    width, height = int(job.get("width") or 1024), int(job.get("height") or 1024)
    return files + 2048 + int(4096 * width * height / (1024 * 1024))


def should_offload(free_mib, wanted_mib: int) -> bool:
    """Put the pipeline's parts on the host and stream them per step?  Yes when the card demonstrably has less
    than the draw plans with; unknown free space (None) is treated as enough, because a card that cannot answer
    the question is usually the only card and offloading it would only make it slower."""
    if free_mib is None:
        return False
    try:
        return float(free_mib) < float(wanted_mib)
    except (TypeError, ValueError):
        return False


def _sides(job: dict) -> tuple[int, int]:
    width, height = int(job.get("width") or 1024), int(job.get("height") or 1024)
    for name, v in (("width", width), ("height", height)):
        if not MIN_SIDE <= v <= MAX_SIDE or v % 8:
            raise ValueError(f'job "{name}" must be a multiple of 8 between {MIN_SIDE} and {MAX_SIDE}, not {v}')
    return width, height


def _progress(steps: int):
    """A per-step progress line in the shape serve/images.py watches (its STEP_LINE: "|== | 3/20 - 0.42s/it"), so
    /v1/status can say how far along a picture is while this process is drawing it.

    diffusers calls a per-step callback back with the callback_kwargs dict it handed in, and uses whatever the
    callback returns as the kwargs for the step that follows - so answering None stops a draw part way through.
    The dict goes straight back, and an empty one when this diffusers did not hand one over."""
    t0 = time.monotonic()

    def report(*args, **kwargs):
        handed = args[-1] if (args and isinstance(args[-1], dict)) else kwargs.get("callback_kwargs")
        back = handed if isinstance(handed, dict) else {}
        step = None
        for arg in list(args) + list(kwargs.values()):
            if isinstance(arg, int) and 0 <= arg <= steps:
                step = arg
                break
        if step is not None:
            secs = (time.monotonic() - t0) / max(1, step + 1)
            print(f"|{'=' * (step * 30 // max(1, steps))}{'.' * (30 - step * 30 // max(1, steps))}| "
                  f"{step + 1}/{steps} - {secs:.2f}s/it", flush=True)
        return back

    return report


def vae_slicing(pipe) -> str:
    """Decode a picture in rows instead of all at once, which is what keeps the VAE inside a card that is still
    holding the UNet.  diffusers moved this switch off the pipeline ("enable_vae_slicing") and onto the VAE itself
    ("vae.enable_slicing"), and which one exists depends on the build installed here, so both names are tried.
    -> the door that answered: "vae", "pipeline", or "none" when neither exists (it decodes whole, and costs VRAM)."""
    vae = getattr(pipe, "vae", None)
    if hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
        return "vae"
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
        return "pipeline"
    return "none"


def render(job: dict, out_dir) -> list[Path]:
    """Draw job["n"] pictures from job["checkpoint"] into out_dir -> the files written.  Needs torch + diffusers."""
    import torch
    from diffusers import StableDiffusionXLPipeline

    width, height = _sides(job)
    steps = int(job.get("steps") or 20)
    if not MIN_STEPS <= steps <= MAX_STEPS:
        raise ValueError(f'job "steps" must be between {MIN_STEPS} and {MAX_STEPS}, not {steps}')
    n = max(1, min(4, int(job.get("n") or 1)))
    seed = int(job.get("seed") or 0)
    scale = float(job.get("cfg_scale") if job.get("cfg_scale") is not None else 5.0)
    checkpoint = str(job.get("checkpoint") or "")
    if not checkpoint:
        raise ValueError('job "checkpoint" is empty: pick a ".safetensors" or ".ckpt" file')
    out_dir = Path(out_dir)

    cuda = torch.cuda.is_available()
    bf16 = bool(cuda and torch.cuda.is_bf16_supported())
    dtype_name = choose_dtype(job.get("dtype"), cuda, bf16)
    dtype = getattr(torch, dtype_name)
    print(f"sdxl_worker: {checkpoint} as {dtype_name} on "
          f"{'cuda ' + str(torch.cuda.get_device_name(0)) if cuda else 'cpu'}", flush=True)

    pipe = StableDiffusionXLPipeline.from_single_file(checkpoint, torch_dtype=dtype)
    name = SCHEDULERS.get(str(job.get("scheduler") or "").strip().lower())
    if name:
        from diffusers.schedulers import __all__ as sched_names
        if name in sched_names:
            from diffusers import __getattr__ as _lazy     # noqa: F401 - the module resolves it lazily
            import diffusers
            pipe.scheduler = getattr(diffusers, name).from_config(pipe.scheduler.config)
        else:
            print(f"sdxl_worker: no {name} in this diffusers; drawing with the checkpoint's own schedule", flush=True)
    if vae_slicing(pipe) == "none":
        print("sdxl_worker: this diffusers has no VAE slicing switch at all, so the decode holds the whole "
              "picture at once", flush=True)

    if cuda:
        try:
            free, _total = torch.cuda.mem_get_info()
        except (RuntimeError, AttributeError):
            free = None
        free_mib = free >> 20 if free is not None else None
        if should_offload(free_mib, need_mib(job)):
            try:
                pipe.enable_model_cpu_offload()
                print(f"sdxl_worker: only {free_mib} MiB free of the {need_mib(job)} MiB this draw plans with, "
                      "so the parts stream in from the host", flush=True)
            except (ImportError, RuntimeError, AttributeError) as e:
                print(f"sdxl_worker: the host hand-off is not available ({e}); keeping everything on the card",
                      flush=True)
                pipe.to("cuda")
        else:
            pipe.to("cuda")
    else:
        pipe.to("cpu")

    made: list[Path] = []
    for i in range(n):
        gen = torch.Generator(device="cpu").manual_seed(seed + i)
        kwargs = {"prompt": job.get("prompt") or "", "negative_prompt": job.get("negative_prompt") or "",
                  "width": width, "height": height, "num_inference_steps": steps, "guidance_scale": scale,
                  "generator": gen}
        try:
            out = pipe(**kwargs, callback_on_step_end=_progress(steps))
        except TypeError:                    # an older diffusers has no per-step callback
            out = pipe(**kwargs)
        path = out_dir / f"img_{i}.png"
        out.images[0].save(path)
        made.append(path)
        print(f"sdxl_worker: wrote {path.name}", flush=True)
    return made


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="draw one serve/images.py job through diffusers")
    ap.add_argument("--job", required=True, help="the job's JSON, as serve/images.py wrote it")
    ap.add_argument("--out", required=True, help="the folder for img_0.png, img_1.png, ...")
    args = ap.parse_args(argv)
    try:
        job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"sdxl_worker: the job could not be read: {e}", flush=True)
        return 2
    if not isinstance(job, dict):
        print("sdxl_worker: the job is not a JSON object", flush=True)
        return 2
    try:
        made = render(job, args.out)
    except Exception as e:                   # noqa: BLE001 - the server reports the end of this log, so say it well
        print(f"sdxl_worker: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return 1
    return 0 if made else 1


if __name__ == "__main__":
    sys.exit(main())
