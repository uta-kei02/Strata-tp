# Image generation (Qwen-Image-2.1-Turbo)

This page is for people who want Strata's server to make images through `POST /v1/images/generations`, OpenAI's
images API. It is optional, off unless you ask for it, and separate from reading pictures in chat (for that, use
`strata launch --vision on` with a supported model and reader).

It needs a [source checkout](SOURCE_INSTALL.md) and build tools. The steps below are not part of a normal app install.

The model is [Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) (8 steps, CFG 1) in
[Unsloth's GGUF quants](https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF), run by
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) (`sd-cli`), which setup compiles for your GPU.
It is under the **Qwen Research License**, not Apache 2.0. Read
[its license](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/LICENSE) before you use the images
commercially.

## Quick start

```sh
./setup.sh --setup --images qwen-image          # Linux
START-HERE.bat --setup --images qwen-image      # Windows
```

For an install that is already set up, without running the whole setup again:

```sh
terminal/.venv/bin/python terminal/tools/image/install.py --config strata-<model>.json
```

Then request an image:

```sh
curl http://127.0.0.1:8080/v1/images/generations -H "Content-Type: application/json" \
  -d '{"prompt": "a cartoon sloth mascot waving, flat vector illustration", "size": "1024x1024", "seed": 42}'
```

## What setup does

Setup compiles `sd-cli` (stable-diffusion.cpp at a pinned commit) into `engine-image/`, downloads three files into the
data folder's `models/qwen-image-2.1-turbo/`, checks each against its SHA-256 and writes an `"images"` section into the
model's run config.

| Piece | File | Size |
| --- | --- | --- |
| Denoiser, chosen by GPU memory | `qwen-image-2.1-turbo-Q4_K_M.gguf` up to 8 GB, `Q6_K` up to 12 GB, `Q8_0` above | 4.2 / 6.3 / 7.6 GB |
| Text encoder | `Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf` | 5.1 GB |
| VAE | `qwen_image_2.1_vae_bf16.safetensors` | 0.7 GB |

### Setup options

| Option | Effect |
| --- | --- |
| `--image-quant Q4_K_M\|Q6_K\|Q8_0` | Picks the denoiser. A bigger one than recommended is kept, with a warning. |
| `--image-backend cuda\|hip\|vulkan\|cpu` | Picks the backend. |
| `--image-gpu-policy auto\|keep\|shrink\|unload` | Sets `images.gpu_policy` ([below](#sharing-the-gpu-with-the-text-model)). |
| `--images no` | Takes the section out of the config. |

### Backends

| Backend | Used for |
| --- | --- |
| CUDA | NVIDIA. Needs the CUDA Toolkit. |
| HIP | AMD cards with their own memory, on Linux, with the same ROCm as the engine. |
| Vulkan | AMD APUs and iGPUs (Radeon 780M, Strix Point and Halo), Intel Arc, and AMD under Windows. |
| CPU | Fallback. |

A Linux PC without the Vulkan development files gets the LunarG Vulkan SDK unpacked into `third_party/` (no sudo). On
Windows, install the Vulkan SDK first. On Vulkan, setup adds `--vae-tiling --vae-tile-overlap 0.25`. An untiled
1024x1024 VAE decode on a Radeon 780M is one GPU job long enough to trip the kernel driver's job timeout, and the
quarter overlap decodes in half the time of sd.cpp's default half overlap.

## Request fields

| Field | Meaning |
| --- | --- |
| `prompt` | The description (required). |
| `size` | `WIDTHxHEIGHT`, each side a multiple of 32 from 256 to 2048 (`max_side`). Default and `auto`: `1024x1024`. |
| `n` | Images, 1 to 4 (`max_n`). Image *i* uses seed + *i*. |
| `response_format` | `b64_json` (default) or `url` (`/v1/images/files/<random name>.png`; the server keeps the newest 64). |
| `seed` | Strata's: a whole number for a repeatable image. Default: random; the answer says which. |
| `steps` | Strata's: 8 (Turbo's schedule). Another count uses stable-diffusion.cpp's own schedule, which Turbo was not made for. |
| `model` | Strata's: which file draws. Default: the model setup chose. Else a name from `images.profiles`, or `browse:<root>:<path inside>` for a file in an `images.browse_roots` folder - it must stay inside that folder, or the answer is a 400 ([below](#picking-the-model-file-in-the-browser)). |
| `backend` | Strata's: which program draws it - `sd-cli`, `sdxl_python`, `comfy_api` or `xmoe_rw_jit`. Default: the folder's `default_backend`, else what the file's extension suggests; an explicit one wins ([runners](#runners)). |
| `negative_prompt` | What to leave out. Optional; `comfy_api` puts it in the workflow, `sdxl_python` in the pipeline. |
| `cfg_scale` | Guidance, 0 to 20. Default: the folder's or the config's. sd-cli keeps the Turbo card's 1.0. |
| `background` | `auto` (default) or `opaque`: the picture on white, as an 8-bit RGB PNG. `transparent`: the model's own transparency kept (an RGBA PNG). |

The answer has OpenAI's shape (`created`, `data[].b64_json` or `data[].url`, `revised_prompt` = the prompt,
`background`) plus `data[].seed` and a `strata` object with the seconds, steps, backend and `flatten_s` (the time
spent putting the picture on white). The settings are the model card's for stable-diffusion.cpp: 8 steps, CFG 1, euler,
Turbo's own sigmas, `--diffusion-fa`. The model can leave parts of a picture transparent; the API puts the picture on
white and returns an 8-bit RGB PNG, with the PNG's text chunk (prompt and settings) unchanged. With
`"background": "transparent"` you get the PNG exactly as plain `sd-cli` writes it, transparent areas included.

## Picking the model file in the browser

A config can offer more than the one model setup wrote. `images.browse_roots` registers folders the server may look
through (an SSD of checkpoints, a ComfyUI workflow folder), `images.profiles` named models, and the web page's Images
tab grows a **Browse ...** button that opens a server-side file picker: root tabs, a breadcrumb, one folder level per
click, a name filter, sizes and an extension badge. The page never types or sees a path - it names a registered root
and a place inside it.

```json
{"images": {
   "runner": "sd-cli",
   "gpu_policy": "l2_demote",
   "browse_roots": [
     {"id": "ssd",  "label": "SSD models",  "path": "<a folder of checkpoints>",
      "default_backend": "sdxl_python", "python": "<a venv python with torch and diffusers>", "gpu_index": 0},
     {"id": "hdd",  "label": "HDD models",  "path": "<another folder>", "extensions": [".gguf", ".safetensors"]},
     {"id": "flow", "label": "Workflows",   "path": "<a ComfyUI workflows folder>",
      "default_backend": "comfy_api", "base_url": "http://127.0.0.1:8189"}
   ],
   "profiles": {"illustrious": {"path": "<a .safetensors>", "default_backend": "sdxl_python"}}
 }}
```

| Field | Meaning |
| --- | --- |
| `id`, `label` | What the page calls the folder. `id` is what a request names. |
| `path` | The folder. A drive nobody mounted lists as `available: false` and the server still starts. |
| `default_backend` | Which runner files from here draw with: `sd-cli`, `sdxl_python` or `comfy_api`. |
| `extensions` | What the list shows. Default: `.safetensors`, `.ckpt`, `.gguf`, `.json`. |
| anything else | The runner options for this folder: `python`, `gpu_index`, `base_url`, `dtype`, `steps`, `cfg_scale`, `width` / `height`, `gpu_policy`, `target_free_mib`, `timeout_s`. |

Nothing is opened or scanned until somebody asks, one level at a time (`os.scandir`, no recursion), and a request that
names a path climbing out of its folder - `..`, a bare absolute path, a symlink pointing elsewhere - is a 400.

`gpu_index` becomes the helper's `CUDA_VISIBLE_DEVICES` (`serve/images.py:309-314`), so it follows the order
`nvidia-smi` prints; export `CUDA_DEVICE_ORDER=PCI_BUS_ID` before the server when the card order has to be pinned.

### GET /v1/images/browse

`?root=<id>&subpath=<a folder inside it>`, both optional: no `root` answers the registered folders plus the first
usable one's own contents.  The answer is `{roots, root, label, available, subpath, parent_subpath, breadcrumbs,
dirs, files, extensions, truncated, limit}`; each file carries `name`, `rel_path`, `size_bytes`, `mtime` and
`suggested_backend`.  With nothing registered the endpoint is a 404 and the page keeps the plain form.

### Turning the words into English tags

The checkpoints behind this tab read English tags, so the Images tab asks the model that is already on the card for
the words first.  A **"Turn the words into English tags"** box (on by default) and a **"To English"** button sit under
the prompt: with the box on, **Generate** hands a prompt written in any non-ASCII language to
`POST /v1/chat/completions` *before* it asks for a picture, so the LLM is never stopped and nothing is downloaded.
The ask is cold and short - `temperature: 0.2`, `max_tokens: 256`, `reasoning_budget_tokens: 64` - and wants exactly
one line of Danbooru-style tags, so a thinking model spends its tokens on the tags instead of on an essay; the answer
is read down to that one line and the words actually drawn with are shown as text under the form.  A translation that
fails (no model loaded, an error, an empty answer) costs the draw nothing: the words are used exactly as they were
typed and a quiet note says why.  **To English** does the same on purpose and writes the result back into the boxes,
where it can still be edited.  The seconds shown count the drawing, not the translating.

The CFG box opens at `6`, the number SDXL is drawn with; set `images.cfg_scale` and the page prefills that instead,
until someone types a CFG of their own (`GET /v1/status` carries it).

### Runners

| Runner | Draws with | Needs |
| --- | --- | --- |
| `sd-cli` (default) | stable-diffusion.cpp, as setup built it. | `images.exe`. |
| `sdxl_python` | `terminal/serve/sdxl_worker.py` in its own process: `StableDiffusionXLPipeline.from_single_file` at `bf16` (or `fp16`) with VAE slicing - whichever switch this diffusers build has, the VAE's `enable_slicing()` or the pipeline's `enable_vae_slicing()` - plus CPU offload when the card's free VRAM is too small. | A `python` with `torch` and `diffusers`; `gpu_index` picks the card. |
| `comfy_api` | A ComfyUI server already running, driven over HTTP: `POST /prompt`, poll `/history/<id>`, `GET /view`, and always `POST /free` at the end so ComfyUI gives its VRAM back. | `base_url`, plus the chosen `.json` as the workflow. |
| `xmoe_rw_jit` | xmoe_rw's own worker, kept as a standing process per turn and driven over NDJSON: it grows SDXL's conditions out of the text model's hidden states and draws without CLIP ([below](#growing-the-picture-from-the-models-own-cold-experts)). | A checkout (`xmoe_rw_dir`), a `python` with torch for it, and a folder for its RW state. |

The workflow is the chosen `.json` with `{{prompt}}`, `{{negative_prompt}}`, `{{seed}}`, `{{steps}}`,
`{{cfg_scale}}`, `{{width}}` and `{{height}}` filled in before it goes to ComfyUI.

The runner is in the answer as `strata.runner`, next to the seconds, and in `GET /v1/status`.

## Sharing the GPU with the text model

One job runs at a time. An image job takes the same turn a chat request takes, so a chat request waits for the image
and the other way round. The config's `images.gpu_policy` decides what the text model does meanwhile.

| Policy | The text model during an image job |
| --- | --- |
| `auto` (default) | `keep` when the image job fits next to it (an APU always), else `shrink` when the engine was started with `--vram-elastic`, else `unload`. |
| `keep` | Stays loaded and idle. |
| `shrink` | Gives VRAM from its expert cache (as `POST /v1/vram`) and takes it back afterwards. The conversation stays. |
| `l2_demote` | Nothing is unloaded: the spare card holding the engine's second tier hands its banks back to the host for the job and takes them back afterwards, and the two cards that answer the chat are never touched - so **the chat keeps answering the whole time** (below). |
| `unload` | Its conversation is saved to a file and the engine is stopped. The next start restores the conversation. `"reload": "eager"` starts it again right after the image; the default `lazy` starts it with the next chat request. |

The ask is the engine's own `POST /v1/l2/demote`, taken at a quiet token boundary; the way back is
`POST /v1/l2/promote`, retried from a `finally:` even when the drawing fails or the client hangs up.
`images.demote_mode` picks `all` (the whole tier, so the draw has the spare card to itself) or `target` /
`partial` (only the coldest banks needed to reach `images.target_free_mib`, default: what the picture's size
asks for), and `timeout_s` is how long each of the two moves may wait. Where no second tier is running - a build
without `--l2-bank-mib`, an engine that is down - it warns and draws with what is free anyway.

The room a demote made is that draw's until it hands the room back: while one draw's demote is live,
`POST /v1/l2/promote` from any **other** voice is answered **503** with the reason, before the engine is asked, and
the banks come home only from the hand-back that draw makes itself (its `finally:`, or the turn's lease release).
That is what keeps a synthesis worker's own tidy-up - the walk that gave the card to the picture and is now on its
way out - from pouring the tier back onto a card a picture is rendering on. `"force": true` is the operator's way
past it, for a tier that will not come home on its own.

Each image runs its own `sd-cli` process, so no image memory stays on the GPU between images. Loading the three files
takes a few seconds per image from the page cache.

## Growing the picture from the model's own cold experts

The fourth runner asks nothing of CLIP. It takes the rows the text model pushed through a late layer while it was
answering, grows them into SDXL's conditions through RW clones of the model's own coldest experts, and draws with
those. The growing lives in a separate project, xmoe_rw; Strata only drives it. A server without a checkout does not
offer the runner and every other runner behaves exactly as it did before.

```json
{"images": {
   "gpu_policy": "l2_demote",
   "xmoe_rw_dir": "<an xmoe_rw checkout>",
   "xmoe_rw_python": "<a python with torch for it>",
   "xmoe_rw_state_dir": "<a folder its RW state grows in>",
   "xmoe_rw_cold": 8, "xmoe_rw_target_free_mib": 4000, "xmoe_rw_idle_exit_s": 120
 }}
```

The three paths are the whole requirement: the runner exists when `xmoe_rw_dir` names a folder and
`<checkout>/src/xmoe_rw/workers/jit_image_worker.py` is really inside it. Everything else has a default and may be
written `images.xmoe_rw_<name>` or in the environment as `XMOE_RW_<NAME>`; the names xmoe_rw's worker takes as its own
configuration go through under the same spelling, and a name it does not know is refused here with a message rather
than quietly drawing something else.

A turn goes like this, with `"auto_image": true` on a chat request and `"backend": "xmoe_rw_jit"` in its
`image_options`:

1. **The request taps itself.** A line that names a tap directory (`tap=<dir> cold=8`, optionally `taplayer=<n>`)
   keeps the last 256 rows of that layer's FFN input - by default the second-to-last layer, the one the prefill
   booster on the spare card reads - and writes them as `h_pre-<seq>.npy` (`<f2`, `[rows, dim]`, through a `.tmp`
   name and a rename, so nobody reads half a tensor). Its own `TAP <seq> pre=... pre_rows=... dim=... layer=...
   cold=<l:e,...>` line names the K `(layer, expert)` pairs the routing tally fired least often. `READY` carries
   `tap` when the build can do this; a request that names no directory pays nothing at all for the possibility, and
   the tap adds no kernel to the answer.
2. **The growing starts beside the thinking.** The moment the `pre=` line lands - long before the reply is finished -
   the turn takes the spare card with `l2_demote` and starts a standing worker of its own: one `status` line to ask
   whether anybody is there, then `pre_evolve`. xmoe_rw loads CLIP alone and grows the clone bank, its router bias
   and the condition bridge towards CLIP's own conditions, while the two cards that answer the chat finish the
   answer. Nothing is unloaded, and the answer streams as it always did. One process per turn: the loop holds one
   session, and handing a second request the first one's drawer would draw a picture out of somebody else's growth.
3. **The answer decides.** `draw: true` sends `finalize_and_render` with the reply's own hidden states
   (`h_post-<seq>.npy`) and the settled prompt: a few finishing steps, CLIP freed straight away, then the UNet and
   VAE drawn without ever loading CLIP. `draw: false`, a client that hung up, or a failure sends `abort` instead.
   Every way out ends in a `finally:` that hands the card back with `POST /v1/l2/promote`, retried - one
   demote-promote round trip per turn, the chat answering the whole time.
   A background walk that let go of the card because this picture arrived (`cutoff_reason=render_arrived`) asks for
   nothing on its way out: the room belongs to the draw, and only the draw's own hand-back moves the banks (above).

A state directory nobody grew yet has no teacher pairs to learn from, so the turn first asks the model for six
drawing prompts of its own - one token of answer, sent after the card is taken, never in the middle of a move -
unless `images.xmoe_rw_bootstrap_prompts` owns them.

A turn may also land one revised expert on the tier itself, and these are the knobs for it.  `images.xmoe_rw_cow_bake`
is the switch, off by every spelling; `xmoe_rw_cow_bake_max_seats` (1) is how many `(layer, expert)` seats one turn
may rewrite, and `xmoe_rw_cow_bake_cos_min` (0.90) the reconstruction cosine a packed row must clear before the
engine is ever asked to hold it.  Two places have to be named, because guessing either one lands a row in a codebook
the card does not have: `xmoe_rw_strata_tools_dir`, where this repo's own `tools/` sits and the desk packer
`l3_cow_pack.py` runs from, and `xmoe_rw_cow_bake_ledger`, the `packs/<kind>/native_experts.txt` that is the only
record of each layer's real `gu_type` / `dn_type` - a layer whose `ffn_down_exps` is `Q2_0` has no seat the loader
can cut by 32-value blocks, and is skipped in that loader's own words.  `xmoe_rw_distill_lock_path` names the growth
loop's `loop.lock`, so a bake and the 30-minute idle loop never rewrite the tier at once: a loop that is holding it
costs the turn its bake, never its picture.  All of them reach the worker as `XMOE_RW_<NAME>`, and every one is read
strictly after the banks came home - the bake writes only in the window that
`images.xmoe_rw_promote_mode: "empty"` opens, because the engine takes a copy-on-write revision on a quiet boundary
and nowhere else: `POST /v1/l3/cow` answers 409 while a bank is still leased out, and says it pins no revised rows
when the engine runs with `FNX_L3_COW_MIB=0`.  A `restore` handback therefore declines to bake at all - those seats
are already full of the bytes that were borrowed - and a seat that did land can be handed back through the same door
(`action=revert row="card:layer:expert"`), which is what a walk that ships some other payload owes the model.

The answer's `strata_image` says how the picture grew: `synthesis_mode` (`bootstrap`, `evolve` or
`direct_clip_free`), `clip_skipped`, `teacher_blend`, `eval_cos`, `rw_version`, `cold_slots_used`, the three stage
timings and `overlapped_with_think`. The page prints them as one line of text under the picture
(`JIT evolve (while thinking, cos=0.94, blend=0.00, v3)`). A turn that never started early - no tap line, no word
that sounds like a request for a picture - draws after the verdict through a standing worker all its own, asked the
same three questions in the same order, so the switch either way draws from the model rather than from CLIP.  The
one-shot form (`--request <file>`, one `oneshot` command, process exits) is not started for it any more: it answers
that one command and nothing else, so the growth that happens inside it is invisible and the figures beside the
picture would be nobody's.  `xmoe_rw_idle_exit_s` is the worker's own clock for a server that went away mid-turn: it
ends the process and frees the spare card without waiting for somebody to notice.

## History / older measurements

> **Measured on:** seconds per image through the API, Q8_0, 8 steps, one `sd-cli` process per image with loading
> included. Strata version not recorded.

| GPU | Backend | 1024x1024 | 512x512 |
| --- | --- | --- | --- |
| RTX A4000 16 GB | CUDA | 27 s | 8.8 s |
| Radeon 780M (iGPU) | HIP | 131 s | 29 s |
| Radeon 780M (iGPU) | Vulkan | 179 s | 43 s |

On the 780M, HIP is faster but runs through the ROCm path whose queue evictions reset this GPU on the firmware tested
(a driver or firmware defect, not this feature; no reset was seen in these image runs). Vulkan is setup's default
there. `--image-backend hip` picks HIP.
