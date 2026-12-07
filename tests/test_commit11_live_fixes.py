"""Commit 11: the three defects the first live 8002 run (run5) actually produced.

The tier side passed run5 end to end; the render side did not.  Each defect is
pinned here with no GPU at all:

* **``--block-streaming`` must never bulk-load the core.**  The machine run put
  the whole bf16 UNet (~5.1 GiB) on the 5070 *before* the sliding window opened,
  so the 4.53 GiB a ``partial`` demote had just freed was already committed:
  ``CUDA out of memory`` at 4.36 GiB, inside ``load_sdxl_unet_only``.  The CLI
  now asks for ``cpu`` for a streaming core (:func:`l2_tier_cli.core_build_device`)
  and the residency controller sweeps the host copy away under ``--l4-clean-drop``;
* **an aborted load may not hold the card.**  ``load_sdxl_unet_only`` fills
  ``rows`` tensor by tensor, and the traceback of the OOM on its way out kept
  that frame -- with the half-loaded core inside it -- alive: the lease then
  promoted against a card reporting 58 MiB free and lost all three attempts,
  while a manual promote after the process died took 334 ms.  The loader clears
  what it reserved before re-raising, and both CLIs drop their own references
  before ``__exit__`` reaches the promote;
* **``JFL_SUBMODEL_PATH`` had to reach the RW pipeline too.**  It read only
  ``--checkpoint``, so a run launched with the knob alone stopped with exit code
  2; it now shares ``generate_e2e_image``'s contract, and the checkpoint is
  resolved *before* any bank is demoted.

Every CUDA statement above is about the *device string* a caller asked for: the
suite runs under ``CUDA_VISIBLE_DEVICES=""``, so nothing here ever touches a card.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import io
import json
import os
import sys
import tempfile
import unittest
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "experiments" / "comfy_bridge"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch  # noqa: E402

import generate_e2e_image as e2e  # noqa: E402
import l2_tier_cli as T  # noqa: E402
import verify_illustrious_integration as I  # noqa: E402
import verify_rw_pipeline as rw  # noqa: E402
from xmoe_rw import llm_client  # noqa: E402
from xmoe_rw.loaders import sdxl_runtime as R  # noqa: E402

MIB = 1024 * 1024
FIXTURE = {"channels": (8, 16), "context_dim": 24, "depth": 1, "seed": 4242}
BASE = "http://127.0.0.1:9"


def tier_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse only the tier flags, so every other default stays untouched."""
    parser = argparse.ArgumentParser()
    T.add_tier_args(parser)
    return parser.parse_args(argv or [])


def tier_status(state: str, free_mib: float, *, ok: bool = True, status: int = 200,
                error: Optional[str] = None) -> Dict[str, Any]:
    """One ``/v1/l2/*`` answer in the shape ``llm_client`` expects."""
    return {
        "ok": bool(ok),
        "status": int(status),
        "error": error,
        "elapsed_ms": 1.0,
        "body": {
            "enabled": True,
            "state": str(state),
            "tier_gpu": 2,
            "tier_free_mib": float(free_mib),
            "bank_mib": 128,
            "banks_total": 45,
            "banks_active": 45,
            "banks_demoted": 0,
            "l2_pf_active": state == "active",
            "demoted_experts": 0,
            "freed_vram_bytes": 0,
            "ram_delta_bytes": 0,
        },
    }


class ScriptedTransport:
    """A stand-in tier: each route answers from a queue and logs the call."""

    def __init__(self, answers: Dict[str, List[Dict[str, Any]]]) -> None:
        self.answers = {route: list(rows) for route, rows in answers.items()}
        self.calls: List[Dict[str, Any]] = []

    def __call__(self, url: str, payload: Optional[Dict[str, Any]] = None,
                 timeout: Optional[float] = None,
                 method: Optional[str] = None) -> Dict[str, Any]:
        route = url.split("127.0.0.1:9")[-1]
        self.calls.append({"route": route, "payload": payload, "method": method})
        queue = self.answers.get(route) or []
        if not queue:
            return tier_status("active", 2100.0, ok=False, status=500,
                               error=f"{route} exhausted")
        return queue.pop(0) if len(queue) > 1 else queue[0]

    @property
    def routes(self) -> List[str]:
        return [row["route"] for row in self.calls]


# --------------------------------------------------------------------------- #
# fix 1 -- a streaming core is built on the host, never on the card
# --------------------------------------------------------------------------- #
class CoreBuildDeviceTests(unittest.TestCase):
    """``--block-streaming`` owns the card block by block, so the core starts on CPU."""

    def test_a_streaming_core_is_built_on_the_host(self) -> None:
        for device in ("cuda", "cuda:0", "cuda:2"):
            args = argparse.Namespace(block_streaming=True, device=device)
            self.assertEqual(T.core_build_device(args), "cpu", device)

    def test_full_residency_keeps_the_callers_device(self) -> None:
        # the pre-Commit-8 path is the one that must not change a single bit
        for device in ("cuda", "cuda:0"):
            args = argparse.Namespace(block_streaming=False, device=device)
            self.assertEqual(T.core_build_device(args), device)
        # a host run is unaffected, with the flag or without it
        self.assertEqual(T.core_build_device(argparse.Namespace(block_streaming=True, device="cpu")), "cpu")
        self.assertEqual(T.core_build_device(argparse.Namespace(block_streaming=False, device="cpu")), "cpu")

    def test_the_explicit_device_argument_follows_the_same_rule(self) -> None:
        streaming = argparse.Namespace(block_streaming=True)
        self.assertEqual(T.core_build_device(streaming, device="cuda:1"), "cpu")
        self.assertEqual(T.core_build_device(streaming, device="cpu"), "cpu")
        resident = argparse.Namespace(block_streaming=False)
        self.assertEqual(T.core_build_device(resident, device="cuda:1"), "cuda:1")

    # -- the CLI itself, with the loader replaced by a recording double -------
    def _load_kwargs(self, argv: List[str]) -> Dict[str, Any]:
        """Run the CLI until it asks for the core, then abort like an OOM would."""
        seen: List[Dict[str, Any]] = []

        def recorder(_path: Any, **kwargs: Any) -> Any:
            seen.append(dict(kwargs))
            raise MemoryError("simulated out-of-memory while filling the core")

        buffer = io.StringIO()
        with mock.patch.object(R, "load_sdxl_unet_only", recorder):
            with contextlib.redirect_stdout(buffer):
                with self.assertRaises(MemoryError):
                    e2e.main(argv)
        self.assertEqual(len(seen), 1, "the CLI never asked for the core")
        return seen[0]

    def test_the_cli_never_bulk_loads_a_streaming_core(self) -> None:
        kwargs = self._load_kwargs(
            [
                "--dry-run", "--device", "cuda", "--block-streaming",
                "--window-mib", "3000", "--prefetch", "2", "--l4-clean-drop",
                "--steps", "3", "--prompt", "1girl, test",
            ]
        )
        self.assertEqual(kwargs.get("device"), "cpu", kwargs)

    def test_the_cli_still_uses_the_card_without_the_flag(self) -> None:
        kwargs = self._load_kwargs(
            ["--dry-run", "--device", "cuda", "--steps", "3", "--prompt", "1girl, test"]
        )
        self.assertEqual(kwargs.get("device"), "cuda", kwargs)


class RegistrationSweepTests(unittest.TestCase):
    """With ``--l4-clean-drop`` the host copy is handed back the moment the window opens."""

    checkpoint: Path = Path(".")
    header: Any = None
    refs: Any = None
    resident: Any = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="xmoe_c11_sweep_"))
        fixture = R.write_synthetic_sdxl(cls.tmp / "core.safetensors", **FIXTURE)
        cls.checkpoint = Path(fixture["path"])
        cls.header = R.open_header(cls.checkpoint)
        cls.refs = T.source_refs(cls.checkpoint, header=cls.header, component="unet")
        cls.resident = R.load_sdxl_unet_only(
            cls.checkpoint, header=cls.header, device="cpu", dtype=torch.float32
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.resident = None
        gc.collect()
        import shutil

        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _inputs(self, seed: int = 11) -> Tuple[Any, Any, Any, Dict[str, Any]]:
        gen = torch.Generator().manual_seed(seed)
        sample = torch.randn(1, 4, 8, 8, generator=gen)
        ctx = torch.randn(1, 77, int(self.resident.spec.ctx_dim), generator=gen) * 0.1
        added = {
            "text_embeds": torch.randn(1, R.POOLED_DIM, generator=gen) * 0.1,
            "time_ids": torch.randn(1, R.TIME_IDS_DIM, generator=gen) * 0.1,
        }
        return sample, torch.tensor([1.0]), ctx, added

    def test_the_sweep_releases_the_host_copy_and_reports_it(self) -> None:
        handle = R.load_sdxl_unet_only(
            self.checkpoint, header=self.header, device="cpu", dtype=torch.float32
        )
        controller, scheduler, registration = T.open_residency(
            tier_args(["--block-streaming", "--l4-clean-drop"]), handle.model,
            device="cpu", refs=self.refs, clean_drop=True,
        )
        self.assertGreaterEqual(int(registration["registered_drops"]), 1, registration)
        self.assertGreater(int(registration["registered_drop_bytes"]), 0, registration)
        self.assertEqual(registration["core_build_device"], "cpu", registration)
        stats = controller.stats()
        self.assertEqual(int(stats["clean_drops"]), int(registration["registered_drops"]), stats)
        self.assertEqual(int(stats["resident_blocks"]), 0, stats)
        # the target here is the host, so what came back is RAM, not VRAM: an
        # accounting bug in the other direction would claim VRAM that never existed
        ledger = stats["l4"]
        self.assertEqual(int(ledger["ram_release_bytes"]), int(registration["registered_drop_bytes"]), ledger)
        self.assertEqual(int(ledger["vram_release_bytes"]), 0, ledger)
        self.assertEqual(int(ledger["disk_write_bytes"]), 0, ledger)
        self.assertEqual(int(ledger["spill_file_writes"]), 0, ledger)
        self.assertEqual(int(stats["l3_stash_moves"]), 0, stats)
        self.assertTrue(bool(stats["l4_invariants_ok"]), stats)
        self.assertEqual(list(stats["violations"]), [], stats)
        self.assertLess(int(stats["resident_bytes"]), int(stats["blocks_total_bytes"]), stats)
        self.assertEqual(int(scheduler.block_schedule()["l1_intrusions"]), 0)

    def test_the_sweep_still_draws_the_same_picture(self) -> None:
        # every dropped block comes back by re-reading its own byte range, so a
        # swept core must produce the reference output bit for bit, twice over
        handle = R.load_sdxl_unet_only(
            self.checkpoint, header=self.header, device="cpu", dtype=torch.float32
        )
        T.open_residency(
            tier_args(["--block-streaming", "--l4-clean-drop"]), handle.model,
            device="cpu", refs=self.refs, clean_drop=True,
        )
        sample, timestep, ctx, added = self._inputs()
        with torch.no_grad():
            reference = self.resident.model(sample, timestep, ctx, added)
            first = handle.model(sample, timestep, ctx, added)
            second = handle.model(sample, timestep, ctx, added)
        self.assertTrue(torch.equal(reference, first), "swept core pass 1")
        self.assertTrue(torch.equal(reference, second), "swept core pass 2")

    def test_the_sweep_runs_even_while_a_graph_is_enabled(self) -> None:
        # ``_droppable`` refuses while grad is live because a running block's
        # activations point at its own weights; at registration nothing has run,
        # so the sweep wraps itself in no_grad -- without that it dropped 0 blocks
        # and the whole core stayed in host RAM
        handle = R.load_sdxl_unet_only(
            self.checkpoint, header=self.header, device="cpu", dtype=torch.float32
        )
        with torch.enable_grad():
            _, _, registration = T.open_residency(
                tier_args(["--block-streaming", "--l4-clean-drop"]), handle.model,
                device="cpu", refs=self.refs, clean_drop=True,
            )
        self.assertGreaterEqual(int(registration["registered_drops"]), 1, registration)
        self.assertGreater(float(registration["registered_drop_mib"]), 0.0, registration)

    def test_a_stash_window_sweeps_nothing(self) -> None:
        # no page table, no provenance: dropping there would lose bytes, so the
        # core stays in host RAM exactly as it did before Commit 8
        handle = R.load_sdxl_unet_only(
            self.checkpoint, header=self.header, device="cpu", dtype=torch.float32
        )
        controller, _, registration = T.open_residency(
            tier_args(["--block-streaming"]), handle.model,
            device="cpu", refs=self.refs, clean_drop=False,
        )
        self.assertEqual(int(registration["registered_drops"]), 0, registration)
        self.assertEqual(int(registration["registered_drop_bytes"]), 0, registration)
        stats = controller.stats()
        self.assertEqual(stats["drop_mode"], "l3_stash", stats)
        self.assertEqual(int(stats["clean_drops"]), 0, stats)
        self.assertFalse(any(p.is_meta for p in handle.model.parameters()))


# --------------------------------------------------------------------------- #
# fix 2 -- a half-loaded core must not stay on the card
# --------------------------------------------------------------------------- #
class AbortedLoadTests(unittest.TestCase):
    """The loader gives its partial rows back before the error leaves the frame."""

    checkpoint: Path = Path(".")
    header: Any = None
    shapes: Dict[str, Tuple[int, ...]] = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="xmoe_c11_rows_"))
        fixture = R.write_synthetic_sdxl(cls.tmp / "core.safetensors", **FIXTURE)
        cls.checkpoint = Path(fixture["path"])
        cls.header = R.open_header(cls.checkpoint)
        cls.shapes = {entry.name: tuple(entry.shape) for entry in cls.header.tensors}
        cls.unet_names = sorted(
            name for name in cls.shapes if R.classify_component(name) == "unet"
        )
        cls.vae_names = sorted(
            name for name in cls.shapes if R.classify_component(name) == "vae"
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.header = None
        gc.collect()
        import shutil

        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _reader(self, fail_after: int) -> tuple[Any, List[weakref.ref], Dict[str, int]]:
        """``safe_open`` handing out real tensors, then raising like an OOM does."""

        alive: List[weakref.ref] = []
        state = {"handed": 0}

        class FailingReader:
            def __enter__(self) -> "FailingReader":
                return self

            def __exit__(self, *_exc: Any) -> bool:
                return False

            def get_tensor(self, name: str) -> torch.Tensor:
                if state["handed"] >= fail_after:
                    raise MemoryError("simulated out-of-memory while filling the core")
                tensor = torch.zeros(self_shapes[name], dtype=torch.float16)
                alive.append(weakref.ref(tensor))
                state["handed"] += 1
                return tensor

        self_shapes = self.shapes
        return FailingReader, alive, state

    @staticmethod
    def _live(alive: List[weakref.ref]) -> int:
        return sum(1 for ref in alive if ref() is not None)

    def _abort(self, loader: Any, fail_after: int) -> Tuple[List[weakref.ref], List[BaseException]]:
        reader, alive, state = self._reader(fail_after)
        caught: List[BaseException] = []
        with mock.patch.object(R, "safe_open", lambda *args, **kwargs: reader()):
            try:
                loader()
            except BaseException as exc:  # noqa: BLE001 - the point of the test
                caught.append(exc)
        self.assertEqual(len(caught), 1, "the reader never failed")
        self.assertGreater(state["handed"], 0, "nothing was reserved before the failure")
        return alive, caught

    def test_an_aborted_unet_load_gives_its_rows_back(self) -> None:
        alive, caught = self._abort(
            lambda: R.load_sdxl_unet_only(
                self.checkpoint, header=self.header, device="cpu", dtype=torch.float16
            ),
            3,
        )
        # the exception is still held by ``caught``: its traceback keeps the
        # loader's frame alive, which is the situation on the machine run
        traceback = caught[0].__traceback__
        self.assertIsNotNone(traceback)
        self.assertEqual(self._live(alive), 0, "a half-loaded core outlived the loader")
        gc.collect()
        self.assertEqual(self._live(alive), 0, "the partial rows were never freed")

    def test_an_aborted_vae_load_gives_its_rows_back(self) -> None:
        alive, _ = self._abort(
            lambda: R.load_sdxl_vae_only(
                self.checkpoint, header=self.header, device="cpu",
                dtype=torch.float16, backend="mapping",
            ),
            4,
        )
        self.assertEqual(self._live(alive), 0, "a half-read VAE outlived the reader")
        gc.collect()
        self.assertEqual(self._live(alive), 0, "the partial VAE rows were never freed")

    def test_a_successful_load_still_returns_its_rows(self) -> None:
        # the clear is an error path only: a full read has to keep everything
        handle = R.load_sdxl_vae_only(
            self.checkpoint, header=self.header, device="cpu",
            dtype=torch.float16, backend="mapping",
        )
        self.assertGreater(int(handle.n_tensors), 0)
        self.assertEqual(int(handle.n_tensors), len(self.vae_names))
        self.assertEqual(handle.rows and len(handle.rows), len(self.vae_names))


# --------------------------------------------------------------------------- #
# fix 2 (client side) -- the promote runs only after the card was let go
# --------------------------------------------------------------------------- #
class PromoteFreesTheCardFirstTests(unittest.TestCase):
    """A promote is a ``cudaMalloc`` on the server: it needs our bytes back first."""

    def test_the_free_runs_before_the_first_attempt_and_every_retry(self) -> None:
        transport = ScriptedTransport({
            "/v1/l2/promote": [
                tier_status("demoted_l3", 58.0, ok=False, status=503, error="no room"),
                tier_status("demoted_l3", 60.0, ok=False, status=503, error="no room"),
                tier_status("active", 2100.0),
            ]
        })
        seen: List[int] = []
        answer = llm_client.l2_promote(
            BASE, transport=transport, attempts=3, retry_backoff=0.0,
            free_memory=lambda: seen.append(len(transport.calls)),
        )
        # 0 -> before the first POST, 1 -> before the first retry, 2 -> before the
        # second: retrying without releasing the card again would fail the same way
        self.assertEqual(seen, [0, 1, 2], answer)
        self.assertEqual(int(answer["attempt_count"]), 3, answer)
        self.assertEqual(int(answer["free_memory_calls"]), 3, answer)
        self.assertTrue(bool(answer["ok"]), answer)

    def test_no_hook_means_no_extra_calls(self) -> None:
        transport = ScriptedTransport({"/v1/l2/promote": [tier_status("active", 2100.0)]})
        answer = llm_client.l2_promote(BASE, transport=transport, retry_backoff=0.0)
        self.assertEqual(int(answer["free_memory_calls"]), 0, answer)
        self.assertEqual(transport.routes, ["/v1/l2/promote"])

    def test_a_failing_hook_never_costs_the_promote(self) -> None:
        def angry() -> None:
            raise RuntimeError("the collector exploded")

        transport = ScriptedTransport({"/v1/l2/promote": [tier_status("active", 2100.0)]})
        answer = llm_client.l2_promote(BASE, transport=transport, free_memory=angry,
                                       retry_backoff=0.0)
        self.assertTrue(bool(answer["ok"]), answer)
        self.assertEqual(int(answer["free_memory_calls"]), 0, answer)

    def test_the_lease_frees_the_card_before_the_promote(self) -> None:
        transport = ScriptedTransport({
            "/v1/l2/status": [tier_status("active", 1913.0)],
            "/v1/l2/demote": [tier_status("partial_l3", 4594.0)],
            "/v1/l2/promote": [tier_status("active", 1906.0)],
        })
        seen: List[int] = []
        hook = lambda: seen.append(len(transport.calls))  # noqa: E731
        with mock.patch.object(llm_client, "free_device_memory", hook):
            lease = llm_client.L2DemoteLease(
                BASE, mode="partial", transport=transport, handle_signals=False
            )
            with lease:
                pass
        self.assertEqual(transport.routes, ["/v1/l2/status", "/v1/l2/demote", "/v1/l2/promote"])
        self.assertGreaterEqual(len(seen), 1, "the promote ran without freeing first")
        self.assertEqual(seen[0], 2, f"the free must precede the promote call: {seen}")
        self.assertTrue(bool(lease.record.acquired), lease.record.as_dict())

    def test_free_device_memory_cleared_a_visible_card(self) -> None:
        calls: List[str] = []

        class _Cuda:
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def empty_cache() -> None:
                calls.append("empty_cache")

        class _Torch:
            cuda = _Cuda()

        with mock.patch.dict(sys.modules, {"torch": _Torch()}):
            row = llm_client.free_device_memory()
        self.assertEqual(calls, ["empty_cache"], row)
        self.assertTrue(bool(row["collected"]), row)
        self.assertTrue(bool(row["empty_cache"]), row)

    def test_free_device_memory_survives_a_broken_or_absent_torch(self) -> None:
        class _BrokenCuda:
            @staticmethod
            def is_available() -> bool:
                raise RuntimeError("no driver")

        class _Torch:
            cuda = _BrokenCuda()

        with mock.patch.dict(sys.modules, {"torch": _Torch()}):
            row = llm_client.free_device_memory()
        self.assertTrue(bool(row["collected"]), row)
        self.assertFalse(bool(row["empty_cache"]), row)
        # an LLM-only process never imports torch: it must stay that way
        with mock.patch.dict(sys.modules, {"torch": None}):
            row = llm_client.free_device_memory()
        self.assertTrue(bool(row["collected"]), row)
        self.assertFalse(bool(row["empty_cache"]), row)


# --------------------------------------------------------------------------- #
# fix 3 -- the RW pipeline reads the same knob as every other tool
# --------------------------------------------------------------------------- #
class CheckpointFromTheEnvironmentTests(unittest.TestCase):
    """``--checkpoint`` alone was not enough: ``JFL_SUBMODEL_PATH`` had to work too."""

    def test_the_parser_defaults_to_the_knob(self) -> None:
        with mock.patch.dict(os.environ, {I.DEFAULT_ENV: "somewhere/core.safetensors"}):
            self.assertEqual(rw.build_parser().parse_args([]).checkpoint, "somewhere/core.safetensors")
            self.assertEqual(
                rw.build_parser().parse_args(["--checkpoint", "explicit.safetensors"]).checkpoint,
                "explicit.safetensors",
            )
        with mock.patch.dict(os.environ, {I.DEFAULT_ENV: ""}):
            self.assertEqual(rw.build_parser().parse_args([]).checkpoint, "")

    def _gate_args(self, transport: ScriptedTransport) -> argparse.Namespace:
        args = rw.build_parser().parse_args(
            ["--allow-full-gpu", "--device", "cuda", "--l2-demote", "full",
             "--llm-url", BASE]
        )
        # the two seams a live run gets from the machine: an answer for the tier,
        # and a free-VRAM reading the gate has to accept without a CUDA device
        args.tier_transport = transport
        args.free_vram_override_mib = 9000.0
        return args

    def test_a_missing_checkpoint_refuses_before_any_demote(self) -> None:
        # an empty knob behaves exactly like an unset one
        transport = ScriptedTransport({})
        with mock.patch.dict(os.environ, {I.DEFAULT_ENV: ""}):
            report, code = rw.run(self._gate_args(transport))
        self.assertEqual(code, rw.EXIT_ARGS, report)
        self.assertTrue(
            any(I.DEFAULT_ENV in str(item) for item in report["problems"]),
            report["problems"],
        )
        self.assertEqual(transport.routes, [], "a run with no checkpoint demoted the tier anyway")

    def test_the_knob_reaches_the_checkpoint_gate(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="xmoe_c11_env_"))
        try:
            wanted = tmp / "from-the-knob.safetensors"
            transport = ScriptedTransport({})
            with mock.patch.dict(os.environ, {I.DEFAULT_ENV: str(wanted)}):
                report, code = rw.run(self._gate_args(transport))
            self.assertEqual(code, rw.EXIT_ARGS, report)
            # the file name can only appear if the environment path was resolved
            self.assertTrue(
                any("from-the-knob.safetensors" in str(item) for item in report["problems"]),
                report["problems"],
            )
            self.assertEqual(transport.routes, [], "the tier was demoted before the path was checked")
        finally:
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)

    def test_a_real_checkpoint_named_by_the_knob_gets_audited(self) -> None:
        # the same run, now with a file that exists: the gate is behind it, so the
        # audit stage -- not the argument check -- is what answers
        tmp = Path(tempfile.mkdtemp(prefix="xmoe_c11_env2_"))
        try:
            fixture = R.write_synthetic_sdxl(tmp / "core.safetensors", **FIXTURE)
            transport = ScriptedTransport({
                "/v1/l2/status": [tier_status("active", 1913.0)],
                "/v1/l2/demote": [tier_status("demoted_l3", 9200.0, ok=False, status=503)],
                "/v1/l2/promote": [tier_status("active", 1906.0)],
            })
            with mock.patch.dict(os.environ, {I.DEFAULT_ENV: str(fixture["path"])}):
                report, code = rw.run(self._gate_args(transport))
            self.assertEqual(report.get("checkpoint"), "core.safetensors", report)
            self.assertIn("audit", [row["stage"] for row in report["stages"]], report)
            self.assertEqual(code, rw.EXIT_VERIFY, report)
            self.assertEqual(
                transport.routes, ["/v1/l2/status", "/v1/l2/demote", "/v1/l2/promote"], report
            )
        finally:
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
