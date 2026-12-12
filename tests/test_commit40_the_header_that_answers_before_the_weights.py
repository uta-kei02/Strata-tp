"""Answer "can this file do the job?" from the wrapper, and bridge it by shape.

Two things were missing before this commit, and both of them cost the vessel
time it cannot borrow back:

* deciding which weight file answers a turn meant *loading* weight files.  On a
  spinning disk that is seconds per candidate, and on a card that is already
  nine-tenths full it is the refusal the 8002 rerun actually hit.  So the first
  question is now answered from the header alone -- tensor names, dtype mixture,
  name-prefix groups, declared payload, mtime -- and a file whose ``size`` and
  ``mtime_ns`` have not moved is never read again, which is what keeps a HDD
  asleep between turns;
* every bridge question was told in image words.  A codec checkpoint, a future
  modality, or simply a differently-shaped matrix tree could not be asked at all
  without a new branch of code that happened to know that family exists.

So the contract is three calls and one version number -- ``inspect_match``,
``extract_teacher``, ``synthesize_output`` under
``MODALITY_ADAPTER_API_VERSION`` -- and the matcher scores structure, never a
model name.  Both halves are proven below with a synthetic matrix file and a
synthetic convolutional file: one intent, one contract, the same three steps, no
list of modalities anywhere in the code.

Everything here is CPU-only and reads a few hundred bytes per file; the byte
count is part of the test, not an implementation detail.
"""

from __future__ import annotations

import builtins
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tools", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch

from xmoe_rw import header_catalog as HC
from xmoe_rw import modality_contract as MC
from xmoe_rw.loaders.gguf_slice import GGML_TYPES, write_gguf
from xmoe_rw.loaders.safetensors_slice import write_safetensors

#: the f16 ggml type id, looked up rather than written down by hand
F16 = [gid for gid, (name, _blk, _bytes) in GGML_TYPES.items() if name == "F16"][0]

IMAGE_NAME = "vision-diffuser.safetensors"
AUDIO_NAME = "speech-codec.gguf"
#: a matrix-shaped tree: one family's possible weight layout
IMAGE_TENSORS: Dict[str, Tuple[int, ...]] = {
    "blocks.0.q.weight": (64, 64),
    "blocks.1.q.weight": (128, 64),
    "time_emb.weight": (32, 128),
    "out.weight": (4, 128),
}
#: a convolutional tree: another modality, and no code path changes for it
AUDIO_TENSORS: Dict[str, Tuple[int, ...]] = {
    "enc.conv.weight": (16, 8),
    "enc.proj.weight": (32, 16),
    "dec.proj.weight": (16, 32),
}
#: bytes the image file's weight blob occupies, pinned so the byte-count test
#: cannot quietly pass by shrinking the fixture
IMAGE_PAYLOAD_BYTES = 67584


def _elements(shape: Sequence[int]) -> int:
    total = 1
    for dim in shape:
        total *= int(dim)
    return total


def write_image(path: Path, tensors: "Mapping[str, Sequence[int]] | None" = None,
                *, fill: int = 1) -> Path:
    """A synthetic matrix file; ``fill`` changes bytes without changing structure."""
    chosen = dict(tensors if tensors is not None else IMAGE_TENSORS)
    rows = {
        name: ("F32", tuple(shape), bytes((fill,)) * (4 * _elements(shape)))
        for name, shape in chosen.items()
    }
    return write_safetensors(path, rows, metadata={"format": "pt"})


def write_audio(path: Path) -> Path:
    """A synthetic convolutional file: same writer spirit, different modality."""
    return write_gguf(
        path,
        {"general.architecture": "codec", "general.name": "synthetic codec"},
        [
            (name, tuple(shape), F16, bytes((index,)) * (2 * _elements(shape)))
            for index, (name, shape) in enumerate(AUDIO_TENSORS.items())
        ],
    )


def build_tree(root: Path) -> Dict[str, Path]:
    """Two readable models, one lie, one truncation -- four rows, two honest."""
    out: Dict[str, Path] = {}
    out["image"] = write_image(root / IMAGE_NAME)
    out["audio"] = write_audio(root / AUDIO_NAME)
    broken = root / "broken.safetensors"
    broken.write_bytes(b"\x05\x00not a header at all")
    out["broken"] = broken
    raw = out["image"].read_bytes()
    header_len = int.from_bytes(raw[:8], "little")
    truncated = root / "truncated.safetensors"
    truncated.write_bytes(raw[: 8 + header_len])
    out["truncated"] = truncated
    return out


class CountingOpener:
    """Stand in for ``open`` and count the bytes that actually left the disk."""

    def __init__(self) -> None:
        self.counts: Dict[str, int] = {}
        self.paths: List[str] = []
        self._real = builtins.open

    def __call__(self, file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        handle = self._real(file, mode, *args, **kwargs)
        key = str(file)
        self.paths.append(key)
        if "b" not in str(mode):
            return handle
        counts = self.counts

        class Wrapped:
            def read(self, size: int = -1) -> bytes:
                data = handle.read(size)
                if data:
                    counts[key] = int(counts.get(key, 0)) + len(data)
                return data

            def __getattr__(self, item: str) -> Any:
                return getattr(handle, item)

            def __enter__(self) -> "Wrapped":
                return self

            def __exit__(self, *exc: Any) -> bool:
                handle.close()
                return False

        return Wrapped()


def good_contract_llm(messages: Sequence[Mapping[str, str]], stats: Any = None) -> str:
    """A model that answers with the reference bridge, fenced the way a chat reply is."""
    if stats is not None:
        stats["finish_reason"] = "stop"
    return "```python\n" + MC.BUILTIN_CONTRACT + "\n```"


def half_contract_llm(messages: Sequence[Mapping[str, str]], stats: Any = None) -> str:
    """A model that writes one hook and forgets the other two."""
    return "```python\ndef inspect_match(header):\n    return {}\n```"


# --------------------------------------------------------------------------- #
# 1. the header, and nothing else
# --------------------------------------------------------------------------- #
class HeaderOnlyTest(unittest.TestCase):
    """A catalogue row costs a few hundred bytes, never the weights."""

    def setUp(self) -> None:
        root = Path(tempfile.mkdtemp(prefix="xmoe-c40-header-"))
        self.addCleanup(shutil.rmtree, root, True)
        self.root = root
        self.files = build_tree(root)

    def test_a_header_read_never_walks_the_weight_blob(self) -> None:
        for key, payload in (("image", IMAGE_PAYLOAD_BYTES), ("audio", 2304)):
            path = self.files[key]
            size = path.stat().st_size
            opener = CountingOpener()
            with mock.patch.object(builtins, "open", opener):
                row = HC.read_header_row(path)
            self.assertEqual("", row["error"], msg=key)
            self.assertNotIn(
                "tensors", row,
                msg="a catalogue row that carries shapes is a catalogue that grows "
                    "into the checkpoint it describes",
            )
            read = int(opener.counts.get(str(path), 0))
            self.assertLess(read, size, msg=key)
            self.assertGreaterEqual(
                size - read, payload,
                msg=f"{key}: {read} bytes read left no room for the {payload} B blob",
            )

    def test_a_safetensors_header_read_stops_exactly_at_the_blob(self) -> None:
        path = self.files["image"]
        header_len = int.from_bytes(path.read_bytes()[:8], "little")
        opener = CountingOpener()
        with mock.patch.object(builtins, "open", opener):
            row = HC.read_header_row(path)
        self.assertEqual(8 + header_len, int(opener.counts[str(path)]))
        self.assertEqual(4, row["n_tensors"])
        self.assertEqual(IMAGE_PAYLOAD_BYTES, row["payload_bytes"])
        self.assertEqual(HC.FORMAT_SAFETENSORS, row["format"])
        self.assertEqual(["F32"], sorted(row["dtypes"]))
        self.assertEqual(
            ["blocks.0", "blocks.1", "out.weight", "time_emb.weight"],
            sorted(row["prefixes"]),
        )

    def test_the_shapes_a_bridge_needs_come_from_the_same_few_bytes(self) -> None:
        path = self.files["image"]
        header_len = int.from_bytes(path.read_bytes()[:8], "little")
        opener = CountingOpener()
        with mock.patch.object(builtins, "open", opener):
            rows = MC.header_tensor_rows(path)
        self.assertEqual(8 + header_len, int(opener.counts[str(path)]))
        self.assertEqual(sorted(IMAGE_TENSORS), sorted(str(row["name"]) for row in rows))
        by_name = {str(row["name"]): row for row in rows}
        self.assertEqual([64, 64], by_name["blocks.0.q.weight"]["shape"])
        self.assertEqual("F32", by_name["blocks.0.q.weight"]["dtype"])

    def test_a_lie_where_the_header_should_be_is_a_row_not_a_crash(self) -> None:
        row = HC.read_header_row(self.files["broken"])
        self.assertTrue(str(row["error"]).startswith("header read failed:"))
        self.assertEqual(0, int(row["n_tensors"]))
        self.assertEqual("broken.safetensors", row["name"])

    def test_a_header_that_points_past_the_end_of_the_file_says_so(self) -> None:
        truncated = self.files["truncated"]
        row = HC.read_header_row(truncated)
        self.assertIn("exceeds file size", str(row["error"]))
        self.assertEqual("", row["format"])
        self.assertEqual(0, int(row["payload_bytes"]))
        self.assertEqual(truncated.stat().st_size, int(row["size_bytes"]))

    def test_a_file_that_is_not_a_model_is_named_and_skipped(self) -> None:
        note = self.root / "notes.txt"
        note.write_text("not a checkpoint")
        row = HC.read_header_row(note)
        self.assertIn(".safetensors, .gguf", str(row["error"]))


# --------------------------------------------------------------------------- #
# 2. the cache that keeps the disks asleep
# --------------------------------------------------------------------------- #
class CatalogCacheTest(unittest.TestCase):
    """Nothing is re-read unless its size or mtime disagrees."""

    def setUp(self) -> None:
        root = Path(tempfile.mkdtemp(prefix="xmoe-c40-catalog-"))
        self.addCleanup(shutil.rmtree, root, True)
        self.root = root
        self.files = build_tree(root)
        self.state = root / "state"

    def test_a_still_tree_costs_one_stat_per_file(self) -> None:
        first = HC.build_catalog([self.root], state_dir=self.state)
        again = HC.build_catalog([self.root], state_dir=self.state)
        self.assertEqual(4, int(first["counts"]["files"]))
        self.assertEqual(2, int(first["counts"]["unreadable"]))
        self.assertEqual(0, int(again["counts"]["reread"]))
        self.assertEqual(int(first["counts"]["files"]), int(again["counts"]["reused"]))
        self.assertEqual(
            [dict(row) for row in first["rows"]], [dict(row) for row in again["rows"]]
        )

    def test_a_moved_file_is_the_only_one_re_read(self) -> None:
        HC.build_catalog([self.root], state_dir=self.state)
        audio = self.files["audio"]
        audio.write_bytes(audio.read_bytes())
        third = HC.build_catalog([self.root], state_dir=self.state)
        self.assertEqual(1, int(third["counts"]["reread"]))
        self.assertEqual(3, int(third["counts"]["reused"]))

    def test_the_catalog_lives_in_the_state_dir_and_round_trips(self) -> None:
        built = HC.build_catalog([self.root], state_dir=self.state)
        target = Path(HC.default_catalog_path(self.state))
        self.assertEqual(HC.CATALOG_FILE_NAME, target.name)
        self.assertTrue(target.is_file())
        loaded = HC.load_catalog(target)
        self.assertEqual(HC.CATALOG_API_VERSION, int(loaded["api_version"]))
        self.assertEqual([dict(row) for row in built["rows"]], [dict(row) for row in loaded["rows"]])
        side = self.state / "handy.json"
        HC.save_catalog(built, side)
        self.assertEqual([dict(row) for row in built["rows"]],
                         [dict(row) for row in HC.load_catalog(side)["rows"]])

    def test_a_fingerprint_follows_the_tensor_tree_not_the_shelf(self) -> None:
        image = HC.read_header_row(self.files["image"])
        same_shelf = self.root / "second-copy.safetensors"
        write_image(same_shelf, fill=9)  # different bytes, same tree
        renamed = HC.read_header_row(same_shelf)
        audio = HC.read_header_row(self.files["audio"])
        self.assertEqual(HC.structural_fingerprint(image), HC.structural_fingerprint(renamed))
        self.assertNotEqual(HC.structural_fingerprint(image), HC.structural_fingerprint(audio))

        grown = self.root / "grown.safetensors"
        wider = dict(IMAGE_TENSORS)
        wider["out.weight"] = (8, 128)
        write_image(grown, wider)
        self.assertNotEqual(
            HC.structural_fingerprint(image),
            HC.structural_fingerprint(HC.read_header_row(grown)),
            msg="a different element count is a different bridge",
        )

    def test_a_renamed_file_keeps_the_connection_it_earned(self) -> None:
        built = HC.build_catalog([self.root], state_dir=self.state)
        by_name = {str(row["name"]): row for row in built["rows"]}
        before = HC.structural_fingerprint(by_name[IMAGE_NAME])
        moved = self.root / ("renamed-" + IMAGE_NAME)
        self.files["image"].rename(moved)
        after = HC.build_catalog([self.root], state_dir=self.state)
        found = {str(row["name"]): row for row in after["rows"]}
        self.assertEqual(before, HC.structural_fingerprint(found[moved.name]))


# --------------------------------------------------------------------------- #
# 3. matching: structure decides, reasoning only orders
# --------------------------------------------------------------------------- #
class HeaderMatchTest(unittest.TestCase):
    """One intent finds both modalities; no list of modalities is consulted."""

    def setUp(self) -> None:
        root = Path(tempfile.mkdtemp(prefix="xmoe-c40-match-"))
        self.addCleanup(shutil.rmtree, root, True)
        self.root = root
        self.files = build_tree(root)
        self.catalog = HC.build_catalog([root], state_dir=root / "state")
        self.intent = {
            "modality": "generate",
            "task": "condition",
            "hints": ["weight", "proj", "conv", "codebook"],
            "requirements": {"min_tensors": 2},
        }

    def test_one_intent_ranks_a_matrix_file_and_a_convolutional_file(self) -> None:
        answer = HC.match_models_by_header(self.catalog, self.intent)
        self.assertTrue(answer["ok"], msg=json.dumps(answer["notes"]))
        self.assertEqual(4, int(answer["n_rows"]))
        self.assertEqual(2, int(answer["n_scored"]))
        self.assertEqual(0, int(answer["llm_calls"]))
        self.assertFalse(answer["llm_used"])
        names = [str(row["name"]) for row in answer["candidates"]]
        self.assertEqual([AUDIO_NAME, IMAGE_NAME], names)
        formats = {str(row["format"]) for row in answer["candidates"]}
        self.assertEqual({HC.FORMAT_GGUF, HC.FORMAT_SAFETENSORS}, formats)
        for row in answer["candidates"]:
            self.assertNotIn("/", str(row["name"]))
            self.assertIn("n_tensors", row["structure"])

    def test_the_same_intent_finds_the_only_modality_on_the_shelf(self) -> None:
        for path, name in ((self.files["image"], IMAGE_NAME), (self.files["audio"], AUDIO_NAME)):
            single = {"rows": [row for row in self.catalog["rows"] if str(row["name"]) == name]}
            answer = HC.match_models_by_header(single, self.intent)
            self.assertTrue(answer["ok"])
            self.assertEqual([name], [str(row["name"]) for row in answer["candidates"]])

    def test_a_requirement_nobody_meets_drops_the_shortlist(self) -> None:
        for requirements, wanted in (
            ({"tokens_any": ["codebook"]}, []),
            ({"tokens_any": ["conv"]}, [AUDIO_NAME]),
            ({"tokens_any": ["blocks"]}, [IMAGE_NAME]),
            ({"min_tensors": 99}, []),
        ):
            answer = HC.match_models_by_header(
                self.catalog, {"modality": "generate", "requirements": requirements}
            )
            self.assertEqual(
                wanted, [str(row["name"]) for row in answer["candidates"]],
                msg=json.dumps(requirements),
            )
            self.assertEqual(bool(wanted), bool(answer["ok"]))
            if not wanted:
                self.assertIn("no header in this catalogue met the intent", answer["notes"])

    def test_a_requirement_nobody_understood_is_named_not_silently_dropped(self) -> None:
        answer = HC.match_models_by_header(
            self.catalog,
            {"requirements": {"totally_unknown": 3, "min_tensors": 2}},
        )
        self.assertTrue(answer["ok"])
        joined = " ".join(
            reason for row in answer["candidates"] for reason in row["reasons"]
        )
        self.assertIn("requirement 'totally_unknown' is not understood", joined)

    def test_the_reasoning_model_is_asked_to_order_and_never_to_remember_a_path(self) -> None:
        seen: List[Any] = []

        def flip(messages: Sequence[Mapping[str, str]]) -> str:
            seen.append(messages)
            return json.dumps({"order": [1, 0], "reason": "the smaller tree first"})

        answer = HC.match_models_by_header(self.catalog, self.intent, llm_fn=flip)
        self.assertEqual(1, int(answer["llm_calls"]))
        self.assertTrue(answer["llm_used"])
        self.assertEqual([IMAGE_NAME, AUDIO_NAME],
                         [str(row["name"]) for row in answer["candidates"]])
        brief = json.dumps(seen[0], sort_keys=True)
        self.assertNotIn("/", brief, msg="a path in the brief teaches the model a shelf")
        self.assertNotIn(str(self.root), brief)
        self.assertNotIn("prompt", brief.lower())

    def test_a_model_that_answers_nonsense_costs_nothing_and_says_so(self) -> None:
        structural = HC.match_models_by_header(self.catalog, self.intent)
        babble = HC.match_models_by_header(self.catalog, self.intent,
                                           llm_fn=lambda messages: "not json at all")
        self.assertEqual(1, int(babble["llm_calls"]))
        self.assertFalse(babble["llm_used"])
        self.assertIn(
            "the reasoning model gave no usable order, keeping the structural order",
            babble["notes"],
        )
        self.assertEqual(
            [str(row["name"]) for row in structural["candidates"]],
            [str(row["name"]) for row in babble["candidates"]],
        )
        offline = HC.match_models_by_header(
            self.catalog, self.intent,
            llm_fn=lambda messages: (_ for _ in ()).throw(RuntimeError("no card")),
        )
        self.assertFalse(offline["llm_used"])
        self.assertTrue(any("did not answer" in note for note in offline["notes"]))

    def test_a_capability_intent_that_hands_over_a_string_is_refused(self) -> None:
        with self.assertRaises(HC.HeaderCatalogError):
            HC.CapabilityIntent.from_mapping({"requirements": "conv and proj"})
        intent = HC.CapabilityIntent.from_mapping(
            {"modality": "generate", "hints": ["proj"]}
        )
        self.assertEqual("generate", intent.modality)
        self.assertIn("proj", intent.hints)


# --------------------------------------------------------------------------- #
# 4. the thin contract, told once for every modality
# --------------------------------------------------------------------------- #
class ModalityContractTest(unittest.TestCase):
    """Header in, working bridge out -- and the same three calls for both trees."""

    def setUp(self) -> None:
        root = Path(tempfile.mkdtemp(prefix="xmoe-c40-contract-"))
        self.addCleanup(shutil.rmtree, root, True)
        self.root = root
        self.files = build_tree(root)

    def _model_for(self, header: Mapping[str, Any]) -> Dict[str, Any]:
        gen = torch.Generator().manual_seed(11)
        return {
            "tensors": {
                str(row["name"]): torch.randn(
                    list(row["shape"]), generator=gen, dtype=torch.float32
                )
                for row in list(header.get("tensors") or [])
            }
        }

    def test_the_same_three_steps_drive_a_matrix_tree_and_a_convolutional_one(self) -> None:
        for label, key in (("image", "image"), ("audio", "audio")):
            header = MC.header_for_bridge(self.files[key])
            solved = MC.solve_contract(
                header,
                self.root / "state" / label,
                mode=MC.MODE_AUTO,
                intent={"modality": label, "task": "draft"},
                llm_fn=good_contract_llm,
            )
            row = solved["row"]
            self.assertEqual(MC.SOURCE_SYNTHESIZED, row["source"], msg=label)
            self.assertTrue(row["used"], msg=label)
            self.assertEqual(1, int(row["llm_calls"]), msg=label)
            self.assertEqual(0, int(row["repair_rounds"]), msg=label)
            handle = solved["handle"]
            self.assertIsNotNone(handle)
            self.assertEqual(MC.MODALITY_ADAPTER_API_VERSION, 1)

            spec = handle.spec
            model = self._model_for(header)
            model["spec"] = spec
            condition = handle.teacher(model, {"input": torch.ones(1, 8)})
            self.assertEqual(
                [int(dim) for dim in spec["cond_shape"]], list(condition.shape),
                msg=label,
            )
            self.assertTrue(bool(torch.isfinite(condition).all()), msg=label)
            artifact = handle.artifact(model, condition, {})
            self.assertEqual(
                [int(dim) for dim in spec["output_shape"]], list(artifact.shape),
                msg=label,
            )
            self.assertTrue(bool(torch.isfinite(artifact).all()), msg=label)
            verdict = handle.matches(header, {"modality": label, "task": "draft"})
            self.assertTrue(verdict["ok"], msg=json.dumps(verdict))
            self.assertEqual([], verdict["problems"])

    def test_a_second_look_at_the_same_structure_costs_no_reasoning(self) -> None:
        header = MC.header_for_bridge(self.files["image"])
        state = self.root / "state"
        first = MC.solve_contract(header, state, mode=MC.MODE_AUTO,
                                  intent={"modality": "image", "task": "draft"},
                                  llm_fn=good_contract_llm)
        second = MC.solve_contract(header, state, mode=MC.MODE_AUTO,
                                   intent={"modality": "image", "task": "draft"})
        self.assertEqual(MC.SOURCE_CACHE, second["row"]["source"])
        self.assertEqual(0, int(second["row"]["llm_calls"]))
        self.assertEqual(first["row"]["fingerprint"], second["row"]["fingerprint"])
        self.assertEqual(MC.SOURCE_CACHE, second["handle"].source)
        # the same tree under a new name still resolves to the cached connection
        renamed = self.root / ("renamed-" + IMAGE_NAME)
        write_image(renamed, fill=7)
        third = MC.solve_contract(MC.header_for_bridge(renamed), state, mode=MC.MODE_AUTO,
                                  intent={"modality": "image", "task": "draft"})
        self.assertEqual(MC.SOURCE_CACHE, third["row"]["source"])
        self.assertEqual(0, int(third["row"]["llm_calls"]))

    def test_a_bridge_nobody_wrote_falls_back_and_records_the_stage(self) -> None:
        for label, key in (("image", "image"), ("audio", "audio")):
            header = MC.header_for_bridge(self.files[key])
            fell = MC.solve_contract(
                header,
                self.root / "state" / ("fallback-" + label),
                mode=MC.MODE_AUTO,
                intent={"modality": label, "task": "draft"},
                llm_fn=half_contract_llm,
            )
            self.assertEqual(MC.SOURCE_BUILTIN, fell["row"]["source"], msg=label)
            self.assertTrue(fell["row"]["used"], msg="the builtin bridge still draws")
            self.assertEqual("", str(fell["row"]["path"]), msg="no file was published")
            self.assertTrue(
                any("fallback" in str(item) for item in fell["row"]["notes"]),
                msg=label,
            )
            self.assertGreater(int(fell["row"]["llm_calls"]), 0)
            self.assertTrue([str(item["stage"]) for item in fell["row"]["attempts"]])
            self.assertIsNotNone(fell["handle"], msg="the builtin bridge still draws")

    def test_off_asks_nobody_and_require_refuses_an_empty_header(self) -> None:
        header = MC.header_for_bridge(self.files["image"])
        off = MC.solve_contract(header, self.root / "state", mode=MC.MODE_OFF,
                                llm_fn=good_contract_llm)
        self.assertIsNone(off["handle"])
        self.assertEqual(0, int(off["row"]["llm_calls"]))
        self.assertEqual(MC.SOURCE_BUILTIN, off["row"]["source"])

        empty = {"format": HC.FORMAT_GGUF, "n_tensors": 0}
        with self.assertRaises(MC.ContractSynthError):
            MC.solve_contract(empty, self.root / "state", mode=MC.MODE_REQUIRE)
        polite = MC.solve_contract(empty, self.root / "state", mode=MC.MODE_AUTO)
        self.assertIsNone(polite["handle"])
        self.assertIn("no tensors", str(polite["row"]["error"]))

    def test_an_unknown_mode_is_refused_before_anything_is_asked(self) -> None:
        with self.assertRaises(MC.ContractSynthError):
            MC.solve_contract(MC.header_for_bridge(self.files["image"]),
                              self.root / "state", mode="maybe")

    def test_the_reference_bridge_passes_its_own_lint_and_names_one_api(self) -> None:
        verdict = MC.lint_contract(MC.BUILTIN_CONTRACT)
        self.assertTrue(verdict["ok"], msg=json.dumps(verdict)[:600])
        self.assertIn("MODALITY_ADAPTER_API_VERSION = 1", MC.BUILTIN_CONTRACT)
        for hook in ("inspect_match", "extract_teacher", "synthesize_output"):
            self.assertIn("def " + hook + "(", MC.BUILTIN_CONTRACT)

    def test_a_header_row_with_no_path_still_bridges_from_declared_shapes(self) -> None:
        row = dict(HC.read_header_row(self.files["audio"]))
        row["tensors"] = MC.header_tensor_rows(self.files["audio"])
        solved = MC.solve_contract(row, self.root / "state", mode=MC.MODE_AUTO,
                                   intent={"modality": "audio", "task": "draft"},
                                   llm_fn=good_contract_llm)
        self.assertEqual(MC.SOURCE_SYNTHESIZED, solved["row"]["source"])
        self.assertEqual(AUDIO_NAME, solved["row"]["model_name"])


if __name__ == "__main__":
    unittest.main()
