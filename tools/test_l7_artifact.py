"""The artifact reader (tools/l7_artifact.py): a header, a framing, and runs of one bank.

Every file here is written by this test, so the checks run on a CPU with no model plugged in.
The three real GGUFs and the real tensor-index files on this box are checked by the Step 7c
runner (logs/tmp/gatec_step1/run_gatec_step1.sh, Run 21b..21e).
"""
import json
import os
import re
import struct
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l7_artifact as la  # noqa: E402

TMP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".l7artifact-test")

#: The scratch files of both Step 7c suites leave no trace in the working tree: an untracked
#   directory here would break the "only the six .bak_pre_* leaves are untracked" gate.
SCRATCH = (TMP, os.path.join(os.path.dirname(TMP), ".l7bundle-test"))


def _clean_scratch():
    import shutil
    for root in SCRATCH:
        shutil.rmtree(root, ignore_errors=True)


import atexit                                        # noqa: E402  (both entry points clean up)

atexit.register(_clean_scratch)

#: design 15: no modality word, no model word, no architecture word -- in the contract or in the file
FORBIDDEN_WORDS = ("image", "audio", "clip", "t5", "sdxl", "flux", "unet", "dit", "vae",
                   "illustrious", "qwen", "deepseek")


def _pack(dtype, values):
    """Numbers -> the bytes that dtype stores them in, so a test never hand-rolls a layout."""
    import numpy as np
    key = str(dtype).upper()
    table = {"F32": "<f4", "F64": "<f8", "I16": "<i2", "I32": "<i4", "I64": "<i8", "I8": "|i1",
             "U8": "|u1", "BOOL": "?", "F16": "<f2"}
    if key in table:
        return np.asarray(values, dtype=table[key]).tobytes()
    if key == "BF16":
        return (np.asarray(values, dtype=np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()
    if key in ("F8_E4M3", "F8_E5M2"):
        return bytes(int(v) for v in values)
    raise AssertionError("no packer for %s" % dtype)


def write_index(path, entries, metadata=None):
    """A tensor-index file: the 8-byte length prefix, one JSON object, then the payload.

    `entries` is a list of (name, dtype, shape, payload).  The offsets in the header are the ones the
    payload really sits at, because a header that lies about an offset would test a lie."""
    import numpy as np
    blob = {}
    payload = b""
    for name, dtype, shape, values in entries:
        kind, width = la.INDEX_TYPES[str(dtype).upper()]
        raw = values if isinstance(values, (bytes, bytearray)) else _pack(dtype, values)
        n_values = 1
        for d in shape:
            n_values *= max(int(d), 0)
        if len(raw) != n_values * width:
            raise AssertionError("%s: %d byte(s) for %d value(s) of %s"
                                 % (name, len(raw), n_values, dtype))
        lo, hi = len(payload), len(payload) + len(raw)
        blob[name] = {"dtype": str(dtype).upper(), "shape": [int(x) for x in shape],
                      "data_offsets": [lo, hi]}
        payload += raw
    if metadata:
        blob["__metadata__"] = metadata
    head = json.dumps(blob, sort_keys=True, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(head)) + head + payload)
    return {"head_bytes": len(head), "payload": payload}


class TempCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.makedirs(TMP, exist_ok=True)

    def leaf(self, name):
        return os.path.join(TMP, name)


class Framing(TempCase):
    def test_a_tensor_index_file_is_recognised_and_its_body_is_never_read(self):
        path = self.leaf("framing-index.bin")
        write_index(path, [("alpha.weight", "F32", [4], [1.0, 2.0, 3.0, 4.0])])
        got = la.sniff(path)
        self.assertEqual(got["container"], la.CONTAINER_INDEX)
        self.assertEqual(got["bytes_read"], 9, "a framing decision costs eight bytes and one probe")
        index = la.read_index(path)
        self.assertEqual(index["n_tensors"], 1)
        self.assertEqual(index["tensors"]["alpha.weight"]["shape"], [4])
        self.assertEqual(index["bytes_read"], 8 + index["header_bytes"])
        self.assertEqual(index["payload_start"], 8 + index["header_bytes"],
                         "the data section begins after the length prefix and the header")

    def test_the_gguf_magic_is_named_and_nothing_else_is_assumed(self):
        path = self.leaf("framing-gguf.g")
        with open(path, "wb") as fh:
            fh.write(b"GGUF" + b"\x03\x00\x00\x00" + b"\x00" * 64)
        got = la.sniff(path)
        self.assertEqual(got["container"], la.CONTAINER_GGUF)
        self.assertEqual(got["bytes_read"], 8)

    def test_a_foreign_container_is_refused_after_eight_bytes(self):
        path = self.leaf("framing-foreign.p")
        with open(path, "wb") as fh:
            fh.write(b"\x80\x02\x81\x00\x00\x00\x00\x00" + b"\x00" * 512)
        got = la.sniff(path)
        self.assertEqual(got["container"], la.CONTAINER_UNKNOWN)
        self.assertEqual(got["bytes_read"], 8, "refusing a foreign framing must not read past the prefix")
        self.assertIn("not a plausible JSON header", got["why"])
        with self.assertRaises(IOError) as ctx:
            la.read_index(path)
        self.assertIn("8 bytes", str(ctx.exception))

    def test_a_length_that_would_allocate_forever_is_a_refusal_not_an_allocation(self):
        path = self.leaf("framing-huge.bin")
        with open(path, "wb") as fh:
            fh.write(struct.pack("<Q", 578712552184433488) + b"{" * 64)
        got = la.sniff(path)
        self.assertEqual(got["container"], la.CONTAINER_UNKNOWN)
        self.assertLess(int(re.search(r"prefix (\d+)", got["why"]).group(1)), 10 ** 18)

    def test_a_header_that_is_not_json_refuses(self):
        path = self.leaf("framing-notjson.bin")
        with open(path, "wb") as fh:
            head = b"[1,2,3]"
            fh.write(struct.pack("<Q", len(head)) + head)
        got = la.sniff(path)
        self.assertEqual(got["container"], la.CONTAINER_UNKNOWN)
        self.assertIn("JSON object", got["why"])

    def test_a_header_entry_that_lies_about_its_bytes_refuses(self):
        path = self.leaf("framing-lie.bin")
        write_index(path, [("alpha.weight", "F32", [4], [1.0, 2.0, 3.0, 4.0])])
        with open(path, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            head = json.loads(fh.read(n).decode("utf-8"))
            payload = fh.read()
        head["alpha.weight"]["shape"] = [8]                      # the header now claims twice the bytes
        blob = json.dumps(head, sort_keys=True, separators=(",", ":")).encode("utf-8")
        with open(path, "wb") as fh:
            fh.write(struct.pack("<Q", len(blob)) + blob + payload)
        with self.assertRaises(IOError) as ctx:
            la.read_index(path)
        self.assertIn("wants", str(ctx.exception))

class Decoders(TempCase):
    def test_the_plain_and_widening_layouts_decode_to_their_numbers(self):
        cases = [("F32", [1.5, -2.25, 0.0, 7.0]), ("F16", [1.5, -2.25, 0.0, 7.0]),
                 ("BF16", [1.5, -2.0, 0.0, 4.0]), ("F64", [1.5, -2.25, 0.0, 7.0]),
                 ("I16", [1, -2, 3, 4]), ("I32", [10, -20, 30, 40])]
        for dtype, values in cases:
            import numpy as np
            width = la.INDEX_TYPES[dtype][1]
            buf = self._pack(dtype, values)
            got = la.decode(dtype, buf, len(values))
            self.assertEqual(len(buf), len(values) * width)
            self.assertTrue(np.allclose(np.asarray(got, dtype=np.float64), np.asarray(values,
                                                                                       dtype=np.float64)),
                             "%s decoded to %s" % (dtype, list(got)))

    def _pack(self, dtype, values):
        return _pack(dtype, values)

    def test_the_two_byte_exponent_layouts_decode_by_their_own_tables(self):
        import numpy as np
        e4m3 = {0x00: 0.0, 0x80: -0.0, 0x38: 1.0, 0xB8: -1.0, 0x40: 2.0, 0xC0: -2.0,
                0x3F: 1.875, 0x01: 0.001953125}
        for raw, want in e4m3.items():
            got = float(la.decode("F8_E4M3", bytes([raw]), 1)[0])
            self.assertAlmostEqual(got, want, places=6, msg="F8_E4M3 0x%02x -> %r, not %r"
                                   % (raw, got, want))
        e5m2 = {0x00: 0.0, 0x7C: float("inf"), 0x3C: 1.0, 0xBC: -1.0, 0x40: 2.0, 0xC0: -2.0,
                0x7F: float("nan")}
        for raw, want in e5m2.items():
            got = float(la.decode("F8_E5M2", bytes([raw]), 1)[0])
            if want != want:
                self.assertNotEqual(got, got, "0x%02x should be not-a-number" % raw)
            else:
                self.assertAlmostEqual(got, want, places=6, msg="F8_E5M2 0x%02x -> %r" % (raw, got))

    def test_a_dtype_this_release_has_no_decoder_for_refuses_rather_than_guessing(self):
        self.assertFalse(la.decodable("F4"))
        self.assertFalse(la.decodable(""))
        self.assertTrue(la.decodable("F8_E4M3"))
        with self.assertRaises(IOError) as ctx:
            la.decode("F4", bytes(8), 8)
        self.assertIn("cannot be read here", str(ctx.exception))
        with self.assertRaises(ValueError):
            la.row_bytes("F4", 8)
        self.assertEqual(la.row_bytes("BF16", 4), 8)
        self.assertEqual(la.row_bytes("F32", 0), 0)

    def test_a_decoded_run_with_a_non_finite_value_is_named(self):
        import numpy as np
        buf = self._pack("F32", [1.0, float("nan"), 3.0, 4.0])
        self.assertFalse(la.is_finite(la.decode("F32", buf, 4)))
        self.assertTrue(la.is_finite(la.decode("F32", _pack("F32", [1.0, 2.0, 3.0, 4.0]), 4)))


class Slices(unittest.TestCase):
    def test_the_cuts_are_never_wider_than_one_bank_and_cover_the_run(self):
        ranges = la.slice_ranges(1 << 20, 263192576)
        self.assertEqual(len(ranges), 2, "one measured tensor is 263,192,576 bytes wide")
        self.assertTrue(all(n <= la.BANK_BYTES for _off, n in ranges))
        self.assertEqual(sum(n for _off, n in ranges), 263192576)
        self.assertEqual(ranges[0][0], 1 << 20)
        self.assertEqual([r[0] + r[1] for r in ranges][0], (1 << 20) + la.BANK_BYTES)

    def test_an_empty_run_and_a_default_chunk(self):
        self.assertEqual(la.slice_ranges(0, 0), [])
        self.assertEqual(la.slice_ranges(0, 134217728, 0), [(0, 134217728)])


class Reader(TempCase):
    def setUp(self):
        self.path = self.leaf("reader-index.bin")
        write_index(self.path, [
            ("alpha.head.weight", "F16", [2, 2], [0.5, 1.0, -1.0, 2.0]),
            ("beta.body.weight", "F32", [6], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            ("beta.tail.weight", "F32", [2], [9.0, 8.0]),
        ])
        self.art = la.ArtifactFile(self.path, chunk=8)

    def tearDown(self):
        self.art.close()

    def test_a_read_across_the_cut_is_the_same_bytes_as_the_whole_thing(self):
        whole = self.art.read_at(0, 8 + 24)
        self.assertEqual(len(whole), 32)
        self.assertGreaterEqual(self.art.slice_calls, 4, "the run was cut into pieces of at most 8 bytes")
        self.assertEqual(self.art.dropped_bytes, 32, "every piece was dropped from the page cache")
        self.assertEqual(self.art.read_bytes, 32)

    def test_the_rows_answer_both_spellings_of_a_shape(self):
        row = self.art.tensor("beta.body.weight")
        self.assertEqual(row["dims"], [6])
        self.assertEqual(row["shape"], [6])
        self.assertEqual(row["offset"], row["off"])
        self.assertEqual(self.art.type_of("beta.body.weight"), "F32")

    def test_reading_one_tensor_decodes_it_and_refuses_a_non_finite_run(self):
        import numpy as np
        values = self.art.read_tensor("beta.body.weight")
        self.assertTrue(np.allclose(values, [1, 2, 3, 4, 5, 6]))
        bad = self.leaf("reader-nan.bin")
        write_index(bad, [("alpha.w", "F32", [2], [1.0, float("nan")])])
        other = la.ArtifactFile(bad, chunk=64)
        try:
            with self.assertRaises(IOError) as ctx:
                other.read_tensor("alpha.w")
            self.assertIn("NaN", str(ctx.exception))
        finally:
            other.close()

    def test_the_read_budget_is_a_refusal_not_an_overread(self):
        tight = la.ArtifactFile(self.path, max_read_bytes=8, chunk=8)
        try:
            self.assertEqual(len(tight.read_at(0, 8)), 8)
            with self.assertRaises(IOError) as ctx:
                tight.read_at(8, 16)
            self.assertIn("read budget", str(ctx.exception))
        finally:
            tight.close()

    def test_reading_leaves_the_file_it_read_exactly_as_it_was(self):
        import time
        before = os.stat(self.path)
        self.art.read_tensor("beta.body.weight")
        after = os.stat(self.path)
        self.assertEqual((before.st_ino, before.st_size), (after.st_ino, after.st_size))
        self.assertEqual(int(before.st_mtime), int(after.st_mtime))

    def test_a_gguf_file_is_not_opened_through_this_door(self):
        path = self.leaf("reader-gguf.g")
        with open(path, "wb") as fh:
            fh.write(b"GGUF" + b"\x00" * 40)
        with self.assertRaises(IOError) as ctx:
            la.ArtifactFile(path)
        self.assertIn("tensor-index", str(ctx.exception))


class Vocabulary(unittest.TestCase):
    """design 15: the contract carries no modality word and no model word.

    Comments in a module written before Step 7c may still name the precedent they were built from,
    so an existing module is scanned for code only (docstrings and comments dropped).  A module
    written for Step 7c is scanned in full, prose included.
    """

    PROSE_EXEMPT = ("l7_hints.py", "l7_distill.py", "l7_scaffold.py", "l7_synth.py")

    def _text(self, name):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
        src = open(path, encoding="utf-8").read()
        if name not in self.PROSE_EXEMPT:
            return src
        import ast
        import io
        import tokenize
        tree = ast.parse(src)
        skip = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                body = node.body
                if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                        and isinstance(body[0].value.value, str)):
                    skip.update(range(body[0].lineno, body[0].end_lineno + 1))
        out, prev = [], ""
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT or tok.start[0] in skip:
                continue
            if prev == ".":
                continue
            prev = tok.string
            if tok.type in (tokenize.NAME, tokenize.STRING, tokenize.OP):
                out.append(tok.string)
        return "\n".join(out)

    def test_no_module_names_a_modality_or_a_model(self):
        for name in ("l7_artifact.py", "l7_bundle.py", "l7_hints.py", "l7_distill.py",
                     "l7_scaffold.py", "l7_synth.py", "test_l7_bundle.py"):
            text = self._text(name)
            hits = sorted(set(m.group(0) for m in
                              re.finditer(r"\b(%s)\b" % "|".join(FORBIDDEN_WORDS), text, re.I)))
            self.assertEqual(hits, [], "%s names %s" % (name, hits))


if __name__ == "__main__":
    unittest.main(verbosity=2)
    _clean_scratch()
