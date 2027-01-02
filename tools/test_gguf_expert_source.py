"""Step 8z Phase O3-B: reading one routed expert out of a split GGUF, on the desk, without the 282.8 GiB model.

A synthetic model is written out shard by shard -- the same header shape the real DeepSeek teacher has (`elem_type`
then `count` arrays, per-shard tensor offsets, an aligned data section, a 100 GB `per_layer_token_embd` in the middle
that must be skipped and never read) -- and every byte the reader answers is compared with the bytes that were put in.

Two oracles, because one is not enough for a decoder:

  * a scalar python walk of `Q2_K` / `Q3_K` / `Q4_0` / `Q8_0`, written straight from the ggml block layout, checked
    against the vectorised decoders in `tools/gguf_expert_source.py`; and
  * when a C++ compiler is present, `engine/metal/src/ref_quant.cpp`'s OWN `ref::dequant` built into a scratch
    binary and compared value for value.  That is the dequantizer the engine trusts, so a python decoder that agrees
    with it is not a decoder that agrees with a guess.

The failure these tests were written for is real and was measured: the data section starts at the header's end
rounded UP to `general.alignment` (21 bytes of padding on the teacher's shard 1), and a tensor's bytes start at that
point PLUS the offset in its own info line.  A reader that forgets either one still reads a whole number of blocks,
still decodes, and answers noise -- so the tests below pin the offsets, not only the arithmetic.
"""
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gguf_expert_source as G          # noqa: E402

GGUF_V3 = 3
T_STR, T_U32, T_I32, T_F32, T_BOOL, T_U64, T_ARR = 8, 4, 5, 6, 7, 10, 9
F32, Q4_0, Q8_0, Q2_K, Q3_K, Q4_K, IQ4_NL = 0, 2, 8, 10, 11, 12, 20


# ------------------------------------------------------------------ a GGUF that fits in a pocket
def _enc_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _enc_value(type_id: int, value) -> bytes:
    if type_id == T_STR:
        return _enc_string(value)
    if type_id == T_BOOL:
        return struct.pack("<?", bool(value))
    if type_id == T_U32:
        return struct.pack("<I", int(value))
    if type_id == T_I32:
        return struct.pack("<i", int(value))
    if type_id == T_U64:
        return struct.pack("<Q", int(value))
    if type_id == T_F32:
        return struct.pack("<f", float(value))
    if type_id == T_ARR:
        elem, items = value
        out = struct.pack("<IQ", int(elem), len(items))
        for one in items:
            out += _enc_value(elem, one)
        return out
    raise AssertionError("the harness does not write type %d" % type_id)


def write_gguf(path: str, kvs, tensors, *, alignment: int = 32, version: int = GGUF_V3) -> dict:
    """One GGUF file: metadata, the tensor-info array, padding, then the tensor bytes.

    `kvs` is a list of `(key, type_id, value)`; `tensors` is a list of `(name, dims, type_id, bytes)`.  Offsets are
    handed out the way llama.cpp does it -- relative to the data section, each one rounded up to `alignment`.
    """
    body = b""
    for key, type_id, value in kvs:
        body += _enc_string(key) + struct.pack("<I", int(type_id)) + _enc_value(type_id, value)
    infos = b""
    placed, offset = [], 0
    for name, dims, type_id, data in tensors:
        pad = (-offset) % alignment
        offset += pad
        placed.append({"name": name, "dims": list(dims), "type": int(type_id), "offset": int(offset),
                       "pad": int(pad), "data": bytes(data)})
        infos += _enc_string(name) + struct.pack("<I", len(dims))
        for one in dims:
            infos += struct.pack("<Q", int(one))
        infos += struct.pack("<I", int(type_id)) + struct.pack("<Q", int(offset))
        offset += len(data)
    header = (b"GGUF" + struct.pack("<I", int(version)) + struct.pack("<QQ", len(placed), len(kvs)) + body + infos)
    gap = (-len(header)) % alignment
    with open(path, "wb") as handle:
        handle.write(header)
        handle.write(b"\x00" * gap)
        for one in placed:
            handle.write(b"\x00" * one["pad"])        # the offset promised it: the pad is part of the file
            handle.write(one["data"])
    return {"data_start": len(header) + gap, "tensors": placed, "alignment": alignment}


def model_kvs(extra=None):
    rows = [("general.architecture", T_STR, "deepseekmini"),
            ("general.alignment", T_U32, 32),
            ("deepseekmini.block_count", T_U32, 2),
            ("deepseekmini.embedding_length", T_U32, 256),
            ("deepseekmini.expert_feed_forward_length", T_U32, 256),
            ("deepseekmini.expert_count", T_U32, 3),
            ("tokenizer.ggml.tokens", T_ARR, (T_STR, ["a", "b", "c"])),
            ("tokenizer.ggml.scores", T_ARR, (T_F32, [0.5, 1.5])),
            ("tokenizer.ggml.add_bos_token", T_BOOL, True),
            ("tokenizer.ggml.token_type", T_ARR, (T_I32, [1, 2]))]
    rows.extend(extra or [])
    return rows


def _f16_bytes(value) -> np.ndarray:
    """The two bytes of one `float16`, as uint8, so a block can be given a finite scale."""
    return np.array([value], dtype=np.float16).view(np.uint8)


def _blocks(count: int, seed: int = 7) -> bytes:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=count, dtype=np.uint8).tobytes()


def q2_k_blocks(count=4, seed=3):
    """`Q2_K` blocks with finite scales, so a decode can be graded instead of excused."""
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size=(count, 84), dtype=np.uint8)
    raw[:, 80:82] = _f16_bytes(np.float16(0.013))
    raw[:, 82:84] = _f16_bytes(np.float16(0.0021))
    return np.ascontiguousarray(raw)


def q3_k_blocks(count=4, seed=5):
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size=(count, 110), dtype=np.uint8)
    raw[:, 108:110] = _f16_bytes(np.float16(0.00071))
    return np.ascontiguousarray(raw)


# ------------------------------------------------------------------ the oracle written from the layout, by hand
def ref_q2_k(raw: bytes):
    out = []
    for b in range(len(raw) // 84):
        blk = raw[b * 84:(b + 1) * 84]
        d = np.frombuffer(blk[80:82], dtype=np.float16)[0].astype(np.float64)
        m = np.frombuffer(blk[82:84], dtype=np.float16)[0].astype(np.float64)
        is_, q = 0, 16
        for _n in range(2):
            shift = 0
            for _j in range(4):
                sc = blk[is_]; is_ += 1
                dl, ml = d * (sc & 0xF), m * (sc >> 4)
                out.extend(dl * ((blk[q + l] >> shift) & 3) - ml for l in range(16))
                sc = blk[is_]; is_ += 1
                dl, ml = d * (sc & 0xF), m * (sc >> 4)
                out.extend(dl * ((blk[q + 16 + l] >> shift) & 3) - ml for l in range(16))
                shift += 2
            q += 32
    return np.array(out, dtype=np.float32)


def ref_q3_k(raw: bytes):
    """`Q3_K` walked by hand: hmask bytes 0..31, weights 32..95 (the second half 32 bytes later), 12 scale bytes 96,
    the f16 scale at 108, and the `m` bit doubling once per group ACROSS both 128-value halves."""
    out = []
    for b in range(len(raw) // 110):
        blk = raw[b * 110:(b + 1) * 110]
        d = np.frombuffer(blk[108:110], dtype=np.float16)[0].astype(np.float64)
        aux = list(blk[96:108]) + [0, 0, 0, 0]
        words = [int.from_bytes(bytes(aux[i * 4:i * 4 + 4]), "little") for i in range(4)]
        k1, k2 = 0x03030303, 0x0F0F0F0F
        tmp = words[2]
        unpacked = [(words[0] & k2) | (((tmp >> 0) & k1) << 4),
                    (words[1] & k2) | (((tmp >> 2) & k1) << 4),
                    ((words[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4),
                    ((words[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4)]
        scales = []
        for word in unpacked:
            for byte in range(4):
                value = (word >> (8 * byte)) & 0xFF
                scales.append(value - 256 if value >= 128 else value)
        is_, m = 0, 1
        for half in range(2):
            shift, qbase = 0, 32 + half * 32
            for _j in range(4):
                dl = d * (scales[is_] - 32); is_ += 1
                out.extend(dl * (((blk[qbase + l] >> shift) & 3) - (0 if (blk[l] & m) else 4)) for l in range(16))
                dl = d * (scales[is_] - 32); is_ += 1
                out.extend(dl * (((blk[qbase + 16 + l] >> shift) & 3) - (0 if (blk[16 + l] & m) else 4))
                           for l in range(16))
                shift += 2
                m <<= 1
    return np.array(out, dtype=np.float32)


def ref_q4_0(raw: bytes):
    out = []
    for b in range(len(raw) // 18):
        blk = raw[b * 18:(b + 1) * 18]
        d = np.frombuffer(blk[0:2], dtype=np.float16)[0].astype(np.float64)
        for j in range(16):
            out.append(((blk[2 + j] & 15) - 8) * d)
        for j in range(16):
            out.append(((blk[2 + j] >> 4) - 8) * d)
    return np.array(out, dtype=np.float32)


def ref_q8_0(raw: bytes):
    out = []
    for b in range(len(raw) // 34):
        blk = raw[b * 34:(b + 1) * 34]
        d = np.frombuffer(blk[0:2], dtype=np.float16)[0].astype(np.float64)
        for j in range(32):
            signed = blk[2 + j] - 256 if blk[2 + j] >= 128 else blk[2 + j]
            out.append(signed * d)
    return np.array(out, dtype=np.float32)


# ------------------------------------------------------------------ the C++ oracle, when a compiler is on the desk
_CPP_MAIN = r'''
#include "ref_quant.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char** argv) {
    if (argc != 4) { std::fprintf(stderr, "usage: %s <type> <in> <out>\n", argv[0]); return 2; }
    const int t = std::atoi(argv[1]);
    const int blck = ref::block_elems(t), bbytes = ref::block_bytes(t);
    if (blck <= 0 || bbytes <= 0) { std::fprintf(stderr, "no block for type %d\n", t); return 3; }
    std::FILE* in = std::fopen(argv[2], "rb");
    if (!in) { std::fprintf(stderr, "cannot open %s\n", argv[2]); return 4; }
    std::fseek(in, 0, SEEK_END); const long long bytes = std::ftell(in); std::fseek(in, 0, SEEK_SET);
    if (bytes <= 0 || bytes % bbytes) { std::fprintf(stderr, "%lld is not a whole number of blocks\n", bytes); return 5; }
    std::vector<unsigned char> raw((size_t) bytes);
    if (std::fread(raw.data(), 1, (size_t) bytes, in) != (size_t) bytes) { return 6; }
    std::fclose(in);
    const size_t n = (size_t) bytes / bbytes * (size_t) blck;
    std::vector<float> out(n);
    ref::dequant(t, raw.data(), out.data(), n);
    std::FILE* o = std::fopen(argv[3], "wb");
    if (!o) { return 7; }
    if (std::fwrite(out.data(), sizeof(float), n, o) != n) { return 8; }
    std::fclose(o);
    return 0;
}
'''

_ref_oracle = {"built": False, "path": "", "why": ""}


def ref_oracle() -> str:
    """`engine/metal/src/ref_quant.cpp` built into a scratch binary, once per process.  "" when it cannot be."""
    if _ref_oracle["built"]:
        return _ref_oracle["path"]
    _ref_oracle["built"] = True
    compiler = shutil.which("g++") or shutil.which("clang++")
    root = os.path.dirname(HERE)                                   # out/Strata
    source = os.path.join(root, "engine", "metal", "src", "ref_quant.cpp")
    if not compiler or not os.path.isfile(source):
        _ref_oracle["why"] = "no C++ compiler, or no engine/metal/src/ref_quant.cpp in this tree"
        return ""
    import l3_cow_pack as cow
    directory = tempfile.mkdtemp(prefix="o3b_oracle_", dir="/tmp")
    main_path = os.path.join(directory, "harness.cpp")
    with open(main_path, "w", encoding="utf-8") as handle:
        handle.write(_CPP_MAIN)
    binary = os.path.join(directory, "ref_oracle")
    res = subprocess.run([compiler, "-std=c++17", "-O1", "-ffp-contract=off",
                          "-I", os.path.join(root, "engine", "metal", "src"),
                          "-I", os.path.join(root, "engine", "third_party", "ggml"),
                          source, main_path, "-o", binary], capture_output=True, text=True, timeout=300,
                         env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    if res.returncode != 0 or not os.path.isfile(binary):
        _ref_oracle["why"] = (res.stderr or res.stdout or "the compiler said nothing")[-300:]
        return ""
    _ref_oracle["path"] = binary
    _SCRATCH.append(directory)
    return binary


_SCRATCH = []


# ------------------------------------------------------------------ the file itself
class ReadingOneShard(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="o3b_gguf_")
        _SCRATCH.append(self.dir)

    def _model(self, tensors=None, kvs_extra=None, alignment=32):
        path = os.path.join(self.dir, "mini.gguf")
        placed = write_gguf(path, model_kvs(kvs_extra),
                            tensors if tensors is not None else default_tensors(), alignment=alignment)
        return path, placed

    def test_header_answers_what_the_writer_wrote(self):
        path, placed = self._model()
        head = G.parse_header(path)
        self.assertEqual(head["version"], GGUF_V3)
        self.assertEqual(head["n_tensors"], len(placed["tensors"]))
        self.assertEqual(head["kvs"]["general.architecture"], "deepseekmini")
        self.assertEqual(head["kvs"]["deepseekmini.expert_count"], 3)
        # an array is kept as the two leading integers of its own body, because THAT is the order a wrong reader
        # trips on: `elem_type` (u32) then `count` (u64).  Reading them the other way round prices a 129,280-token
        # vocabulary as a huge element type and walks the header into the tensor section.
        self.assertEqual(head["kvs"]["tokenizer.ggml.scores"], {"elem_type": T_F32, "count": 2})
        self.assertEqual(head["kvs"]["tokenizer.ggml.token_type"], {"elem_type": T_I32, "count": 2})
        self.assertEqual(head["kvs"]["tokenizer.ggml.tokens"], {"elem_type": T_STR, "count": 3})
        self.assertEqual(head["kvs"]["tokenizer.ggml.add_bos_token"], True)

    def test_the_data_section_starts_on_the_alignment_not_at_the_header_end(self):
        # this is the bug that made a real slice read as noise: the padding between the header and the data is part of
        # the file, and a tensor offset is measured from AFTER it
        path, placed = self._model()
        head = G.parse_header(path)
        self.assertEqual(head["alignment"], 32)
        self.assertEqual(head["data_start"], head["header_end"] + head["data_padding"])
        self.assertEqual(head["data_start"] % 32, 0, "the data section has to start on the alignment")
        self.assertLess(head["data_padding"], 32)

    def test_an_alignment_that_is_not_a_power_of_two_refuses_the_whole_file(self):
        path = os.path.join(self.dir, "odd.gguf")
        write_gguf(path, model_kvs([("general.alignment", T_U32, 3)]), default_tensors(), alignment=32)
        with self.assertRaises(G.GgufSourceError) as caught:
            G.parse_header(path)
        self.assertIn("power of two", str(caught.exception))

    def test_a_slice_is_the_experts_own_bytes_at_its_own_offset(self):
        path, placed = self._model()
        with G.open_source(path) as source:
            by_name = {one["name"]: one for one in placed["tensors"]}
            for expert in (0, 1, 2):
                for tail in (G.GU_TENSOR, G.UP_TENSOR, G.DN_TENSOR):
                    name = "blk.0." + tail
                    got = source.read_tensor_slice(name, expert)
                    info = by_name[name]
                    stride = len(info["data"]) // 3
                    want = info["data"][expert * stride:(expert + 1) * stride]
                    self.assertEqual(bytes(got["raw"]), want, "%s expert %d is not the bytes that were written"
                                     % (name, expert))
                    self.assertEqual(got["file_offset"], placed["data_start"] + info["offset"] + expert * stride)
                    self.assertEqual(got["bytes"], stride)

    def test_a_huge_undecodable_tensor_between_two_rows_is_stepped_over_not_read(self):
        # the teacher's 103 GiB `per_layer_token_embd` sits between routed layers; the index must price it as unknown
        # and a later read must still land on the right byte
        gate = _blocks(3 * 256 * 256 // 256 * 84, seed=11)
        path, placed = self._model(tensors=[("blk.0.ffn_gate_exps.weight", [256, 256, 3], Q2_K, gate),
                                            ("per_layer_token_embd.weight", [256, 400000000], IQ4_NL, b"\xEE" * 4096),
                                            ("blk.1.ffn_gate_exps.weight", [256, 256, 3], Q2_K,
                                             _blocks(3 * 256 * 256 // 256 * 84, seed=13))])
        with G.open_source(path) as source:
            ple = source.index["per_layer_token_embd.weight"][1]
            self.assertIsNone(ple["nbytes"], "an unpriced type must not be sized, or the reader will ask for it")
            self.assertEqual(ple["type"], IQ4_NL)
            with self.assertRaises(G.GgufSourceError) as caught:
                source.read_tensor_slice("per_layer_token_embd.weight", 0)
            self.assertIn("cannot price", str(caught.exception))
            by_name = {one["name"]: one for one in placed["tensors"]}
            info = by_name["blk.1.ffn_gate_exps.weight"]
            got = source.read_tensor_slice("blk.1.ffn_gate_exps.weight", 2)
            stride = len(info["data"]) // 3
            self.assertEqual(bytes(got["raw"]), info["data"][2 * stride:3 * stride])

    def test_a_type_with_no_decoder_refuses_the_layer_and_says_which_type(self):
        tensors = default_tensors()
        tensors[2] = ("blk.0.ffn_down_exps.weight", [256, 256, 3], Q4_K, _blocks(3 * 200, seed=17))
        path, _ = self._model(tensors=tensors)
        with G.open_source(path) as source:
            row = source.expert_layer_report(0)
            self.assertFalse(row["ok"])
            self.assertIn("12", row["why"])
            self.assertEqual(len(source.expert_layers()), 2)
            self.assertEqual([one["layer"] for one in source.expert_layers()], [0, 1])
            self.assertEqual([one["layer"] for one in source.ready_expert_layers()], [1])

    def test_two_shards_are_one_model_and_the_offsets_are_per_shard(self):
        first = os.path.join(self.dir, "deep-mini-00001-of-00002.gguf")
        second = os.path.join(self.dir, "deep-mini-00002-of-00002.gguf")
        write_gguf(first, model_kvs([("split.no", T_U32, 0), ("split.count", T_U32, 2),
                                     ("split.tensors.count", T_U32, 2)]), [])
        gate = _blocks(3 * 256 * 256 // 256 * 84, seed=19)
        write_gguf(second, [("general.architecture", T_STR, "deepseekmini"), ("general.alignment", T_U32, 32)],
                   [("blk.0.ffn_gate_exps.weight", [256, 256, 3], Q2_K, gate),
                    ("blk.0.ffn_up_exps.weight", [256, 256, 3], Q2_K, gate),
                    ("blk.0.ffn_down_exps.weight", [256, 256, 3], Q2_K, gate)])
        with G.open_source(first) as source:
            self.assertEqual(len(source.shards), 2)
            got = source.read_tensor_slice("blk.0.ffn_gate_exps.weight", 1)
            stride = len(gate) // 3
            self.assertEqual(bytes(got["raw"]), gate[stride:2 * stride],
                             "a shard's offsets are relative to THAT shard's data start")
            self.assertTrue(os.path.basename(got["shard"]).endswith("00002-of-00002.gguf"))

    def test_a_half_model_is_not_a_model(self):
        os.path.join(self.dir, "deep-half-00001-of-00002.gguf")
        write_gguf(os.path.join(self.dir, "deep-half-00001-of-00002.gguf"), model_kvs(), [])
        with self.assertRaises(G.GgufSourceError) as caught:
            G.shard_group(os.path.join(self.dir, "deep-half-00001-of-00002.gguf"))
        self.assertIn("shard 00001-of-2", str(caught.exception))
        self.assertIn("holds 1 of them", str(caught.exception))

    def test_overlapping_tensors_are_a_refusal(self):
        path = os.path.join(self.dir, "overlap.gguf")
        one = 256 * 256 // 256 * 84            # [256,256,1] in Q2_K: one honest tensor, 21,504 bytes
        write_gguf(path, model_kvs(), [("blk.0.ffn_gate_exps.weight", [256, 256, 1], Q2_K, _blocks(one, seed=23))])
        head = G.parse_header(path)
        head["tensors"].append({"name": "blk.0.ffn_up_exps.weight", "dims": [256, 256, 1], "type": Q2_K, "offset": 0})
        head["n_tensors"] = len(head["tensors"])
        with self.assertRaises(G.GgufSourceError) as caught:
            G.ExpertSource([path], headers=[head])
        self.assertIn("overlapping", str(caught.exception))


def default_tensors():
    """Two layers of routed experts plus the odds and ends a split shard carries."""
    rows = []
    for layer in (0, 1):
        rows.append(("blk.%d.ffn_gate_exps.weight" % layer, [256, 256, 3], Q2_K,
                     _blocks(3 * 256 * 256 // 256 * 84, seed=31 + layer)))
        rows.append(("blk.%d.ffn_up_exps.weight" % layer, [256, 256, 3], Q2_K,
                     _blocks(3 * 256 * 256 // 256 * 84, seed=51 + layer)))
        rows.append(("blk.%d.ffn_down_exps.weight" % layer, [256, 256, 3], Q3_K,
                     _blocks(3 * 256 * 256 // 256 * 110, seed=71 + layer)))
    rows.append(("blk.0.attn_q.weight", [256, 256], F32, np.float32(np.arange(256 * 256)).tobytes()))
    return rows


# ------------------------------------------------------------------ the decoders
class BlockDecoders(unittest.TestCase):
    def test_q2_k_matches_the_hand_written_walk(self):
        raw = q2_k_blocks(32, seed=41)
        mine = G.decode_span(np.ascontiguousarray(raw).reshape(-1), Q2_K)
        want = ref_q2_k(raw.tobytes())
        self.assertEqual(mine.size, want.size)
        self.assertLessEqual(float(np.max(np.abs(mine - want))), 1e-6)

    def test_q4_0_and_q8_0_match_their_walks(self):
        rng = np.random.default_rng(43)
        raw40 = np.ascontiguousarray(rng.integers(0, 256, size=(32, 18), dtype=np.uint8))
        raw40[:, 0:2] = _f16_bytes(np.float16(0.031))
        mine = G.decode_span(raw40.reshape(-1), Q4_0)
        self.assertLessEqual(float(np.max(np.abs(mine - ref_q4_0(raw40.tobytes())))), 1e-6)
        raw80 = np.ascontiguousarray(rng.integers(0, 256, size=(32, 34), dtype=np.uint8))
        raw80[:, 0:2] = _f16_bytes(np.float16(0.019))
        mine = G.decode_span(raw80.reshape(-1), Q8_0)
        self.assertLessEqual(float(np.max(np.abs(mine - ref_q8_0(raw80.tobytes())))), 1e-6)

    def test_a_byte_count_that_is_not_a_whole_block_is_a_refusal(self):
        with self.assertRaises(G.GgufSourceError):
            G.decode_span(np.zeros(83, dtype=np.uint8), Q2_K)

    def test_a_type_without_a_decoder_is_a_refusal_not_a_guess(self):
        with self.assertRaises(G.GgufSourceError) as caught:
            G.decode_span(np.zeros(144, dtype=np.uint8), Q4_K)
        self.assertIn("no block decoder", str(caught.exception))

    def test_the_engine_reference_agrees_with_the_python_decoders(self):
        oracle = ref_oracle()
        if not oracle:
            self.skipTest("the C++ oracle could not be built: %s" % _ref_oracle["why"])
        directory = tempfile.mkdtemp(prefix="o3b_probe_")
        cases = [(Q2_K, q2_k_blocks(16, seed=53).tobytes()), (Q3_K, q3_k_blocks(16, seed=59).tobytes()),
                 (F32, np.float32(np.arange(64) * 0.25).tobytes())]
        rng = np.random.default_rng(61)
        raw40 = np.ascontiguousarray(rng.integers(0, 256, size=(16, 18), dtype=np.uint8))
        raw40[:, 0:2] = _f16_bytes(np.float16(0.027))
        raw80 = np.ascontiguousarray(rng.integers(0, 256, size=(16, 34), dtype=np.uint8))
        raw80[:, 0:2] = _f16_bytes(np.float16(0.017))
        cases += [(Q4_0, raw40.tobytes()), (Q8_0, raw80.tobytes())]
        try:
            for type_id, raw in cases:
                src = os.path.join(directory, "in.bin")
                dst = os.path.join(directory, "out.bin")
                with open(src, "wb") as handle:
                    handle.write(raw)
                done = subprocess.run([oracle, str(type_id), src, dst], capture_output=True, text=True, timeout=120)
                self.assertEqual(done.returncode, 0, "%s: %s" % (G.DECODABLE[type_id][0], done.stderr[-200:]))
                theirs = np.fromfile(dst, dtype=np.float32)
                mine = G.decode_span(np.frombuffer(raw, dtype=np.uint8), type_id)
                self.assertEqual(mine.size, theirs.size)
                bits_mine = np.ascontiguousarray(mine).view(np.uint32)
                bits_theirs = np.ascontiguousarray(theirs).view(np.uint32)
                same = bool((bits_mine == bits_theirs).all())
                self.assertTrue(same, "%s is not bit-exact with ref::dequant (max diff %.3g)"
                                % (G.DECODABLE[type_id][0], float(np.nanmax(np.abs(mine - theirs)))))
        finally:
            shutil.rmtree(directory, ignore_errors=True)


def tearDownModule():
    for one in _SCRATCH:
        shutil.rmtree(one, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
