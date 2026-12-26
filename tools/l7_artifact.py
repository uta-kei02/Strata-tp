#!/usr/bin/env python3
"""l7_artifact.py -- one external artifact, read the way the tier asks of it: the header once, the
payload in runs of at most 128 MiB, and the page cache dropped straight after every run
(docs/step7_heterogeneous_distillation_and_naturalization_design.md 15.2, 15.4).

    python3 tools/l7_artifact.py --scan FILE [FILE...]
    python3 tools/l7_artifact.py --stream FILE --tensor NAME [--chunk BYTES] [--meta-out F]

Two framings are spoken for, and neither is a model word:

  * ``gguf``         -- the four magic bytes at offset 0.  tools/l7_hints.py reads that header, and
                        tools/l7_distill.py reads its rows, so this module only names the framing.
  * ``tensor-index`` -- a little-endian 64-bit header length at offset 0 with one JSON object behind
                        it: name -> {dtype, shape, offsets}.  Tensor payload bytes read: 0 until a
                        row is actually asked for.

Anything else is refused after eight bytes.  This is not caution for its own sake: the byte string a
different framing happens to have at offset 0 decodes as a header length of ~5.8e17, and the
allocation that follows it is what killed the pre-guard version of the Step 7c investigation
(logs/tmp/s7_bundle_inspect.txt keeps that traceback).  A container nobody can name must cost eight
bytes and a refusal, never a gigabyte.

Nothing in here names a model, a modality, or an architecture.  The one branch this module makes is
on a framing, and the one thing it refuses to do is interpret a dtype it has no decoder for: an
unmet dtype ships in the hint as `unknown_axes` and the mother decides what to do about it.

The 128 MiB unit is not decoration.  Step 6a and 6c stream a model through the same-sized virtual
bank (`bank128.hpp:51`, live `bank_mib 128`), and one tensor is wider than one bank on a real file
measured in §15.1 -- so the cut has to happen inside a tensor, and the cache has to be dropped at
every cut or the run pays for the platter twice.
"""
import argparse
import hashlib
import json
import os
import struct
import sys

try:
    import numpy as np
except ImportError:                                    # the scan path works without it
    np = None

MiB = 1024 * 1024

#: the unit Step 6a / 6c bank a model in, and the unit Step 7c distills an artifact node in.
BANK_BYTES = 128 * MiB

#: A tensor-index header bigger than this is not a header. The largest one measured on this box is
#: 364,784 bytes (one file carrying three components), so a terabyte here is a wrong number.
HEADER_MAX_BYTES = 1 << 30

CONTAINER_GGUF = "gguf"
CONTAINER_INDEX = "tensor-index"
CONTAINER_UNKNOWN = "unknown"

GGUF_MAGIC = b"GGUF"

#: dtype name -> (kind, bytes per element).  `kind` is `plain` (a host-endian run), `halfish`
#: (16-bit wide, needs a widening step) or `bytefloat` (a sign / exponent / mantissa byte).
#: Every name here is a dtype a tensor-index header can carry; none of them is a ggml block type,
#: and the two tables are allowed to disagree -- tools/l7_distill.py:_TYPES is the ggml one.
INDEX_TYPES = {
    "BOOL": ("plain", 1), "U8": ("plain", 1), "I8": ("plain", 1),
    "I16": ("plain", 2), "I32": ("plain", 4), "I64": ("plain", 8),
    "F16": ("plain", 2), "F32": ("plain", 4), "F64": ("plain", 8),
    "BF16": ("halfish", 2), "F8_E4M3": ("bytefloat", 1), "F8_E5M2": ("bytefloat", 1),
}

#: The dtypes this release can turn into numbers.  A dtype outside it is not guessed at: the read is
#: refused, the name ships in `unknown_axes`, and the node stays `external_only` rather than
#: sealing a bank whose payload means something to nobody (the reason l6_idle.hpp:206 gives).
DECODABLE_INDEX = sorted(k for k, v in INDEX_TYPES.items() if v[0] in ("plain", "halfish", "bytefloat"))


def _byte_float_table(significand_bits, exponent_bits, exponent_bias, finite_top):
    """A 256-entry lookup for an 8-bit float layout: sign, then exponent, then mantissa.

    `finite_top` says which of the two 8-bit layouts this is: the one that spends its all-ones exponent
    on numbers (and keeps only the last encoding for "not a number"), or the one that keeps the
    infinities and reads an all-ones exponent with any mantissa bit as "not a number".  Built once per
    name, never per row -- a per-row decision is how an exponent table becomes a slow guess.
    """
    mantissa_mask = (1 << significand_bits) - 1
    exponent_max = (1 << exponent_bits) - 1
    table = []
    for raw in range(256):
        sign = -1.0 if (raw >> (exponent_bits + significand_bits)) & 1 else 1.0
        exponent = (raw >> significand_bits) & exponent_max
        mantissa = raw & mantissa_mask
        if exponent == exponent_max:
            if not finite_top:
                table.append(float("nan") if mantissa else sign * float("inf"))
            elif mantissa == mantissa_mask:
                table.append(float("nan"))
            else:
                table.append(sign * (1.0 + mantissa / float(1 << significand_bits)) *
                             2.0 ** (exponent - exponent_bias))
        elif exponent == 0:
            table.append(sign * (mantissa / float(1 << significand_bits)) * 2.0 ** (1 - exponent_bias))
        else:
            table.append(sign * (1.0 + mantissa / float(1 << significand_bits)) *
                         2.0 ** (exponent - exponent_bias))
    return table


_BYTE_FLOAT_TABLES = {
    "F8_E4M3": _byte_float_table(3, 4, 7, True),      # no infinities; 0x7f is not-a-number
    "F8_E5M2": _byte_float_table(2, 5, 15, False),    # keeps infinities; 0x7c is one of them
}


def decodable(dtype_name):
    """True when this release can turn `dtype_name` into numbers -- a fact, never a guess."""
    return str(dtype_name or "").strip().upper() in DECODABLE_INDEX


def row_bytes(dtype_name, n_values):
    """Bytes one run of `n_values` elements of `dtype_name` occupies. These framings are element
    aligned, so there is no block table to consult and nothing to round."""
    key = str(dtype_name or "").strip().upper()
    if key not in INDEX_TYPES:
        raise ValueError("%s is not a dtype this reader knows (%s)" % (dtype_name or "(none)",
                                                                       ", ".join(DECODABLE_INDEX)))
    if int(n_values) <= 0:
        return 0
    return int(n_values) * INDEX_TYPES[key][1]


def decode(dtype_name, buf, n_values):
    """One contiguous run of `n_values` elements -> float32, the shape tools/l7_distill.py:472 answers."""
    key = str(dtype_name or "").strip().upper()
    if key not in INDEX_TYPES:
        raise IOError("%s cannot be read here.  This release decodes %s; a dtype it has never met is "
                      "refused rather than guessed, because a wrong byte layout lands a bank of "
                      "meaningless bytes" % (dtype_name or "(none)", ", ".join(DECODABLE_INDEX)))
    if np is None:
        raise IOError("turning %s into numbers needs numpy, and this interpreter has none" % key)
    if int(n_values) <= 0:
        return np.zeros(0, dtype=np.float32)
    kind, width = INDEX_TYPES[key]
    want = int(n_values) * width
    if len(buf) < want:
        raise IOError("%s: %d byte(s) for %d value(s) is short of the %d the dtype needs"
                      % (key, len(buf), int(n_values), want))
    raw = bytes(buf[:want])
    if kind == "plain":
        numpy_kind = {"BOOL": "?", "U8": "|u1", "I8": "|i1", "I16": "<i2", "I32": "<i4",
                      "I64": "<i8", "F16": "<f2", "F32": "<f4", "F64": "<f8"}[key]
        return np.frombuffer(raw, dtype=numpy_kind, count=int(n_values)).astype(np.float32)
    if kind == "halfish":
        return (np.frombuffer(raw, dtype="<u2", count=int(n_values)).astype(np.uint32) << 16).view(np.float32)
    table = _BYTE_FLOAT_TABLES[key]
    as_bytes = np.frombuffer(raw, dtype=np.uint8, count=int(n_values))
    out = np.array([table[int(v)] for v in as_bytes], dtype=np.float32)
    return out


def is_finite(values):
    """False when a decoded run carries a NaN or an infinity -- one place, so no caller guesses."""
    if np is None:
        raise IOError("checking a decoded run needs numpy, and this interpreter has none")
    return bool(np.isfinite(values).all())


def sniff(path):
    """Eight bytes decide the framing.  Payload bytes read: at most 8, always closed after."""
    answer = {"path": os.path.abspath(path), "container": CONTAINER_UNKNOWN, "why": "", "bytes_read": 0,
              "file_size": 0}
    try:
        st = os.stat(path)
    except OSError as exc:
        answer["why"] = "cannot stat %s (%s)" % (path, exc.__class__.__name__)
        return answer
    answer["file_size"] = st.st_size
    if not os.path.isfile(path):
        answer["why"] = "%s is not a regular file" % os.path.basename(path)
        return answer
    with open(path, "rb") as fh:
        head = fh.read(8)
        answer["bytes_read"] = len(head)
        if head[:4] == GGUF_MAGIC:
            answer["container"] = CONTAINER_GGUF
            return answer
        if len(head) < 8:
            answer["why"] = "too short for any framing this module speaks (%d byte(s))" % len(head)
            return answer
        (n,) = struct.unpack("<Q", head)
        if n < 2 or n > min(st.st_size - 8, HEADER_MAX_BYTES):
            answer["why"] = ("header length prefix %d is not a plausible JSON header for a %d byte file"
                             % (n, st.st_size))
            return answer
        if head[:1] in (b"\x80", b"\x02"):
            answer["why"] = ("offset 0 holds %s, which is a pickle opcode and not a length prefix"
                             % "0x80")
            return answer
        probe = fh.read(1)
        answer["bytes_read"] = len(head) + len(probe)
        if probe != b"{":
            answer["why"] = ("header length prefix %d points at %r, not at a JSON object"
                             % (n, probe))
            return answer
        answer["container"] = CONTAINER_INDEX
        return answer


def read_index(path, max_header_bytes=HEADER_MAX_BYTES):
    """The tensor index of one `tensor-index` file: name -> dtype / shape / offsets.  Payload: 0."""
    cap = int(max_header_bytes)
    if cap > HEADER_MAX_BYTES:
        cap = HEADER_MAX_BYTES
    with open(path, "rb") as fh:
        head = fh.read(8)
        read_bytes = len(head)
        if len(head) < 8:
            raise IOError("%s: too short for a header length prefix" % os.path.basename(path))
        (n,) = struct.unpack("<Q", head)
        size = os.fstat(fh.fileno()).st_size
        if n < 2 or n > min(size - 8, cap):
            raise IOError("%s: header length prefix %d is not a plausible JSON header for a %d byte "
                          "file (this reader speaks the gguf magic and the tensor-index framing, and "
                          "refuses everything else after 8 bytes)"
                          % (os.path.basename(path), n, size))
        blob = fh.read(n)
        read_bytes += len(blob)
        if len(blob) != n:
            raise IOError("%s: header said %d byte(s) and the file answered %d"
                          % (os.path.basename(path), n, len(blob)))
        if blob[:1] != b"{":
            raise IOError("%s: header does not open with a JSON object" % os.path.basename(path))
    try:
        doc = json.loads(blob.decode("utf-8"))
    except Exception as exc:                              # noqa: BLE001
        raise IOError("%s: header json unparseable (%s)" % (os.path.basename(path), exc))
    if not isinstance(doc, dict):
        raise IOError("%s: header json is not an object" % os.path.basename(path))
    meta = doc.pop("__metadata__", None)
    tensors = {}
    for name in sorted(doc):
        row = doc[name]
        if not isinstance(row, dict) or "dtype" not in row or "shape" not in row:
            raise IOError("%s: header entry %r is not a tensor index row" % (os.path.basename(path), name))
        offs = row.get("data_offsets") or row.get("offsets") or [0, 0]
        if not (isinstance(offs, (list, tuple)) and len(offs) == 2):
            raise IOError("%s: tensor %r carries offsets %r" % (os.path.basename(path), name, offs))
        lo, hi = int(offs[0]), int(offs[1])
        shape = [int(x) for x in row["shape"]]
        dtype = str(row["dtype"]).strip().upper()
        n_values = 1
        for d in shape:
            n_values *= max(d, 0)
        if hi < lo:
            raise IOError("%s: tensor %r runs backwards (%d..%d)" % (os.path.basename(path), name, lo, hi))
        if hi - lo != row_bytes(dtype, n_values) and dtype in INDEX_TYPES:
            raise IOError("%s: tensor %r says %d byte(s) for %d value(s) of %s, which wants %d"
                          % (os.path.basename(path), name, hi - lo, n_values, dtype,
                             row_bytes(dtype, n_values)))
        tensors[name] = {"name": name, "dtype": dtype, "shape": shape, "dims": list(shape),
                         "off": lo, "offset": lo, "bytes": hi - lo, "values": n_values,
                         "type_id": None}
    meta_keys = sorted(meta) if isinstance(meta, dict) else []
    # An index says where a tensor sits *inside the data section*, which begins after the 8-byte
    # length prefix and the header itself.  Reading a row at the unshifted number shifts every row by
    # the header length -- the same trap as a GGUF's alignment padding (tools/l7_distill.py:payload_start).
    payload_start = 8 + n
    for row in tensors.values():
        row["abs_off"] = payload_start + int(row["off"])
    return {"path": os.path.abspath(path), "container": CONTAINER_INDEX, "tensors": tensors,
            "n_tensors": len(tensors), "header_bytes": n, "bytes_read": read_bytes, "file_size": size,
            "payload_start": payload_start, "metadata_keys": meta_keys,
            "tensor_bytes": max((t["off"] + t["bytes"] for t in tensors.values()), default=0)}


def slice_ranges(offset, nbytes, chunk=BANK_BYTES):
    """The cuts a run of `nbytes` at `offset` is read in: every piece at most one bank wide.

    One tensor is wider than one bank on a real artifact (§15.1: 263,192,576 bytes in one tensor),
    so a single read of it would park a quarter of the RAM frame in one allocation.  The ranges are
    half-open and cover the run exactly, which is what lets a resumed run pick up at the same cut.
    """
    want = int(nbytes)
    if want <= 0:
        return []
    step = int(chunk) if int(chunk) > 0 else BANK_BYTES
    base = int(offset)
    out = []
    left = want
    while left > 0:
        take = min(step, left)
        out.append((base, take))
        base += take
        left -= take
    return out


class ArtifactFile(object):
    """A tensor-index artifact read the way the tier asks of it: the index once, rows by pread, cache
    dropped after every run.  Duck-typed against tools/l7_distill.py:541 so one bridge reads either
    framing and is graded against the same numbers."""

    def __init__(self, path, max_read_bytes=4 * 1024 ** 3, chunk=BANK_BYTES):
        self.path = os.path.abspath(path)
        if not os.path.isfile(self.path):
            raise IOError("no artifact at %s" % self.path)
        sniffed = sniff(self.path)
        if sniffed["container"] != CONTAINER_INDEX:
            raise IOError("%s: %s -- this reader opens the tensor-index framing here"
                          % (os.path.basename(path), sniffed["why"] or "not the tensor-index framing"))
        index = read_index(self.path)
        self.index = index
        self.parsed = index
        self.byname = dict((k, v) for k, v in index["tensors"].items())
        self.payload_start = int(index["payload_start"])
        self.container = CONTAINER_INDEX
        self.fh = open(self.path, "rb")
        self.max_read_bytes = int(max_read_bytes)
        self.chunk = int(chunk) if int(chunk) > 0 else BANK_BYTES
        self.read_bytes = 0
        self.read_calls = 0
        self.slice_calls = 0
        self.dropped_calls = 0
        self.dropped_bytes = 0
        st = os.fstat(self.fh.fileno())
        self.inode = st.st_ino
        self.source_size = st.st_size
        self.source_mtime = int(st.st_mtime)

    def close(self):
        try:
            self.fh.close()
        except Exception:
            pass

    def tensor(self, name):
        row = self.byname.get(name)
        if row is None:
            raise IOError("%s has no tensor named %r" % (os.path.basename(self.path), name))
        return row

    def type_of(self, name):
        return str(self.tensor(name)["dtype"])

    def names(self):
        return sorted(self.byname)

    def read_at(self, offset, nbytes):
        """`nbytes` at `offset`, read in runs of at most one bank, each run dropped from the page
        cache as soon as it is in hand.  The file is opened read-only and never written."""
        need = int(nbytes)
        if need < 0:
            raise IOError("asked for %d byte(s)" % need)
        if self.read_bytes + need > self.max_read_bytes:
            raise IOError("this run's read budget of %d byte(s) is spent (asked for %d more)"
                          % (self.max_read_bytes, need))
        off = int(offset)
        if off + need > self.source_size:
            raise IOError("%s: bytes %d..%d run past the end of a %d byte file"
                          % (os.path.basename(self.path), off, off + need, self.source_size))
        self.fh.seek(off)
        parts = []
        for start, take in slice_ranges(off, need, self.chunk):
            self.fh.seek(start)
            piece = self.fh.read(take)
            if len(piece) != take:
                raise IOError("short read of %d byte(s) at %d in %s"
                              % (take, start, os.path.basename(self.path)))
            parts.append(piece)
            self.slice_calls += 1
            try:
                os.posix_fadvise(self.fh.fileno(), start, len(piece), os.POSIX_FADV_DONTNEED)
                self.dropped_calls += 1
                self.dropped_bytes += len(piece)
            except (AttributeError, OSError):
                pass
        self.read_bytes += sum(len(p) for p in parts)
        self.read_calls += 1
        return b"".join(parts)

    def read_tensor(self, name, dtype=None):
        """Every value of one tensor, one bank at a time -> float32. NaN and infinity refuse."""
        row = self.tensor(name)
        kind = str(dtype or row["dtype"]).strip().upper()
        if kind != str(row["dtype"]).strip().upper():
            raise IOError("%s: asked to read %s and the file stores %s"
                          % (name, kind, row["dtype"]))
        buf = self.read_at(self.payload_start + int(row["off"]), row["bytes"])
        values = decode(kind, buf, row["values"])
        if not np.isfinite(values).all():
            raise IOError("%s decoded with a NaN or an infinity" % name)
        return values

    def inode_now(self):
        st = os.stat(self.path)
        return st.st_ino

    def facts(self):
        return {"path": self.path, "container": self.container, "inode": self.inode,
                "size": self.source_size, "tensors": self.index["n_tensors"],
                "header_bytes": self.index["header_bytes"], "read_bytes": self.read_bytes,
                "read_calls": self.read_calls, "slice_calls": self.slice_calls,
                "dropped_calls": self.dropped_calls, "dropped_bytes": self.dropped_bytes,
                "chunk_bytes": self.chunk, "payload_start": self.payload_start}


def main(argv=None):
    ap = argparse.ArgumentParser(description="read one artifact container's header, or stream one tensor")
    ap.add_argument("--scan", nargs="+", metavar="FILE", help="header facts for each file, payload read 0")
    ap.add_argument("--stream", metavar="FILE", help="stream one tensor of this artifact")
    ap.add_argument("--tensor", default="", help="the tensor name to stream")
    ap.add_argument("--chunk", type=int, default=BANK_BYTES, help="bytes per run (default one 128 MiB bank)")
    ap.add_argument("--max-read-bytes", type=int, default=4 * 1024 ** 3)
    ap.add_argument("--meta-out", help="write the machine-readable facts here")
    ap.add_argument("--json", action="store_true", help="one JSON line per file instead of prose")
    if not argv:
        argv = sys.argv[1:]
    args = ap.parse_args(argv)

    if args.stream:
        if not args.tensor:
            raise SystemExit("--stream needs --tensor")
        before = os.stat(args.stream)
        art = ArtifactFile(args.stream, max_read_bytes=args.max_read_bytes, chunk=args.chunk)
        values = art.read_tensor(args.tensor)
        after = os.stat(args.stream)
        answer = {"ok": True, "stage": "streamed", "tensor": args.tensor, "values": int(values.size),
                  "dtype": art.type_of(args.tensor), "shape": list(art.tensor(args.tensor)["shape"]),
                  "bytes": int(art.tensor(args.tensor)["bytes"]), "sha256": hashlib.sha256(
                      np.ascontiguousarray(values, dtype=np.float32).tobytes()).hexdigest(),
                  "min": float(values.min()) if values.size else 0.0,
                  "max": float(values.max()) if values.size else 0.0,
                  "finite": bool(np.isfinite(values).all()), **art.facts(),
                  "inode_unchanged": before.st_ino == after.st_ino,
                  "size_unchanged": before.st_size == after.st_size,
                  "mtime_unchanged": int(before.st_mtime) == int(after.st_mtime)}
        if args.meta_out:
            with open(args.meta_out, "w", encoding="utf-8") as fh:
                json.dump(answer, fh, sort_keys=True, indent=1)
                fh.write("\n")
        print(json.dumps(answer, sort_keys=True))
        art.close()
        return 0 if answer["inode_unchanged"] and answer["size_unchanged"] else 1

    rc = 0
    for path in (args.scan or []):
        got = sniff(path)
        if got["container"] == CONTAINER_INDEX:
            try:
                index = read_index(path)
            except IOError as exc:
                got["why"] = str(exc)
                got["container"] = CONTAINER_UNKNOWN
                index = None
            if index is not None:
                dtypes = {}
                for row in index["tensors"].values():
                    dtypes[row["dtype"]] = dtypes.get(row["dtype"], 0) + 1
                over = [(name, row["bytes"], len(slice_ranges(row["off"], row["bytes"])))
                        for name, row in index["tensors"].items() if row["bytes"] > BANK_BYTES]
                over.sort(key=lambda x: -x[1])
                got.update({"tensors": index["n_tensors"], "tensor_bytes": index["tensor_bytes"],
                            "banks": (index["tensor_bytes"] + BANK_BYTES - 1) // BANK_BYTES,
                            "header_bytes": index["header_bytes"], "dtypes": dtypes,
                            "undecodable_dtypes": sorted(k for k in dtypes if not decodable(k)),
                            "over_bank_tensors": len(over),
                            "largest_tensor_bytes": max((r["bytes"] for r in index["tensors"].values()),
                                                        default=0),
                            "largest_tensor_slices": over[0][2] if over else 1})
        elif got["container"] == CONTAINER_UNKNOWN:
            rc = 2
        if args.json:
            print(json.dumps(got, sort_keys=True))
        else:
            print("%-92s %-13s bytes_read=%-9d %s" % (
                got["path"], got["container"], got["bytes_read"],
                got["why"] or ("tensors=%d tensor_bytes=%d banks=%d dtypes=%s"
                               % (got.get("tensors", 0), got.get("tensor_bytes", 0), got.get("banks", 0),
                                  ",".join("%s:%d" % kv for kv in sorted(
                                      (got.get("dtypes") or {}).items()))))))
    return rc


if __name__ == "__main__":
    sys.exit(main())
