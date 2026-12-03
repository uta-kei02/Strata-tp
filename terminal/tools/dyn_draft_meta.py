"""tools/dyn_draft_meta.py - the draft vocabulary meta, written from the tokenizer the server already has.

WHY IT EXISTS. A draft head scores M_card rows of the model's own `output.weight`, and which rows those are is a
choice: the ids this conversation actually produces are the ones worth having. The engine makes that choice while it
answers (`engine/src/split/src/dyn_draft_core.hpp`), but it cannot tell what an id SAYS - the weights it reads carry
no text - and it must not care which model form those weights came in. So the server, which has already loaded a
tokenizer for a completely different reason, writes the answer once at start-up and hands the engine a file: twelve
bytes of header and then two bytes an id, its script and how common it is. 248,320 ids is 497 KB.

WHAT THAT BUYS. GGUF, safetensors, a Strata pack: this reads `vocab.json` / `tokenizer.json`, never a weight file, so
the same feature works for a model the engine loads in any of those forms. Nothing here names a vocabulary size, a
hidden width, or a language: the scripts come from a range table, and an id that matches none of them is `other`.

THE RULES ARE THE ENGINE'S, NOT THIS FILE'S. The script names, the character range table and the order of both are
generated out of `dyn_draft_core.hpp` by `out/_work/p11_dyn_draft/pygen/mk_module.py`, and a token classified here
must classify the same way there - the two disagree, and the frame gets filled with rows for a script the prompt is
not written in. `main()` prints the table of what a vocabulary classifies as, which is how that equality is checked.

A run without FNX_DYN_DRAFT never imports this file, and nothing here writes anything for it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

# dyn_draft_core.hpp's kMagic ("FNDM" little endian) and kMetaVersion, and the header's size
MAGIC = 0x4D444E46
VERSION = 1
HEADER = 12

# enum Script, in its order. The names are what the engine's one line per swap prints, so they are the contract too.
SCRIPTS: tuple[str, ...] = (
    "arabic",
    "bopomofo",
    "cjk_symbol",
    "control",
    "cyrillic",
    "digit",
    "frag_other",
    "greek",
    "han",
    "hangul",
    "hebrew",
    "indic",
    "kana",
    "latin",
    "other",
    "space",
    "symbol",
    "thai",
)

# The ids every draft vocabulary already holds: they carry no language, so they never stand up as a band of their own.
BASE = frozenset({"latin", "space", "digit", "symbol", "control", "cjk_symbol"})

_INDEX = {name: i for i, name in enumerate(SCRIPTS)}
FRAG = _INDEX["frag_other"]
OTHER = _INDEX["other"]
SPACE = _INDEX["space"]

# 196 ranges of code points, first match wins, in dyn_draft_core.hpp's `ranges()` order. Three blocks: the
# exceptions where an NFKC reading moves a character out of its own block, the blocks, and the exceptions whose NFKC
# reading lands inside a block. What none of them mentions is `control` - unassigned, or a real control, or a currency
# sign - and which of those it is never changes what the engine does with the id.
_RANGES: tuple[tuple[int, int, int], ...] = (
    # NFKC moves these out of their own block
    (0x374, 0x374, 13), (0x37A, 0x37A, 14), (0x37E, 0x37E, 16), (0x384, 0x385, 3), (0x387, 0x387, 16),
    (0x3038, 0x303A, 8), (0x309B, 0x309C, 3), (0xFC5E, 0xFC63, 14), (0xFE70, 0xFE70, 14), (0xFE72, 0xFE72, 14),
    (0xFE74, 0xFE74, 14), (0xFE76, 0xFE76, 14), (0xFE78, 0xFE78, 14), (0xFE7A, 0xFE7A, 14), (0xFE7C, 0xFE7C, 14),
    (0xFE7E, 0xFE7E, 14),
    # the blocks
    (0x41, 0x5A, 13), (0x61, 0x7A, 13), (0xC0, 0x24F, 13), (0x250, 0x2FF, 13), (0x1E00, 0x1EFF, 13),
    (0x370, 0x3FF, 7), (0x400, 0x52F, 4), (0x530, 0x58F, 14), (0x590, 0x5FF, 10), (0x600, 0x6FF, 0),
    (0x750, 0x77F, 0), (0x7C0, 0x8FF, 0), (0x900, 0xDFF, 11), (0xE00, 0xEFF, 17), (0x1000, 0x109F, 14),
    (0x10A0, 0x10FF, 14), (0x1100, 0x11FF, 9), (0x1200, 0x137F, 14), (0x20000, 0x3134F, 8), (0x3000, 0x303F, 2),
    (0x3041, 0x309F, 12), (0x30A0, 0x30FF, 12), (0x3100, 0x312F, 1), (0x3130, 0x318F, 9), (0x31F0, 0x31FF, 12),
    (0x3400, 0x4DBF, 8), (0x4E00, 0x9FFF, 8), (0xA960, 0xA97F, 9), (0xAC00, 0xD7AF, 9), (0xD7B0, 0xD7FF, 9),
    (0xF900, 0xFAFF, 8), (0xFB50, 0xFDFF, 0), (0xFE70, 0xFEFF, 0), (0x1B000, 0x1B16F, 12),
    # NFKC reads these into a block
    (0xB5, 0xB5, 7), (0x1D5D, 0x1D61, 7), (0x1D66, 0x1D6A, 7), (0x1D78, 0x1D78, 4), (0x1DBF, 0x1DBF, 7),
    (0x1F71, 0x1F71, 7), (0x1F73, 0x1F73, 7), (0x1F75, 0x1F75, 7), (0x1F77, 0x1F77, 7), (0x1F79, 0x1F79, 7),
    (0x1F7B, 0x1F7B, 7), (0x1F7D, 0x1F7D, 7), (0x1FBB, 0x1FBB, 7), (0x1FBE, 0x1FBE, 7), (0x1FC9, 0x1FC9, 7),
    (0x1FCB, 0x1FCB, 7), (0x1FD3, 0x1FD3, 7), (0x1FDB, 0x1FDB, 7), (0x1FE3, 0x1FE3, 7), (0x1FEB, 0x1FEB, 7),
    (0x1FF9, 0x1FF9, 7), (0x1FFB, 0x1FFB, 7), (0x2126, 0x2126, 7), (0x2135, 0x2138, 10), (0x213C, 0x213F, 7),
    (0x2E9F, 0x2E9F, 8), (0x2EF3, 0x2EF3, 8), (0x2F00, 0x2FD5, 8), (0x3192, 0x319F, 8), (0x3244, 0x3247, 8),
    (0x3260, 0x327E, 9), (0x3280, 0x32B0, 8), (0x32D0, 0x32FE, 12), (0x32FF, 0x32FF, 8), (0x3300, 0x3357, 12),
    (0x337B, 0x337F, 8), (0x3382, 0x3382, 7), (0x338C, 0x338D, 7), (0x3395, 0x3395, 7), (0x339B, 0x339B, 7),
    (0x33B2, 0x33B2, 7), (0x33B6, 0x33B6, 7), (0x33BC, 0x33BC, 7), (0xA69C, 0xA69D, 4), (0xFB1D, 0xFB1D, 10),
    (0xFB1F, 0xFB28, 10), (0xFB2A, 0xFB36, 10), (0xFB38, 0xFB3C, 10), (0xFB3E, 0xFB3E, 10), (0xFB40, 0xFB41, 10),
    (0xFB43, 0xFB44, 10), (0xFB46, 0xFB4F, 10), (0xFF65, 0xFF9F, 12), (0xFFA0, 0xFFBE, 9), (0xFFC2, 0xFFC7, 9),
    (0xFFCA, 0xFFCF, 9), (0xFFD2, 0xFFD7, 9), (0xFFDA, 0xFFDC, 9), (0x1D6A8, 0x1D6C0, 7), (0x1D6C2, 0x1D6DA, 7),
    (0x1D6DC, 0x1D6FA, 7), (0x1D6FC, 0x1D714, 7), (0x1D716, 0x1D734, 7), (0x1D736, 0x1D74E, 7),
    (0x1D750, 0x1D76E, 7), (0x1D770, 0x1D788, 7), (0x1D78A, 0x1D7A8, 7), (0x1D7AA, 0x1D7C2, 7),
    (0x1D7C4, 0x1D7CB, 7), (0x1E030, 0x1E049, 4), (0x1E04B, 0x1E06B, 4), (0x1E06D, 0x1E06D, 4),
    (0x1EE00, 0x1EE03, 0), (0x1EE05, 0x1EE1F, 0), (0x1EE21, 0x1EE22, 0), (0x1EE24, 0x1EE24, 0),
    (0x1EE27, 0x1EE27, 0), (0x1EE29, 0x1EE32, 0), (0x1EE34, 0x1EE37, 0), (0x1EE39, 0x1EE39, 0),
    (0x1EE3B, 0x1EE3B, 0), (0x1EE42, 0x1EE42, 0), (0x1EE47, 0x1EE47, 0), (0x1EE49, 0x1EE49, 0),
    (0x1EE4B, 0x1EE4B, 0), (0x1EE4D, 0x1EE4F, 0), (0x1EE51, 0x1EE52, 0), (0x1EE54, 0x1EE54, 0),
    (0x1EE57, 0x1EE57, 0), (0x1EE59, 0x1EE59, 0), (0x1EE5B, 0x1EE5B, 0), (0x1EE5D, 0x1EE5D, 0),
    (0x1EE5F, 0x1EE5F, 0), (0x1EE61, 0x1EE62, 0), (0x1EE64, 0x1EE64, 0), (0x1EE67, 0x1EE6A, 0),
    (0x1EE6C, 0x1EE72, 0), (0x1EE74, 0x1EE77, 0), (0x1EE79, 0x1EE7C, 0), (0x1EE7E, 0x1EE7E, 0),
    (0x1EE80, 0x1EE89, 0), (0x1EE8B, 0x1EE9B, 0), (0x1EEA1, 0x1EEA3, 0), (0x1EEA5, 0x1EEA9, 0),
    (0x1EEAB, 0x1EEBB, 0), (0x1F200, 0x1F202, 12), (0x1F210, 0x1F212, 8), (0x1F213, 0x1F213, 12),
    (0x1F214, 0x1F23B, 8), (0x1F250, 0x1F251, 8),
    # the ASCII and Latin-1 base, so a token of punctuation or digits reads as what it is
    (0x20, 0x20, 15), (0x21, 0x23, 16), (0x25, 0x2B, 16), (0x2C, 0x2F, 16), (0x30, 0x39, 5), (0x3A, 0x3B, 16),
    (0x3F, 0x40, 16), (0x5B, 0x5D, 16), (0x5F, 0x5F, 16), (0x7B, 0x7B, 16), (0x7D, 0x7D, 16), (0xA0, 0xA0, 15),
    (0xA1, 0xA1, 16), (0xA7, 0xA7, 16), (0xAA, 0xAA, 13), (0xAB, 0xAB, 16), (0xB2, 0xB3, 5), (0xB6, 0xB7, 16),
    (0xB9, 0xB9, 5), (0xBA, 0xBA, 13), (0xBB, 0xBB, 16), (0xBC, 0xBE, 5), (0xBF, 0xBF, 16), (0x300, 0x36F, 16),
    (0x1AB0, 0x1AFF, 16), (0x1DC0, 0x1DFF, 16), (0x2000, 0x200A, 15), (0x2010, 0x2027, 16), (0x2028, 0x2029, 15),
    (0x202A, 0x202E, 3), (0x202F, 0x202F, 15), (0x2030, 0x205E, 16), (0x205F, 0x205F, 15), (0x2060, 0x206F, 3),
    (0x20D0, 0x20F0, 16), (0xFE20, 0xFE2F, 16),
)


def nfkc_lite(cp: int) -> int:
    """What the tokenizer reads a fullwidth or compatibility form as: U+FF01..U+FF5E are ASCII one shift over."""
    return cp - 0xFEE0 if 0xFF01 <= cp <= 0xFF5E else cp


def char_group(cp: int) -> int:
    """The script index of one code point, from the table above; nothing it mentions is `control`."""
    cp = nfkc_lite(cp)
    for lo, hi, g in _RANGES:
        if lo <= cp <= hi:
            return g
    return _INDEX["control"]


def is_spaceish(cp: int) -> bool:
    """Python's str.isspace(): the separators plus the four controls that end a line. A token of nothing but these
    carries no script of its own."""
    return (0x09 <= cp <= 0x0D or 0x1C <= cp <= 0x1F or cp in (0x20, 0x85, 0xA0, 0x1680)
            or 0x2000 <= cp <= 0x200A or cp in (0x2028, 0x2029, 0x202F, 0x205F, 0x3000))


def _byte_of(cp: int) -> int:
    """GPT-2's byte alphabet: the 188 printable bytes stand for themselves and the 68 the table skips live at
    U+0100 up. A code point the table has no byte for is what the real tokenizer reads it as: '?'."""
    if 33 <= cp <= 126 or 161 <= cp <= 172 or 174 <= cp <= 255:
        return cp
    if 0x100 <= cp < 0x121:
        return cp - 0x100
    if 0x121 <= cp < 0x143:
        return 127 + (cp - 0x121)
    if cp == 0x143:
        return 173
    return 0x3F


def _is_table_cp(cp: int) -> bool:
    """Does this code point stand for a byte, the way a byte-level BPE vocabulary writes one?"""
    return 33 <= cp <= 126 or 161 <= cp <= 172 or 174 <= cp <= 255 or 0x100 <= cp <= 0x143


def token_bytes(tok: str) -> bytes:
    """A token's text as the bytes it stands for, whichever way a vocabulary spells it.

    A byte-level BPE (GPT-2, Qwen, the tokenizers Strata runs on) writes bytes with the table above, so every
    character of one of its tokens comes back as the byte it means. A vocabulary that writes real text instead
    (SentencePiece, some GGUFs) holds code points the table has no byte for, and those keep their own UTF-8. Both
    readings land on the same characters, and neither is a special case here - which is what lets one meta file serve
    every model form without naming one.
    """
    out = bytearray()
    for ch in tok:
        if _is_table_cp(ord(ch)):
            out.append(_byte_of(ord(ch)))
        else:
            out += ch.encode("utf-8", "replace")     # a lone surrogate is "?", which is what the engine reads too
    return bytes(out)


def frag_group(b: bytes) -> int:
    """A token that is a piece of a UTF-8 sequence: its leading byte says which script it most likely belongs to.
    Only the unambiguous ones; the rest is `frag_other`, which no band can be built from but which the engine's
    seen-id tier still reaches."""
    n = len(b)
    for i, x in enumerate(b):
        if x < 0xC0:
            continue
        nxt = b[i + 1] if i + 1 < n else -1
        if x <= 0xC3:
            return _INDEX["latin"]
        if x in (0xCE, 0xCF):
            return _INDEX["greek"]
        if x in (0xD0, 0xD1):
            return _INDEX["cyrillic"]
        if x in (0xD8, 0xD9):
            return _INDEX["arabic"]
        if x == 0xE3:
            return _INDEX["cjk_symbol"] if nxt == 0x80 else _INDEX["kana"]
        if 0xE4 <= x <= 0xE9:
            return _INDEX["han"]
        if 0xEA <= x <= 0xED:
            return _INDEX["hangul"]
        if 0xE0 <= x <= 0xE2:
            return _INDEX["indic"]
        return OTHER
    return FRAG


def classify_token(tok: str) -> str:
    """The script of one vocabulary id, by name: the script that holds most of the characters of the text its bytes
    make (a tie goes to whichever appears first). With nothing to read, a partial sequence says which script by its
    leading byte, a token of spaces says nothing, and the rest is `frag_other`."""
    b = token_bytes(tok or "")
    cut, cps = len(b), []
    while cut > 0:
        try:
            cps = list(b[:cut].decode("utf-8"))
            break
        except UnicodeDecodeError:
            cut -= 1
    if not cps:
        cut = 0 if cut == 0 else cut      # nothing decoded: the bytes are one bare fragment

    counts: dict[int, int] = {}
    order: list[int] = []
    for ch in cps:
        g = char_group(ord(ch))
        if SCRIPTS[g] in BASE:
            continue
        if counts.get(g, 0) == 0:
            order.append(g)
        counts[g] = counts.get(g, 0) + 1
    if order:
        best = order[0]
        for g in order[1:]:
            if counts[g] > counts[best]:
                best = g
        return SCRIPTS[best]

    if b and cps and all(is_spaceish(ord(ch)) for ch in cps):
        return SCRIPTS[frag_group(b) if cut < len(b) else char_group(ord(cps[0]))]
    if cps:
        for ch in cps:
            if not is_spaceish(ord(ch)):
                return SCRIPTS[char_group(ord(ch))]
        return SCRIPTS[SPACE]
    if not b:
        return SCRIPTS[FRAG]
    return SCRIPTS[FRAG if cut == 0 else frag_group(b)]


def rank_of(i: int, vocab: int) -> int:
    """How common an id is, from the only order a byte-level BPE vocabulary gives away for free: its own number.
    A low id is an early merge, which is a common string. Quantised to a byte, and nothing about a model in it."""
    return min(255, (i * 256) // vocab) if vocab else 0


def signature(tokens: list[str]) -> str:
    """A fingerprint of one vocabulary: its size and every token's text. The meta file's name carries it, so a cached
    meta can never be read against a different vocabulary - and a stale one is simply not the name we ask for."""
    h = hashlib.sha256()
    h.update(("%d\x00" % len(tokens)).encode("ascii"))
    for t in tokens:
        h.update((t or "").encode("utf-8", "replace"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def meta_bytes(tokens: list[str]) -> bytes:
    """The whole file: header plus two bytes an id. Built in one pass, with no model's numbers in it."""
    vocab = len(tokens)
    pair = bytearray(2 * vocab)
    for i, t in enumerate(tokens):
        pair[2 * i] = _INDEX[classify_token(t)]
        pair[2 * i + 1] = rank_of(i, vocab)
    return MAGIC.to_bytes(4, "little") + VERSION.to_bytes(4, "little") + vocab.to_bytes(4, "little") + bytes(pair)


def ensure_meta(base: Path | str, tokens: list[str]) -> tuple[Path, bool]:
    """The meta file for `tokens`, under `base` (the run's own working directory - never the pack, never /tmp), and
    whether this call is the one that wrote it. A file that is already there with the right size is reused as is."""
    name = "dyn_draft_meta-v%d-%s.bin" % (len(tokens), signature(tokens))
    path = Path(base) / name
    want = HEADER + 2 * len(tokens)
    if path.exists() and path.stat().st_size == want:
        return path, False
    data = meta_bytes(tokens)
    fd, tmp = tempfile.mkstemp(prefix=name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path, True


def tokens_from_pack(tokenizer_dir: Path | str) -> list[str]:
    """The vocabulary of a model directory, in id order, from whichever files are there: a Strata pack's `vocab.json`,
    else a Hugging Face `vocab.json` (token -> id), else `tokenizer.json`'s added_tokens. Nothing opens a weight file."""
    d = Path(tokenizer_dir)
    vj = d / "vocab.json"
    if vj.exists():
        try:
            vocab = json.loads(vj.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            vocab = None
        if isinstance(vocab, dict) and vocab:
            if set(vocab.values()) == set(range(len(vocab))):
                tokens = [None] * len(vocab)
                for text, i in vocab.items():
                    tokens[i] = text
                return [t if t is not None else "" for t in tokens]
    tj = d / "tokenizer.json"
    if tj.exists():
        cfg = json.loads(tj.read_text(encoding="utf-8"))
        vocab = cfg.get("model", {}).get("vocab")
        if isinstance(vocab, dict) and vocab:
            tokens = [""] * len(vocab)
            for text, i in vocab.items():
                if 0 <= int(i) < len(tokens):
                    tokens[int(i)] = text
            return tokens
    if tj.exists():
        cfg = json.loads(tj.read_text(encoding="utf-8"))
        return [t.get("content", "") for t in cfg.get("added_tokens", [])]
    raise SystemExit("%s holds no vocab.json and no tokenizer.json" % d)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tokenizer-dir", help="the model directory: its vocab.json / tokenizer.json, not its weights")
    ap.add_argument("--out", help="write the meta here instead of under --base")
    ap.add_argument("--base", help="the run's working directory: the meta is cached there, named after the vocabulary")
    ap.add_argument("--report", action="store_true", help="print what the vocabulary classifies as, per script")
    args = ap.parse_args(argv)
    if not args.tokenizer_dir:
        ap.error("--tokenizer-dir is required")
    tokens = tokens_from_pack(args.tokenizer_dir)
    counts: dict[str, int] = {}
    if args.report:
        import collections
        counts = collections.Counter(classify_token(t) for t in tokens)
        for name in sorted(counts, key=lambda n: -counts[n]):
            print("%-11s %8d  %5.2f%%" % (name, counts[name], 100.0 * counts[name] / max(1, len(tokens))))
    if args.out:
        path, made = Path(args.out), True
        Path(args.out).write_bytes(meta_bytes(tokens))
    elif args.base:
        path, made = ensure_meta(args.base, tokens)
    else:
        ap.error("--out or --base is needed to write anything")
    print("%s meta: vocab %d, %d B%s" % ("wrote" if made else "reusing", len(tokens), HEADER + 2 * len(tokens), path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
