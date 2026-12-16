"""Minimal PNG encode / decode, so a draw can be judged without PIL or torch.

The engine has to answer one question with its own eyes: *did the RW rewrite
actually draw a picture, and is it free of NaN garbage?*  A float tensor on the
host is not an answer a human can check, so the sampling pipeline writes real
8-bit PNGs.  Reading them back matters just as much -- a truncated or filtered
file that nobody can decode is a silent failure -- hence the decoder here is a
real one (filters 0..4, no dependency), not just a signature sniff.

Nothing in this module touches torch: the writer accepts anything that exposes
``.tolist()`` (a torch tensor, a numpy array) or plain nested lists, so the file
format can be verified on a machine that has no accelerator in the loop.
"""

from __future__ import annotations

import zlib
from pathlib import Path
from typing import Any

#: ``\x89PNG\r\n\x1a\n`` -- the eight bytes every PNG starts with.
SIGNATURE = b"\x89PNG\r\n\x1a\n"

#: How a float sample maps onto 0..255.  ``tanh`` is the diffusion image range.
VALUE_RANGES = ("tanh", "01")

#: channel count -> PNG color type (1 gray, 3 RGB, 2 gray+alpha, 4 RGBA)
_COLOR_TYPE = {1: 0, 2: 4, 3: 2, 4: 6}
_CHANNELS_BY_COLOR_TYPE = {value: key for key, value in _COLOR_TYPE.items()}

#: channel counts a bare tensor can plausibly have (used to read the layout)
_CHANNEL_HINTS = (1, 2, 3, 4)

_INF = float("inf")


class PngError(RuntimeError):
    """A value cannot be written, or a file is not a PNG this module can read."""


# --------------------------------------------------------------------------- #
# normalising an arbitrary float container into scanlines
# --------------------------------------------------------------------------- #
def _dims_of(nested: Any) -> list[int]:
    """Leading list/tuple shape of a nested container (0 if already a scalar)."""
    dims: list[int] = []
    cursor = nested
    while isinstance(cursor, (list, tuple)):
        dims.append(len(cursor))
        if not cursor:
            break
        cursor = cursor[0]
    return dims


def _scalar(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:  # pragma: no cover - malformed input
        raise PngError(f"non-numeric pixel value {value!r}") from exc


def resolve_layout(dims: list[int]) -> str:
    """``"gray"`` / ``"chw"`` / ``"hwc"`` for a squeezed 2- or 3-D shape.

    A square 3-channel tensor is genuinely ambiguous (``3 x 3 x 3``); channel
    first wins, because that is what every diffusion and vision backbone emits
    and what the bridge hands over.  Pass ``layout=`` to ``write_png`` to settle
    a case the shape cannot decide.
    """
    if len(dims) == 2:
        return "gray"
    if len(dims) != 3:
        raise PngError(f"expected [H,W] / [C,H,W] / [H,W,C] (plus a batch axis); got {dims}")
    first, last = int(dims[0]), int(dims[2])
    if last in _CHANNEL_HINTS and first not in _CHANNEL_HINTS:
        return "hwc"
    if first in _CHANNEL_HINTS:
        return "chw"
    raise PngError(f"cannot tell channels from space for shape {dims}")


def to_scanplanes(
    image: Any, *, layout: str = "auto"
) -> tuple[int, int, int, list[list[float]]]:
    """Any float container -> ``(height, width, channels, interleaved rows)``.

    A leading batch axis is always dropped (the first item is drawn).  Rows hold
    ``width * channels`` floats in PNG order, still as floats: quantisation is a
    separate, reportable step.
    """
    if hasattr(image, "tolist") and not isinstance(image, (list, tuple)):
        image = image.tolist()
    if isinstance(image, (bytes, bytearray)):
        raise PngError("raw bytes are not an image; pass a float container")
    dims = _dims_of(image)
    if not dims or not dims[-1]:
        raise PngError("empty image container")
    if len(dims) == 4:
        image = image[0]
        dims = dims[1:]
    kind = layout if layout != "auto" else resolve_layout(dims)
    if kind == "gray":
        rows = [[_scalar(value) for value in row] for row in image]
        if any(len(row) != len(rows[0]) for row in rows):
            raise PngError("ragged rows in a grayscale image")
        return len(rows), len(rows[0]), 1, rows
    if kind == "chw":
        channels, height, width = int(dims[0]), int(dims[1]), int(dims[2])
        planes = [[[_scalar(v) for v in row] for row in plane] for plane in image]
        rows = [
            [planes[c][y][x] for x in range(width) for c in range(channels)]
            for y in range(height)
        ]
        return height, width, channels, rows
    if kind == "hwc":
        height, width, channels = int(dims[0]), int(dims[1]), int(dims[2])
        rows = [[_scalar(v) for pixel in row for v in pixel] for row in image]
        return height, width, channels, rows
    raise PngError(f"unknown layout {layout!r}")  # pragma: no cover - guarded above


def quantise(
    rows: list[list[float]], *, value_range: str = "tanh"
) -> tuple[bytes, dict[str, Any]]:
    """Float scanplanes -> 8-bit bytes, with the stats a report needs.

    ``value_range="tanh"`` maps ``-1..1`` (what a diffusion UNet lives in) onto
    ``0..255``; ``"01"`` assumes the caller already normalised.  Out-of-range
    samples clamp, and every non-finite sample clamps to black *and* is counted,
    so a NaN core can never hide inside a plausible-looking picture.
    """
    if value_range not in VALUE_RANGES:
        raise PngError(f"value_range must be one of {VALUE_RANGES}, got {value_range!r}")
    shifted = value_range == "tanh"
    flat: list[float] = []
    for row in rows:
        if shifted:
            flat.extend((value + 1.0) * 0.5 for value in row)
        else:
            flat.extend(row)
    lowest = min(flat)
    highest = max(flat)
    non_finite = sum(1 for value in flat if not (-_INF < value < _INF))
    out = bytearray()
    append = out.append
    for value in flat:
        if not (-_INF < value < _INF):
            append(0)
            continue
        if value <= 0.0:
            append(0)
        elif value >= 1.0:
            append(255)
        else:
            append(int(value * 255.0 + 0.5))
    stats = {
        "value_range": value_range,
        "n_samples": len(flat),
        "min": round(lowest * 2.0 - 1.0 if shifted else lowest, 6),
        "max": round(highest * 2.0 - 1.0 if shifted else highest, 6),
        "n_non_finite": int(non_finite),
        "finite": bool(non_finite == 0),
        "clipped_low": int(sum(1 for value in flat if -_INF < value < _INF and value <= 0.0)),
        "clipped_high": int(sum(1 for value in flat if -_INF < value < _INF and value >= 1.0)),
    }
    return bytes(out), stats


# --------------------------------------------------------------------------- #
# chunk-level encode / decode
# --------------------------------------------------------------------------- #
def _chunk(kind: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return len(payload).to_bytes(4, "big") + kind + payload + crc.to_bytes(4, "big")


def encode_png(
    rows: list[list[float]], *, width: int, height: int, channels: int
) -> bytes:
    """8-bit RGB / gray PNG bytes (filter 0, single IDAT, no interlace)."""
    color_type = _COLOR_TYPE.get(int(channels))
    if color_type is None:
        raise PngError(f"{channels} channels cannot be encoded as PNG")
    stride = int(width) * int(channels)
    if any(len(row) != stride for row in rows) or len(rows) != int(height):
        raise PngError(f"expected {height} rows of {stride} samples")
    raw = bytearray()
    for row in rows:
        raw.append(0)  # filter type 0 (None): the decoder still has to handle 1..4
        raw.extend(row)
    ihdr = (
        int(width).to_bytes(4, "big")
        + int(height).to_bytes(4, "big")
        + bytes((8, color_type, 0, 0, 0))
    )
    return (
        SIGNATURE
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + _chunk(b"IEND", b"")
    )


def _unfilter(raw: bytes, *, width: int, height: int, channels: int) -> bytes:
    """Reverse PNG row filters 0..4 (all four really are implemented)."""
    stride = int(width) * int(channels)
    if len(raw) != (stride + 1) * int(height):
        raise PngError(f"IDAT holds {len(raw)} B, expected {(stride + 1) * height}")
    out = bytearray(stride * int(height))
    previous = bytearray(stride)
    filters: set[int] = set()
    for y in range(int(height)):
        base = y * (stride + 1)
        kind = raw[base]
        filters.add(int(kind))
        line = bytearray(raw[base + 1 : base + stride + 1])
        if kind == 0:
            pass
        elif kind == 1:
            for i in range(channels, stride):
                line[i] = (line[i] + line[i - channels]) & 0xFF
        elif kind == 2:
            for i in range(stride):
                line[i] = (line[i] + previous[i]) & 0xFF
        elif kind == 3:
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                line[i] = (line[i] + ((left + previous[i]) >> 1)) & 0xFF
        elif kind == 4:
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                up = previous[i]
                upper_left = previous[i - channels] if i >= channels else 0
                predictor = left + up - upper_left
                da, db, dc = abs(predictor - left), abs(predictor - up), abs(predictor - upper_left)
                guess = left if (da <= db and da <= dc) else (up if db <= dc else upper_left)
                line[i] = (line[i] + guess) & 0xFF
        else:
            raise PngError(f"unknown PNG filter {kind} on row {y}")
        out[y * stride : (y + 1) * stride] = line
        previous = line
    stats_row = {"filters_seen": sorted(filters)}
    _unfilter.last_filters = stats_row  # type: ignore[attr-defined]
    return bytes(out)


def iter_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    """Split PNG bytes into ``(type, payload)`` pairs, checking every CRC."""
    if not data.startswith(SIGNATURE):
        raise PngError("missing PNG signature")
    cursor = len(SIGNATURE)
    chunks: list[tuple[bytes, bytes]] = []
    while cursor + 8 <= len(data):
        length = int.from_bytes(data[cursor : cursor + 4], "big")
        kind = data[cursor + 4 : cursor + 8]
        begin = cursor + 8
        end = begin + length
        if end + 4 > len(data):
            raise PngError(f"{kind!r} chunk runs past the end of the file")
        payload = data[begin:end]
        crc = int.from_bytes(data[end : end + 4], "big")
        if (zlib.crc32(kind + payload) & 0xFFFFFFFF) != crc:
            raise PngError(f"{kind!r} chunk CRC mismatch")
        chunks.append((kind, payload))
        cursor = end + 4
    if not any(kind == b"IHDR" for kind, _ in chunks):
        raise PngError("no IHDR chunk")
    if not any(kind == b"IEND" for kind, _ in chunks):
        raise PngError("no IEND chunk (truncated file?)")
    return chunks


def png_signature_ok(path: str | Path) -> bool:
    """Cheap yes/no: does the file start with the PNG signature?"""
    try:
        with open(path, "rb") as handle:
            return handle.read(8) == SIGNATURE
    except OSError:
        return False


def read_png_size(path: str | Path) -> dict[str, Any]:
    """Header-only read: dimensions, color type, IDAT bytes.  Never decodes."""
    source = Path(path)
    try:
        data = source.read_bytes()
    except OSError as exc:
        raise PngError(f"cannot read {source.name}: {exc}") from exc
    chunks = iter_chunks(data)
    ihdr = next(payload for kind, payload in chunks if kind == b"IHDR")
    if len(ihdr) < 13:
        raise PngError("IHDR is too short")
    width = int.from_bytes(ihdr[0:4], "big")
    height = int.from_bytes(ihdr[4:8], "big")
    bit_depth = ihdr[8]
    color_type = ihdr[9]
    interlace = ihdr[12]
    channels = _CHANNELS_BY_COLOR_TYPE.get(int(color_type))
    return {
        "path": source.name,
        "file_size_bytes": len(data),
        "width": width,
        "height": height,
        "bit_depth": bit_depth,
        "color_type": color_type,
        "channels": channels,
        "interlace": interlace,
        "compression": ihdr[10],
        "filter_method": ihdr[11],
        "n_idat": int(sum(len(payload) for kind, payload in chunks if kind == b"IDAT")),
        "chunk_names": [kind.decode("ascii", "replace") for kind, _ in chunks],
        "ok": bool(
            channels is not None and bit_depth == 8 and interlace == 0 and width > 0 and height > 0
        ),
    }


def decode_png(path: str | Path) -> dict[str, Any]:
    """Decode an 8-bit PNG back to raw samples, proving the file really reads."""
    info = read_png_size(path)
    if not info["ok"]:
        raise PngError(
            f"{info['path']}: unsupported PNG (bit_depth={info['bit_depth']} "
            f"color_type={info['color_type']} interlace={info['interlace']})"
        )
    data = Path(path).read_bytes()
    chunks = iter_chunks(data)
    compressed = b"".join(payload for kind, payload in chunks if kind == b"IDAT")
    try:
        raw = zlib.decompress(compressed)
    except zlib.error as exc:  # pragma: no cover - corrupt stream
        raise PngError(f"{info['path']}: IDAT stream is corrupt: {exc}") from exc
    samples = _unfilter(
        raw, width=int(info["width"]), height=int(info["height"]), channels=int(info["channels"])
    )
    out = dict(info)
    out.update(
        {
            "raw_bytes": len(raw),
            "samples": samples,
            "n_samples": len(samples),
            "min": min(samples) if samples else 0,
            "max": max(samples) if samples else 0,
            "filters_seen": getattr(_unfilter, "last_filters", {}).get("filters_seen", []),
        }
    )
    return out


def write_png(
    path: str | Path,
    image: Any,
    *,
    value_range: str = "tanh",
    layout: str = "auto",
) -> dict[str, Any]:
    """Write one image as an 8-bit PNG and return a machine-checkable summary.

    ``image`` may be ``[B,C,H,W]`` / ``[C,H,W]`` / ``[H,W,C]`` / ``[H,W]`` as a
    tensor, an array or nested lists.  The returned dict already carries the
    verdict the pipeline needs (``ok`` = wrote a file, signature verified, no
    non-finite sample), so a caller never has to re-read the image to know
    whether the draw was clean.
    """
    target = Path(path)
    height, width, channels, rows = to_scanplanes(image, layout=layout)
    payload, stats = quantise(rows, value_range=value_range)
    if target.parent != Path("."):
        target.parent.mkdir(parents=True, exist_ok=True)
    encoded = encode_png(
        [list(payload[y * width * channels : (y + 1) * width * channels]) for y in range(height)],
        width=width,
        height=height,
        channels=channels,
    )
    target.write_bytes(encoded)
    return {
        "path": target.name,
        "width": int(width),
        "height": int(height),
        "channels": int(channels),
        "value_range": value_range,
        "file_size_bytes": len(encoded),
        "signature_ok": png_signature_ok(target),
        **stats,
        "ok": bool(
            len(encoded) > 0
            and png_signature_ok(target)
            and stats["finite"]
            and width > 0
            and height > 0
        ),
    }


__all__ = [
    "PngError",
    "SIGNATURE",
    "VALUE_RANGES",
    "decode_png",
    "encode_png",
    "png_signature_ok",
    "quantise",
    "read_png_size",
    "resolve_layout",
    "to_scanplanes",
    "write_png",
]
