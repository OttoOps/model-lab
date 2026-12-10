from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from gguf.constants import GGML_QUANT_SIZES, QK_K, GGMLQuantizationType
from numpy.typing import NDArray

Q4_K = GGMLQuantizationType.Q4_K
Q5_K = GGMLQuantizationType.Q5_K
Q6_K = GGMLQuantizationType.Q6_K
Q8_0 = GGMLQuantizationType.Q8_0
SUPPORTED = (Q4_K, Q5_K, Q6_K, Q8_0)

K_SCALE_BYTES = 12
SUB_BLOCK = {Q4_K: 32, Q5_K: 32, Q6_K: 16, Q8_0: 32}
CODE_RANGE = {Q4_K: (0, 15), Q5_K: (0, 31), Q6_K: (0, 63), Q8_0: (-128, 127)}
CODE_OFFSET = {Q4_K: 0, Q5_K: 0, Q6_K: -32, Q8_0: 0}


@dataclass(frozen=True)
class Blocks:
    """Every field of n blocks of one type; `codes` holds one entry per weight.

    Q4_K and Q5_K carry `dmin` and the 6-bit `mins`, and `scales` are the 6-bit
    sub-block scales. Q6_K `scales` are int8 and its codes are stored unsigned
    (0..63, dequantized as code - 32). Q8_0 has no scales: `d` alone sets the step.
    """

    qtype: GGMLQuantizationType
    d: NDArray[np.float16]
    codes: NDArray[Any]
    scales: NDArray[Any] | None = None
    dmin: NDArray[np.float16] | None = None
    mins: NDArray[np.uint8] | None = None

    @property
    def n_blocks(self) -> int:
        return int(self.d.shape[0])


def _check_type(qtype: GGMLQuantizationType) -> None:
    if qtype not in SUPPORTED:
        raise NotImplementedError(f"no block codec for {qtype.name}")


def as_blocks(raw: NDArray[Any], qtype: GGMLQuantizationType) -> NDArray[np.uint8]:
    _check_type(qtype)
    type_size = GGML_QUANT_SIZES[qtype][1]
    flat = np.ascontiguousarray(raw).view(np.uint8).reshape(-1)
    if flat.size % type_size:
        raise ValueError(
            f"{flat.size} bytes is not a whole number of {qtype.name} blocks"
        )
    return flat.reshape(-1, type_size)


def _f16(b: NDArray[np.uint8]) -> NDArray[np.float16]:
    return np.ascontiguousarray(b).view(np.float16).reshape(-1)


def _unpack_scale_min(
    s: NDArray[np.uint8],
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    d, m, m_d = s[:, 0:4], s[:, 4:8], s[:, 8:12]
    sc = np.concatenate([d & 0x3F, (m_d & 0x0F) | ((d >> 2) & 0x30)], axis=1)
    mn = np.concatenate([m & 0x3F, (m_d >> 4) | ((m >> 2) & 0x30)], axis=1)
    return sc, mn


def _pack_scale_min(sc: NDArray[np.uint8], mn: NDArray[np.uint8]) -> NDArray[np.uint8]:
    lo_sc, hi_sc = sc[:, :4], sc[:, 4:]
    lo_mn, hi_mn = mn[:, :4], mn[:, 4:]
    return np.concatenate(
        [
            lo_sc | ((hi_sc >> 4) << 6),
            lo_mn | ((hi_mn >> 4) << 6),
            (hi_sc & 0x0F) | ((hi_mn & 0x0F) << 4),
        ],
        axis=1,
    ).astype(np.uint8)


def _unpack_nibbles(qs: NDArray[np.uint8]) -> NDArray[np.uint8]:
    n = qs.shape[0]
    q = qs.reshape(n, 4, 1, 32)
    return np.concatenate([q & 0x0F, q >> 4], axis=2).reshape(n, QK_K)


def _pack_nibbles(low: NDArray[Any]) -> NDArray[np.uint8]:
    n = low.shape[0]
    c = low.astype(np.uint8).reshape(n, 4, 2, 32)
    packed: NDArray[np.uint8] = c[:, :, 0] | (c[:, :, 1] << np.uint8(4))
    return packed.reshape(n, QK_K // 2)


def unpack(raw: NDArray[Any], qtype: GGMLQuantizationType) -> Blocks:
    b = as_blocks(raw, qtype)
    n = b.shape[0]
    if qtype == Q8_0:
        return Blocks(
            qtype, _f16(b[:, 0:2]), np.ascontiguousarray(b[:, 2:]).view(np.int8)
        )
    if qtype == Q6_K:
        ql, qh = b[:, 0:128], b[:, 128:192]
        scales = np.ascontiguousarray(b[:, 192:208]).view(np.int8)
        ql4 = ql.reshape(n, 2, 1, 64)
        low = np.concatenate([ql4 & 0x0F, ql4 >> 4], axis=2).reshape(n, 2, 128)
        shifts = np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)
        high = ((qh.reshape(n, 2, 1, 32) >> shifts) & 0x03).reshape(n, 2, 128)
        codes = (low | (high << 4)).reshape(n, QK_K).astype(np.uint8)
        return Blocks(qtype, _f16(b[:, 208:210]), codes, scales)
    sc, mn = _unpack_scale_min(b[:, 4:16])
    kcodes: NDArray[Any]
    if qtype == Q4_K:
        kcodes = _unpack_nibbles(b[:, 16:144])
    else:
        bit = np.arange(8, dtype=np.uint8).reshape(1, 8, 1)
        hi5 = ((b[:, 16:48].reshape(n, 1, 32) >> bit) & 0x01).reshape(n, QK_K)
        kcodes = _unpack_nibbles(b[:, 48:176]) | (hi5 << 4)
    return Blocks(qtype, _f16(b[:, 0:2]), kcodes, sc, _f16(b[:, 2:4]), mn)


N_SCALES = {Q4_K: 8, Q5_K: 8, Q6_K: 16}
SCALE_RANGE = {Q4_K: (0, 63), Q5_K: (0, 63), Q6_K: (-128, 127)}


def _check_field(
    name: str, a: NDArray[Any] | None, shape: tuple[int, ...], lo: int, hi: int
) -> NDArray[Any]:
    if a is None:
        raise ValueError(f"{name} is missing")
    a = np.asarray(a)
    if a.shape != shape:
        raise ValueError(f"{name} has shape {a.shape}, the layout needs {shape}")
    if not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"{name} must be integers, not {a.dtype}")
    if a.size and (int(a.min()) < lo or int(a.max()) > hi):
        raise ValueError(f"{name} out of range {lo}..{hi}")
    return a


def _check_f16(name: str, a: NDArray[Any] | None, n: int) -> NDArray[np.uint8]:
    if a is None:
        raise ValueError(f"{name} is missing")
    a = np.asarray(a)
    if a.dtype != np.float16 or a.shape != (n,):
        raise ValueError(f"{name} must be float16 of shape ({n},)")
    return np.ascontiguousarray(a).view(np.uint8).reshape(n, 2)


def pack(blocks: Blocks) -> NDArray[np.uint8]:
    qtype = blocks.qtype
    _check_type(qtype)
    n = blocks.n_blocks
    block_size, type_size = GGML_QUANT_SIZES[qtype]
    lo, hi = CODE_RANGE[qtype]
    codes = _check_field("codes", blocks.codes, (n, block_size), lo, hi)
    d = _check_f16("d", blocks.d, n)
    if qtype == Q8_0:
        q8 = np.ascontiguousarray(codes.astype(np.int8)).view(np.uint8)
        out = np.concatenate([d, q8], axis=1)
    else:
        s_lo, s_hi = SCALE_RANGE[qtype]
        scales = _check_field("scales", blocks.scales, (n, N_SCALES[qtype]), s_lo, s_hi)
        c8 = codes.astype(np.uint8)
        if qtype == Q6_K:
            c = c8.reshape(n, 2, 128)
            low = (c & 0x0F).reshape(n, 2, 2, 64)
            ql = (low[:, :, 0] | (low[:, :, 1] << 4)).reshape(n, 128)
            high = (c >> 4).reshape(n, 2, 4, 32)
            qh = (
                high[:, :, 0]
                | (high[:, :, 1] << 2)
                | (high[:, :, 2] << 4)
                | (high[:, :, 3] << 6)
            ).reshape(n, 64)
            sc8 = np.ascontiguousarray(scales.astype(np.int8)).view(np.uint8)
            out = np.concatenate([ql, qh, sc8, d], axis=1)
        else:
            mins = _check_field("mins", blocks.mins, (n, 8), 0, 63)
            head = [
                d,
                _check_f16("dmin", blocks.dmin, n),
                _pack_scale_min(scales.astype(np.uint8), mins.astype(np.uint8)),
            ]
            if qtype == Q4_K:
                out = np.concatenate([*head, _pack_nibbles(c8)], axis=1)
            else:
                bits = (c8 >> 4).reshape(n, 8, 32)
                qh5 = np.zeros((n, 32), dtype=np.uint8)
                for k in range(8):
                    qh5 |= bits[:, k] << k
                low5: NDArray[Any] = c8 & 0x0F
                out = np.concatenate([*head, qh5, _pack_nibbles(low5)], axis=1)
    packed: NDArray[np.uint8] = out.astype(np.uint8, copy=False)
    if packed.shape != (n, type_size):
        raise AssertionError(f"packed {packed.shape}, expected {(n, type_size)}")
    return packed


def _grid(blocks: Blocks) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Per sub-block step and offset: weight = step * (code + CODE_OFFSET) - offset."""
    n = blocks.n_blocks
    d = blocks.d.astype(np.float32).reshape(n, 1)
    if blocks.qtype == Q8_0:
        return d, np.zeros_like(d)
    if blocks.scales is None:
        raise ValueError(f"{blocks.qtype.name} blocks need scales")
    step = d * blocks.scales.astype(np.float32)
    if blocks.qtype == Q6_K:
        return step, np.zeros_like(step)
    if blocks.dmin is None or blocks.mins is None:
        raise ValueError(f"{blocks.qtype.name} blocks need mins and dmin")
    offset = blocks.dmin.astype(np.float32).reshape(n, 1) * blocks.mins.astype(
        np.float32
    )
    return step, offset


def _values(
    step: NDArray[np.float32],
    offset: NDArray[np.float32],
    codes: NDArray[Any],
    qtype: GGMLQuantizationType,
) -> NDArray[np.float32]:
    q = (codes.astype(np.int16) + CODE_OFFSET[qtype]).astype(np.float32)
    v = step[..., None] * q
    if qtype in (Q4_K, Q5_K):
        v = v - offset[..., None]
    return v.astype(np.float32, copy=False)


def _sub_shape(blocks: Blocks) -> tuple[int, int, int]:
    sub = SUB_BLOCK[blocks.qtype]
    return blocks.n_blocks, GGML_QUANT_SIZES[blocks.qtype][0] // sub, sub


def dequantize(blocks: Blocks) -> NDArray[np.float32]:
    n, n_sub, sub = _sub_shape(blocks)
    step, offset = _grid(blocks)
    codes = np.asarray(blocks.codes).reshape(n, n_sub, sub)
    return _values(step, offset, codes, blocks.qtype).reshape(n, n_sub * sub)


def _closer(
    a: NDArray[np.float64], b: NDArray[np.float64], x: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """Whether grid value a is strictly nearer x than b, by the exact midpoint test."""
    mid = a / 2 + b / 2
    return np.where(a > b, x > mid, np.where(a < b, x < mid, False))


def encode(blocks: Blocks, values: NDArray[Any]) -> Blocks:
    """Re-encode values onto the blocks' existing grid: scales fixed, codes chosen.

    Each weight takes the code whose dequantized value is nearest, the current code
    winning ties, so values that already sit on the grid keep their codes. A sub-block
    whose step is zero or whose grid is not finite keeps its codes.
    """
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        return _encode(blocks, values)


def _encode(blocks: Blocks, values: NDArray[Any]) -> Blocks:
    qtype = blocks.qtype
    n, n_sub, sub = _sub_shape(blocks)
    lo, hi = CODE_RANGE[qtype]
    step, offset = _grid(blocks)
    current = np.asarray(blocks.codes).reshape(n, n_sub, sub).astype(np.int16)
    x = np.asarray(values, dtype=np.float64).reshape(n, n_sub, sub)
    frozen = ~np.isfinite(step) | (step == 0) | ~np.isfinite(offset)
    if not np.isfinite(x[~frozen]).all():
        raise ValueError("values must be finite where the grid is")
    safe_step = np.where(frozen, 1.0, step.astype(np.float64))
    safe_off = np.where(frozen, 0.0, offset.astype(np.float64))
    if qtype not in (Q4_K, Q5_K):
        safe_off = np.zeros_like(safe_off)
    with np.errstate(over="ignore", invalid="ignore"):
        r = np.rint((x + safe_off[..., None]) / safe_step[..., None])
    r = np.clip(np.nan_to_num(r, nan=0.0) - CODE_OFFSET[qtype], lo, hi)
    r16 = r.astype(np.int16)
    best = current
    with np.errstate(over="ignore", invalid="ignore"):
        best_v = _values(step, offset, best, qtype).astype(np.float64)
        for cand in (np.clip(r16 - 1, lo, hi), r16, np.clip(r16 + 1, lo, hi)):
            cand_v = _values(step, offset, cand, qtype).astype(np.float64)
            better = _closer(cand_v, best_v, x)
            best = np.where(better, cand, best)
            best_v = np.where(better, cand_v, best_v)
    codes = np.where(frozen[..., None], current, best).reshape(n, n_sub * sub)
    dtype = np.int8 if qtype == Q8_0 else np.uint8
    return replace(blocks, codes=codes.astype(dtype))


def requantize(
    raw: NDArray[Any], qtype: GGMLQuantizationType, values: NDArray[Any]
) -> NDArray[np.uint8]:
    return pack(encode(unpack(raw, qtype), values))
