from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("gguf")

from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType  # noqa: E402
from gguf.quants import dequantize as gguf_dequantize  # noqa: E402
from gguf.quants import quantize as gguf_quantize  # noqa: E402

from model_lab.weights_lab import kquant  # noqa: E402

TYPES = list(kquant.SUPPORTED)
N_BLOCKS = 512


def random_blocks(
    qtype: GGMLQuantizationType, n: int = N_BLOCKS, seed: int = 0
) -> np.ndarray:
    size = GGML_QUANT_SIZES[qtype][1]
    return np.random.default_rng(seed).integers(0, 256, (n, size), dtype=np.uint8)


def finite_blocks(qtype: GGMLQuantizationType, n: int = N_BLOCKS) -> np.ndarray:
    """Random blocks whose fp16 fields are small, positive and finite."""
    raw = random_blocks(qtype, n, seed=1)
    rng = np.random.default_rng(2)
    d = rng.uniform(1e-4, 1e-2, n).astype(np.float16).view(np.uint8).reshape(n, 2)
    dmin = rng.uniform(1e-4, 1e-2, n).astype(np.float16).view(np.uint8).reshape(n, 2)
    if qtype == kquant.Q6_K:
        raw[:, 208:210] = d
    else:
        raw[:, 0:2] = d
        if qtype in (kquant.Q4_K, kquant.Q5_K):
            raw[:, 2:4] = dmin
    return raw


@pytest.mark.parametrize("qtype", TYPES, ids=lambda t: t.name)
def test_pack_unpack_is_byte_identical_for_every_bit_pattern(
    qtype: GGMLQuantizationType,
) -> None:
    raw = random_blocks(qtype)
    assert np.array_equal(kquant.pack(kquant.unpack(raw, qtype)), raw)


@pytest.mark.parametrize("qtype", TYPES, ids=lambda t: t.name)
def test_dequantize_matches_gguf_py_bit_for_bit(qtype: GGMLQuantizationType) -> None:
    raw = random_blocks(qtype)
    ours = kquant.dequantize(kquant.unpack(raw, qtype)).reshape(-1)
    theirs = gguf_dequantize(raw.reshape(1, -1), qtype).reshape(-1)
    np.testing.assert_array_equal(ours.view(np.uint32), theirs.view(np.uint32))


@pytest.mark.parametrize("qtype", TYPES, ids=lambda t: t.name)
def test_fields_unpack_to_their_ranges(qtype: GGMLQuantizationType) -> None:
    b = kquant.unpack(random_blocks(qtype), qtype)
    lo, hi = kquant.CODE_RANGE[qtype]
    assert b.codes.shape == (N_BLOCKS, GGML_QUANT_SIZES[qtype][0])
    assert int(b.codes.min()) == lo and int(b.codes.max()) == hi
    if qtype in (kquant.Q4_K, kquant.Q5_K):
        assert b.scales is not None and b.mins is not None
        assert b.scales.shape == b.mins.shape == (N_BLOCKS, 8)
        assert int(b.scales.max()) == 63 and int(b.mins.max()) == 63


def test_q4_k_fields_land_where_ggml_puts_them() -> None:
    raw = np.zeros((1, 144), dtype=np.uint8)
    raw[0, 0:2] = np.array([1.5], dtype=np.float16).view(np.uint8)
    raw[0, 2:4] = np.array([0.25], dtype=np.float16).view(np.uint8)
    b = kquant.unpack(raw, kquant.Q4_K)
    scales = np.array([[1, 2, 3, 4, 33, 47, 60, 63]], dtype=np.uint8)
    mins = np.array([[5, 6, 7, 8, 17, 31, 48, 62]], dtype=np.uint8)
    codes = np.arange(256, dtype=np.uint8).reshape(1, 256) % 16
    edited = kquant.Blocks(b.qtype, b.d, codes, scales=scales, dmin=b.dmin, mins=mins)
    packed = kquant.pack(edited)
    sc, mn = kquant._unpack_scale_min(packed[:, 4:16])
    assert np.array_equal(sc, scales) and np.array_equal(mn, mins)
    w = gguf_dequantize(packed.reshape(1, -1), kquant.Q4_K).reshape(8, 32)
    for j in range(8):
        expected = np.float32(1.5) * np.float32(scales[0, j]) * (
            np.arange(32) % 16
        ) - np.float32(0.25) * np.float32(mins[0, j])
        np.testing.assert_allclose(w[j], expected, rtol=1e-6)


@pytest.mark.parametrize("qtype", TYPES, ids=lambda t: t.name)
def test_reencoding_dequantized_values_is_a_no_op(qtype: GGMLQuantizationType) -> None:
    for raw in (random_blocks(qtype), finite_blocks(qtype)):
        values = kquant.dequantize(kquant.unpack(raw, qtype))
        assert np.array_equal(kquant.requantize(raw, qtype, values), raw)


def _brute_nearest(blocks: kquant.Blocks, x: np.ndarray) -> np.ndarray:
    lo, hi = kquant.CODE_RANGE[blocks.qtype]
    sub = kquant.SUB_BLOCK[blocks.qtype]
    n = blocks.n_blocks
    step, offset = kquant._grid(blocks)
    codes = np.arange(lo, hi + 1).reshape(1, 1, 1, -1)
    grid = kquant._values(step[..., None], offset[..., None], codes, blocks.qtype)
    err: np.ndarray = np.abs(grid - x.reshape(n, -1, sub)[..., None])
    return err.min(axis=-1).reshape(n, -1)


@pytest.mark.parametrize("qtype", TYPES, ids=lambda t: t.name)
def test_encode_picks_the_nearest_code_on_the_fixed_grid(
    qtype: GGMLQuantizationType,
) -> None:
    raw = finite_blocks(qtype, 64)
    blocks = kquant.unpack(raw, qtype)
    base = kquant.dequantize(blocks)
    rng = np.random.default_rng(3)
    x = (base + rng.normal(0, np.abs(base).mean() + 1e-3, base.shape)).astype(
        np.float32
    )
    enc = kquant.encode(blocks, x)
    err = np.abs(kquant.dequantize(enc) - x)
    np.testing.assert_allclose(err, _brute_nearest(blocks, x), rtol=0, atol=1e-6)
    for field in ("d", "dmin", "scales", "mins"):
        a, b = getattr(blocks, field), getattr(enc, field)
        assert (a is None and b is None) or np.array_equal(a, b)


def test_encode_keeps_codes_where_the_step_is_zero() -> None:
    raw = finite_blocks(kquant.Q4_K, 4)
    blocks = kquant.unpack(raw, kquant.Q4_K)
    assert blocks.scales is not None
    scales = blocks.scales.copy()
    scales[:, 0] = 0
    scales[:, 1:] = 10
    zeroed = kquant.Blocks(
        blocks.qtype, blocks.d, blocks.codes, scales, blocks.dmin, blocks.mins
    )
    x = np.full((4, 256), 123.0, dtype=np.float32)
    enc = kquant.encode(zeroed, x)
    assert np.array_equal(enc.codes[:, :32], blocks.codes[:, :32])
    assert (enc.codes[:, 32:] == 15).all()


def test_encode_rejects_non_finite_values() -> None:
    blocks = kquant.unpack(finite_blocks(kquant.Q6_K, 2), kquant.Q6_K)
    x = kquant.dequantize(blocks)
    x[1, 7] = np.nan
    with pytest.raises(ValueError, match="finite"):
        kquant.encode(blocks, x)


@pytest.mark.parametrize(
    ("qtype", "field", "value"),
    [
        (kquant.Q4_K, "codes", 16),
        (kquant.Q5_K, "codes", 32),
        (kquant.Q6_K, "codes", 64),
        (kquant.Q4_K, "scales", 64),
        (kquant.Q5_K, "mins", 64),
    ],
)
def test_pack_rejects_values_the_layout_cannot_hold(
    qtype: GGMLQuantizationType, field: str, value: int
) -> None:
    b = kquant.unpack(random_blocks(qtype, 2), qtype)
    arr = getattr(b, field).copy()
    arr[0, 0] = value
    fields = {f: getattr(b, f) for f in ("d", "codes", "scales", "dmin", "mins")}
    fields[field] = arr
    with pytest.raises(ValueError, match="out of range"):
        kquant.pack(kquant.Blocks(qtype, **fields))


def test_q8_0_encode_is_never_worse_than_gguf_py_quantize() -> None:
    x = np.random.default_rng(4).normal(0, 0.05, (16, 64)).astype(np.float32)
    raw = gguf_quantize(x, kquant.Q8_0)
    b = kquant.unpack(raw, kquant.Q8_0)
    assert np.array_equal(kquant.pack(b).reshape(raw.shape), raw)
    ours = kquant.dequantize(kquant.encode(b, x)).reshape(x.shape)
    theirs = gguf_dequantize(raw, kquant.Q8_0)
    assert (np.abs(ours - x) <= np.abs(theirs - x)).all()


def test_unsupported_types_raise() -> None:
    for qtype in (GGMLQuantizationType.IQ4_NL, GGMLQuantizationType.F32):
        with pytest.raises(NotImplementedError):
            kquant.unpack(np.zeros(36, dtype=np.uint8), qtype)


@pytest.mark.parametrize("qtype", TYPES, ids=lambda t: t.name)
def test_partial_block_bytes_raise(qtype: GGMLQuantizationType) -> None:
    size = GGML_QUANT_SIZES[qtype][1]
    with pytest.raises(ValueError, match="whole number"):
        kquant.unpack(np.zeros(size + 1, dtype=np.uint8), qtype)


@pytest.mark.parametrize("qtype", TYPES, ids=lambda t: t.name)
def test_empty_block_slices_round_trip(qtype: GGMLQuantizationType) -> None:
    raw = np.zeros((0, GGML_QUANT_SIZES[qtype][1]), dtype=np.uint8)
    blocks = kquant.unpack(raw, qtype)
    assert kquant.pack(blocks).shape == raw.shape
    assert kquant.dequantize(blocks).shape == (0, GGML_QUANT_SIZES[qtype][0])
    assert kquant.requantize(raw, qtype, np.zeros((0,), np.float32)).shape == raw.shape


def test_pack_rejects_fields_of_the_wrong_shape_or_type() -> None:
    b = kquant.unpack(random_blocks(kquant.Q6_K, 2), kquant.Q6_K)
    assert b.scales is not None
    with pytest.raises(ValueError, match="out of range"):
        kquant.pack(replace(b, scales=b.scales.astype(np.int16) + 200))
    with pytest.raises(ValueError, match="shape"):
        kquant.pack(replace(b, scales=np.zeros((2, 17), np.int8)))
    q8 = kquant.unpack(random_blocks(kquant.Q8_0, 2), kquant.Q8_0)
    with pytest.raises(ValueError, match="shape"):
        kquant.pack(replace(q8, codes=q8.codes[:, :30]))
    with pytest.raises(ValueError, match="integers"):
        kquant.pack(replace(q8, codes=q8.codes.astype(np.float32)))
    with pytest.raises(ValueError, match="float16"):
        kquant.pack(replace(q8, d=q8.d.astype(np.float32)))


def _one_q4_k(d: float, sc: int, dmin: float, m: int, code: int) -> kquant.Blocks:
    return kquant.Blocks(
        kquant.Q4_K,
        np.array([d], np.float16),
        np.full((1, 256), code, np.uint8),
        np.full((1, 8), sc, np.uint8),
        np.array([dmin], np.float16),
        np.full((1, 8), m, np.uint8),
    )


def test_encode_separates_distances_float32_would_tie() -> None:
    blocks = _one_q4_k(1.0, 2, 1.0, 1, code=0)
    x = np.full((1, 256), 2.0**-26, np.float32)
    assert (kquant.encode(blocks, x).codes == 1).all()
    q8 = kquant.Blocks(
        kquant.Q8_0, np.array([2.0**-24], np.float16), np.zeros((1, 32), np.int8)
    )
    assert (kquant.encode(q8, np.full((1, 32), 4.0, np.float32)).codes == 127).all()
    q8 = replace(q8, d=np.array([1.0], np.float16))
    assert (kquant.encode(q8, np.full((1, 32), 1e10, np.float32)).codes == 127).all()


def test_encode_is_exact_at_extreme_magnitudes() -> None:
    blocks = _one_q4_k(1.0, 2, 1.0, 1, code=0)
    x = np.full((1, 256), 2.0**-60, np.float64)
    assert (kquant.encode(blocks, x).codes == 1).all()
    q8 = kquant.Blocks(
        kquant.Q8_0, np.array([1.0], np.float16), np.zeros((1, 32), np.int8)
    )
    assert (kquant.encode(q8, np.full((1, 32), 1e20, np.float32)).codes == 127).all()
    near_mid = np.full((1, 32), 0.5 + 2.0**-40, np.float64)
    assert (kquant.encode(q8, near_mid).codes == 1).all()


def test_encode_keeps_codes_under_a_signalling_nan_scale() -> None:
    d = np.array([0x7D00], np.uint16).view(np.float16)
    q8 = kquant.Blocks(kquant.Q8_0, d, np.arange(32, dtype=np.int8).reshape(1, 32))
    with np.errstate(all="raise"):
        enc = kquant.encode(q8, np.zeros((1, 32), np.float32))
    assert np.array_equal(enc.codes, q8.codes)


def test_encode_tolerates_underflow_under_strict_numpy() -> None:
    raw = np.zeros((1, 34), dtype=np.uint8)
    raw[0, :2] = np.frombuffer(np.float16(3).tobytes(), dtype=np.uint8)
    blocks = kquant.unpack(raw, GGMLQuantizationType.Q8_0)
    values = np.full((1, 32), np.nextafter(0.0, 1.0))
    with np.errstate(all="raise"):
        out = kquant.encode(blocks, values)
    assert (np.asarray(out.codes) == 0).all()
