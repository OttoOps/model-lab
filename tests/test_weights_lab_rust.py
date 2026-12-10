from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("gguf")

import numpy as np  # noqa: E402
import wl_kquant  # noqa: E402
from gguf import GGUFReader, GGUFWriter  # noqa: E402
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType  # noqa: E402
from gguf.quants import dequantize as gguf_dequantize  # noqa: E402

from model_lab.weights_lab import gguf_io, kquant  # noqa: E402

TYPES = list(kquant.SUPPORTED)
N_BLOCKS = 512
HCQ8_SHARD1 = Path(
    "/srv/models/unsloth-qwen4-35b-a3b-gguf/Q4_K_S-hcq8/"
    "Qwen4-35B-A3B-Q4_K_S-hcq8-00001-of-00002.gguf"
).expanduser()


def random_blocks(
    qtype: GGMLQuantizationType, n: int = N_BLOCKS, seed: int = 0
) -> np.ndarray:
    size = GGML_QUANT_SIZES[qtype][1]
    return np.random.default_rng(seed).integers(0, 256, (n, size), dtype=np.uint8)


def finite_blocks(
    qtype: GGMLQuantizationType, n: int = N_BLOCKS, seed: int = 1
) -> np.ndarray:
    raw = random_blocks(qtype, n, seed)
    rng = np.random.default_rng(seed + 1)
    d = rng.uniform(-1e-2, 1e-2, n).astype(np.float16).view(np.uint8).reshape(n, 2)
    dmin = rng.uniform(0, 1e-2, n).astype(np.float16).view(np.uint8).reshape(n, 2)
    if qtype == kquant.Q6_K:
        raw[:, 208:210] = d
    else:
        raw[:, 0:2] = d
        if qtype in (kquant.Q4_K, kquant.Q5_K):
            raw[:, 2:4] = dmin
    return raw


def rust_dequantize(raw: np.ndarray, qtype: GGMLQuantizationType) -> np.ndarray:
    return wl_kquant.dequantize(raw.reshape(-1), int(qtype))


def numpy_requantize(
    raw: np.ndarray, qtype: GGMLQuantizationType, values: np.ndarray
) -> np.ndarray:
    return kquant.requantize(raw, qtype, values).reshape(-1)


def rust_requantize(
    raw: np.ndarray, qtype: GGMLQuantizationType, values: np.ndarray
) -> np.ndarray:
    return wl_kquant.requantize(raw.reshape(-1), int(qtype), values.reshape(-1))


@pytest.mark.parametrize("qtype", TYPES, ids=lambda t: t.name)
@pytest.mark.parametrize("make", [random_blocks, finite_blocks])
def test_dequantize_matches_gguf_py_and_numpy_bit_for_bit(
    qtype: GGMLQuantizationType, make: Callable[[GGMLQuantizationType], np.ndarray]
) -> None:
    raw = make(qtype)
    ours = rust_dequantize(raw, qtype).view(np.uint32)
    gguf = gguf_dequantize(raw.reshape(1, -1), qtype).reshape(-1)
    with np.errstate(all="ignore"):
        oracle = kquant.dequantize(kquant.unpack(raw, qtype)).reshape(-1)
    nan = np.isnan(gguf)
    assert np.array_equal(np.isnan(ours.view(np.float32)), nan)
    assert np.array_equal(ours[~nan], gguf.view(np.uint32)[~nan])
    assert np.array_equal(ours[~nan], oracle.view(np.uint32)[~nan])


@pytest.mark.parametrize("qtype", TYPES, ids=lambda t: t.name)
@pytest.mark.parametrize("reencode", [False, True])
def test_block_round_trip_is_byte_identical_for_any_bytes(
    qtype: GGMLQuantizationType, reencode: bool
) -> None:
    for raw in (random_blocks(qtype), finite_blocks(qtype)):
        out, changed = wl_kquant.roundtrip(raw.reshape(-1), int(qtype), reencode)
        assert changed == 0
        assert np.array_equal(out, raw.reshape(-1))
        assert np.array_equal(gguf_io.roundtrip_blocks(raw, qtype, reencode), raw)


@pytest.mark.parametrize("qtype", TYPES, ids=lambda t: t.name)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("noise", [0.0, 0.3, 1.0, 8.0])
def test_requantize_matches_numpy_byte_for_byte(
    qtype: GGMLQuantizationType, dtype: type, noise: float
) -> None:
    for seed, raw in enumerate((finite_blocks(qtype), random_blocks(qtype, seed=5))):
        with np.errstate(all="ignore"):
            base = kquant.dequantize(kquant.unpack(raw, qtype)).reshape(-1)
        base = np.where(np.isfinite(base), base, 0).astype(np.float64)
        scale = np.abs(base).mean() * noise
        rng = np.random.default_rng(seed)
        x: np.ndarray = (base + rng.normal(0, scale, base.shape)).astype(dtype)
        ours = rust_requantize(raw, qtype, x)
        assert np.array_equal(ours, numpy_requantize(raw, qtype, x))


@pytest.mark.parametrize("qtype", TYPES, ids=lambda t: t.name)
def test_requantize_matches_numpy_at_exact_midpoints(
    qtype: GGMLQuantizationType,
) -> None:
    raw = finite_blocks(qtype, 64)
    blocks = kquant.unpack(raw, qtype)
    lo, hi = kquant.CODE_RANGE[qtype]
    step, offset = kquant._grid(blocks)
    sub = kquant.SUB_BLOCK[qtype]
    codes = np.random.default_rng(7).integers(lo, hi, blocks.codes.shape)
    codes = codes.reshape(64, -1, sub)
    a = kquant._values(step, offset, codes, qtype).astype(np.float64)
    b = kquant._values(step, offset, codes + 1, qtype).astype(np.float64)
    x = (a / 2 + b / 2).reshape(64, -1)
    assert np.array_equal(
        rust_requantize(raw, qtype, x), numpy_requantize(raw, qtype, x)
    )


def _one_block(qtype: GGMLQuantizationType, d: int, scale: int) -> np.ndarray:
    raw = finite_blocks(qtype, 1)
    f16 = np.array([d], np.uint16).view(np.uint8)
    if qtype == kquant.Q6_K:
        raw[0, 208:210] = f16
        raw[0, 192:208] = scale
    elif qtype == kquant.Q8_0:
        raw[0, 0:2] = f16
    else:
        raw[0, 0:2] = f16
        raw[0, 4:16] = scale
    return raw


@pytest.mark.parametrize("qtype", TYPES, ids=lambda t: t.name)
@pytest.mark.parametrize(
    "d_bits", [0x0000, 0x0001, 0x7C00, 0xFC00, 0x7E00, 0x7D00, 0x7BFF, 0x8001]
)
@pytest.mark.parametrize("x", [0.0, 1e-30, -3.5, 1e20, 2.0**-60, 0.5 + 2.0**-40])
def test_requantize_matches_numpy_on_edge_grids_and_values(
    qtype: GGMLQuantizationType, d_bits: int, x: float
) -> None:
    for scale in (0, 1, 0x3F):
        raw = _one_block(qtype, d_bits, scale)
        values = np.full(GGML_QUANT_SIZES[qtype][0], x, np.float64)
        assert np.array_equal(
            rust_requantize(raw, qtype, values), numpy_requantize(raw, qtype, values)
        )


def test_requantize_rejects_what_numpy_rejects() -> None:
    raw = finite_blocks(kquant.Q6_K, 2)
    x = rust_dequantize(raw, kquant.Q6_K)
    x[20] = np.nan
    with pytest.raises(ValueError, match="finite"):
        rust_requantize(raw, kquant.Q6_K, x)
    with pytest.raises(ValueError, match="finite"):
        numpy_requantize(raw, kquant.Q6_K, x)
    frozen = _one_block(kquant.Q8_0, 0x7E00, 0)
    nan = np.full(32, np.nan, np.float32)
    assert np.array_equal(rust_requantize(frozen, kquant.Q8_0, nan), frozen[0])
    with pytest.raises(ValueError, match="values given"):
        rust_requantize(raw, kquant.Q6_K, x[:-1])
    with pytest.raises(ValueError, match="whole number"):
        wl_kquant.roundtrip(np.zeros(35, np.uint8), int(kquant.Q8_0), False)
    with pytest.raises(NotImplementedError):
        wl_kquant.roundtrip(np.zeros(36, np.uint8), int(GGMLQuantizationType.F32), True)


@pytest.mark.parametrize("qtype", TYPES, ids=lambda t: t.name)
def test_empty_input_is_empty(qtype: GGMLQuantizationType) -> None:
    empty = np.zeros(0, np.uint8)
    assert rust_dequantize(empty.reshape(0, 1), qtype).size == 0
    assert wl_kquant.requantize(empty, int(qtype), np.zeros(0, np.float32)).size == 0


def _reader_rows(path: Path) -> list[tuple[str, int, list[int], int]]:
    r = GGUFReader(path, "r")
    return [
        (t.name, int(t.tensor_type), [int(d) for d in t.shape], int(t.data_offset))
        for t in r.tensors
    ]


def _index_rows(path: Path) -> list[tuple[str, int, list[int], int]]:
    data_offset, rows = wl_kquant.gguf_index(path)
    return [(n, t, dims, data_offset + off) for n, t, dims, off in rows]


@pytest.mark.parametrize("alignment", [None, 64, 4096])
def test_gguf_index_matches_gguf_reader(tmp_path: Path, alignment: int | None) -> None:
    path = tmp_path / "m.gguf"
    writer = GGUFWriter(path, "qwen4exp")
    if alignment:
        writer.add_custom_alignment(alignment)
    writer.add_array("tokenizer.ggml.tokens", [f"tok{i}" for i in range(3000)])
    writer.add_array("tokenizer.ggml.scores", [float(i) for i in range(3000)])
    writer.add_array("nested.ints", [1, 2, 3])
    writer.add_string("general.name", "fixture")
    writer.add_uint64("some.u64", 7)
    writer.add_bool("some.flag", True)
    rng = np.random.default_rng(0)
    for i, qtype in enumerate(TYPES):
        raw = finite_blocks(qtype, 4 * (i + 1)).reshape(4, -1)
        writer.add_tensor(f"t{i}.weight", raw, raw_dtype=qtype)
    writer.add_tensor("f.weight", rng.normal(size=(3, 5)).astype(np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    assert _index_rows(path) == _reader_rows(path)


def test_gguf_index_refuses_what_is_not_gguf(tmp_path: Path) -> None:
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"not a gguf file")
    with pytest.raises(ValueError, match="not a GGUF file"):
        wl_kquant.gguf_index(bad)
    swapped = tmp_path / "be.gguf"
    swapped.write_bytes(b"GGUF" + (3).to_bytes(4, "big") + bytes(16))
    with pytest.raises(ValueError, match="host byte order"):
        wl_kquant.gguf_index(swapped)
    short = tmp_path / "short.gguf"
    short.write_bytes(b"GGUF" + (3).to_bytes(4, "little") + (1).to_bytes(8, "little"))
    with pytest.raises(ValueError, match="truncated"):
        wl_kquant.gguf_index(short)


@pytest.mark.skipif(not HCQ8_SHARD1.exists(), reason="hcq8 shard 1 is not on disk")
def test_gguf_index_matches_gguf_reader_on_hcq8_shard_1() -> None:
    assert _index_rows(HCQ8_SHARD1) == _reader_rows(HCQ8_SHARD1)
