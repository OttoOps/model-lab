from __future__ import annotations

import fcntl
import json
import os
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("gguf")
pytest.importorskip("jinja2")

from gguf import GGUFWriter  # noqa: E402
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType  # noqa: E402

from model_lab.weights_lab import edits, imatrix, layout, requant  # noqa: E402
from model_lab.weights_lab.edits import Editor, EditRefused  # noqa: E402
from model_lab.weights_lab.gguf_io import ShardSet  # noqa: E402
from model_lab.weights_lab.hashing import sha256_file  # noqa: E402
from model_lab.weights_lab.layout import Layout, LayoutError, Replacement  # noqa: E402
from model_lab.weights_lab.manifest import Model, ModelFile  # noqa: E402
from model_lab.weights_lab.profiles import PROFILES  # noqa: E402

Q = GGMLQuantizationType
ARCH = "qwen4exp"
KEY = "blk.0.ple_key.weight"
VALUE = "blk.0.ple_value.weight"
ATTN = "blk.0.attn_q.weight"
OUT = "output.weight"
ROUTER = "blk.0.ffn_gate_inp.weight"
NORM = "blk.0.attn_norm.weight"
ENGRAM = "per_layer_token_embd.weight"
STOCK = {
    ATTN: (Q.Q8_0, (8, 64)),
    KEY: (Q.Q4_K, (4, 512)),
    VALUE: (Q.Q4_K, (2, 256)),
    OUT: (Q.Q6_K, (6, 256)),
}
Tensors = dict[str, tuple[np.ndarray, Q | None]]


def _raw(qtype: Q, shape: tuple[int, ...], seed: int) -> np.ndarray:
    block, size = GGML_QUANT_SIZES[qtype]
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, (*shape[:-1], shape[-1] // block * size), np.uint8)
    blocks = raw.reshape(-1, size)
    d = rng.uniform(1e-3, 1e-2, (blocks.shape[0], 2)).astype(np.float16)
    f16 = d.view(np.uint8).reshape(-1, 4)
    if qtype == Q.Q6_K:
        blocks[:, 208:210] = f16[:, 0:2]
    elif qtype == Q.Q8_0:
        blocks[:, 0:2] = f16[:, 0:2]
    else:
        blocks[:, 0:4] = f16
    return raw


def _write(path: Path, tensors: Tensors, declared: int | None) -> None:
    writer = GGUFWriter(path, ARCH)
    writer.add_string("tokenizer.chat_template", TEMPLATE)
    if declared is not None:
        writer.add_uint32("split.tensors.count", declared)
        writer.add_uint32(f"{ARCH}.block_count", 1)
        writer.add_uint32(f"{ARCH}.expert_count", 4)
        writer.add_uint32(f"{ARCH}.expert_used_count", 2)
        writer.add_uint32(f"{ARCH}.ple.ngram_size", 3)
        writer.add_uint32(f"{ARCH}.ple.heads_per_ngram", 2)
    for name, (data, qtype) in tensors.items():
        writer.add_tensor(name, data, raw_dtype=qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


TEMPLATE = (
    "{%- for m in messages -%}<|im_start|>{{ m.role }}\n"
    "{%- if m.role == 'assistant' %}<think>{{ m.reasoning_content }}</think>"
    "{% generation %}{{ m.content }}{% endgeneration %}"
    "{%- else %}{{ m.content }}{% endif %}<|im_end|>\n{%- endfor -%}"
    "{%- if reasoning_effort %}[{{ reasoning_effort }}]{% endif -%}"
)


def _main(seed: int = 0, **swap: tuple[Q, tuple[int, ...]]) -> Tensors:
    spec = STOCK | swap
    out: Tensors = {
        name: (_raw(qtype, shape, seed + i), qtype)
        for i, (name, (qtype, shape)) in enumerate(spec.items())
    }
    rng = np.random.default_rng(9)
    out[ROUTER] = (rng.normal(size=(4, 32)).astype(np.float32), None)
    out[NORM] = (rng.normal(size=(32,)).astype(np.float32), None)
    out["blk.0.ssm_a"] = (rng.normal(size=(4,)).astype(np.float32), None)
    return out


@pytest.fixture
def model(tmp_path: Path) -> dict[str, Path]:
    stock = tmp_path / "stock"
    stock.mkdir()
    paths = {
        "shard": stock / "model-00001-of-00002.gguf",
        "engram": stock / "engram-Q8_0.gguf_file",
        "engram_bf16": stock / "engram-BF16.gguf",
        "donor": stock / "donor.gguf",
        "same": stock / "same-type.gguf",
    }
    main = _main()
    _write(paths["shard"], main, len(main) + 1)
    _write(paths["engram"], {ENGRAM: (_raw(Q.Q8_0, (40, 128), 7), Q.Q8_0)}, None)
    table = np.random.default_rng(3).normal(size=(40, 128)).astype(np.float32)
    bf16 = (table.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8)
    _write(paths["engram_bf16"], {ENGRAM: (bf16.reshape(40, 256), Q.BF16)}, None)
    donor = _main(seed=50, **{KEY: (Q.Q8_0, (4, 512)), VALUE: (Q.Q8_0, (2, 256))})
    _write(paths["donor"], donor, len(donor) + 1)
    same = _main(seed=80)
    _write(paths["same"], same, len(same) + 1)
    return paths


@pytest.fixture
def editor(model: dict[str, Path], tmp_path: Path) -> Iterator[Editor]:
    ed = Editor.working_copy(
        [model["shard"]],
        tmp_path / "work",
        tmp_path / "log",
        extra=[model["engram"]],
        hash_cache=tmp_path / "sha256.json",
    )
    yield ed
    ed.close()


def _donor_bytes(path: Path, name: str) -> np.ndarray:
    lay = Layout.read(path)
    info = lay.by_name()[name]
    with path.open("rb") as f:
        f.seek(lay.data_start + info.offset)
        return np.frombuffer(f.read(info.n_bytes), np.uint8)


def _work_file(ed: Editor) -> Path:
    return ed.shards.paths[0]


def _as_output(plan: Mapping[str, Any], donor: Path) -> Path:
    out = Path(plan["output"]["path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(donor.read_bytes())
    return out


def test_layout_matches_the_rust_index_and_is_canonical(model: dict[str, Path]) -> None:
    import wl_kquant

    for path in model.values():
        lay = Layout.read(path)
        data_start, rows = wl_kquant.gguf_index(str(path))
        assert data_start == lay.data_start
        assert [(r[0], r[1], tuple(r[2]), r[3]) for r in rows] == [
            (i.name, int(i.qtype), i.dims, i.offset) for i in lay.infos
        ]
        with path.open("rb") as f:
            lay.check_canonical(f)


def test_rewrite_with_nothing_replaced_reproduces_the_file(
    model: dict[str, Path], tmp_path: Path
) -> None:
    src = model["shard"]
    dst = tmp_path / "copy.gguf"
    dst.write_bytes(b"\xff" * 17)
    lay = Layout.read(src)
    s = os.open(src, os.O_RDONLY)
    d = os.open(dst, os.O_RDWR)
    try:
        for i in lay.infos:
            layout.copy_range(
                s, lay.data_start + i.offset, d, lay.data_start + i.offset, i.n_bytes
            )
        new, placed = layout.rewrite(d, s, lay, {})
    finally:
        os.close(s)
        os.close(d)
    assert placed == {}
    assert new == lay
    assert sha256_file(dst) == sha256_file(src)


def test_rewrite_repacks_a_retyped_tensor(
    model: dict[str, Path], tmp_path: Path
) -> None:
    src, donor = model["shard"], model["donor"]
    dst = tmp_path / "out.gguf"
    dst.write_bytes(src.read_bytes())
    old = Layout.read(src)
    s, b, d = (
        os.open(p, f)
        for p, f in ((src, os.O_RDONLY), (donor, os.O_RDONLY), (dst, os.O_RDWR))
    )
    try:
        offset = (
            Layout.read(donor).data_start + Layout.read(donor).by_name()[KEY].offset
        )
        new, placed = layout.rewrite(d, s, old, {KEY: Replacement(Q.Q8_0, b, offset)})
    finally:
        for fd in (s, b, d):
            os.close(fd)
    assert Layout.read(dst) == new
    assert new.by_name()[KEY].qtype == Q.Q8_0
    assert placed[KEY] == new.data_start + new.by_name()[KEY].offset
    with dst.open("rb") as f:
        new.check_canonical(f)
    assert (_donor_bytes(dst, KEY) == _donor_bytes(donor, KEY)).all()
    for name in (ATTN, VALUE, OUT, ROUTER, NORM):
        assert (_donor_bytes(dst, name) == _donor_bytes(src, name)).all()


def test_a_file_with_trailing_bytes_is_not_canonical(model: dict[str, Path]) -> None:
    with model["shard"].open("ab") as f:
        f.write(b"\0" * 64)
    with pytest.raises(LayoutError, match="round-trip"):
        Layout.read(model["shard"]).check_canonical()


def test_graft_of_one_tensor_round_trips_through_manifest_and_revert(
    editor: Editor, model: dict[str, Path], tmp_path: Path
) -> None:
    stock = sha256_file(model["shard"])
    quote = editor.price({KEY: "Q8_0"})
    m = editor.graft(model["donor"], KEY)
    assert m["kind"] == "graft"
    assert m["schema_version"] == edits.SCHEMA_VERSION == 2
    grown = 4 * 512 // 32 * 34 - 4 * 2 * 144
    assert m["cost"]["delta_bytes_per_token"] == grown
    assert m["cost"]["delta_vram_bytes"] == grown
    assert m["cost"]["delta"]["file_bytes"] == grown
    assert m["cost"] == quote == m["price"]
    [t] = m["tensors"]
    assert (t["type"], t["new_type"]) == ("Q4_K", "Q8_0")
    assert (t["n_bytes"], t["new_n_bytes"]) == (1152, 2176)
    assert m["regions"] == []
    assert m["site"]["donor"]["tensor_sha256"][KEY] == t["edited_sha256"]
    assert (editor.shards.read_raw(KEY) == _donor_bytes(model["donor"], KEY)).all()
    assert editor.shards.tensor(KEY).raw.data_offset == t["new_offset"]
    for name in (ATTN, VALUE, OUT, ROUTER):
        assert (
            editor.shards.read_raw(name) == _donor_bytes(model["shard"], name)
        ).all()
    work = _work_file(editor)
    assert work.stat().st_size == model["shard"].stat().st_size + grown
    entry = tmp_path / "log" / m["id"]
    assert sorted(p.name for p in entry.iterdir()) == ["manifest.json", "original.bin"]
    assert json.loads((entry / "manifest.json").read_text()) == m
    assert not [p for p in work.parent.iterdir() if p.name.endswith(".snapshot")]

    r = editor.revert()
    assert r["kind"] == "revert" and r["reverts"] == m["id"]
    assert r["cost"]["delta_bytes_per_token"] == -grown
    assert sha256_file(work) == stock
    assert [f["sha256"] for f in r["files"]] == [stock]
    assert editor.shards.tensor(KEY).qtype == Q.Q4_K
    assert not editor.applied


def test_requant_of_ple_key_and_value_matches_its_dry_run_price(
    editor: Editor, model: dict[str, Path], tmp_path: Path
) -> None:
    base, source = _models(model, tmp_path)
    plan = requant.build_plan(
        base,
        source,
        [requant.Change.parse(r"ple_(key|value)\.weight$=q8_0")],
        out_dir=tmp_path / "plans",
        name="ple-kv",
        imatrix=tmp_path / "imatrix.gguf",
    )
    assert plan["targets"] == [KEY, VALUE]
    grown = (4 * 512 // 32 * 34 - 4 * 2 * 144) + (2 * 256 // 32 * 34 - 2 * 144)
    assert plan["cost"]["delta_bytes_per_token"] == grown
    assert plan["cost"]["delta_vram_bytes"] == grown
    text = plan["type_file"]["text"].splitlines()
    assert r"^blk\.0\.ple_key\.weight$=q8_0" in text
    assert r"^output\.weight$=q6_k" in text
    assert len(text) == len(_main()) + 1
    cmd = plan["command"]
    assert "--allow-requantize" not in cmd
    assert cmd[cmd.index("--tensor-type-file") + 1] == plan["type_file"]["path"]
    assert cmd[cmd.index("--imatrix") + 1] == str(tmp_path / "imatrix.gguf")
    assert cmd[-4:] == [str(source.load[0]), plan["output"]["path"], "Q4_K_S", "4"]
    assert plan["unit"][:3] == ["systemd-run", "--user", "--unit=wl-requant-ple-kv"]
    assert "MemoryMax=8G" in plan["unit"] and "CPUQuota=400%" in plan["unit"]
    out = requant.describe(plan)
    assert f"delta bytes/token: +{grown:,} B" in out
    assert f"delta VRAM (GPU-resident): +{grown:,} B" in out

    with pytest.raises(EditRefused, match="the file its command wrote"):
        editor.requant(plan, model["donor"])
    m = editor.requant(plan, _as_output(plan, model["donor"]))
    assert m["kind"] == "requant"
    assert m["cost"] == plan["cost"]
    assert [t["tensor"] for t in m["tensors"]] == [KEY, VALUE]
    assert m["parameters"]["changes"] == plan["changes"]
    entry = tmp_path / "log" / m["id"]
    assert json.loads((entry / "plan.json").read_text())["targets"] == [KEY, VALUE]
    editor.revert()
    assert sha256_file(_work_file(editor)) == sha256_file(model["shard"])


def _models(model: dict[str, Path], tmp_path: Path) -> tuple[Model, Model]:
    src = tmp_path / "bf16" / "src-00001-of-00001.gguf"
    src.parent.mkdir()
    tensors: Tensors = {}
    for name, (_, shape) in STOCK.items():
        tensors[name] = (np.zeros(shape, np.float32), None)
    main = _main()
    for name in (ROUTER, NORM, "blk.0.ssm_a"):
        tensors[name] = main[name]
    tensors[ENGRAM] = (np.zeros((40, 128), np.float32), None)
    _write(src, tensors, len(tensors))

    def m(mid: str, paths: list[Path]) -> Model:
        files = tuple(
            ModelFile(p, "shard", p.stat().st_size, "0" * 64, "local", True, None, None)
            for p in paths
        )
        return Model(mid, mid, files, tuple(paths))

    return m("base", [model["shard"], model["engram"]]), m("src", [src])


def test_plan_refusals(model: dict[str, Path], tmp_path: Path) -> None:
    base, source = _models(model, tmp_path)

    def plan(*changes: str, whole: bool = False) -> dict[str, Any]:
        return requant.build_plan(
            base,
            source,
            [requant.Change.parse(c) for c in changes],
            whole=whole,
            out_dir=tmp_path,
            name="x",
        )

    with pytest.raises(requant.PlanError, match="matches no tensor"):
        plan("nothing_here=q8_0")
    with pytest.raises(requant.PlanError, match="does not quantize"):
        plan("attn_norm=q8_0")
    with pytest.raises(requant.PlanError, match="stays stock"):
        plan("per_layer_token_embd=q4_k")
    with pytest.raises(requant.PlanError, match="fall back"):
        plan(r"ple_value\.weight$=q4_k", r"attn_q\.weight$=q4_k")
    with pytest.raises(requant.PlanError, match="not both"):
        plan("ple_key=q8_0", whole=True)
    with pytest.raises(requant.PlanError, match="not a ggml type"):
        plan("ple_key=q9_9")
    with pytest.raises(requant.PlanError, match="cannot write Q8_1"):
        plan("ple_key=q8_1")
    with pytest.raises(requant.PlanError, match="cannot write I32"):
        plan("ple_key=i32")
    with pytest.raises(requant.PlanError, match="needs an imatrix for IQ2_XS"):
        plan(r"ple_key\.weight$=iq2_xs")

    def split_pair(tag: str, second_no: int, wide: bool) -> Model:
        two = [tmp_path / f"{tag}-0000{i}-of-00002.gguf" for i in (1, 2)]
        for i, f in enumerate(two):
            w = GGUFWriter(f, ARCH)
            no = second_no if i else 0
            (w.add_uint32 if wide and i else w.add_uint16)("split.no", no)
            w.add_uint16("split.count", 2)
            w.add_tensor(f"t{i}", np.zeros(32, np.float32))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
        return Model(source.id, "", source.files, tuple(two))

    for bad, why in (
        (split_pair("renum", 0, False), "is not split 2 of 2"),
        (split_pair("wide", 1, True), "stores split.no"),
    ):
        with pytest.raises(requant.PlanError, match=why):
            requant.build_plan(base, bad, [], whole=True, out_dir=tmp_path, name="x")
    with pytest.raises(requant.PlanError, match="needs an imatrix for IQ2_XS"):
        plan(r"^output\.weight$=iq2_xs")
    split = Model(source.id, "", source.files, (*source.load, model["engram_bf16"]))
    with pytest.raises(requant.PlanError, match="llama-quantize loads"):
        requant.build_plan(base, split, [], whole=True, out_dir=tmp_path, name="x")
    with pytest.raises(requant.PlanError, match="cannot write NVFP4"):
        plan("ple_key=nvfp4")
    with pytest.raises(requant.PlanError, match="needs an imatrix for Q2_K"):
        requant.build_plan(
            base,
            source,
            [requant.Change.parse(r"ple_key\.weight$=q2_k")],
            out_dir=tmp_path,
            name="x",
            ftype="Q2_K_S",
        )
    with pytest.raises(requant.PlanError, match="never --allow-requantize"):
        requant.build_plan(source, base, [], whole=True, out_dir=tmp_path, name="x")


def test_whole_requant_targets_every_quantized_tensor_at_zero_cost(
    editor: Editor, model: dict[str, Path], tmp_path: Path
) -> None:
    base, source = _models(model, tmp_path)
    plan = requant.build_plan(
        base, source, [], whole=True, out_dir=tmp_path, name="all"
    )
    assert plan["targets"] == [ATTN, KEY, VALUE, OUT]
    assert set(plan["cost"]["delta"].values()) == {0}
    m = editor.requant(plan, _as_output(plan, model["same"]))
    assert m["regions"] and "tensors" not in m
    assert set(m["cost"]["delta"].values()) == {0}
    assert (editor.shards.read_raw(OUT) == _donor_bytes(model["same"], OUT)).all()
    editor.revert()
    assert sha256_file(_work_file(editor)) == sha256_file(model["shard"])


def test_requant_refuses_a_donor_in_other_types(
    editor: Editor, model: dict[str, Path], tmp_path: Path
) -> None:
    base, source = _models(model, tmp_path)
    plan = requant.build_plan(
        base, source, [requant.Change.parse("ple_key=q8_0")], out_dir=tmp_path, name="k"
    )
    write = requant.write_plan(plan)
    assert (write.parent / "types.txt").read_text() == plan["type_file"]["text"]
    with pytest.raises(FileExistsError):
        requant.write_plan(plan)
    with pytest.raises(EditRefused, match="the plan wants Q8_0"):
        editor.requant(plan, _as_output(plan, model["same"]))
    with pytest.raises(EditRefused, match="priced under"):
        editor.requant({**plan, "profile": "bf16-kld"}, model["donor"])
    editor.graft(model["donor"], KEY)
    donor = _as_output(plan, model["donor"])
    with pytest.raises(EditRefused, match="plan it again"):
        editor.requant(plan, donor)


def test_graft_refusals_leave_the_file_alone(
    editor: Editor, model: dict[str, Path], tmp_path: Path
) -> None:
    before = sha256_file(_work_file(editor))
    odd = tmp_path / "odd.gguf"
    other = _main(seed=5, **{KEY: (Q.Q4_K, (8, 256))})
    _write(odd, other, len(other) + 1)
    with pytest.raises(EditRefused, match="in the donor"):
        editor.graft(odd, KEY)
    with pytest.raises(EditRefused, match="not editable"):
        editor.graft(model["donor"], "blk.0.ssm_a")
    with pytest.raises(EditRefused, match="once"):
        editor.graft(model["donor"], [KEY, KEY])
    bad = _main(seed=6)
    bad[ATTN][0].reshape(-1, 34)[3, 0:2] = np.array([np.inf], np.float16).view(np.uint8)
    nan = tmp_path / "nan.gguf"
    _write(nan, bad, len(bad) + 1)
    with pytest.raises(EditRefused, match="not finite"):
        editor.graft(nan, ATTN)
    short = tmp_path / "short.gguf"
    some = {k: v for k, v in _main().items() if k != OUT}
    _write(short, some, len(some) + 1)
    with pytest.raises(EditRefused, match="has no output.weight"):
        editor.graft(short, OUT)
    q40 = _main(seed=7, **{ATTN: (Q.Q4_0, (8, 64))})
    q40[ATTN][0].reshape(-1, 18)[2, 0:2] = np.array([np.nan], np.float16).view(np.uint8)
    nan40 = tmp_path / "nan40.gguf"
    _write(nan40, q40, len(q40) + 1)
    with pytest.raises(EditRefused, match="not finite"):
        editor.graft(nan40, ATTN)
    mx = _main(seed=8, **{ATTN: (Q.MXFP4, (8, 64))})
    mx[ATTN][0].reshape(-1, 17)[1, 0] = 0xFF
    mxfp4 = tmp_path / "mxfp4.gguf"
    _write(mxfp4, mx, len(mx) + 1)
    with pytest.raises(EditRefused, match="not finite"):
        editor.graft(mxfp4, ATTN)
    nv = _main(seed=9, **{ATTN: (Q.NVFP4, (8, 64))})
    nvfp4 = tmp_path / "nvfp4.gguf"
    _write(nvfp4, nv, len(nv) + 1)
    with pytest.raises(EditRefused, match="no check for a NVFP4"):
        editor.graft(nvfp4, ATTN)
    assert sha256_file(_work_file(editor)) == before
    assert not editor.entries


def test_same_type_graft_is_a_zero_byte_edit(
    editor: Editor, model: dict[str, Path]
) -> None:
    m = editor.graft(model["same"], [OUT, ATTN])
    assert m["regions"] and "tensors" not in m
    assert set(m["cost"]["delta"].values()) == {0}
    assert [t["tensor"] for t in m["site"]["tensors"]] == [ATTN, OUT]
    assert (editor.shards.read_raw(OUT) == _donor_bytes(model["same"], OUT)).all()
    editor.revert()
    assert sha256_file(_work_file(editor)) == sha256_file(model["shard"])


def test_interrupted_graft_rolls_back_from_its_snapshot(
    editor: Editor, model: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    stock = sha256_file(model["shard"])
    real = layout.rewrite

    def crash(*args: Any, **kwargs: Any) -> Any:
        real(*args, **kwargs)
        raise OSError("disk went away")

    monkeypatch.setattr(layout, "rewrite", crash)
    with pytest.raises(OSError, match="disk went away"):
        editor.graft(model["donor"], KEY)
    monkeypatch.undo()
    work = _work_file(editor)
    assert sha256_file(work) != stock
    assert [p for p in work.parent.iterdir() if p.name.endswith(".snapshot")]
    with pytest.raises(EditRefused, match="recover"):
        editor.graft(model["donor"], VALUE)
    [done] = editor.recover()
    assert done.name.endswith(".abandoned")
    assert sha256_file(work) == stock
    assert editor.shards.tensor(KEY).qtype == Q.Q4_K
    assert not [p for p in work.parent.iterdir() if p.name.endswith(".snapshot")]
    m = editor.graft(model["donor"], KEY)
    assert m["id"] == "0002-graft"


def test_interrupted_revert_of_a_graft_is_finished_by_recover(
    editor: Editor, model: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    m = editor.graft(model["donor"], [KEY, VALUE])

    def crash(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(layout, "rewrite", crash)
    with pytest.raises(KeyboardInterrupt):
        editor.revert()
    monkeypatch.undo()
    [done] = editor.recover()
    assert done.name == "0002-revert"
    assert sha256_file(_work_file(editor)) == sha256_file(model["shard"])
    assert json.loads((done / "manifest.json").read_text())["reverts"] == m["id"]


def _reopen(
    editor: Editor, model: dict[str, Path], tmp_path: Path, profile: str = "serve-262k"
) -> Editor:
    paths = editor.shards.paths
    editor.close()
    return Editor(
        ShardSet(paths, writable=True),
        tmp_path / "log",
        extra=[model["engram"]],
        profile=profile,
        hash_cache=tmp_path / "sha256.json",
    )


def test_short_writes_and_slow_copies_still_write_the_whole_file(
    editor: Editor, model: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    real = os.pwrite

    def short(fd: int, data: Any, at: int) -> int:
        return real(fd, bytes(data)[:7], at)

    def no_kernel(*args: Any) -> int:
        raise OSError("no copy_file_range here")

    monkeypatch.setattr(os, "pwrite", short)
    monkeypatch.setattr(layout, "_copy_kernel", no_kernel)
    m = editor.graft(model["donor"], KEY)
    assert editor.shards.tensor(KEY).qtype == Q.Q8_0
    assert m["tensors"][0]["edited_sha256"] == Editor._tensor_sha(editor.shards, KEY)
    editor.revert()
    assert sha256_file(_work_file(editor)) == sha256_file(model["shard"])


def test_growing_graft_stopped_after_its_header_reopens_for_recover(
    editor: Editor,
    model: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = layout.copy_range

    def crash(*args: Any) -> None:
        if sys._getframe(1).f_code.co_name == "rewrite":
            raise OSError("stopped after the header")
        real(*args)

    monkeypatch.setattr(layout, "copy_range", crash)
    with pytest.raises(OSError, match="after the header"):
        editor.graft(model["donor"], [KEY, VALUE])
    monkeypatch.undo()
    with _reopen(editor, model, tmp_path) as ed:
        [done] = ed.recover()
        assert done.name.endswith(".abandoned")
        assert sha256_file(ed.shards.paths[0]) == sha256_file(model["shard"])


def test_recover_stopped_after_restoring_runs_again(
    editor: Editor, model: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    real = layout.rewrite

    def crash(*args: Any, **kwargs: Any) -> Any:
        real(*args, **kwargs)
        raise OSError("disk went away")

    monkeypatch.setattr(layout, "rewrite", crash)
    with pytest.raises(OSError):
        editor.graft(model["donor"], KEY)
    monkeypatch.undo()
    rename = Path.rename

    def stop(self: Path, target: Any) -> Any:
        if self.name.endswith(".pending"):
            raise KeyboardInterrupt
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", stop)
    with pytest.raises(KeyboardInterrupt):
        editor.recover()
    monkeypatch.undo()
    [done] = editor.recover()
    assert done.name.endswith(".abandoned")
    work = _work_file(editor)
    assert sha256_file(work) == sha256_file(model["shard"])
    assert not [p for p in work.parent.iterdir() if p.name.endswith(".snapshot")]


def test_recovered_revert_records_the_bytes_it_saves(
    editor: Editor,
    model: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    m = editor.graft(model["donor"], KEY)
    real = layout.rewrite

    def crash(*args: Any, **kwargs: Any) -> Any:
        real(*args, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(layout, "rewrite", crash)
    with pytest.raises(KeyboardInterrupt):
        editor.revert()
    monkeypatch.undo()
    with _reopen(editor, model, tmp_path, "bf16-kld") as ed:
        with pytest.raises(EditRefused, match="priced under another profile"):
            ed.recover()
        paths = ed.shards.paths
    with Editor(
        ShardSet(paths, writable=True),
        tmp_path / "log",
        extra=[model["engram"]],
        hash_cache=tmp_path / "sha256.json",
    ) as ed:
        [done] = ed.recover()
        r = json.loads((done / "manifest.json").read_text())
        assert r["cost"]["delta_bytes_per_token"] == -m["cost"]["delta_bytes_per_token"]
        assert r["cost"]["delta_vram_bytes"] == -m["cost"]["delta_vram_bytes"]


def test_opening_an_editor_deletes_only_the_snapshots_it_took(
    editor: Editor,
    model: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    editor.graft(model["same"], ATTN)
    monkeypatch.setattr(Editor, "_drop_snapshots", lambda *a: None)
    m = editor.graft(model["donor"], KEY)
    monkeypatch.undo()
    work = _work_file(editor)
    left = work.parent / f".{m['id']}.{work.name}.snapshot"
    assert left.exists() and (tmp_path / "log" / m["id"] / "snapshots.json").exists()
    notes = work.parent / ".0001-graft.notes.snapshot"
    notes.write_bytes(b"mine")
    with _reopen(editor, model, tmp_path) as ed:
        assert notes.read_bytes() == b"mine"
        assert not left.exists()
        assert not (tmp_path / "log" / m["id"] / "snapshots.json").exists()
        paths = ed.shards.paths
    alike = work.parent / f".0001-graft.{work.name}.snapshot"
    alike.write_bytes(b"mine")
    with pytest.raises(EditRefused, match="unsettled change"):
        Editor(
            ShardSet(paths, writable=True),
            tmp_path / "log",
            extra=[model["engram"]],
            hash_cache=tmp_path / "sha256.json",
        )
    assert alike.read_bytes() == b"mine"


def test_another_log_cannot_edit_over_an_unsettled_change(
    editor: Editor,
    model: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def crash(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(layout, "rewrite", crash)
    with pytest.raises(KeyboardInterrupt):
        editor.graft(model["donor"], KEY)
    monkeypatch.undo()
    paths = editor.shards.paths
    editor.close()
    with pytest.raises(EditRefused, match="another log's unsettled change"):
        Editor(ShardSet(paths, writable=True), tmp_path / "other-log")


def test_a_donor_under_edit_is_refused(
    editor: Editor, model: dict[str, Path], tmp_path: Path
) -> None:
    with (
        Editor.working_copy(
            [model["donor"]],
            tmp_path / "work2",
            tmp_path / "log2",
            extra=[model["engram"]],
            hash_cache=tmp_path / "h2.json",
        ) as other,
        pytest.raises(EditRefused, match="is being edited"),
    ):
        editor.graft(other.shards.paths[0], KEY)
    assert not editor.entries


def test_half_written_table_is_put_back_before_the_copy_reopens(
    editor: Editor,
    model: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = layout.write_all

    def torn(fd: int, data: bytes, at: int) -> None:
        if at == 0 and sys._getframe(1).f_code.co_name == "rewrite":
            real(fd, data[: len(data) - 20], at)
            raise OSError("I/O error")
        real(fd, data, at)

    monkeypatch.setattr(layout, "write_all", torn)
    with pytest.raises(OSError, match="I/O error"):
        editor.graft(model["donor"], [KEY, VALUE])
    monkeypatch.undo()
    paths = editor.shards.paths
    with pytest.raises(EditRefused, match="an editor holds"):
        edits.restore_snapshots(tmp_path / "log", paths)
    editor.close()
    held = os.open(paths[0], os.O_RDONLY)
    fcntl.flock(held, fcntl.LOCK_SH)
    with pytest.raises(EditRefused, match="open elsewhere"):
        edits.restore_snapshots(tmp_path / "log", paths)
    os.close(held)
    assert edits.restore_snapshots(tmp_path / "log", paths) == [paths[0].name]
    with Editor(
        ShardSet(paths, writable=True),
        tmp_path / "log",
        extra=[model["engram"]],
        hash_cache=tmp_path / "sha256.json",
    ) as ed:
        [done] = ed.recover()
        assert done.name.endswith(".abandoned")
        assert sha256_file(paths[0]) == sha256_file(model["shard"])


def test_reopened_log_keeps_resized_edits(
    editor: Editor, model: dict[str, Path], tmp_path: Path
) -> None:
    m = editor.graft(model["donor"], KEY)
    shards = editor.shards
    editor.close()
    again = ShardSet(shards.paths, writable=True)
    with Editor(
        again, tmp_path / "log", extra=[model["engram"]], hash_cache=tmp_path / "h.json"
    ) as ed:
        assert ed.applied[-1]["id"] == m["id"]
        ed.revert()
        assert sha256_file(ed.shards.paths[0]) == sha256_file(model["shard"])


def test_engram_swap_prices_the_other_table_and_reverts(
    editor: Editor, model: dict[str, Path], tmp_path: Path
) -> None:
    m = editor.swap_shard(model["engram_bf16"])
    assert m["kind"] == "shard-swap"
    q8, bf16 = 40 * 128 // 32 * 34, 40 * 128 * 2
    rows = 2 * 2
    assert m["cost"]["delta"]["cpu_resident_bytes"] == bf16 - q8
    assert m["cost"]["delta_vram_bytes"] == 0
    assert m["cost"]["delta_bytes_per_token"] == (bf16 - q8) // 40 * rows
    assert m["cost"] == m["price"]
    assert m["site"]["from"]["type"] == "Q8_0" and m["site"]["to"]["type"] == "BF16"
    assert m["site"]["to"]["sha256"] == sha256_file(model["engram_bf16"])
    assert editor.extra == (model["engram_bf16"],)
    assert [e["path"] for e in m["extra"]] == [str(model["engram_bf16"].resolve())]
    with pytest.raises(EditRefused, match="already serves"):
        editor.swap_shard(model["engram_bf16"])
    with pytest.raises(EditRefused, match="must hold only"):
        editor.swap_shard(model["donor"])
    mixed = tmp_path / "mixed.gguf"
    _write(
        mixed,
        {
            ENGRAM: (_raw(Q.Q8_0, (40, 128), 7), Q.Q8_0),
            ATTN: (_raw(Q.Q8_0, (8, 64), 8), Q.Q8_0),
        },
        None,
    )
    held = editor.extra
    editor.extra = (mixed,)
    with pytest.raises(EditRefused, match="must hold only"):
        editor.swap_shard(model["engram"])
    editor.extra = held

    shards = editor.shards
    editor.close()
    again = ShardSet(shards.paths, writable=True)
    with pytest.raises(ValueError, match="open it with that extra"):
        Editor(again, tmp_path / "log", extra=[model["engram"]])
    with Editor(
        again,
        tmp_path / "log",
        extra=[model["engram_bf16"]],
        hash_cache=tmp_path / "sha256.json",
    ) as ed:
        r = ed.revert()
        assert r["cost"]["delta_bytes_per_token"] == -m["cost"]["delta_bytes_per_token"]
        assert ed.extra == (Path(m["site"]["from"]["path"]),)


def test_corpus_renders_passing_traces_through_the_template() -> None:
    rows: list[Mapping[str, Any]] = [
        {
            "model": "hcq8",
            "passed": True,
            "question_id": "1",
            "sample": 0,
            "seed": 7,
            "messages": [{"role": "user", "content": "add"}],
            "reasoning": "think hard",
            "content": "print(2)",
            "settings": {"chat_template_kwargs": {"reasoning_effort": "xhigh"}},
        },
        {
            "model": "hcq8",
            "passed": False,
            "messages": [],
            "reasoning": "",
            "content": "",
        },
        {
            "model": "bf16",
            "passed": True,
            "messages": [],
            "reasoning": "",
            "content": "",
        },
    ]
    corpus = imatrix.build_corpus(rows, TEMPLATE)
    assert corpus.text == (
        "<|im_start|>useradd<|im_end|>"
        "<|im_start|>assistant<think>think hard</think>print(2)<|im_end|>[xhigh]"
    )
    assert corpus.traces == [
        {"question_id": "1", "sample": 0, "seed": 7, "completion_tokens": None}
    ]
    with pytest.raises(ValueError, match="no passing"):
        imatrix.build_corpus(rows[1:], TEMPLATE)


def test_imatrix_command_parses_specials_and_places_the_model(
    model: dict[str, Path], tmp_path: Path
) -> None:
    base, _ = _models(model, tmp_path)
    hcq8 = Model("q4_k_s-hcq8", "", base.files, base.load)
    with pytest.raises(ValueError, match="has none"):
        imatrix.imatrix_command(
            hcq8, tmp_path / "c.txt", tmp_path / "i.gguf", nextn=True
        )
    nextn = _main()
    nextn["blk.1.nextn.eh_proj.weight"] = nextn.pop(ATTN)
    _write(model["shard"], nextn, len(nextn) + 1)
    cmd = imatrix.imatrix_command(
        hcq8, tmp_path / "c.txt", tmp_path / "i.gguf", nextn=True
    )
    assert cmd[1:5] == ["-m", str(model["shard"]), "--shard", str(model["engram"])]
    assert "--parse-special" in cmd and cmd[-1] == "--nextn"
    assert cmd[cmd.index("-c") + 1] == str(imatrix.DEFAULT_CTX)
    assert "--override-tensor" in cmd and "--spec-type" not in cmd
    split = [tmp_path / f"m-0000{i}-of-00003.gguf" for i in (1, 2, 3)]
    bf16 = Model("bf16", "", (), tuple(split))
    cmd = imatrix.imatrix_command(bf16, tmp_path / "c.txt", tmp_path / "i.gguf")
    assert "--shard" not in cmd and "--nextn" not in cmd
    assert cmd[cmd.index("-ncmoe") + 1] == "30"
    unit = imatrix.unit_command("x", cmd, tmp_path / "x.log", 30000)
    assert "gpu-policy run --need 30000 --wait --" in unit[-1]
    assert "LimitNOFILE=1048576" in unit
    import subprocess

    inner = unit[-1].replace("gpu-policy run --need 30000 --wait -- ", "false ")
    assert subprocess.run(["bash", "-c", inner]).returncode == 1
    assert (tmp_path / "x.log").read_text() == "FAILED\n"


def test_imatrix_plan_keeps_its_corpus_private_and_in_place(
    model: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        imatrix.main(["plan", "--name", "../escape", "--out-dir", str(out)])
    traces = tmp_path / "t.jsonl"
    traces.write_text("{}\n")
    served = SimpleNamespace(id="hcq8", load=[model["shard"], model["engram"]])
    manifest = SimpleNamespace(model=lambda mid: served)
    monkeypatch.setattr(imatrix, "load_manifest", lambda path: manifest)
    monkeypatch.setattr(imatrix, "chat_template", lambda path: "t")
    monkeypatch.setattr(imatrix, "build_corpus", lambda *a: imatrix.Corpus("x"))

    def refuse(*a: Any, **k: Any) -> list[str]:
        raise ValueError("has none")

    monkeypatch.setattr(imatrix, "imatrix_command", refuse)
    args = ["plan", "--name", "run", "--out-dir", str(out), "--traces", str(traces)]
    assert imatrix.main([*args, "--nextn"]) == 2
    assert not (out / "run").exists()
    monkeypatch.setattr(imatrix, "imatrix_command", lambda *a, **k: ["imatrix"])
    assert imatrix.main(args) == 0
    run = out / "run"
    assert run.stat().st_mode & 0o777 == 0o700
    modes = {p.name: p.stat().st_mode & 0o777 for p in run.iterdir()}
    assert modes == {"corpus.txt": 0o600, "corpus.json": 0o600}
    meta = json.loads((run / "corpus.json").read_text())
    assert (meta["schema_version"], meta["kind"]) == (edits.SCHEMA_VERSION, "imatrix")
    assert meta["cost"]["delta_bytes_per_token"] == 0
    assert meta["cost"]["delta_vram_bytes"] == 0
    with pytest.raises(FileExistsError):
        imatrix.main(args)


def test_coverage_reads_the_final_imatrix(tmp_path: Path) -> None:
    partial = "save_imatrix: entry '{}' has partial data ({})"
    log = "\n".join(
        [
            partial.format("    blk.3.ffn_up_exps.weight", "50.00%"),
            "save_imatrix: no data for tensor blk.9.ffn_gate_exps.weight",
            "save_imatrix: no data for tensor blk.8.ffn_gate_exps.weight",
            "save_imatrix_legacy: entry ' blk.7.ffn_gate_exps.weight' has no data"
            " - skipping",
            "save_imatrix: no data for tensor blk.8.ffn_gate_exps.weight",
        ]
    )
    model = tmp_path / "model.gguf"
    writer = GGUFWriter(model, "imatrix")
    writer.add_tensor("blk.3.ffn_up_exps.weight", np.zeros(4, np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    out = tmp_path / "imatrix.gguf"
    bare = tmp_path / "counts-only.gguf"
    for path, sums in ((out, True), (bare, False)):
        writer = GGUFWriter(path, "imatrix")
        writer.add_type("imatrix")
        writer.add_uint32("imatrix.chunk_count", 10)
        for name, counts in (
            ("blk.3.ffn_up_exps.weight", [5, 1, 2, 3]),
            ("blk.3.ffn_down_exps.weight", [5, 0, 0, 3]),
            ("blk.9.ffn_gate_exps.weight", [1, 1, 1, 1]),
            ("blk.0.attn_q.weight", [7]),
        ):
            if sums:
                n = len(counts) * 8
                writer.add_tensor(f"{name}.in_sum2", np.ones(n, np.float32))
            writer.add_tensor(f"{name}.counts", np.array(counts, np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    assert imatrix.coverage(log).summary().startswith("the run did not finish")
    done = log + "\nllama_perf_context_print:        load time = 1 ms"
    assert imatrix.coverage(done).summary().startswith("the run did not finish")
    assert imatrix.coverage(done, tmp_path / "missing.gguf").finished is False
    assert imatrix.coverage(done, model).finished is False
    assert imatrix.coverage(done, bare).finished is False
    write_failed = "gguf_write_to_file: failed to write GGUF data into 'x.gguf'"
    assert imatrix.coverage(f"{write_failed}\n{done}", out).failed
    cov = imatrix.coverage(done, out)
    assert cov.finished and not cov.failed
    assert cov.partial == {"blk.3.ffn_down_exps.weight": 50.0}
    assert cov.no_data == ["blk.8.ffn_gate_exps.weight"]
    assert cov.summary().splitlines() == [
        "1 entries with partial data, 1 with none",
        "   50.00%  blk.3.ffn_down_exps.weight",
        "  no data  blk.8.ffn_gate_exps.weight",
    ]
    assert imatrix.coverage(done + "\nFAILED", out).failed


def test_profiles_price_the_same_change_differently(
    model: dict[str, Path],
) -> None:
    paths = [model["shard"], model["engram"]]
    for name in ("serve-262k", "bf16-kld"):
        before, after = edits.price(paths, PROFILES[name], {KEY: "Q8_0"})
        assert after["tensor_bytes"] - before["tensor_bytes"] == 1024
