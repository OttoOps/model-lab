from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from model_lab.weights_lab.manifest import ManifestError
from model_lab.weights_lab.tier0 import analyze
from model_lab.weights_lab.tier0.build import (
    Tier0Spec,
    add_slice,
    chunk_round_robin,
    merge_ranges,
    rushing_fails,
    scored_ranges,
    trace_windows,
    transcript_segments,
)
from model_lab.weights_lab.tier0.chat import (
    completion_tail,
    generation_prompt,
    render_messages,
)
from model_lab.weights_lab.tier0.config import (
    ConfigError,
    SliceConfig,
    load_config,
    parse_config,
)
from model_lab.weights_lab.tier0.metrics import (
    clustered_mean,
    contrast,
    first_divergence,
    greedy_agreement,
    log_survival,
    token_margin,
    watch_margin,
)
from model_lab.weights_lab.tier0.screen import (
    ScreenError,
    changed,
    loader_files,
    ref_bytes,
)
from model_lab.weights_lab.tier0.sources import parse_dataset
from model_lab.weights_lab.tier0.tapio import (
    RECORD_MAGIC,
    TOKENS_MAGIC,
    TapSeq,
    read_greedy,
    read_records,
    read_tokens,
    record_dtype,
    spec_bytes,
)

STOP = 9


def records(rows: list[dict[str, Any]], n_watch: int = 1) -> np.ndarray[Any, Any]:
    dt = record_dtype(n_watch)
    out = np.zeros(len(rows), dt)
    for i, r in enumerate(rows):
        for k, v in r.items():
            out[k][i] = v
    return out


def test_token_margin_uses_runner_up_when_target_is_top() -> None:
    m = token_margin([5, 5], [-0.1, -2.0], [5, 7], [-0.1, -0.5], [-3.0, -2.0])
    assert m.tolist() == pytest.approx([2.9, -1.5])


def test_watch_margin_against_best_other_token() -> None:
    m = watch_margin([-0.2, -4.0], STOP, [STOP, 3], [-0.2, -0.3], [-1.7, -4.0])
    assert m.tolist() == pytest.approx([1.5, -3.7])


def test_log_survival_is_log_of_product_of_not_stopping() -> None:
    p = np.array([0.1, 0.5, 0.01])
    assert log_survival(np.log(p)) == pytest.approx(math.log(0.9 * 0.5 * 0.99))


def test_clustered_mean_singletons_reduce_to_standard_error() -> None:
    v = np.array([1.0, 2.0, 4.0, 7.0])
    est = clustered_mean(v, np.arange(4))
    assert est.mean == pytest.approx(3.5)
    assert est.se == pytest.approx(v.std(ddof=1) / 2.0)
    assert (est.n, est.clusters) == (4, 4)


def test_clustered_mean_matches_cr1_by_hand() -> None:
    v = np.array([1.0, 3.0, 2.0, 6.0, 8.0])
    c = np.array([0, 0, 1, 1, 1])
    mean = v.mean()
    s0 = (1 - mean) + (3 - mean)
    s1 = (2 - mean) + (6 - mean) + (8 - mean)
    expected = math.sqrt(2 / 1 * (s0**2 + s1**2) / 25)
    est = clustered_mean(v, c)
    assert est.se == pytest.approx(expected)
    assert est.clusters == 2


def test_clustered_mean_widens_for_correlated_clusters() -> None:
    v = np.repeat([0.0, 1.0, 0.0, 1.0], 25)
    naive = clustered_mean(v, np.arange(v.size)).se
    clustered = clustered_mean(v, np.repeat(np.arange(4), 25)).se
    assert clustered > 3 * naive


def test_clustered_mean_edge_cases() -> None:
    assert math.isnan(clustered_mean(np.array([]), np.array([])).mean)
    one = clustered_mean(np.array([1.0, 2.0]), np.array([0, 0]))
    assert one.mean == 1.5 and math.isnan(one.se)
    with pytest.raises(ValueError):
        clustered_mean(np.array([1.0]), np.array([0, 1]))


def test_greedy_agreement_counts_prefix_before_first_difference() -> None:
    stock = [[1, 2, 3, 4], [1, 2, 3, 4], [5, 6, 7, 8]]
    cand = [[1, 2, 3, 4], [1, 9, 3, 4], [0, 6, 7, 8]]
    g = greedy_agreement(stock, cand)
    assert g.prefix.mean == pytest.approx((1 + 0.25 + 0) / 3)
    assert g.exact == pytest.approx(1 / 3)
    assert first_divergence([1, 2], [1, 2]) == 2
    with pytest.raises(ValueError):
        greedy_agreement([[1, 2]], [[1]])


def test_contrast_is_pass_mean_minus_fail_mean() -> None:
    assert contrast([1.0, 3.0], [0.5]) == pytest.approx(1.5)
    assert math.isnan(contrast([], [1.0]))


def test_rushing_fails_by_ratio_to_pass_median() -> None:
    lengths = {
        1: (True, 100),
        2: (True, 300),
        3: (False, 90),
        4: (False, 150),
        5: (False, 101),
    }
    assert rushing_fails(lengths, 2.0) == {3}
    assert rushing_fails({1: (False, 3)}, 2.0) == set()


@pytest.mark.parametrize(
    ("role", "reasoning", "depths", "expected"),
    [
        ("rushing-fail", 100, [100], ("hotspot", ((100, 0, 101),))),
        ("rushing-fail", 5000, [5000], ("hotspot", ((5000, 2953, 5001),))),
        ("pass", 9000, [5000], ("hotspot", ((5000, 2953, 5001),))),
        (
            "pass",
            9000,
            [5000, 100, 5000],
            ("hotspot", ((100, 0, 101), (5000, 2953, 5001))),
        ),
        ("pass", 300, [5000], ("head", ((300, 0, 301),))),
        ("pass", 5000, [5000], ("head", ((5000, 0, 2048),))),
        ("pass", 9000, [], ("head", ((9000, 0, 2048),))),
        ("fail", 30, [5000], ("head", ((30, 0, 31),))),
    ],
)
def test_trace_windows(
    role: Any, reasoning: int, depths: list[int], expected: tuple[str, Any]
) -> None:
    assert trace_windows(role, reasoning, depths, 2048) == expected


def test_merge_ranges() -> None:
    assert merge_ranges([(5, 9), (0, 3), (3, 4), (8, 12)]) == ((0, 4), (5, 12))


def test_chunk_round_robin_interleaves_documents() -> None:
    docs = [list(range(10)), list(range(100, 104)), list(range(200, 206))]
    out = chunk_round_robin(docs, 2, 5)
    assert out == [
        (0, [0, 1]),
        (1, [100, 101]),
        (2, [200, 201]),
        (0, [2, 3]),
        (1, [102, 103]),
    ]


def test_add_slice_scores_last_positions_and_flags_greedy() -> None:
    spec = Tier0Spec(greedy_n=4)
    sc = SliceConfig("wk", "d", "perplexity-chunks", 8, 3, 3, 2)
    add_slice(spec, sc, ["doc"], [list(range(30))])
    assert [(s.ranges, s.greedy, s.ref) for s in spec.seqs] == [
        (((4, 7),), True, True),
        (((4, 7),), True, True),
        (((4, 7),), False, True),
    ]
    assert spec.seqs[1].tokens == tuple(range(8, 16))


def test_chat_render_matches_qwen4_template_layout() -> None:
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    text = "".join(t for t, _ in generation_prompt(msgs, "xhigh"))
    assert text == (
        "<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n"
        "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n"
        "<|im_start|>assistant\n<think>"
    )
    turns = render_messages([{"role": "assistant", "content": " A \n"}], "high")
    assert "".join(t for t, _ in turns).endswith(
        "<|im_start|>assistant\n<think></think>A<|im_end|>\n"
    )
    assert [s for _, s in completion_tail("C")] == [True, False, True]
    assert all(
        not special for t, special in generation_prompt(msgs, "high") if t in ("S", "U")
    )


def test_spec_bytes_layout(tmp_path: Path) -> None:
    seqs = [
        TapSeq((1, 2, 3, 4), ((0, 1), (2, 3)), greedy=True),
        TapSeq.span((4, 5), 1, 1, ref=True),
    ]
    raw = spec_bytes(seqs, [7, 8], 32)
    assert raw[:8] == b"WLTAPSP2"
    assert struct.unpack_from("<II2iI", raw, 8) == (2, 2, 7, 8, 32)
    assert struct.unpack_from("<III4I4i", raw, 28) == (4, 2, 1, 0, 1, 2, 3, 1, 2, 3, 4)
    assert struct.unpack_from("<III2I2i", raw, 72) == (2, 1, 2, 1, 1, 4, 5)
    assert len(raw) == 100
    assert seqs[0].n_scored == 2
    with pytest.raises(ValueError):
        TapSeq.span((1, 2), 0, 2)
    with pytest.raises(ValueError):
        TapSeq((1, 2, 3, 4), ((2, 3), (0, 1)))


def test_read_records_tokens_and_greedy(tmp_path: Path) -> None:
    recs = records([{"seq": 0, "pos": 3, "target": 5, "logp": -0.5, "watch": [-2.0]}])
    path = tmp_path / "r.bin"
    path.write_bytes(
        RECORD_MAGIC
        + struct.pack("<IIi", 1, recs.dtype.itemsize, STOP)
        + recs.tobytes()
    )
    watch, got = read_records(path)
    assert watch == [STOP] and got["pos"][0] == 3 and got["watch"][0, 0] == -2.0
    tok = tmp_path / "t.bin"
    tok.write_bytes(TOKENS_MAGIC + struct.pack("<II2iI", 2, 2, 10, 11, 0))
    assert read_tokens(tok) == [[10, 11], []]
    g = tmp_path / "g.bin"
    g.write_bytes(b"WLTAPGR1" + struct.pack("<II2iI2i", 2, 4, 1, 2, 6, 3, 4))
    assert read_greedy(g) == {4: [1, 2], 6: [3, 4]}


def _trace_infos() -> list[analyze.SeqInfo]:
    def t(sample: int, passed: bool, role: str, stop: int | None) -> dict[str, Any]:
        return {
            "item": "x",
            "sample": sample,
            "passed": passed,
            "role": role,
            "window": "hotspot",
            "prompt_tokens": 3,
            "reasoning_tokens": 2,
            "stop_pos": stop,
            "matched": [[2, 0, 3]],
        }

    return [
        analyze.SeqInfo(0, 6, ((2, 5),), t(1, True, "pass", None), None),
        analyze.SeqInfo(1, 6, ((2, 5),), t(2, False, "rushing-fail", 4), None),
    ]


def _trace_recs(
    shift_pass: float, shift_fail: float, stop_lp: float
) -> list[np.ndarray[Any, Any]]:
    def rows(seq: int, shift: float, stop: float | None) -> list[dict[str, Any]]:
        return [
            {
                "seq": seq,
                "pos": p,
                "target": 1,
                "logp": -1.0 + shift,
                "top1": 1,
                "logp_top1": -1.0 + shift,
                "top2": 2,
                "logp_top2": -1.5,
                "watch": [stop if (stop is not None and p == 4) else -5.0],
            }
            for p in (2, 3, 4)
        ]

    return [records(rows(0, shift_pass, None)), records(rows(1, shift_fail, stop_lp))]


def test_trace_deltas_reward_margin_and_stop() -> None:
    infos = _trace_infos()
    stock = _trace_recs(0.0, 0.0, -0.5)
    cand = _trace_recs(0.2, -0.1, -0.9)
    per = analyze.trace_deltas(infos, stock, cand, [STOP], 1.0)
    s = analyze.delta_summary(per)
    assert s["items"]["x"]["reward_margin"] == pytest.approx(0.3)
    assert s["items"]["x"]["delta_stop_logp"] == pytest.approx(-0.4)
    surv = log_survival(np.full(3, -5.0))
    assert per["x/s1"]["delta_log_survival"] == pytest.approx(surv - surv)
    stats = analyze.trace_stats(infos, stock, [STOP], 1.0)
    assert stats["x/s2"]["stop_logp"] == pytest.approx(-0.5)
    assert stats["x/s1"]["depth"] == [0, 3]
    items = analyze.item_summary(stats)
    assert items["x"]["rushing_fails"] == [2] and items["x"][
        "contrast_logp"
    ] == pytest.approx(0.0)


def test_trace_deltas_refuses_misaligned_records() -> None:
    infos = _trace_infos()
    stock = _trace_recs(0.0, 0.0, -0.5)
    cand = _trace_recs(0.0, 0.0, -0.5)
    cand[0]["pos"][0] = 9
    with pytest.raises(ValueError):
        analyze.trace_deltas(infos, stock, cand, [STOP], 1.0)


def test_slice_drift_clusters_by_sequence() -> None:
    infos = [
        analyze.SeqInfo(
            i,
            4,
            ((1, 3),),
            None,
            {"slice": "s", "index": i, "source": "d", "greedy": i == 0},
        )
        for i in range(3)
    ]
    kl = [[0.1, 0.1], [0.3, 0.3], [0.2, 0.2]]
    cand = [
        records(
            [
                {
                    "seq": i,
                    "pos": p,
                    "kl_ref_new": k,
                    "kl_new_ref": k,
                    "top1": 1,
                    "ref_top1": 1,
                    "logp": -1.0,
                    "logp_ref_target": -1.0,
                }
                for p, k in zip((1, 2), kl[i], strict=True)
            ]
        )
        for i in range(3)
    ]
    stock = [
        records(
            [
                {"seq": i, "pos": p, "top1": 1 if p == 1 else 2, "logp": -0.5}
                for p in (1, 2)
            ]
        )
        for i in range(3)
    ]
    out = analyze.slice_drift(infos, stock, cand, {0: [1, 2]}, {0: [1, 3]})
    est = out["s"]["kl_stock_cand"]
    assert est["mean"] == pytest.approx(0.2) and est["clusters"] == 3
    assert est["se"] == pytest.approx(
        clustered_mean(np.array([0.1, 0.3, 0.2]), np.arange(3)).se
    )
    assert out["s"]["greedy"]["prefix_agreement"]["mean"] == pytest.approx(0.5)
    assert out["all"]["positions"] == 6
    assert out["s"]["delta_nll"]["mean"] == pytest.approx(0.5)
    assert out["s"]["same_top1"]["mean"] == pytest.approx(0.5)
    shifted = [records([{"seq": i, "pos": p + 1} for p in (1, 2)]) for i in range(3)]
    with pytest.raises(ValueError):
        analyze.slice_drift(infos, shifted, cand, {}, {})


def test_by_seq_splits_and_checks_order() -> None:
    recs = records([{"seq": 0}, {"seq": 0}, {"seq": 2}])
    parts = analyze.by_seq(recs, 3)
    assert [p.size for p in parts] == [2, 0, 1]
    with pytest.raises(ValueError):
        analyze.by_seq(records([{"seq": 1}, {"seq": 0}]), 2)


def test_default_config_loads_and_items_override() -> None:
    cfg = load_config()
    assert "3765" in cfg.traces.items and cfg.slice("wikitext").ctx == 512
    other = cfg.with_items(("arc196_a",))
    assert other.traces.items == ("arc196_a",) and other.digest() != cfg.digest()


def test_config_rejects_bad_slice() -> None:
    raw = {
        "model": "m",
        "traces": {
            "dataset": "t",
            "model": "h",
            "items": ["a"],
            "effort": "x",
            "rushing_ratio": 2,
            "window": 8,
            "decision_margin": 1,
        },
        "watch": ["w"],
        "greedy_tokens": 4,
        "slices": [
            {
                "id": "s",
                "dataset": "d",
                "kind": "chunks",
                "ctx": 8,
                "count": 1,
                "score_last": 8,
                "greedy": 0,
            }
        ],
        "bf16": {"dataset": "b", "slice": "s"},
        "run": {"batch": 1, "ubatch": 1, "need_mib": 1},
    }
    with pytest.raises(ConfigError):
        parse_config(raw)


def test_parse_dataset_requires_a_source() -> None:
    sha = "0" * 64
    ds = parse_dataset(
        {"id": "d", "files": [{"path": "/x", "size": 1, "sha256": sha}]}, "d"
    )
    assert ds.files[0].sha256 == sha
    with pytest.raises(ManifestError):
        parse_dataset({"id": "d"}, "d")
    with pytest.raises(ManifestError):
        parse_dataset(
            {"id": "d", "files": [{"path": "x", "size": 1, "sha256": sha}]}, "d"
        )


def test_scored_ranges_shift_clip_and_cap() -> None:
    lengths, scored = [4, 3, 2, 3, 1], [False, True, False, True, False]
    assert scored_ranges(lengths, scored, 0, 99) == ((3, 6), (8, 11))
    assert scored_ranges(lengths, scored, 5, 99) == ((0, 1), (3, 6))
    assert scored_ranges(lengths, scored, 0, 4) == ((5, 6), (8, 11))
    assert scored_ranges(lengths, scored, 0, 2) == ((9, 11),)
    assert scored_ranges(lengths, scored, 7, 99) == ((1, 4),)


def test_transcript_segments_score_only_replies() -> None:
    msgs = [
        {"role": "system", "content": "S"},
        {"role": "assistant", "content": " A "},
        {"role": "user", "content": "U"},
        {"role": "assistant", "content": "B"},
    ]
    segs = transcript_segments(msgs)
    joined = "".join(t for pieces, _ in segs for t, _ in pieces)
    assert joined == "".join(t for t, _ in render_messages(msgs, "high"))
    assert [("".join(t for t, _ in p), f) for p, f in segs if f] == [
        ("A<|im_end|>", True),
        ("B<|im_end|>", True),
    ]


def test_hotspots_compare_each_stop_at_its_own_depth() -> None:
    def t(sample: int, role: str, reasoning: int, matched: Any) -> dict[str, Any]:
        return {
            "item": "x",
            "sample": sample,
            "passed": role == "pass",
            "role": role,
            "window": "hotspot",
            "prompt_tokens": 1,
            "reasoning_tokens": reasoning,
            "stop_pos": reasoning if role != "pass" else None,
            "matched": matched,
        }

    infos = [
        analyze.SeqInfo(0, 8, ((0, 6),), t(1, "pass", 9, [[1, 0, 2], [5, 0, 6]]), None),
        analyze.SeqInfo(1, 3, ((0, 2),), t(2, "rushing-fail", 1, [[1, 0, 2]]), None),
        analyze.SeqInfo(2, 7, ((0, 6),), t(3, "rushing-fail", 5, [[5, 0, 6]]), None),
    ]

    def recs(seq: int, logps: list[float]) -> np.ndarray[Any, Any]:
        return records(
            [
                {"seq": seq, "pos": p, "logp": lp, "watch": [-9.0]}
                for p, lp in enumerate(logps)
            ]
        )

    stock = [
        recs(0, [-1.0, -1.0, -3.0, -3.0, -3.0, -3.0]),
        recs(1, [-2.0, -2.0]),
        recs(2, [-2.0] * 6),
    ]
    stats = analyze.trace_stats(infos, stock, [STOP], 1.0)
    assert stats["x/s1"]["at"]["1"]["mean_logp"] == pytest.approx(-1.0)
    assert stats["x/s1"]["at"]["5"]["mean_logp"] == pytest.approx(-7 / 3)
    items = analyze.item_summary(stats)
    assert items["x"]["contrast_logp"] == pytest.approx(((1.0) + (-1 / 3)) / 2)
    cand = [
        recs(0, [-0.5, -0.5, -3.0, -3.0, -3.0, -3.0]),
        recs(1, [-2.0, -2.0]),
        recs(2, [-2.0] * 6),
    ]
    per = analyze.trace_deltas(infos, stock, cand, [STOP], 1.0)
    assert per["x/s1"]["at"]["1"]["delta_logp"] == pytest.approx(0.5)
    assert per["x/s1"]["at"]["5"]["delta_logp"] == pytest.approx(1 / 6)
    summary = analyze.delta_summary(per)
    assert summary["items"]["x"]["reward_margin"] == pytest.approx((0.5 + 1 / 6) / 2)


def test_changed_uses_both_kl_directions() -> None:
    per = {"x/s1": {"delta_logp": 0.0, "max_abs_token_delta_logp": 0.0}}

    def drift(kl: float, rkl: float) -> dict[str, Any]:
        return {
            "all": {
                "kl_stock_cand": {"mean": kl},
                "kl_cand_stock": {"mean": rkl},
                "greedy": {"exact_rate": 1.0},
            }
        }

    assert not changed(per, drift(-4e-8, 3e-6))["changed"]
    assert changed(per, drift(5e-6, 2e-5))["changed"]
    assert changed(per, drift(2e-5, 0.0))["changed"]
    moved = {"x/s1": {"delta_logp": 0.0, "max_abs_token_delta_logp": 1.0}}
    assert changed(moved, drift(0.0, 0.0))["changed"]


def test_ref_bytes_matches_the_tap_row_layout() -> None:
    spec = Tier0Spec()
    spec.add(TapSeq.span(range(10), 2, 5, ref=True))
    spec.add(TapSeq.span(range(10), 2, 9))
    assert ref_bytes(spec, 248320) == 3 * (248320 + 4) * 2
    assert ref_bytes(spec, 7) == 3 * (8 + 4) * 2


def test_manifest_pins_the_tap_sources() -> None:
    import hashlib

    import yaml

    repo = Path(__file__).resolve().parents[1]
    data = yaml.safe_load(
        (repo / "src/model_lab/weights_lab/manifest.yaml").read_text()
    )
    (tap,) = [h for h in data["harnesses"] if h["id"] == "llama-tap"]
    for f in tap["files"]:
        digest = hashlib.sha256((repo / f["path"]).read_bytes()).hexdigest()
        assert digest == f["sha256"], f["path"]


def test_tap_selftest_reverse_kl_with_promoted_tail_token() -> None:
    import os
    import subprocess

    from model_lab.weights_lab.tier0.runner import TapError, tap_binary

    try:
        binary = tap_binary()
    except TapError:
        pytest.skip("llama-tap is not built")
    out = subprocess.run(
        [str(binary), "selftest"],
        env=os.environ | {"CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0 and "SELFTEST_OK" in out.stdout, out.stdout


def test_matched_contrast_skips_pass_traces_that_stop_first() -> None:
    passes: list[dict[str, Any]] = [
        {"at": {"10": {"mean_logp": -1.0}}},
        {"at": {}},
    ]
    fails = [
        {"reasoning_tokens": 10, "mean_logp": -2.0},
        {"reasoning_tokens": 50, "mean_logp": -3.0},
    ]
    assert analyze._matched_contrast(passes, fails, "mean_logp") == pytest.approx(1.0)
    assert math.isnan(analyze._matched_contrast(passes[1:], fails, "mean_logp"))


def test_changed_trips_on_nonfinite_kl() -> None:
    per = {"x/s1": {"delta_logp": 0.0, "max_abs_token_delta_logp": 0.0}}
    drift = {
        "all": {
            "kl_stock_cand": {"mean": 0.0},
            "kl_cand_stock": {"mean": math.nan},
            "greedy": {"exact_rate": 1.0},
        }
    }
    assert changed(per, drift)["changed"]


def test_empty_items_override_is_rejected() -> None:
    with pytest.raises(ConfigError):
        load_config().with_items(())
    with pytest.raises(ConfigError):
        load_config().with_items(("3765", "3765"))


def test_stock_publish_swaps_generations(tmp_path: Path) -> None:
    from model_lab.weights_lab.tier0.screen import _publish, _remove_stale_generations

    first = tmp_path / "gen-1-a"
    first.mkdir()
    _publish(tmp_path, first)
    assert (tmp_path / "stock").resolve() == first.resolve()
    second = tmp_path / "gen-2-b"
    second.mkdir()
    _publish(tmp_path, second)
    assert (tmp_path / "stock").resolve() == second.resolve()
    assert not first.exists()
    orphan = tmp_path / "gen-999999999-c"
    orphan.mkdir()
    _remove_stale_generations(tmp_path)
    assert not orphan.exists() and second.exists()
    dead_link = tmp_path / "stock.link-999999999"
    dead_link.symlink_to(second.name)
    _remove_stale_generations(tmp_path)
    assert not dead_link.is_symlink()
    (tmp_path / "stock").unlink()
    (tmp_path / "stock").mkdir()
    with pytest.raises(ScreenError):
        _remove_stale_generations(tmp_path)
    third = tmp_path / "gen-3-c"
    third.mkdir()
    with pytest.raises(ScreenError):
        _publish(tmp_path, third)
    assert second.exists() and (tmp_path / "stock").is_dir()


def _gguf(path: Path, names: list[str]) -> Path:
    from gguf import GGUFWriter

    writer = GGUFWriter(path, "qwen4exp")
    for name in names:
        writer.add_tensor(name, np.zeros(4, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def test_loader_files_mirror_split_resolution(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    first = _gguf(a / "m-00001-of-00002.gguf", ["x"])
    ple = _gguf(b / "engram.gguf", ["per_layer_token_embd.weight"])
    other = _gguf(b / "extra.gguf", ["y"])
    assert loader_files([first, ple], 2) == [first, ple]
    with pytest.raises(ScreenError):
        loader_files([first, other], 2)
    second = _gguf(b / "m-00002-of-00002.gguf", ["z"])
    assert loader_files([first, other, second], 2) == [first, second, other]
    with pytest.raises(ScreenError):
        loader_files([first, second, second], 2)
    beside = _gguf(a / "m-00002-of-00002.gguf", ["z"])
    with pytest.raises(ScreenError):
        loader_files([first, ple], 2)
    assert loader_files([first, ple, beside], 2) == [first, beside, ple]
    odd = _gguf(a / "odd.gguf", ["x"])
    assert loader_files([odd, second], 2) == [odd, second]
    with pytest.raises(ScreenError):
        loader_files([odd], 2)
    assert loader_files([odd, ple], 1) == [odd, ple]


def test_tap_env_drops_score_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    from model_lab.weights_lab.tier0.runner import tap_env

    monkeypatch.setenv("LLAMA_ARG_CTX_SIZE", "8")
    monkeypatch.setenv("LLAMA_MOE_RANDOM_ROUTING", "1")
    monkeypatch.setenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE", "f16")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")
    monkeypatch.setenv("WL_KEEP", "1")
    env = tap_env()
    assert not any(k.startswith(("LLAMA_", "GGML_", "CUDA_", "NVIDIA_")) for k in env)
    assert env["WL_KEEP"] == "1"


def test_model_args_refuse_comma_and_quote() -> None:
    from model_lab.weights_lab.tier0.runner import TapError, model_args

    assert model_args([Path("a"), Path("b")]) == ["-m", "a", "--shard", "b"]
    for bad in ("x,y.gguf", 'x"y.gguf'):
        with pytest.raises(TapError):
            model_args([Path("a"), Path(bad)])


def test_extra_args_allowlist() -> None:
    import yaml

    from model_lab.weights_lab.tier0.config import DEFAULT_CONFIG

    raw = yaml.safe_load(DEFAULT_CONFIG.read_text())
    assert parse_config(raw).run.extra_args
    for bad in (["-m", "x.gguf"], ["--shard", "x.gguf"], ["-hf", "a/b"]):
        raw["run"]["extra_args"] = ["-ngl", "99", *bad]
        with pytest.raises(ConfigError):
            parse_config(raw)
    raw["run"]["extra_args"] = ["-t", "-1", "-ngl", "99"]
    parse_config(raw)


def test_screen_pin_outlives_publish(tmp_path: Path) -> None:
    from model_lab.weights_lab.tier0.screen import (
        _pin_stock,
        _publish,
        _remove_stale_generations,
        _stock_lock,
    )

    old = tmp_path / "gen-999999998-a"
    old.mkdir()
    _publish(tmp_path, old)
    new = tmp_path / "gen-999999997-b"
    new.mkdir()
    with _pin_stock(tmp_path) as pinned:
        assert pinned == old.resolve()
        with _stock_lock(tmp_path, exclusive=True):
            pass
        _publish(tmp_path, new)
        assert old.exists()
        with _stock_lock(tmp_path, exclusive=True):
            _remove_stale_generations(tmp_path)
        assert old.exists()
    with _stock_lock(tmp_path, exclusive=True):
        _remove_stale_generations(tmp_path)
    assert not old.exists() and new.exists()


def test_publish_failure_leaves_no_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from model_lab.weights_lab.tier0 import screen as screen_mod

    gen = tmp_path / "gen-1-a"
    gen.mkdir()

    def boom(a: object, b: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(KeyboardInterrupt):
        screen_mod._publish(tmp_path, gen)
    monkeypatch.undo()
    assert not list(tmp_path.glob("stock*link*"))
    assert not (tmp_path / "stock").exists()


def test_changed_trips_on_any_nonfinite_trace_delta() -> None:
    drift = {
        "all": {
            "kl_stock_cand": {"mean": 0.0},
            "kl_cand_stock": {"mean": 0.0},
            "greedy": {"exact_rate": 1.0},
        }
    }
    for order in ((0.0, math.nan), (math.nan, 0.0)):
        per = {
            f"x/s{i}": {"delta_logp": 0.0, "max_abs_token_delta_logp": v}
            for i, v in enumerate(order)
        }
        assert changed(per, drift)["changed"]


def test_delta_summary_pools_finite_items() -> None:
    def trace(item: str, passed: bool, d: float) -> dict[str, Any]:
        return {
            "item": item,
            "passed": passed,
            "role": "pass" if passed else "fail",
            "delta_logp": d,
            "decision_delta_margin": d,
            "top1_changed": 0.0,
        }

    per = {
        "x/p": trace("x", True, 0.3),
        "x/f": trace("x", False, 0.1),
        "y/p": trace("y", True, 0.5),
    }
    s = analyze.delta_summary(per)
    assert math.isnan(s["items"]["y"]["reward_margin"])
    assert s["reward_margin"]["mean"] == pytest.approx(0.2)
    assert s["reward_margin"]["n"] == 1


def test_dangling_stock_link(tmp_path: Path) -> None:
    from model_lab.weights_lab.tier0.screen import _pin_stock, _publish

    gone = tmp_path / "gen-999999996-a"
    gone.mkdir()
    _publish(tmp_path, gone)
    gone.rmdir()
    with pytest.raises(ScreenError), _pin_stock(tmp_path):
        pass
    new = tmp_path / "gen-999999995-b"
    new.mkdir()
    _publish(tmp_path, new)
    assert (tmp_path / "stock").resolve() == new.resolve()
    with _pin_stock(tmp_path) as pinned:
        assert pinned == new.resolve()
    assert not list(new.iterdir())


def test_stamps_catch_replacement(tmp_path: Path) -> None:
    import os

    from model_lab.weights_lab.tier0.screen import _stamps

    f = tmp_path / "c.gguf"
    f.write_bytes(b"a")
    before = _stamps([f])
    swap = tmp_path / "swap"
    swap.write_bytes(b"b")
    os.replace(swap, f)
    assert _stamps([f]) != before
    f.unlink()
    assert _stamps([f]) == [None]
