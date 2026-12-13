import re

from model_lab.data.build_v13_sft_data import (
    apply_id_remap,
    build_dataset,
    build_id_remap,
    classify,
    shuffle_example,
)


def test_build_id_remap_collects_only_id_bearing_contexts() -> None:
    # bracket [094.3], quoted '007', Doc 108 are ids; bare "manifest 094" and "15"
    # are not
    text = "manifest 094, cite [094.3] and '007', see Doc 108, beyond 15 sessions"
    remap = build_id_remap(text, seed=1)
    assert set(remap.keys()) == {"094", "007", "108"}  # NOT 15, NOT bare 094
    assert len(set(remap.values())) == 3  # bijection, no collisions
    assert all(re.fullmatch(r"\d{3}", v) for v in remap.values())


def test_apply_id_remap_preserves_dotted_suffix() -> None:
    assert apply_id_remap("[094.7] [094.2]", {"094": "050"}) == "[050.7] [050.2]"


def test_apply_id_remap_consistent_across_forms() -> None:
    out = apply_id_remap(
        "[094.3] | [Doc 094] | '094' | [007]", {"094": "311", "007": "422"}
    )
    assert out == "[311.3] | [Doc 311] | '311' | [422]"


def test_apply_id_remap_does_not_corrupt_prose_quantities() -> None:
    # THE bug that output inspection caught: "15 sessions" must NOT become
    # "513 sessions".
    s = (
        "IOP beyond 15 sessions, refund in 60 days, 365-day filing, "
        "2 years licensure [094]"
    )
    out = apply_id_remap(
        s, {"094": "050", "15": "999", "60": "888", "365": "777", "2": "111"}
    )
    assert "beyond 15 sessions" in out
    assert "60 days" in out and "365-day" in out and "2 years" in out
    assert "[050]" in out  # the real id IS remapped


def test_apply_id_remap_does_not_touch_decimals_or_long_numbers() -> None:
    assert apply_id_remap("v=1234 pi=3.14", {"123": "999"}) == "v=1234 pi=3.14"


def test_shuffle_example_keeps_prompt_completion_ids_consistent() -> None:
    # ids appear quoted in the prompt manifest and bracketed in the completion citation
    ex = {
        "prompt": "manifest: '094' supervision; '007' denials",
        "completion": "answer cites [094.3] and [007]",
    }
    out = shuffle_example(ex, seed=5)
    pid = set(re.findall(r"'(\d{3})'", out["prompt"]))
    cid = set(re.findall(r"\[(\d{3})", out["completion"]))
    assert cid <= pid  # every cited id appears in the prompt context
    assert "094" not in out["completion"] and "007" not in out["completion"]


def test_classify_buckets() -> None:
    assert classify({"completion": "x = llm_query('read doc')"})["delegates"]
    assert classify({"completion": "answer [094]"})["cites"]
    assert classify({"completion": "for r in manifest: re.split(x)"})["raw_python"]
    assert classify(
        {"completion": "No information was found in the provided documents"}
    )["refusal"]


def test_build_dataset_shuffles_two_variants_no_leak() -> None:
    src = [
        {"prompt": "manifest 094 supervision", "completion": "answer [094]"},
        {"prompt": "manifest 007 denials", "completion": "for r in manifest: re.x"},
    ]
    out, audit = build_dataset(src, variants=2, seed=0)
    assert len(out) == 2 * len(src)
    assert audit["true_id_leak"] == 0
    assert audit["src_delegate_and_cite"] == 0  # documents the per-step artifact
    # the cited id in a shuffled variant is no longer the original
    cited = re.findall(r"\[(\d{3})\]", out[0]["completion"]) + re.findall(
        r"\[(\d{3})\]", out[1]["completion"]
    )
    assert "094" not in cited
