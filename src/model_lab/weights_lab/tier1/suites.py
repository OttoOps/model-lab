from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

Harness = Literal["evalscope", "lm-eval"]
Grader = Literal["evalscope", "ifbench", "lm-eval"]
Tier = Literal["smoke", "full"]

RULER_LENGTHS = (32_768, 131_072, 262_144)
MRCR_BINS = (
    (4_096, 8_192),
    (8_192, 16_384),
    (16_384, 32_768),
    (32_768, 65_536),
    (65_536, 131_072),
    (131_072, 262_144),
)
BFCL_AST = (
    "simple_python",
    "simple_java",
    "simple_javascript",
    "multiple",
    "parallel",
    "parallel_multiple",
    "irrelevance",
    "live_simple",
    "live_multiple",
    "live_parallel",
    "live_parallel_multiple",
    "live_irrelevance",
    "live_relevance",
)
MMLU_PRO_SUBJECTS = (
    "computer science",
    "math",
    "chemistry",
    "engineering",
    "law",
    "biology",
    "health",
    "physics",
    "business",
    "philosophy",
    "economics",
    "other",
    "psychology",
    "history",
)
BFCL_MULTI_TURN = (
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
)


@dataclass(frozen=True)
class Selection:
    name: str
    limit: int | None = None
    subsets: tuple[str, ...] | None = None
    ids: tuple[str, ...] | None = None
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Suite:
    id: str
    harness: Harness
    grader: Grader
    benchmark: str
    datasets: tuple[str, ...]
    effort: str
    answer_reserve: int
    grade_workers: int
    smoke: tuple[Selection, ...]
    full: tuple[Selection, ...]
    dataset_args: Mapping[str, Any] = field(default_factory=dict)
    main_metric: str | None = None
    note: str = ""

    def selections(self, tier: Tier) -> tuple[Selection, ...]:
        return self.smoke if tier == "smoke" else self.full


LCB = Suite(
    id="lcb",
    harness="evalscope",
    grader="evalscope",
    benchmark="live_code_bench",
    datasets=("lcb-code-generation-lite",),
    effort="xhigh",
    answer_reserve=16_384,
    grade_workers=2,
    smoke=(Selection("smoke", ids=("3744", "arc195_b", "abc400_e")),),
    full=(Selection("v6-2024-08", params={"start_date": "2024-08-01"}),),
    note=(
        "LiveCodeBench release_v6 items from the official jsonl files, graded by "
        "execution "
        "(EvalScope's port of lcb_runner, 6 s per test). Tier 1 takes every item dated "
        "2024-08-01 or later (test5 and test6)."
    ),
)

GPQA = Suite(
    id="gpqa",
    harness="evalscope",
    grader="evalscope",
    benchmark="gpqa_diamond",
    datasets=("gpqa-diamond",),
    effort="high",
    answer_reserve=16_384,
    grade_workers=8,
    smoke=(Selection("smoke", limit=3),),
    full=(Selection("diamond"),),
    note=(
        "198 items, generative, exact letter from the last `ANSWER:` line; options "
        "shuffled per question by a hash of the question, so the key is stable."
    ),
)

MMLU_PRO = Suite(
    id="mmlu-pro",
    harness="evalscope",
    grader="evalscope",
    benchmark="mmlu_pro",
    datasets=("mmlu-pro",),
    effort="high",
    answer_reserve=16_384,
    grade_workers=8,
    dataset_args={"few_shot_num": 0, "subset_list": list(MMLU_PRO_SUBJECTS)},
    smoke=(Selection("smoke", limit=1, subsets=("math", "law", "history")),),
    full=(Selection("stratified", limit=25),),
    note=(
        "Zero-shot, generative, exact letter A-J. Tier 1 takes the first 25 items of "
        "each of the 14 subjects (350)."
    ),
)

IFBENCH = Suite(
    id="ifbench",
    harness="evalscope",
    grader="ifbench",
    benchmark="ifbench",
    datasets=("ifbench-test",),
    effort="high",
    answer_reserve=16_384,
    grade_workers=8,
    main_metric="prompt_level_loose",
    smoke=(Selection("smoke", ids=("1", "14", "17")),),
    full=(Selection("test"),),
    note=(
        "EvalScope generates; upstream IFBench verifiers at the pinned commit grade "
        "(EvalScope's vendored copy predates the 2026 verifier fixes). Prompt-level "
        "loose "
        "is the headline, strict is recorded."
    ),
)

BFCL = Suite(
    id="bfcl",
    harness="evalscope",
    grader="evalscope",
    benchmark="bfcl_v4",
    datasets=(),
    effort="high",
    answer_reserve=16_384,
    grade_workers=4,
    main_metric="acc",
    dataset_args={"extra_params": {"is_fc_model": True, "underscore_to_dot": True}},
    smoke=(
        Selection(
            "smoke",
            limit=1,
            subsets=(
                "simple_python",
                "multiple",
                "live_simple",
                "irrelevance",
                "multi_turn_base",
            ),
        ),
    ),
    full=(Selection("ast-multi-turn", subsets=BFCL_AST + BFCL_MULTI_TURN),),
    note=(
        "Native tool calls through llama-server's chat template (is_fc_model). AST and "
        "multi-turn categories only: web search and memory are left out."
    ),
)

MRCR = Suite(
    id="mrcr",
    harness="evalscope",
    grader="evalscope",
    benchmark="openai_mrcr",
    datasets=("openai-mrcr", "qwen4-tokenizer"),
    effort="high",
    answer_reserve=8_192,
    grade_workers=8,
    main_metric="mrcr_score",
    smoke=(
        Selection(
            "smoke",
            params={
                "bins": [[4_096, 8_192], [65_536, 131_072], [131_072, 262_144]],
                "per_bin": 1,
                "needles": [2],
            },
        ),
    ),
    full=(
        Selection(
            "bins-256k",
            params={
                "bins": [list(b) for b in MRCR_BINS],
                "per_bin": 25,
                "needles": [2, 4, 8],
            },
        ),
    ),
    note=(
        "2-, 4- and 8-needle rows binned by o200k tokens up to 256k, keeping rows "
        "whose "
        "Qwen4-tokenized prompt fits the 262,144-token window. SequenceMatcher ratio, "
        "zero "
        "without the hash prefix."
    ),
)

RULER = Suite(
    id="ruler",
    harness="lm-eval",
    grader="lm-eval",
    benchmark="ruler",
    datasets=("ruler-sources", "qwen4-tokenizer"),
    effort="high",
    answer_reserve=1_024,
    grade_workers=1,
    smoke=tuple(
        Selection(
            f"smoke-{n // 1024}k",
            limit=1,
            subsets=("niah_single_1", "niah_single_2", "ruler_vt"),
            params={"length": n},
        )
        for n in RULER_LENGTHS
    ),
    full=tuple(
        Selection(
            f"{n // 1024}k",
            limit=25,
            subsets=(
                "niah_single_1",
                "niah_single_2",
                "niah_single_3",
                "niah_multikey_1",
                "niah_multikey_2",
                "niah_multikey_3",
                "niah_multiquery",
                "niah_multivalue",
                "ruler_vt",
                "ruler_cwe",
                "ruler_fwe",
                "ruler_qa_squad",
                "ruler_qa_hotpot",
            ),
            params={"length": n},
        )
        for n in RULER_LENGTHS
    ),
    note=(
        "lm-eval's RULER tasks over chat completions, sized with the Qwen4 tokenizer. "
        "Each "
        "run draws a fresh seed for the synthetic generators. gen_prefix is dropped, "
        "because "
        "an assistant prefill would skip thinking; scoring is RULER's substring recall."
    ),
)

SUITES: dict[str, Suite] = {
    s.id: s for s in (LCB, GPQA, MMLU_PRO, IFBENCH, BFCL, MRCR, RULER)
}
