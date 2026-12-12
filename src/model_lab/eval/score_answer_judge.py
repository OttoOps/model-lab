"""Judge answers `answer_match` declines to score; validate the judge where both apply.

WHY. `score_gold_accuracy.answer_matches` is a salient-token heuristic: it only judges
an answer when the expected answer carries a discriminating token (a number, a code).
"Yes", "Survey", "Portal Enrollment" have none, so it returns None and reports them as
`answer_match_unscorable` rather than silently scoring False. Declining is right -
scoring them False would have penalised every arm - but it means our best-discriminating
metric runs on a BIASED SUBSAMPLE: the questions that happen to have numeric answers. On
v2 that is 217 of 261 covered asks (83%). Whether an arm is better at PROSE answers is
currently unmeasured, and prose is a real part of the workload.

WHAT THIS DOES. Judges the declined tail with the 26B (`judge_client`), and - this is
the part that makes it trustworthy - ALSO judges a sample the heuristic CAN score, and
reports agreement. A judge that disagrees with the heuristic where the heuristic is
reliable is a judge you cannot believe on the tail. Disagreements are printed, because
they are the interesting cases.

The judge (gemma-4-26b) is a DIFFERENT model from the system under test (qwen3.6-35b),
so this is not self-grading.

SERVING. The judge runs on llama-server, which wants :8080 - the port vLLM holds. Stop
vLLM first:

    systemctl --user stop localai-vllm.service
    # canonical log:
    /srv/src/inference-server/scripts/llama-launch.sh ... 2>&1 \\
        | tee -a /tmp/llama-server.log
    .venv/bin/python -m model_lab.eval.score_answer_judge --asks ASKS.json \
        --artifact runs/<arm>/eval.json
    systemctl --user start localai-vllm.service

Usage: score_answer_judge.py --asks ASKS --artifact ARTIFACT \\
    [--validate N] [--base-url URL]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from model_lab.eval.score_gold_accuracy import answer_matches
from model_lab.rlm.judge_client import make_judge_fn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asks", required=True)
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--base-url", default=None)
    ap.add_argument(
        "--validate",
        type=int,
        default=40,
        help="heuristic-scorable rows to ALSO judge, to check the judge itself",
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    asks = json.loads(Path(args.asks).read_text())
    artifact = json.loads(Path(args.artifact).read_text())
    rows = artifact["rows"]
    reps = len(rows) // len(asks)
    assert reps * len(asks) == len(rows), (
        f"{len(rows)} rows not divisible by {len(asks)} asks"
    )

    judge_fn = make_judge_fn(args.base_url) if args.base_url else make_judge_fn()

    tail: list[tuple[int, dict[str, Any], str, bool | None]]
    checkable: list[tuple[int, dict[str, Any], str, bool | None]]
    tail, checkable = [], []
    for i, row in enumerate(rows):
        ask = asks[i // reps] if reps else asks[i]
        if not ask.get("covered"):
            continue
        answer = (row.get("raw") or {}).get("answer") or ""
        h = answer_matches(answer, ask["expected_answer"])
        (tail if h is None else checkable).append((i, ask, answer, h))

    print(
        f"covered rows: {len(tail) + len(checkable)}  "
        f"heuristic-scorable: {len(checkable)}  declined: {len(tail)}",
        file=sys.stderr,
    )

    # 1) validate the judge where the heuristic is reliable
    sample = checkable[:: max(1, len(checkable) // max(args.validate, 1))][
        : args.validate
    ]
    agree = disagree = 0
    disagreements = []
    for _i, ask, answer, h in sample:
        v = judge_fn(ask["question"], ask["expected_answer"], answer)
        if v is None:
            continue
        if v == h:
            agree += 1
        else:
            disagree += 1
            disagreements.append(
                (ask["question"][:60], ask["expected_answer"][:30], answer[:60], h, v)
            )
    total = agree + disagree
    rate = 100.0 * agree / total if total else 0.0
    print(
        f"\nJUDGE VALIDATION on heuristic-scorable rows: {agree}/{total} agree "
        f"({rate:.1f}%)"
    )
    for q, exp, ans, h, v in disagreements[:8]:
        print(
            f"  DISAGREE heuristic={h} judge={v} | expected={exp!r} | got={ans!r} | {q}"
        )
    if total and rate < 85.0:
        print(
            "\nWARNING: judge agrees with the heuristic on <85% of rows where the "
            "heuristic is reliable. Do NOT trust its verdicts on the declined tail "
            "until this is understood.",
            file=sys.stderr,
        )

    # 2) judge the declined tail
    yes = no = undecided = 0
    for _i, ask, answer, _ in tail:
        v = judge_fn(ask["question"], ask["expected_answer"], answer)
        if v is True:
            yes += 1
        elif v is False:
            no += 1
        else:
            undecided += 1

    h_yes = sum(1 for _, _, _, h in checkable if h)
    combined_n = len(checkable) + yes + no
    combined = 100.0 * (h_yes + yes) / combined_n if combined_n else 0.0
    print(
        f"\nDECLINED TAIL judged: yes={yes} no={no} undecided={undecided} "
        f"(n={len(tail)})"
    )
    print(
        f"heuristic answer_match: {100.0 * h_yes / len(checkable):.1f}%  "
        f"(n={len(checkable)}, 83% of covered)"
    )
    print(
        f"COMBINED answer_match:  {combined:.1f}%  (n={combined_n}, "
        f"{100.0 * combined_n / (len(checkable) + len(tail)):.0f}% of covered)"
    )

    if args.out:
        Path(args.out).write_text(
            json.dumps(
                {
                    "judge_agreement_pct": rate,
                    "judge_agreement_n": total,
                    "tail_yes": yes,
                    "tail_no": no,
                    "tail_undecided": undecided,
                    "heuristic_answer_match_pct": 100.0 * h_yes / len(checkable)
                    if checkable
                    else 0.0,
                    "combined_answer_match_pct": combined,
                    "combined_n": combined_n,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
