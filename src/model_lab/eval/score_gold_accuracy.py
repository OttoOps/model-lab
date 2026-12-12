"""Post-hoc strict scoring for kb_ask_eval artifacts.

`kb_ask_eval.score_result` never reads `gold_ids`: its `ground_cite` means "completed,
cited at least one doc, and cited nothing from training". It does NOT check the cited
doc is the right one, nor that the answer is correct. Two arms can tie on ground_cite
while one cites the correct document and the other cites whatever it happened to read.

This rescorer runs offline over stored rows (every row keeps raw.answer +
raw.citations), so it costs no GPU and applies identically to any past artifact.

Citations carry a chunk-part suffix ("002.1" is part 1 of doc 002) because CorpusStore
splits oversized docs in memory; the suffix is stripped before comparison or every
chunked citation would score as wrong.

  gold_recall   - covered asks: every gold doc was cited (extra citations allowed). This
                  is "did it find the right document", the question ground_cite pretends
                  to ask.
  gold_exact    - covered asks: cited set == gold set. Recall AND no padding.
  citation_prec - mean |cited & gold| / |cited| over rows that cited anything. Recall
                  and precision are reported apart because they fail apart: a run that
                  cites six docs when one is gold has perfect recall and 0.17 precision,
                  and calling that a single number hides which behavior changed.
  no_citation   - covered asks answered with zero citations (refusal or degeneration on
                  an ask the corpus does cover) - the cost side of refusal tuning.
  answer_match  - covered asks: heuristic. Every salient token of expected_answer
                  (numbers, number-words mapped to digits, alphanumeric codes) appears
                  in the answer. Reported with `answer_match_unscorable` so a caller can
                  see how much of the set the heuristic declined to judge rather than
                  silently scoring it False.

Rows are emitted by run_eval in (ask, rep) order, so ask index = row_index // reps. That
is asserted against the stored 60-char question prefix rather than trusted.
"""

import argparse
import json
import re
from typing import Any

_NUMWORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirty": "30",
    "sixty": "60",
    "ninety": "90",
}
# A salient token is a number (12, 16.41, 0450), or a code with a digit
# (1-800-555-0100, G0137). Bare words are not salient: "services"/"days" carry no
# discriminating information.
_TOKEN = re.compile(r"[A-Za-z]*\d[\w.\-]*")
# Inline citations are metadata, not answer content. "[002.1]" tokenizes to "0021"
# and can only ever *add* to the answer's token set, so leaving it in silently
# satisfies a gold token whenever a doc id happens to contain its digits.
_CITE = re.compile(r"\[[^\]]*\]")


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def _numwords_to_digits(text: str) -> str:
    for word, digit in _NUMWORDS.items():
        text = re.sub(rf"\b{word}\b", digit, text)
    return text


def _tokens(text: str) -> set[str]:
    return {d for d in (_digits(t) for t in _TOKEN.findall(text)) if d}


def salient_tokens(expected: str) -> set[str]:
    """Discriminating tokens of a gold answer, normalized to digit strings.

    Digit literals win over number-words. "A one-week (rolling 7-day) window" states one
    quantity twice; spelling out both would demand the answer repeat the gloss, so a
    correct "rolling 7-day window" would score False. Number-words are only consulted
    when the expected answer has no digit literal at all ("Nine visits").
    """
    text = expected.lower()
    literal = _tokens(text)
    if literal:
        return literal
    return _tokens(_numwords_to_digits(text))


def answer_matches(answer: str, expected: str) -> bool | None:
    """True/False, or None when the heuristic has no salient token to judge on.

    The answer is normalized exactly as `salient_tokens` normalizes the expected answer.
    Skipping that made the comparison asymmetric: gold "Nine visits" reduced to {"9"},
    but the model's literally-correct "Nine visits [002.1]" reduced to {"0021"} - a
    correct answer scored as a miss, on every arm, silently.
    """
    want = salient_tokens(expected)
    if not want:
        return None
    got = _tokens(_numwords_to_digits(_CITE.sub(" ", answer.lower())))
    return want <= got


def base_doc(citation: str) -> str:
    """'002.1' (chunk part) -> '002'. Leaves unsuffixed ids alone."""
    return citation.split(".")[0].strip()


def rescore(artifact: dict[str, Any], asks: list[dict[str, Any]]) -> dict[str, Any]:
    rows = artifact["rows"]
    reps = len(rows) // len(asks)
    assert reps * len(asks) == len(rows), (
        f"{len(rows)} rows not divisible by {len(asks)} asks"
    )

    recall = exact = no_cite = cov = 0
    precisions = []
    match_yes = match_no = match_unscorable = 0
    elapsed = []
    misses = []

    for i, row in enumerate(rows):
        ask = asks[i // reps]
        # trust nothing: run_eval stores question[:60]
        assert ask["question"].startswith(row["question"][:40]), (
            f"row {i} question mismatch: {row['question']!r} "
            f"vs {ask['question'][:60]!r}"
        )
        raw = row.get("raw") or {}
        if raw.get("elapsed_s"):
            elapsed.append(raw["elapsed_s"])
        if not ask["covered"]:
            continue
        cov += 1
        cited = {base_doc(c) for c in (raw.get("citations") or [])}
        gold = set(ask["gold_ids"])
        if not cited:
            no_cite += 1
        else:
            precisions.append(len(cited & gold) / len(cited))
        hit = bool(cited) and gold <= cited
        recall += hit
        exact += bool(cited) and cited == gold

        m = answer_matches(raw.get("answer") or "", ask["expected_answer"])
        if m is None:
            match_unscorable += 1
        elif m:
            match_yes += 1
        else:
            match_no += 1
        if not hit or m is False:
            misses.append(
                {
                    "ask": i // reps,
                    "rep": i % reps,
                    "gold": sorted(gold),
                    "cited": sorted(cited),
                    "expected": ask["expected_answer"],
                    "answer": (raw.get("answer") or "")[:160],
                    "gold_recall": hit,
                    "answer_match": m,
                }
            )

    import statistics as st

    lat = {}
    if elapsed:
        e = sorted(elapsed)
        lat = {
            "median_s": round(st.median(e), 1),
            "mean_s": round(st.mean(e), 1),
            "p90_s": round(e[int(0.9 * len(e))], 1),
            "max_s": round(max(e), 1),
            "n_timed": len(e),
        }

    scorable = match_yes + match_no

    def pct(k: int, d: int) -> float | None:
        return round(100 * k / d, 1) if d else None

    return {
        "n_rows": len(rows),
        "reps": reps,
        "covered_rows": cov,
        "gold_recall_pct": pct(recall, cov),
        "gold_exact_pct": pct(exact, cov),
        "citation_precision": round(st.mean(precisions), 3) if precisions else None,
        "no_citation_pct": pct(no_cite, cov),
        "answer_match_pct": pct(match_yes, scorable),
        "answer_match_scorable": scorable,
        "answer_match_unscorable": match_unscorable,
        "latency": lat,
        "legacy_ground_cite_pct": artifact.get("ground_cite_pct"),
        "legacy_refusal_correct_pct": artifact.get("refusal_correct_pct"),
        "misses": misses,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asks", required=True)
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--show-misses", type=int, default=0)
    args = ap.parse_args()
    asks = json.loads(open(args.asks).read())  # noqa: SIM115  # close errors stay non-fatal until #10
    out = rescore(json.loads(open(args.artifact).read()), asks)  # noqa: SIM115  # close errors stay non-fatal until #10
    misses = out.pop("misses")
    print(json.dumps(out, indent=2))
    for m in misses[: args.show_misses]:
        print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
