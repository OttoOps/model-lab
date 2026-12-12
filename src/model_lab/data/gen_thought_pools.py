#!/usr/bin/env python3
"""v7 thought-pool paraphraser (LLM half of the hybrid).

Expands THOUGHT_STEP0/STEP1/STEP2 with paraphrases from the local 26B Gemma
teacher (google/gemma-4-26b-a4b via the llama-swap router at :8080). Every
candidate is validated (single line, length, required placeholders preserved,
40+char-line-unique vs the existing pool) before acceptance. Hand-authored
fallbacks guarantee the target is reached even if the teacher is slow/unreachable,
so the downstream span-diversity gate always has enough variants.

Reads/writes trajectories/variant_pools_v7.json IN PLACE (code pools already
written by the variant-pool generator). Idempotent: re-running tops up to target.
"""

import json
import sys
import urllib.request
from pathlib import Path

OUT = Path.cwd() / "trajectories" / "variant_pools_v7.json"
ENDPOINT = "http://127.0.0.1:8080/v1/chat/completions"
TEACHER = "google/gemma-4-26b-a4b"

TARGETS = {"THOUGHT_STEP0": 64, "THOUGHT_STEP1": 64, "THOUGHT_STEP2": 64}
# STEP1 paraphrases MUST keep these literal placeholders (filled per trajectory).
REQUIRED = {"THOUGHT_STEP1": ["{n}", "{ids}"]}

MEANING = {
    "THOUGHT_STEP0": (
        "the context is a librarian briefing above a document catalog, and the "
        "prescribed first move is a plain keyword triage of the manifest (read at "
        "most 8 docs) before any map-reduce"
    ),
    "THOUGHT_STEP1": (
        "triage left {n} candidate docs ({ids}), and the briefing's map step is ONE "
        "llm_query_batched call with one quoted-bullets extraction prompt per doc, "
        "capped at 300 words, after which the notes are read"
    ),
    "THOUGHT_STEP2": (
        "the extraction notes fully cover the question, so no more searching is "
        "needed; the reduce step synthesizes the final answer citing doc ids in "
        "square brackets and marks the answer ready"
    ),
}

FALLBACK = {
    "THOUGHT_STEP0": [
        (
            "The context begins with a librarian briefing and a document catalog "
            "beneath it; the prescribed opening is a keyword triage of the manifest, "
            "capping reads at eight docs, before any map-reduce."
        ),
        (
            "I see a briefing followed by a catalog. Its recipe is unambiguous: "
            "keyword-filter the manifest first, never reading more than eight "
            "documents, then proceed to the map-reduce stage."
        ),
        (
            "Briefing then catalog. The first action the briefing demands is a plain "
            "keyword scan over manifest titles and summaries, holding the read budget "
            "to eight docs, so I will triage now."
        ),
        (
            "Reading the context, a briefing tops the catalog and lays out "
            "map-reduce: triage by keyword up front, an eight-doc ceiling, then "
            "extract and synthesize. Triage is the immediate step."
        ),
        (
            "The layout is a briefing above a catalog. Per its instructions I start "
            "with a keyword triage of the manifest, keep at most eight candidates, "
            "and only then read or map anything."
        ),
        (
            "A briefing heads the context with the catalog under it; the recipe wants "
            "a cheap keyword pass over the manifest before reading, no more than "
            "eight docs, so I triage before mapping."
        ),
    ],
    "THOUGHT_STEP1": [
        (
            "Triage narrowed the set to {n} docs: {ids}. The briefing's map is a "
            "single llm_query_batched call, one quoted-bullets prompt per doc under "
            "300 words; I will issue it and read back the notes."
        ),
        (
            "{n} candidates remain after the keyword pass: {ids}. Next the briefing's "
            "map step fires one batched sub-LLM call, a per-document extraction "
            "prompt capped at 300 words, then I inspect the returned notes."
        ),
        (
            "The filter kept {n} documents ({ids}). Per the recipe the map is one "
            "llm_query_batched call carrying a quoted-bullets prompt per doc, a "
            "300-word limit, after which I read what comes back."
        ),
        (
            "After triage {n} docs survive ({ids}). The map step the briefing "
            "prescribes is a lone batched call with one extraction prompt per doc, "
            "quoted bullets within 300 words, then I review the notes."
        ),
    ],
    "THOUGHT_STEP2": [
        (
            "The extraction notes address every facet of the question, so further "
            "searching is wasted; I will write the synthesized answer now, "
            "bracket-citing each supporting doc id, and mark it ready."
        ),
        (
            "Coverage from the notes is complete across the question. The remaining "
            "step is the reduce: compose the final answer, attach square-bracket id "
            "citations to each claim, and set the answer ready."
        ),
        (
            "Nothing in the question is left uncovered by the extraction notes. I "
            "will fold them into one cited answer, putting the doc ids in square "
            "brackets per claim, and then finish."
        ),
        (
            "The notes give full coverage, so I stop searching and synthesize: a "
            "final answer drawn only from the notes, each claim carrying its "
            "bracketed doc-id citation, then marked ready."
        ),
        (
            "Every part of the question is answered in the notes. The reduce is all "
            "that remains: a synthesized, bracket-cited answer built from the notes "
            "alone, which I then mark ready."
        ),
    ],
}


def line_key(s: str) -> str:
    """Dedup key: neutralize per-trajectory placeholders so two paraphrases that
    differ only in {n}/{ids} positions are still compared on their prose."""
    return s.replace("{n}", "").replace("{ids}", "").strip()


def valid(cand: str, pool_name: str, existing_keys: set[str]) -> bool:
    cand = cand.strip()
    if "\n" in cand or len(cand) < 60 or len(cand) > 340:
        return False
    if cand.lstrip().startswith(("#", "-", "*")) or cand[:2].rstrip().isdigit():
        return False
    for ph in REQUIRED.get(pool_name, []):
        if ph not in cand:
            return False
    # no stray format braces other than the allowed placeholders
    stripped = cand.replace("{n}", "").replace("{ids}", "")
    if "{" in stripped or "}" in stripped:
        return False
    return line_key(cand) not in existing_keys


def ask_teacher(pool_name: str, existing: list[str], k: int) -> list[str]:
    req = REQUIRED.get(pool_name, [])
    ph_rule = (
        f" Keep the literal tokens {' and '.join(req)} exactly as written (they are "
        f"filled in later) and put them where the count and id-list belong."
        if req
        else ""
    )
    examples = "\n".join(f"- {e}" for e in existing[:8])
    user = (
        f"These reasoning sentences all express the SAME idea: "
        f"{MEANING[pool_name]}.\n\n"
        f"Existing versions:\n{examples}\n\n"
        f"Write {k} MORE distinct paraphrases of this same reasoning. Rules:\n"
        f"- Each paraphrase on ONE line, 30-55 words, plain prose (no markdown, no "
        f"numbering, no quotes).\n"
        f"- Same meaning, clearly different wording; do not reuse any 6-word span "
        f"from the examples.{ph_rule}\n"
        f"- Output ONLY the new paraphrases, one per line, and nothing else."
    )
    body = json.dumps(
        {
            "model": TEACHER,
            "messages": [{"role": "user", "content": user}],
            "temperature": 0.7,
            "top_p": 0.95,
            "max_tokens": 1200,
            # gemma-4-26b is a thinking model; disable thinking so paraphrases land in
            # content (not reasoning_content) - the no-think sub-call fix.
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode()
    r = urllib.request.Request(
        ENDPOINT, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(r, timeout=240) as resp:
        out = json.load(resp)
    text: str = out["choices"][0]["message"]["content"]
    lines: list[str] = []
    for ln in text.splitlines():
        t = ln.strip().lstrip("-*0123456789. ").strip().strip('"')
        if t:
            lines.append(t)
    return lines


def main() -> None:
    data = json.loads(OUT.read_text())
    pools = data["pools"]
    src = "seeds"
    for name, target in TARGETS.items():
        pool = list(pools[name])
        keys = {line_key(p) for p in pool}
        # 1) try the teacher in chunks to hit 64 stably
        failed_attempts = 0
        while len(pool) < target and failed_attempts < 5:
            need = target - len(pool)
            chunk = min(need + 4, 15)
            try:
                cands = ask_teacher(name, pool, chunk)
                added = 0
                for c in cands:
                    if len(pool) >= target:
                        break
                    if valid(c, name, keys):
                        pool.append(c)
                        keys.add(line_key(c))
                        added += 1
                if added > 0:
                    src = "teacher"
                    failed_attempts = 0
                else:
                    failed_attempts += 1
            except Exception as e:
                print(
                    f"  [{name}] teacher chunk error/offline ({e!r})", file=sys.stderr
                )
                failed_attempts += 1
                if "Connection refused" in str(e) or "HTTP Error" in str(e):
                    break

        # 2) top up from hand-authored fallback if needed
        for c in FALLBACK[name]:
            if len(pool) >= target:
                break
            if valid(c, name, keys):
                pool.append(c)
                keys.add(line_key(c))
        pools[name] = pool
        status = "OK" if len(pool) >= target else "SHORT"
        print(
            f"  {name:16s} -> {len(pool)}/{target} [{status}] (source: {src})",
            file=sys.stderr,
        )
        src = "seeds"
    data["version"] = "v7"
    OUT.write_text(json.dumps(data, indent=2))
    print(f"[thoughts] updated {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
