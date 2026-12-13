"""Analyze RLM decode trajectories for STRATEGY and CONTEXT-LOAD behavior (step 3.0).

For each traced trajectory jsonl (prehend RLMLogger output), extract per-iteration:
  - REPL code size (chars)              -> verbosity (v2 wrote 50-70k-char blocks)
  - llm_query / llm_query_batched calls -> DELEGATE signal
  - direct-context-processing ops       -> DIRECT-STRING signal (the healthy mix's
                                           other half)
  - context slice loads + their spans   -> context-load pressure (the overflow driver)

Outputs a compact per-file summary and a strategy ratio (delegate vs direct). This
is the NIAH-collapse early-warning instrument (per
project_12b-dpo-niah-regression): a model that swings to delegate-only or
direct-only has lost the healthy mix.

    python -m model_lab.experiments.analyze_decode_strategy \
        '/tmp/kb-ask-tests/traj/*.jsonl'
    # explicit files
    python -m model_lab.experiments.analyze_decode_strategy \
        q1_v5.jsonl q1_orpo.jsonl
"""

import glob
import json
import re
import sys
from typing import TypedDict

_REPL = re.compile(r"```repl\n(.*?)```", re.S)
_DELEGATE = re.compile(r"\b(?:llm_query_batched|llm_query|rlm_query)\s*\(")
# direct-string processing of the context/docs (the non-delegating half of the mix)
_DIRECT = re.compile(
    r"context\[|\.lower\(|\.upper\(|\.split\(|\.splitlines\(|\.find\(|\.index\("
    r"|\bre\.(?:search|findall|finditer|match|sub)\b|\.strip\(|\bin context\b"
)
_CTX_SLICE = re.compile(r"context\[\s*:?\s*(\d+)?\s*:?\s*(\d+)?\s*\]")


class _IterStats(TypedDict):
    code_chars: int
    delegate: int
    direct: int
    ctx_slices: list[tuple[str, str]]
    resp_chars: int


class FileSummary(TypedDict):
    model: str
    iters: int
    delegate_calls: int
    direct_ops: int
    delegate_frac: float | None
    max_code_block_chars: int
    total_code_chars: int
    max_ctx_slice: int


def repl_blocks(resp: str) -> list[str]:
    return _REPL.findall(resp or "")


def analyze_file(path: str) -> FileSummary:
    iters: list[_IterStats] = []
    root_model = "?"
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("type") == "metadata":
                root_model = r.get("root_model", "?")
                continue
            if r.get("type") != "iteration":
                continue
            resp = r.get("response") or ""
            code = "\n".join(repl_blocks(resp))
            iters.append(
                {
                    "code_chars": len(code),
                    "delegate": len(_DELEGATE.findall(code)),
                    "direct": len(_DIRECT.findall(code)),
                    "ctx_slices": _CTX_SLICE.findall(code),
                    "resp_chars": len(resp),
                }
            )
    n = len(iters)
    tot_delegate = sum(i["delegate"] for i in iters)
    tot_direct = sum(i["direct"] for i in iters)
    max_block = max((i["code_chars"] for i in iters), default=0)
    tot_code = sum(i["code_chars"] for i in iters)
    # largest single context slice span requested (proxy for context-load pressure)
    spans: list[int] = []
    for i in iters:
        for a, b in i["ctx_slices"]:
            for v in (a, b):
                if v:
                    spans.append(int(v))
    max_slice = max(spans, default=0)
    denom = tot_delegate + tot_direct
    return {
        "model": root_model,
        "iters": n,
        "delegate_calls": tot_delegate,
        "direct_ops": tot_direct,
        "delegate_frac": round(tot_delegate / denom, 2) if denom else None,
        "max_code_block_chars": max_block,
        "total_code_chars": tot_code,
        "max_ctx_slice": max_slice,
    }


def main() -> None:
    args = sys.argv[1:]
    files: list[str] = []
    for a in args:
        files.extend(sorted(glob.glob(a)) if any(c in a for c in "*?[") else [a])
    if not files:
        print("no files matched", file=sys.stderr)
        sys.exit(1)
    rows = []
    for f in files:
        try:
            rows.append((f, analyze_file(f)))
        except Exception as e:  # noqa: BLE001
            print(f"  [skip] {f}: {e!r}", file=sys.stderr)
    hdr = (
        f"{'model':42s} {'it':>3s} {'deleg':>6s} {'direct':>6s} {'del%':>5s} "
        f"{'maxblk':>7s} {'totcode':>8s} {'maxslice':>9s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for _f, m in rows:
        df = "-" if m["delegate_frac"] is None else f"{m['delegate_frac']:.2f}"
        print(
            f"{m['model'][:42]:42s} {m['iters']:>3d} {m['delegate_calls']:>6d} "
            f"{m['direct_ops']:>6d} {df:>5s} {m['max_code_block_chars']:>7d} "
            f"{m['total_code_chars']:>8d} {m['max_ctx_slice']:>9d}"
        )


if __name__ == "__main__":
    main()
