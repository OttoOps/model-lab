"""Teacher-forcing log-prob probe: does the Gnosis model CONDITION on REPL outputs?

================================================================================
PURPOSE (the B1 gate)
================================================================================
RC1 (accepted primary root cause): the KTO/DPO trajectory builders strip every
REPL-output turn from the completion (build_kto_data.py:51,
build_corpus_dpo_pairs.py:98-99), so the Gnosis model is trained to emit a multi-turn
assistant chain conditioned only on [system, first-user], never on actual tool
results. The hypothesised consequence is that the model learned NOT to depend on
tool output and confabulates (hallucinated doc ids -> KeyError, asserted find()
results it never read).

The expensive fix (B1) is to interleave REPL outputs into the completion, MASKED
from loss, and retrain. Before building that masking machinery we DE-RISK with a
pure forward-pass probe: on HELD-OUT grounded_correct trajectories, measure
whether the per-token NLL of the tokens the model COPIED FROM a tool output drops
when that output is actually present in context.

This is a read/measure-only diagnostic. It loads the model and runs forward
passes (no training, no server, no weight writes).

================================================================================
DESIGN
================================================================================
For each held-out grounded_correct corpus trajectory we replay each model turn
under two contexts that differ in EXACTLY ONE variable (clean ablation):

  (b) INFERENCE format  : the turn's recorded prompt verbatim -- includes the
                          prior "Code executed:" REPL-output user messages.
  (a) TRAINING format   : the same message list with every "Code executed:"
                          REPL-output message REMOVED (the build_kto_data world).

The only difference between (a) and (b) is the presence of the tool outputs, so
any NLL change on a span is attributable to the model using those outputs.

Three span types are scored inside each TARGET assistant turn:
  COPIED  : the needle part-id literal (e.g. 300.5) and/or the expected_answer
            string, GATED on actually appearing in the immediately-preceding REPL
            output. These are genuine grounding copies -- the locus of interest.
  CONTROL : the model's own planning prose that does NOT appear in any prior
            output. Should be ~insensitive to output presence either way; used to
            difference out any generic effect of a longer/shorter context.
  CONFAB  : (bonus, diagnostic) id-like tokens the model asserts that do NOT
            appear in any prior output (e.g. 002, 015). Expected to be
            output-insensitive (parametric). Not part of the decision rule.

METRIC (per-token mean NLL, nats):
  d_copied  = NLL_a(COPIED)  - NLL_b(COPIED)      # drop when output present
  d_control = NLL_a(CONTROL) - NLL_b(CONTROL)
  DiD       = d_copied - d_control                # difference-in-differences

NLL is computed with the SAME softcapped path training uses (decoder hidden ->
lm_head -> SOFTCAP*tanh -> log_softmax -> gather), SOFTCAP=30.0, so the numbers
are faithful to the trained objective. We subset to the target token positions
(spans are short) to avoid materialising full-vocab logits over the sequence.

================================================================================
PRE-REGISTERED DECISION (state BEFORE running; do not move the goalposts)
================================================================================
Primary statistic: token-weighted DiD aggregated over all COPIED spans, with a
trajectory-level bootstrap 95% CI.

  * DiD <= 0.10 nat/tok  (and the CI upper bound < 0.50):
        The model barely uses the output for the tokens it nominally copies.
        => RC1 CONFIRMED at the representation level. B1 (interleave + loss-mask
           retrain) is JUSTIFIED -- build it.

  * DiD >= 0.50 nat/tok  (and d_copied itself >= 0.50, CI lower bound > 0.10):
        The model already conditions strongly on outputs; confabulation is then
        NOT format-induced but parametric/decoding.
        => REDIRECT to B2 (mine confab negatives) + A1 (anti-confab eval prompt);
           SHELVE B1 -- the masking machinery would not move grounded_correct.

  * 0.10 < DiD < 0.50  (or the CI straddles a threshold):
        INCONCLUSIVE. Do NOT greenlight B1's full build. Expand n (generate more
        held-out grounded_correct trajectories -- needs a GPU eval pass) and/or
        inspect per-span; re-run.

Sanity gates (report; if violated, treat the run as suspect):
  - CONFAB DiD should be ~0 (parametric assertions, output-insensitive).
  - CONTROL d_control should be small in magnitude (|d_control| < ~0.15);
    a large control shift means the context-length change itself is confounding.

================================================================================
HELD-OUT GUARANTEE
================================================================================
Training codes (from trajectories/sft/kto_data_corpus.jsonl prompts) and eval
codes (eval_tasks/corpus_niah.json needles) are DISJOINT (verified: 119 train vs
60 eval, intersection = 0). The grounded_correct eval transcripts therefore test
the model on (code -> classification, part-id) mappings it never trained on. The
script re-asserts this disjointness at startup and refuses to run if it fails.

================================================================================
MODEL / LOADER
================================================================================
Loaded EXACTLY as training/eval-prep loads it (dense gemma4_unified stack:
transformers 5.12.1, base = gemma-4-12B-it-sft-kb-v13-merged, 4-bit nf4 +
trained LoRA adapter), via model_lab.gemma4_unified.train_dpo.build_model +
_load_adapter_into. vLLM is NOT used: it serves for generation and does not
expose faithful per-token teacher-forced NLL with the training softcap; an HF
forward pass does. The 4-bit/served-bf16 quant difference largely cancels in the
DiD (same model, same span, two contexts).

  PRIMARY   : adapter = checkpoint-27 (the s27 candidate), transcripts = the s27
              grounded_correct corpus transcripts that this very checkpoint
              produced. Probe the model on its OWN held-out successes.
  SECONDARY : --adapter none  -> probe the v13-merged BASE (no adapter). Localises
              whether output-blindness is KTO-introduced or inherited from the
              v13 SFT (an open read-only gap from round 1). Run after the primary.

================================================================================
RESOURCES
================================================================================
4-bit 12B weights ~7.5 GB + LoRA + short-sequence activations (transcripts are
small: context ~4.9 KB, full replay < ~12k tokens). Peak well under the 32 GB
5090. Runtime: model load ~1-2 min, ~2-4 s per trajectory x ~6-16 trajectories
x 2 conditions => a few minutes total. Forward-only, torch.no_grad, one
trajectory at a time.

This script does NOT start an inference server, so the promtail/canonical-log
mandate (SGLang/llama.cpp) does not apply; it appends its own progress to --log.
At runtime it needs LD_LIBRARY_PATH=/usr/local/cuda-13/lib64 (cuda-13 trio).

================================================================================
USAGE (DO NOT RUN until the protocol is reviewed and the GPU is cleared)
================================================================================
  # PRIMARY (s27 candidate on its own held-out GC successes)
  LD_LIBRARY_PATH=/usr/local/cuda-13/lib64 ~/.local/bin/uv run python \
    src/model_lab/experiments/probe_output_conditioning.py \
    --adapter .models/gnosis-medpolicy-0.2-kto/checkpoint-27 \
    --transcripts 'benchmarks/kto-s27__corpus_niah__baseline/raw/*.jsonl' \
    --summary benchmarks/kto-s27__corpus_niah__baseline.json \
    --out /tmp/probe_s27.json

  # SECONDARY (v13-merged base; defect localisation)
  ... --adapter none --out /tmp/probe_base.json
"""

import argparse
import glob
import json
import re
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, TypedDict, cast

if TYPE_CHECKING:
    import torch
    from peft import PeftModel
    from transformers import PreTrainedTokenizerBase

ROOT = Path.cwd()
EVAL_TASKS = ROOT / "eval_tasks" / "corpus_niah.json"
KTO_DATA = ROOT / "trajectories" / "sft" / "kto_data_corpus.jsonl"
DEFAULT_BASE = ".models/gemma-4-12B-it-sft-kb-v13-merged"
DEFAULT_ADAPTER = ".models/gnosis-medpolicy-0.2-kto/checkpoint-27"

CODE_RE = re.compile(r"\b[0-9][0-9A-Z]{8}\b")  # NUCC code, e.g. 394P2293T
DOCID_RE = re.compile(r"\b\d{2,3}(?:\.\d{1,2})?\b")  # 300.5 / 104 / 002
REPL_PREFIX = "Code executed:"  # marks a REPL-output user msg

Span = tuple[int, int]
Message = dict[str, Any]
ScoreFn = Callable[[list[Message], str, list[Span]], tuple[float, int]]


class TurnSpans(TypedDict):
    part_id: str | None
    expected: str | None
    target: str
    ctx_a: list[Message]
    ctx_b: list[Message]
    copied: list[Span]
    control: list[Span]
    confab: list[Span]


class TrajRecord(TypedDict):
    task_id: str | None
    code: str | None
    acc: dict[str, dict[str, list[float]]]


# ----------------------------------------------------------------------------- data
def assert_heldout() -> dict[str, tuple[str, str]]:
    """Re-verify train/eval code disjointness; refuse to run if violated."""
    train: set[str] = set()
    with open(KTO_DATA) as f:
        for line in f:
            d = json.loads(line)
            train |= set(CODE_RE.findall(" ".join(m["content"] for m in d["prompt"])))
    with open(EVAL_TASKS) as f:
        ev = json.load(f)
    eval_codes = {t["needle"]["code"] for t in ev}
    overlap = train & eval_codes
    if overlap:
        raise SystemExit(
            f"HELD-OUT VIOLATION: {len(overlap)} eval codes are in training "
            f"data {sorted(overlap)[:5]}... ABORT."
        )
    by_code = {
        t["needle"]["code"]: (t["needle"]["part_id"], t["expected_answer"]) for t in ev
    }
    print(
        f"[heldout] OK: {len(train)} train codes, "
        f"{len(eval_codes)} eval codes, 0 overlap"
    )
    return by_code


def gc_task_ids(summary_path: str) -> set[str]:
    with open(summary_path) as f:
        rows = json.load(f)
    return {r["task_id"] for r in rows if r.get("outcome") == "grounded_correct"}


def load_iterations(jsonl_path: str) -> list[dict[str, Any]]:
    its = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("type") == "iteration" and isinstance(d.get("prompt"), list):
                its.append(d)
    return its


def is_repl_output(msg: Message) -> bool:
    return msg.get("role") == "user" and msg.get("content", "").lstrip().startswith(
        REPL_PREFIX
    )


# ------------------------------------------------------------------------ span logic
def find_char_spans(haystack: str, needle: str | None) -> list[Span]:
    """All [start,end) char spans of `needle` in `haystack` (non-overlapping)."""
    spans: list[Span] = []
    i = 0
    if not needle:
        return spans
    while True:
        j = haystack.find(needle, i)
        if j < 0:
            break
        spans.append((j, j + len(needle)))
        i = j + len(needle)
    return spans


def prior_output_text(context_msgs: list[Message]) -> str:
    return "\n".join(m["content"] for m in context_msgs if is_repl_output(m))


def control_span(target_text: str, prior_text: str) -> Span | None:
    """A run of the model's own prose NOT present in prior output.
    Prefer the natural-language sentence before the first code fence."""
    head = target_text.split("```", 1)[0].strip()
    # split into clauses; pick the longest clause absent from prior output
    cands = [c.strip() for c in re.split(r"(?<=[.\n])", head) if len(c.strip()) >= 12]
    cands.sort(key=len, reverse=True)
    for c in cands:
        if c and c not in prior_text:
            k = target_text.find(c)
            if k >= 0:
                return (k, k + len(c))
    return None


def confab_id_spans(
    target_text: str, prior_text: str, part_id: str | None
) -> list[Span]:
    """id-like tokens asserted in the turn that are NOT in prior output and are NOT
    the real part_id (i.e. confabulated). Diagnostic only."""
    out = []
    for m in DOCID_RE.finditer(target_text):
        tok = m.group(0)
        if tok == part_id:
            continue
        if tok in prior_text:
            continue
        out.append((m.start(), m.end()))
    return out


def collect_spans(
    it: dict[str, Any], by_code: dict[str, tuple[str, str]], code: str | None
) -> TurnSpans:
    """Return dict span_type -> list[(c0,c1)] in TARGET-turn (response) coordinates,
    plus the contexts. Only spans gated as 'present in prior output' count as COPIED."""
    part_id, expected = cast("dict[str | None, tuple[str, str]]", by_code).get(
        code, (None, None)
    )
    target = it["response"]
    ctx_b = it["prompt"]  # inference: with REPL outputs
    ctx_a = [m for m in ctx_b if not is_repl_output(m)]  # training: outputs stripped
    prior = prior_output_text(ctx_b)

    copied = []
    if part_id and part_id in prior:
        copied += find_char_spans(target, part_id)
    if expected and expected in prior:
        copied += find_char_spans(target, expected)
    ctrl = control_span(target, prior)
    confab = confab_id_spans(target, prior, part_id)
    return {
        "part_id": part_id,
        "expected": expected,
        "target": target,
        "ctx_a": ctx_a,
        "ctx_b": ctx_b,
        "copied": copied,
        "control": [ctrl] if ctrl else [],
        "confab": confab,
    }


# --------------------------------------------------------------------------- scoring
def build_scorer(
    tokenizer: "PreTrainedTokenizerBase",
    model: "PeftModel",
    lm_head_w: "torch.Tensor",
    softcap: float,
    device: "torch.device",
) -> ScoreFn:
    import torch

    def span_token_nll(
        messages: list[Message], target_text: str, char_spans: list[Span]
    ) -> tuple[float, int]:
        """Teacher-forced mean per-token NLL over the given char spans of the LAST
        (target) assistant turn. Returns (nll_sum, n_tokens) so callers can
        token-weight across spans/trajectories."""
        if not char_spans:
            return 0.0, 0
        full = messages + [{"role": "assistant", "content": target_text}]
        rendered = tokenizer.apply_chat_template(
            full, tokenize=False, add_generation_prompt=False
        )
        # locate the target turn text (last occurrence) and map span chars ->
        # rendered chars
        base = rendered.rfind(target_text)
        if base < 0:
            return 0.0, 0
        enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        offs = enc["offset_mapping"]
        # token indices whose char-start falls inside any target span
        want = []
        for c0, c1 in char_spans:
            a, b = base + c0, base + c1
            for ti, (s, e) in enumerate(offs):
                if s == e:  # special/zero-width
                    continue
                if s >= a and s < b:
                    want.append(ti)
        want = sorted(set(t for t in want if t >= 1))  # need a predecessor position
        if not want:
            return 0.0, 0
        input_ids = torch.tensor([ids], device=device)
        with torch.no_grad():
            hidden = model.get_decoder()(
                input_ids=input_ids, use_cache=False
            ).last_hidden_state[0]
            prev = torch.tensor([t - 1 for t in want], device=device)
            gold = torch.tensor([ids[t] for t in want], device=device)
            h = hidden.index_select(0, prev).float()  # [|want|, H]
            logits = h @ lm_head_w.float().T  # [|want|, vocab]
            logits = softcap * torch.tanh(logits / softcap)
            logp = torch.log_softmax(logits, dim=-1)
            nll = -logp.gather(1, gold.unsqueeze(1)).squeeze(1)  # [|want|]
        return float(nll.sum().item()), len(want)

    return span_token_nll


# ------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument(
        "--adapter",
        default=DEFAULT_ADAPTER,
        help="LoRA checkpoint dir, or 'none' for the bare base model",
    )
    ap.add_argument(
        "--transcripts", default="benchmarks/kto-s27__corpus_niah__baseline/raw/*.jsonl"
    )
    ap.add_argument(
        "--summary",
        default="benchmarks/kto-s27__corpus_niah__baseline.json",
        help="scored summary json; grounded_correct task_ids are selected",
    )
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--out", default="/tmp/probe_output_conditioning.json")
    ap.add_argument("--log", default="/tmp/probe_output_conditioning.log")
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()

    with open(args.log, "a") as log:

        def say(m: str) -> None:
            print(m, flush=True)
            log.write(m + "\n")
            log.flush()

        by_code = assert_heldout()
        gc_ids = gc_task_ids(args.summary)
        say(f"[probe] adapter={args.adapter} GC tasks={len(gc_ids)}")

        # ---- model (loaded exactly as training does) ----
        import torch

        from model_lab.gemma4_unified.train_dpo import (
            SOFTCAP,
            _load_adapter_into,
            build_model,
        )

        model, tokenizer = build_model(  # type: ignore[no-untyped-call]  # gemma4_unified stays in the mypy baseline until #3 clears it
            SimpleNamespace(model=args.base, rank=args.rank, alpha=args.alpha)
        )
        if args.adapter and args.adapter.lower() != "none":
            _load_adapter_into(model, args.adapter)  # type: ignore[no-untyped-call]  # gemma4_unified stays in the mypy baseline until #3 clears it
            say(f"[probe] loaded adapter {args.adapter}")
        else:
            say("[probe] BASE model (no adapter) -- secondary localisation run")
        model.eval()
        device = torch.device("cuda:0")
        lm_head_w = model.get_output_embeddings().weight
        score = build_scorer(tokenizer, model, lm_head_w, SOFTCAP, device)

        # ---- per-trajectory accumulation ----
        # one record per trajectory: summed nll + token counts per (span,cond)
        per_traj: list[TrajRecord] = []
        files = sorted(
            glob.glob(str(ROOT / args.transcripts)) or glob.glob(args.transcripts)
        )
        for f in files:
            tid_m = re.search(r"(corpus_niah_eval_\d+)", Path(f).name)
            tid = tid_m.group(1) if tid_m else None
            if tid not in gc_ids:
                continue
            its = load_iterations(f)
            if not its:
                continue
            code_m = CODE_RE.search(" ".join(m["content"] for m in its[0]["prompt"]))
            code = code_m.group(0) if code_m else None
            acc: dict[str, dict[str, list[float]]] = {
                st: {"a": [0.0, 0], "b": [0.0, 0]}
                for st in ("copied", "control", "confab")
            }
            for it in its:
                s = collect_spans(it, by_code, code)
                for st in ("copied", "control", "confab"):
                    spans = s[st]
                    if not spans:
                        continue
                    na, ca = score(s["ctx_a"], s["target"], spans)
                    nb, cb = score(s["ctx_b"], s["target"], spans)
                    # only keep when both conditions resolved the same token count
                    if ca and cb and ca == cb:
                        acc[st]["a"][0] += na
                        acc[st]["a"][1] += ca
                        acc[st]["b"][0] += nb
                        acc[st]["b"][1] += cb
            per_traj.append({"task_id": tid, "code": code, "acc": acc})
            c = acc["copied"]
            say(
                f"[traj {tid}] copied_tok={c['a'][1]} "
                f"NLL_a={_m(c['a']):.3f} NLL_b={_m(c['b']):.3f} "
                f"d={_m(c['a']) - _m(c['b']):+.3f}"
            )

        report(per_traj, args, say)


def _m(pair: list[float] | tuple[float, float]) -> float:
    s, n = pair
    return (s / n) if n else float("nan")


def report(
    per_traj: list[TrajRecord],
    args: argparse.Namespace,
    say: Callable[[str], None],
) -> None:
    import random

    def agg(records: list[TrajRecord], st: str, cond: str) -> tuple[float, float]:
        s = sum(r["acc"][st][cond][0] for r in records)
        n = sum(r["acc"][st][cond][1] for r in records)
        return s, n

    def did(records: list[TrajRecord]) -> tuple[float, float, float] | None:
        ca, na = agg(records, "copied", "a")
        cb, nb = agg(records, "copied", "b")
        la, ma = agg(records, "control", "a")
        lb, mb = agg(records, "control", "b")
        if not (na and nb and ma and mb):
            return None
        d_copied = ca / na - cb / nb
        d_control = la / ma - lb / mb
        return d_copied, d_control, d_copied - d_control

    base = did(per_traj)
    out: dict[str, Any] = {
        "adapter": args.adapter,
        "n_traj": len(per_traj),
        # per-trajectory accumulators dumped so separate-adapter runs (s27, s25)
        # can be POOLED offline into one DiD + bootstrap (method unchanged).
        "per_traj": [
            {"task_id": r["task_id"], "code": r["code"], "acc": r["acc"]}
            for r in per_traj
        ],
    }
    for st in ("copied", "control", "confab"):
        a, b = agg(per_traj, st, "a"), agg(per_traj, st, "b")
        out[st] = {
            "nll_a": _m(a),
            "nll_b": _m(b),
            "drop_a_minus_b": _m(a) - _m(b),
            "tokens": a[1],
        }
    if base:
        d_copied, d_control, DiD = base
        # trajectory-level bootstrap CI on DiD
        boots = []
        usable = [
            r
            for r in per_traj
            if r["acc"]["copied"]["a"][1] and r["acc"]["control"]["a"][1]
        ]
        for _ in range(args.bootstrap if usable else 0):
            samp = [random.choice(usable) for _ in usable]
            d = did(samp)
            if d:
                boots.append(d[2])
        boots.sort()
        ci = (
            (boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))])
            if boots
            else (None, None)
        )
        out["DiD"] = {
            "d_copied": d_copied,
            "d_control": d_control,
            "value": DiD,
            "ci95": ci,
            "n_bootstrap": len(boots),
        }
        # pre-registered decision
        lo, hi = ci
        if DiD <= 0.10 and (hi is not None and hi < 0.50):
            verdict = (
                "B1_JUSTIFIED (model does not condition on outputs; "
                "build interleave+mask)"
            )
        elif DiD >= 0.50 and d_copied >= 0.50 and (lo is not None and lo > 0.10):
            verdict = (
                "SHELVE_B1 -> B2+A1 (model already conditions; confab is parametric)"
            )
        else:
            verdict = "INCONCLUSIVE (expand n / inspect; do NOT build B1 yet)"
        out["verdict"] = verdict
        say("\n================ RESULT ================")
        say(
            f"n_traj={len(per_traj)}  copied_tokens={out['copied']['tokens']}  "
            f"control_tokens={out['control']['tokens']}  "
            f"confab_tokens={out['confab']['tokens']}"
        )
        say(
            f"d_copied ={d_copied:+.3f}  d_control={d_control:+.3f}  "
            f"confab_drop={out['confab']['drop_a_minus_b']:+.3f}"
        )
        say(
            f"DiD      ={DiD:+.3f}  CI95=({ci[0]:+.3f},{ci[1]:+.3f})"
            if ci[0] is not None
            else f"DiD={DiD:+.3f} (no CI)"
        )
        say(f"VERDICT  : {verdict}")
    else:
        out["verdict"] = "NO_DATA (no usable copied+control spans found)"
        say("NO usable copied+control spans -- check span extraction / transcript set")

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, default=lambda o: None)
    say(f"[probe] wrote {args.out}")


if __name__ == "__main__":
    main()
