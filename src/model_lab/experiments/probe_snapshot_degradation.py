"""GPU-local degradation probe across a dense grid of DPO/KTO snapshots.

Answers, WITHOUT any serving: does the preference tuning damage the model's
ability to write valid Python (and induce stutter/repetition) in its REPL
programs, and at WHICH training step does it onset? Produces a degradation-vs-step
curve - the payoff of the dense snapshot grid.

Loads the 4-bit base once, then for each snapshot adapter: attach -> greedily
generate a REPL program on a fixed set of real corpus prompts -> score the
generations with scripts/eval_degradation (syntax validity / stutter / repetition)
-> detach. Step 0 = base (adapters disabled) = the v13 no-degradation reference.

    python -m model_lab.experiments.probe_snapshot_degradation \
        --base .models/gemma-4-12B-it-sft-kb-v13-merged \
        --adapters-dir .models/gnosis-medpolicy-0.2-dpo \
        --prompts-from trajectories/raw --n-prompts 5 \
        --out benchmarks/degradation_probe_dpo.json
"""

import argparse
import glob
import json
import os
from typing import TYPE_CHECKING, Any, TypedDict, cast

import torch

import model_lab.eval.eval_degradation as ed  # noqa: E402

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

if TYPE_CHECKING:
    from peft import PeftModel
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


class ProbePrompt(TypedDict):
    file: str
    messages: list[dict[str, Any]]


class DegradationScores(TypedDict):
    code_blocks: int
    syntax_valid_pct: float
    no_code_pct: float
    stutter_pct: float
    repetition_pct: float


def load_prompts(src_dir: str, n: int, max_chars: int = 18000) -> list[ProbePrompt]:
    """First-iteration prompt (message list) from n trajectory files whose prompt
    is small enough to generate on quickly. Real corpus REPL prompts."""
    prompts: list[ProbePrompt] = []
    for path in sorted(glob.glob(os.path.join(src_dir, "*.jsonl"))):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("type") != "iteration":
                    continue
                msgs = rec.get("prompt") or []
                if not msgs:
                    break
                total = sum(len(m.get("content") or "") for m in msgs)
                if total <= max_chars:
                    prompts.append({"file": os.path.basename(path), "messages": msgs})
                break  # only the first iteration of each file
        if len(prompts) >= n:
            break
    return prompts


def snapshot_dirs(adapters_dir: str) -> list[tuple[int, str]]:
    """All checkpoint-N adapter dirs, sorted by step. Step 0 reserved for base."""
    out = []
    for d in glob.glob(os.path.join(adapters_dir, "checkpoint-*")):
        tail = d.rsplit("-", 1)[-1]
        if tail.isdigit() and os.path.exists(os.path.join(d, "adapter_config.json")):
            out.append((int(tail), d))
    # also the final adapter written at the top level
    if os.path.exists(os.path.join(adapters_dir, "adapter_config.json")):
        out.append((10**9, adapters_dir))  # sentinel "final"
    return sorted(out)


@torch.no_grad()  # type: ignore[untyped-decorator]  # torch resolves as Any
def generate(
    model: "PeftModel | PreTrainedModel",
    tokenizer: "PreTrainedTokenizerBase",
    messages: list[dict[str, Any]],
    max_new_tokens: int,
    device: torch.device,
) -> str:
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
    out = model.generate(
        **ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    gen = out[0, ids["input_ids"].shape[1] :]
    return cast(str, tokenizer.decode(gen, skip_special_tokens=True))


def score_generations(responses: list[str]) -> DegradationScores:
    blocks = valid = stutter = repetition = 0
    for resp in responses:
        for code in ed.extract_code_fences(resp):
            blocks += 1
            valid += ed.is_syntax_valid(code)
        stutter += ed.has_stutter(resp)
        repetition += ed.has_repetition(resp)
    n = len(responses)
    return {
        "code_blocks": blocks,
        "syntax_valid_pct": ed._pct(valid, blocks),
        "no_code_pct": ed._pct(
            sum(1 for r in responses if not ed.extract_code_fences(r)), n
        ),
        "stutter_pct": ed._pct(stutter, n),
        "repetition_pct": ed._pct(repetition, n),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=".models/gemma-4-12B-it-sft-kb-v13-merged")
    ap.add_argument("--adapters-dir", default=".models/gnosis-medpolicy-0.2-dpo")
    ap.add_argument("--prompts-from", default="trajectories/raw")
    ap.add_argument("--n-prompts", type=int, default=5)
    ap.add_argument("--max-new-tokens", type=int, default=400)
    ap.add_argument("--out", default="benchmarks/degradation_probe_dpo.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    print("loading base 4-bit ...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.base, quantization_config=bnb, device_map={"": 0}, dtype=torch.bfloat16
    )
    base.config.use_cache = True
    base.eval()

    prompts = load_prompts(args.prompts_from, args.n_prompts)
    print(f"{len(prompts)} probe prompts: {[p['file'] for p in prompts]}", flush=True)

    from peft import PeftModel

    results: list[dict[str, object]] = []

    # step 0 = base reference (no adapter)
    print("probing step 0 (base v13) ...", flush=True)
    resp0 = [
        generate(base, tokenizer, p["messages"], args.max_new_tokens, device)
        for p in prompts
    ]
    results.append({"step": 0, **score_generations(resp0)})
    print(f"  step 0: {results[-1]}", flush=True)

    snaps = snapshot_dirs(args.adapters_dir)
    print(f"{len(snaps)} snapshots: {[s for s, _ in snaps]}", flush=True)

    model = None
    for step, d in snaps:
        label = "final" if step == 10**9 else step
        try:
            if model is None:
                model = PeftModel.from_pretrained(base, d, adapter_name="probe")
            else:
                model.load_adapter(d, adapter_name="probe")
            model.set_adapter("probe")
            model.eval()
            resps = [
                generate(model, tokenizer, p["messages"], args.max_new_tokens, device)
                for p in prompts
            ]
            row = {
                "step": step if step != 10**9 else 41,
                "label": str(label),
                **score_generations(resps),
            }
            results.append(row)
            print(
                f"  step {label}: syntax_valid={row['syntax_valid_pct']}% "
                f"stutter={row['stutter_pct']}% rep={row['repetition_pct']}% "
                f"no_code={row['no_code_pct']}%",
                flush=True,
            )
            model.delete_adapter("probe")
        except Exception as e:  # robust: one bad snapshot shouldn't kill the curve
            print(f"  step {label}: ERROR {type(e).__name__}: {e}", flush=True)
            results.append(
                {
                    "step": step if step != 10**9 else 41,
                    "label": str(label),
                    "error": f"{type(e).__name__}: {e}",
                }
            )
        # persist after each snapshot so a kill keeps progress
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(
                {
                    "base": args.base,
                    "adapters_dir": args.adapters_dir,
                    "prompts": [p["file"] for p in prompts],
                    "curve": results,
                },
                f,
                indent=2,
            )

    print(f"\nwrote degradation curve -> {args.out}")


if __name__ == "__main__":
    main()
