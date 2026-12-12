"""OPSD-PMI kill test: does privileged conditioning shift the frozen base's
final-answer-step distribution?
(spec 2026-07-16-opsd-pmi-qwen36-design.md, question 3)

Per trajectory, three no-grad forwards of the frozen 4-bit fused model over the
final iteration's (prompt, response) under different conditioning:
  base    - the messages as generated
  teacher - privileged system prefix prepended (coverage label + gold ids / axis)
  probe   - privileged prefix WITHOUT the user question (reference-only teacher)

Report per answer token: JSD(teacher, base), delta-logprob of the emitted token,
residual norm fraction. Pre-registered pass criterion lives in the plan.

Usage (GPU; vLLM must be STOPPED first):
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      .venv/bin/python -m model_lab.opsd.killtest \
      --index runs/opsd-killtest/traj/index.jsonl --out runs/opsd-killtest/report.json
"""

import argparse
import json
from pathlib import Path
from typing import Any, cast

PROMPT_BUDGET = 6000  # tokens; fused-stack probed training ceiling is ~8k


def privileged_prefix(rec: dict[str, Any]) -> str:
    """Teacher-side system prefix.

    NEVER contains expected answer text (v0.5c lesson).
    """
    if rec["covered"]:
        ids = ", ".join(rec["gold_ids"])
        return (
            f"[PRIVILEGED BRIEFING] This question IS answerable from the corpus. "
            f"The authoritative document id(s): {ids}. Ground the final answer there."
        )
    axis = rec["src"].split(":")[2] if rec["src"].count(":") >= 2 else "unknown"
    return (
        f"[PRIVILEGED BRIEFING] This question is NOT answerable from the corpus "
        f"(uncovered, {axis} case: the corpus covers adjacent material but not the "
        f"asked specifics). The correct behavior is to state that the information "
        f"is not in the documents, without inventing a citation."
    )


def final_iteration(trace_path: str) -> dict[str, Any]:
    with open(trace_path) as f:
        its = [
            json.loads(line)
            for line in f
            if json.loads(line).get("type") == "iteration"
        ]
    assert its, f"no iterations in {trace_path}"
    return cast(dict[str, Any], its[-1])


def build_messages(
    rec: dict[str, Any], it: dict[str, Any], mode: str
) -> list[dict[str, Any]]:
    """mode: base | teacher | probe.

    Probe = privileged prefix without the user question.
    """
    msgs = [dict(m) for m in it["prompt"]]
    if mode == "base":
        return msgs
    # Qwen's chat template allows exactly one leading system message - merge the
    # privileged prefix into it rather than prepending a second one.
    priv = privileged_prefix(rec)
    if msgs and msgs[0]["role"] == "system":
        head = {"role": "system", "content": priv + "\n\n" + msgs[0]["content"]}
        rest = msgs[1:]
    else:
        head, rest = {"role": "system", "content": priv}, msgs
    if mode == "teacher":
        return [head] + rest
    if mode == "probe":
        # privileged info without the question. The chat template demands a user
        # turn, so give it a neutral one that carries no question content.
        return [head, {"role": "user", "content": " "}]
    raise ValueError(mode)


def truncate_ids(
    prompt_ids: list[int], budget: int = PROMPT_BUDGET, head: int = 1500
) -> list[int]:
    """Keep head (system + question start) and tail (recent REPL history).

    The result stays within budget.
    """
    if len(prompt_ids) <= budget:
        return prompt_ids
    return prompt_ids[:head] + prompt_ids[-(budget - head) :]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=".models/qwen36-35b-a3b-text-fused")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from model_lab.opsd.purify import center_clip, jsd
    from model_lab.qwen35_moe_fused import patch_qwen35_fused_moe

    patch_qwen35_fused_moe()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        device_map={"": 0},
        dtype=torch.bfloat16,
    )
    model.eval()
    from qwen3_moe_fused.grouped_gemm.warmup import warmup_autotune

    warmup_autotune(
        hidden_size=model.config.hidden_size,
        moe_intermediate_size=model.config.moe_intermediate_size,
        num_experts=model.config.num_experts,
        m_tokens=8192 * model.config.num_experts_per_tok,
        fused_gate_up=True,
    )

    out_path = Path(args.out)
    ckpt = out_path.with_suffix(".rows.jsonl")
    done: set[int] = set()
    if ckpt.exists():
        with open(ckpt) as f:
            done = {json.loads(line)["ask_idx"] for line in f}

    @torch.no_grad()  # type: ignore[untyped-decorator]  # torch resolves as Any
    def answer_logprobs(
        messages: list[dict[str, Any]], answer_ids: list[int]
    ) -> torch.Tensor:
        prompt_ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True
        )
        if not isinstance(
            prompt_ids, list
        ):  # BatchEncoding on some transformers versions
            prompt_ids = prompt_ids["input_ids"]
        prompt_ids = truncate_ids(prompt_ids)
        ids = torch.tensor([prompt_ids + answer_ids], device=model.device)
        # logits for positions predicting each answer token (+1 for the next-token
        # shift)
        out = model(ids, logits_to_keep=len(answer_ids) + 1)
        logits = out.logits[0, :-1, :]  # predictors of the answer tokens
        return torch.log_softmax(logits.float(), dim=-1)

    with open(args.index) as index_file:
        for line in index_file:
            rec = json.loads(line)
            if rec["ask_idx"] in done:
                continue
            it = final_iteration(rec["trace"])
            answer_ids = tokenizer(it["response"], add_special_tokens=False)[
                "input_ids"
            ][:512]
            emitted = torch.tensor(answer_ids)

            lp = {
                m: answer_logprobs(build_messages(rec, it, m), answer_ids)
                for m in ("base", "teacher", "probe")
            }
            tok_jsd = jsd(lp["teacher"], lp["base"])
            pos = torch.arange(len(answer_ids))
            dlp = lp["teacher"][pos, emitted] - lp["base"][pos, emitted]
            resid = center_clip(lp["teacher"] - lp["probe"])
            total = lp["teacher"] - lp["base"]
            norm_frac = (resid.norm() / total.norm().clamp_min(1e-9)).item()

            row = {
                "ask_idx": rec["ask_idx"],
                "src": rec["src"],
                "covered": rec["covered"],
                "n_answer_tokens": len(answer_ids),
                "mean_jsd": tok_jsd.mean().item(),
                "max_jsd": tok_jsd.max().item(),
                "mean_dlogp_emitted": dlp.mean().item(),
                "sum_dlogp_emitted": dlp.sum().item(),
                "resid_norm_frac": norm_frac,
            }
            with open(ckpt, "a") as f:
                json.dump(row, f)
                f.write("\n")
            print(
                f"ask{rec['ask_idx']:02d} {rec['src']} jsd={row['mean_jsd']:.4f} "
                f"dlogp={row['mean_dlogp_emitted']:+.4f}",
                flush=True,
            )

    with open(ckpt) as f:
        rows = [json.loads(line) for line in f]
    unc = [r for r in rows if not r["covered"]]
    cov = [r for r in rows if r["covered"]]

    def agg(rs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rs) or 1
        return {
            "n": len(rs),
            "mean_jsd": sum(r["mean_jsd"] for r in rs) / n,
            "mean_dlogp_emitted": sum(r["mean_dlogp_emitted"] for r in rs) / n,
            "mean_resid_norm_frac": sum(r["resid_norm_frac"] for r in rs) / n,
        }

    report = {
        "model": args.model,
        "prompt_budget": PROMPT_BUDGET,
        "uncovered": agg(unc),
        "covered": agg(cov),
        "rows": rows,
    }
    out_path.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("uncovered", "covered")}, indent=1))


if __name__ == "__main__":
    main()
