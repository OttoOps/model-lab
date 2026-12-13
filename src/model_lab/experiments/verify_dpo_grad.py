"""Prove the separate-backward DPO gradient is identical to the current
combined-backward.

The current train_dpo holds BOTH the chosen and rejected forward graphs live, then
does one backward on loss = -logsigmoid(beta*((pc-rc)-(pr-rr))). That 2x peak OOMs on
long pairs.

Separate-backward decomposition (exact): dL/dpc = beta*(sigmoid(z)-1) =: g (scalar),
dL/dpr = -g. So dL/dtheta = g*dpc/dtheta - g*dpr/dtheta, which is reproduced by
computing g from cheap no_grad logp values, then (pc*g).backward() +
(pr*(-g)).backward() - one graph live at a time.

PROOF METHOD (noise-floor): bf16 + gradient-checkpoint recompute is non-deterministic,
so even the SAME method run twice differs slightly. We run combined-backward TWICE
(A1,A2) to measure that floor, and separate-backward once (B). If |A1-B| is within
|A1-A2|, the decomposition adds no systematic error => identical up to fp noise. If
the decomposition were wrong, B would diverge far beyond it.

    LD_LIBRARY_PATH=/usr/local/cuda-13/lib64 .venv/bin/python \
        -m model_lab.experiments.verify_dpo_grad \
        --model .models/gemma-4-19B-REAP-sft-kb-fused
"""

import argparse  # noqa: I001  # gemma4_moe_fused snapshots the quantizer before qwen3
import json
from typing import cast

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

from model_lab.gemma4_moe_fused import patch_gemma4_fused_moe
from qwen3_moe_fused.lora import patch_lora_config
from model_lab.gemma4_moe_fused.train_dpo import _collapse, _encode, _seq_logp, SOFTCAP


def _grad_vec(model: torch.nn.Module) -> torch.Tensor:
    """Flatten all trainable grads into one float32 CPU vector, in stable name order."""
    parts = []
    for _, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if p.requires_grad and p.grad is not None:
            parts.append(p.grad.detach().float().flatten().cpu())
    return torch.cat(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=".models/gemma-4-19B-REAP-sft-kb-fused")
    ap.add_argument("--data", default="trajectories/sft/dpo_pairs_trl.json")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--expert-rank", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--prompt-role", default="user")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    patch_gemma4_fused_moe()
    patch_lora_config()
    tok = AutoTokenizer.from_pretrained(args.model)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb, device_map={"": 0}, dtype=torch.bfloat16
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "gate_up_proj",
        ],
        rank_pattern={
            "experts.gate_up_proj": args.expert_rank,
            "experts.down_proj": args.expert_rank,
        },
        alpha_pattern={
            "experts.gate_up_proj": 2 * args.expert_rank,
            "experts.down_proj": 2 * args.expert_rank,
        },
    )
    model = get_peft_model(model, lora)
    model.train()
    lm_head_w = model.get_output_embeddings().weight
    flce = LigerFusedLinearCrossEntropyLoss(
        reduction="sum", ignore_index=-100, softcap=SOFTCAP
    )

    # pick the SHORTEST valid pair (fast, low fp noise, fits easily)
    with open(args.data) as f:
        raw = json.load(f)
    best: tuple[int, tuple[list[int], int], tuple[list[int], int]] | None = None
    for x in raw:
        p, c, r = _collapse(x)  # type: ignore[no-untyped-call]  # gemma4_moe_fused stays in the mypy baseline until #3 clears it
        ce = _encode(tok, p, c, args.prompt_role, args.max_length)  # type: ignore[no-untyped-call]  # gemma4_moe_fused stays in the mypy baseline until #3 clears it
        re = _encode(tok, p, r, args.prompt_role, args.max_length)  # type: ignore[no-untyped-call]  # gemma4_moe_fused stays in the mypy baseline until #3 clears it
        if ce is None or re is None:
            continue
        tot = len(ce[0]) + len(re[0])
        if best is None or tot < best[0]:
            best = (tot, ce, re)
    assert best, "no valid pair"
    _, ce, re = best
    print(
        f"pair: chosen {len(ce[0])} tok (plen {ce[1]}), "
        f"rejected {len(re[0])} tok (plen {re[1]})"
    )

    beta = args.beta
    with torch.no_grad(), model.disable_adapter():
        rc = _seq_logp(model, lm_head_w, flce, *ce, device).item()  # type: ignore[no-untyped-call]  # gemma4_moe_fused stays in the mypy baseline until #3 clears it
        rr = _seq_logp(model, lm_head_w, flce, *re, device).item()  # type: ignore[no-untyped-call]  # gemma4_moe_fused stays in the mypy baseline until #3 clears it

    def combined() -> tuple[torch.Tensor, float]:
        model.zero_grad(set_to_none=True)
        pc = _seq_logp(model, lm_head_w, flce, *ce, device)  # type: ignore[no-untyped-call]  # gemma4_moe_fused stays in the mypy baseline until #3 clears it
        pr = _seq_logp(model, lm_head_w, flce, *re, device)  # type: ignore[no-untyped-call]  # gemma4_moe_fused stays in the mypy baseline until #3 clears it
        z = beta * ((pc - rc) - (pr - rr))
        loss = -F.logsigmoid(z)
        loss.backward()
        return _grad_vec(model), loss.item()

    def separate() -> tuple[torch.Tensor, float]:
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            pcv = _seq_logp(model, lm_head_w, flce, *ce, device).item()  # type: ignore[no-untyped-call]  # gemma4_moe_fused stays in the mypy baseline until #3 clears it
            prv = _seq_logp(model, lm_head_w, flce, *re, device).item()  # type: ignore[no-untyped-call]  # gemma4_moe_fused stays in the mypy baseline until #3 clears it
        z = beta * ((pcv - rc) - (prv - rr))
        g = beta * (torch.sigmoid(torch.tensor(z)).item() - 1.0)  # scalar dL/dpc
        pc = _seq_logp(model, lm_head_w, flce, *ce, device)  # type: ignore[no-untyped-call]  # gemma4_moe_fused stays in the mypy baseline until #3 clears it
        (pc * g).backward()
        pr = _seq_logp(model, lm_head_w, flce, *re, device)  # type: ignore[no-untyped-call]  # gemma4_moe_fused stays in the mypy baseline until #3 clears it
        (pr * (-g)).backward()
        loss = F.softplus(torch.tensor(-z)).item()
        return _grad_vec(model), loss

    print("running combined #1 ...")
    gA1, lA1 = combined()
    print("running combined #2 ...")
    gA2, lA2 = combined()
    print("running separate   ...")
    gB, lB = separate()

    def rel(a: torch.Tensor, b: torch.Tensor) -> float:
        return cast(float, (a - b).norm().item() / (a.norm().item() + 1e-12))

    def cos(a: torch.Tensor, b: torch.Tensor) -> float:
        return cast(float, F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())

    noise = rel(gA1, gA2)
    test = rel(gA1, gB)
    print("\n" + "=" * 68)
    print(f"params compared: {gA1.numel():,}   grad-norm |A1|={gA1.norm():.4e}")
    print(f"loss: combined {lA1:.6f}/{lA2:.6f}  separate {lB:.6f}")
    print(
        f"NOISE FLOOR  |A1-A2|/|A1| = {noise:.3e}   "
        f"max|A1-A2| = {(gA1 - gA2).abs().max():.3e}"
    )
    print(
        f"TEST         |A1-B |/|A1| = {test:.3e}   "
        f"max|A1-B | = {(gA1 - gB).abs().max():.3e}"
    )
    print(f"cosine(A1,B) = {cos(gA1, gB):.8f}   cosine(A1,A2) = {cos(gA1, gA2):.8f}")
    ok = test <= max(3 * noise, noise + 1e-6) and cos(gA1, gB) > 0.999
    print("-" * 68)
    print(
        f"VERDICT: {
            'IDENTICAL (within noise floor) - separate-backward proven'
            if ok
            else 'DIVERGENT - do NOT use separate-backward'
        }"
    )
    print("=" * 68)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
