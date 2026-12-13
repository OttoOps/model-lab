"""A/B: prove trl 1.5.1's loss_type='chunked_nll' applies gemma's
final_logit_softcapping=30 on our fused-MoE model, so the migration off the
hand-rolled FLCE is loss-equivalent.

Three numbers per example, over the completion tokens only (-100 mask):
  C_soft  = explicit softcapped CE
            (30*tanh(logits/30) -> log_softmax -> mean NLL)          [ground truth]
  C_nosft = explicit CE, NO softcap                                  [must differ]
  patched = trl's REAL patched forward
            (loss_type=chunked_nll, is_vlm=False) .loss              [must match C_soft]

PASS iff  patched ~= C_soft  AND  |C_soft - C_nosft| is non-trivial (softcap
actually bites). If the patch silently dropped the softcap, `patched` would equal
C_nosft instead. Run on GPU.
"""

import json  # noqa: I001  # gemma4_moe_fused snapshots the quantizer before qwen3, trl
import sys
from typing import TYPE_CHECKING, cast

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from model_lab.gemma4_moe_fused import patch_gemma4_fused_moe
from qwen3_moe_fused.lora import patch_lora_config
from trl.trainer.sft_trainer import (
    _patch_chunked_ce_lm_head,
    _CHUNKED_LM_HEAD_CHUNK_SIZE,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

MODEL = ".models/gemma-4-19B-REAP-fused"
DATA = "trajectories/sft/training_data_sharegpt.json"
SOFTCAP = 30.0
_ROLE = {"system": "system", "human": "user", "gpt": "assistant"}


def build_example(
    tokenizer: "PreTrainedTokenizerBase", conv: list[dict[str, str]]
) -> tuple[list[int], list[int], int]:
    """ShareGPT [system,human,gpt] -> (input_ids, labels), prompt masked to -100."""
    msgs = [{"role": _ROLE[t["from"]], "content": t["value"]} for t in conv]
    p_text = tokenizer.apply_chat_template(
        msgs[:-1], tokenize=False, add_generation_prompt=True
    )
    f_text = tokenizer.apply_chat_template(msgs, tokenize=False)
    p_ids = tokenizer(p_text, add_special_tokens=False)["input_ids"]
    f_ids = tokenizer(f_text, add_special_tokens=False)["input_ids"]
    n = 0
    for a, b in zip(p_ids, f_ids, strict=False):
        if a != b:
            break
        n += 1
    labels = list(f_ids)
    for i in range(min(n, len(labels))):
        labels[i] = -100
    return f_ids, labels, n


def explicit_ce(
    hidden: torch.Tensor,
    lm_head_w: torch.Tensor,
    labels: list[int],
    softcap: float | None,
) -> float:
    """Mean NLL over completion tokens via full logits (cheap one-off).

    softcap=None disables it."""
    shift_h = hidden[0, :-1].float()  # (T-1, H)
    shift_l = torch.tensor(labels[1:], device=hidden.device)
    logits = shift_h @ lm_head_w.float().T  # (T-1, V)
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    logp = torch.log_softmax(logits, dim=-1)
    mask = shift_l != -100
    nll = -logp[mask].gather(1, shift_l[mask].unsqueeze(1)).squeeze(1)
    return cast(float, nll.mean().item())


def main() -> None:
    patch_gemma4_fused_moe()
    patch_lora_config()
    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, dtype=torch.bfloat16
    )
    model.config.use_cache = False
    model.eval()
    dev = next(model.parameters()).device

    with open(DATA) as f:
        data = json.load(f)
    # a few shortest examples (fast forwards), skipping degenerate tiny ones
    picks = sorted(
        range(len(data)),
        key=lambda i: sum(len(t["value"]) for t in data[i]["conversations"]),
    )[5:8]

    lm_head_w = model.get_output_embeddings().weight
    all_ok = True

    # The REAL training path: patch the lm-head to chunked-CE (is_vlm=False) and run
    # forward.
    _patch_chunked_ce_lm_head(
        model, chunk_size=_CHUNKED_LM_HEAD_CHUNK_SIZE, is_vlm=False
    )
    print(
        f"{'idx':>5} {'T':>6} {'comp':>5} | "
        f"{'C_soft':>9} {'C_nosft':>9} {'patched':>9} | softcap_gap verdict"
    )
    for idx in picks:
        ids, labels, plen = build_example(tok, data[idx]["conversations"])
        n_comp = sum(1 for x in labels if x != -100)
        ii = torch.tensor([ids], device=dev)
        lab = torch.tensor([labels], device=dev)
        with torch.no_grad():
            hidden = model.get_decoder()(
                input_ids=ii, use_cache=False
            ).last_hidden_state
            c_soft = explicit_ce(hidden, lm_head_w, labels, SOFTCAP)
            c_nosft = explicit_ce(hidden, lm_head_w, labels, None)
            out = model(input_ids=ii, labels=lab)
            patched = out.loss.item()
        match = abs(patched - c_soft) < 1e-2 * (abs(c_soft) + 1)
        gap = abs(c_soft - c_nosft)
        bites = gap > 1e-3
        ok = match and bites
        all_ok &= ok
        print(
            f"{idx:>5} {len(ids):>6} {n_comp:>5} | "
            f"{c_soft:9.4f} {c_nosft:9.4f} {patched:9.4f} | "
            f"{gap:8.4f} {'OK' if ok else 'FAIL'}"
            f"{'' if match else ' [patched!=C_soft]'}"
            f"{'' if bites else ' [softcap no-op?]'}"
        )

    print(
        "\nRESULT:",
        "PASS - chunked_nll applies softcap=30 on this model"
        if all_ok
        else "FAIL - investigate before training",
    )
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
