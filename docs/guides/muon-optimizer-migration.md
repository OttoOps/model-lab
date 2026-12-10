# Muon vs AdamW for model-lab fine-tuning

Research note, 2026-10-24. Question: should model-lab move its LoRA/QLoRA fine-tuning (CPT, SFT, DPO of Gemma 4 and the fused-MoE models) from bitsandbytes 8-bit AdamW to Muon?

## Verdict

**Do not migrate. Run one bounded A/B on the dense Gemma 4 12B SFT, and only revisit if it wins on the registry eval.**

- The published evidence for Muon is overwhelmingly pretraining. For fine-tuning an AdamW-pretrained model, the best results are parity or a sliver better after a separate LR sweep, and several studies find Muon worse or more forgetful under full fine-tuning.
- LoRA is the one setting where recent work finds Muon at least matching Adam on Adam-pretrained models, because LoRA constrains the update. It is also the setting where plain per-factor Muon "does not consistently improve over Adam" according to the one paper built to beat it.
- The "whole-matrix update" hypothesis is weaker under LoRA than it sounds. Factor-wise Muon orthogonalizes A and B separately, never the product BA, and BA is rank r regardless of optimizer.
- Engineering cost is real but bounded. `torch.optim.Muon` exists in the installed torch and is a drop-in for the dense scripts. It rejects the 3D fused-expert LoRA tensors, has no 8-bit/paged variant, and doubles optimizer-state memory relative to the current 8-bit AdamW.
- The likely size of any gain (hundredths of a nat, a few benchmark points either way) is below what the 196 + 39 task registry eval can resolve in one run.

**Scope note.** The brief named torch 2.9.1 and transformers 4.56.2. The project venv actually has torch 2.10.0+cu128, transformers 5.12.1, bitsandbytes 0.49.2, peft 0.19.1, trl 1.5.1, no unsloth (checked with `.venv/bin/python`, `CUDA_VISIBLE_DEVICES=` empty). Both version lines are covered below.

## 1. What Muon does

Muon takes the SGD-Nesterov-momentum update for each 2D weight and replaces it with the nearest semi-orthogonal matrix, that is UV^T from the SVD USV^T. All singular values of the update are pushed toward 1. It computes this with 5 steps of a quintic Newton-Schulz iteration in bf16, coefficients (3.4445, -4.7750, 2.0315), rather than an SVD ([Jordan et al. blog](https://kellerjordan.github.io/posts/muon/)). Adam instead rescales every scalar by its own running second moment, ignoring matrix structure.

The stated motivation is empirical. Jordan reports that SGD-momentum and Adam updates for transformer 2D weights "typically have very high condition number", almost low-rank, and speculates orthogonalization boosts "rare directions" that matter for learning ([blog](https://kellerjordan.github.io/posts/muon/)). A theoretical reading is steepest descent under the spectral norm ([Bernstein and Newhouse, cited in the blog](https://kellerjordan.github.io/posts/muon/)).

Claimed benefits, with evidence:

- **Speedruns.** 1.35x faster NanoGPT speedrun to 3.28 val loss, and a 1.5B model to GPT-2 XL HellaSwag in 10 vs 13.3 8xH100-hours ([blog](https://kellerjordan.github.io/posts/muon/)). The blog itself lists "Is it possible that Muon works only for pretraining, and won't work for finetuning" as an open question.
- **Scale.** Moonlight (3B/16B MoE, 5.7T tokens) reports Muon needs about 52% of AdamW's training FLOPs at compute-optimal settings ([arXiv 2502.16982](https://arxiv.org/abs/2502.16982)). Kimi K2 pretrained a 1T-parameter MoE on 15.5T tokens with MuonClip, which adds QK-Clip to stop attention-logit explosion that "occurs more frequently with Muon" ([arXiv 2507.20534](https://arxiv.org/abs/2507.20534)).
- **Memory.** One momentum buffer instead of Adam's two ([2502.16982, Sec 2.3](https://arxiv.org/abs/2502.16982)).

## 2. Muon on LoRA / QLoRA adapters

LoRA's A (r x d_in) and B (d_out x r) are 2D, so Muon runs on them mechanically. Whether that is meaningful is contested:

- **It cannot orthogonalize the actual weight update.** "It is not mathematically possible to orthogonalize the weight update given by a low-rank parameterization" ([Anson et al., arXiv 2608.14492](https://arxiv.org/abs/2608.14492)). Their sMuon approximation yields "moderate performance improvements", and results are "model- and eval-dependent".
- **Per-factor Muon is not reliably better than Adam.** "Applying a matrix-aware optimizer such as Muon to each factor does not consistently improve over Adam, and neither do the product-aware Muon variants proposed in concurrent works" ([PoLoRA, arXiv 2607.17620](https://arxiv.org/abs/2607.17620)). PoLoRA itself reaches tuned-Adam held-out loss in 1.2-1.7x fewer steps on 1B-8B instruction tuning, but it is a new optimizer, not stock Muon.
- **Per-factor Muon does change the spectrum of BA.** Singular values of the LoRA product "show near-uniform growth across the spectrum, despite orthogonalization being performed on the two factors separately" ([Kang et al., arXiv 2602.06385](https://arxiv.org/abs/2602.06385)). This is the strongest support for the user's intuition (section 7).
- **LoRA mitigates the Adam-to-Muon mismatch.** On Adam-pretrained Llama 2 7B/13B, LoRA-Muon "matches or outperforms" LoRA-Adam, the mismatch perplexity gap shrinks 78%, and LoRA-Muon degrades at high rank "as updates increasingly resemble full fine-tuning" ([Qu et al., arXiv 2605.10468](https://arxiv.org/abs/2605.10468)). Their advice: tune Muon's LR separately, prefer moderate ranks.
- Riemannian generalizations of Muon on the fixed-rank manifold report gains over standard LoRA ([Riemannion, arXiv 2507.12142](https://arxiv.org/abs/2507.12142)). Also not stock Muon.

## 3. Fine-tuning vs pretraining evidence

Every large win cited for Muon is pretraining. The fine-tuning evidence:

- **Moonlight SFT ablation** ([2502.16982, Sec 3.5](https://arxiv.org/abs/2502.16982), full fine-tune, Tulu-3 SFT mix). Muon-pretrained plus Muon-SFT is best. For the AdamW-pretrained model, Muon-SFT vs AdamW-SFT is mixed: MMLU 55.3 vs 52.0, HumanEval 53.7 vs 53.1, MBPP 55.5 vs 55.2, GSM8K 62.1 vs 64.6. On public Qwen2.5-7B, Muon-SFT trails Adam-SFT on all four benchmarks (GSM8K 85.8 vs 89.8). The authors conclude Muon is more effective in pretraining than SFT and name the "pretraining-finetuning mismatch" as open.
- **Optimizer-model consistency** ([Liu, Wang and Zhang, arXiv 2605.06654](https://arxiv.org/abs/2605.06654)). Full fine-tuning with the pretraining optimizer gives the best learning-forgetting tradeoff, beating other optimizers and LoRA. Muon "performs worse when finetuned for reasoning tasks", attributed to "strong tendency towards rote memorization".
- **Tuned full SFT of Qwen3-8B** ([arXiv 2609.01244, Sec 6](https://arxiv.org/abs/2609.01244)). Muon's best validation NLL is at or below AdamW's "by at most 0.012 nats", at an LR "about three times lower". Above its optimum Muon degrades fast while AdamW stays flat. Judged task quality was level. The authors explicitly leave the LoRA case to future work.
- **Qwen3-4B full SFT** ([Bagai, Geiping, Orvieto, NeurIPS 2026](https://neurips.cc/virtual/2026/161532)). Muon trails Adam by 0.113 NLL at default auxiliary-AdamW LR and ties once both LRs are tuned.
- **RL post-training** ([arXiv 2607.16169](https://arxiv.org/abs/2607.16169)). Muon's late-success gain on ALFWorld disappears under an update-RMS-matched control, suggesting the gain is effective step size, not geometry.
- **DPO.** I found no paper evaluating Muon for DPO or other offline preference optimization.

The base models' pretraining optimizer matters for the mismatch argument. Neither Gemma 4 nor Qwen3.5 material that I could find states it. Treat it as unknown, not as Muon.

## 4. MoE fused experts and non-2D parameters

- **Fused-expert LoRA is 3D.** `MoeFusedLinear.weight` is `(num_experts, out_features, in_features)` (`$QWEN3_MOE_FUSED_REPO/qwen3_moe_fused/modular_qwen3_moe_fused.py:54`), and the expert LoRA factors are built from it (`qwen3_moe_fused/lora.py:75-76`). These cover `experts.gate_up_proj` / `experts.down_proj` in `src/model_lab/gemma4_moe_fused/train_sft.py:164-168` and `src/model_lab/qwen35_moe_fused/train_sft.py:100-105`.
- **torch.optim.Muon rejects them.** The constructor raises `ValueError("Muon only supports 2D parameters ...")` for any `p.ndim != 2` (installed `torch/optim/_muon.py:130-133`; same check at [v2.9.0](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/optim/_muon.py)).
- **Keller Jordan's reference handles them.** `zeropower_via_newtonschulz5` asserts `ndim >= 2` and works batched over leading dims, and the shape scale uses the last two dims ([muon.py](https://github.com/KellerJordan/Muon/blob/master/muon.py)). A `(E, r, d)` tensor is orthogonalized per expert, which is the right semantics. `SingleDeviceMuonWithAuxAdam` in the same file is the usable class.
- **Embeddings, lm_head, norms, biases go to AdamW.** Jordan: input and output layers should use AdamW "even though these are typically 2D", plus all scalar/vector params ([blog](https://kellerjordan.github.io/posts/muon/), [README](https://github.com/KellerJordan/Muon)). In this repo only CPT trains embedding-adjacent params (`embed_tokens`, `lm_head` LoRA in `src/model_lab/gemma4_unified/train_cpt.py:257-259`). `bias="none"` everywhere and no norms are trainable, so the SFT and DPO scripts have only 2D LoRA factors.

## 5. Implementation routes on this stack

| Route | Status (verified) |
| --- | --- |
| `torch.optim.Muon` | First shipped in torch 2.9.0 ([PR #160213](https://github.com/pytorch/pytorch/pull/160213), "single-device version"; [2.9.0 release notes](https://github.com/pytorch/pytorch/releases/tag/v2.9.0)). Present in the installed 2.10.0. Has `adjust_lr_fn="match_rms_adamw"` (Moonlight scaling) since 2.9.0. 2D only, no foreach path. |
| HF `TrainingArguments(optim=...)` | No `muon` value. Absent from [v4.56.2 training_args.py](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/training_args.py), from installed 5.12.1 `OptimizerNames`, and from current `main`. [PR #39541](https://github.com/huggingface/transformers/pull/39541) closed unmerged on 2026-10-19, with the maintainer pointing to torch's Muon. 5.12.1 has a generic optimizer-factory hook whose docstring mentions Muon (`trainer_optimizer.py:84`), but no Muon handler. Route: pass `optimizers=(opt, None)` to the trainer. |
| Keller Jordan reference | [github.com/KellerJordan/Muon](https://github.com/KellerJordan/Muon), `pip install git+...`. Includes `MuonWithAuxAdam` and single-device variants. Defaults: momentum 0.95, nesterov, 5 NS steps; "only the learning rate and weight decay must be tuned". |
| Moonlight | [github.com/MoonshotAI/Moonlight](https://github.com/MoonshotAI/Moonlight): toy trainer plus a Megatron-LM ZeRO-1 "Distributed Muon". Aimed at pretraining clusters. |
| Unsloth | Not installed here. Its only Muon reference is the MLX (Apple Silicon) Studio path ([worker.py](https://github.com/unslothai/unsloth/blob/main/studio/backend/core/training/worker.py)). No CUDA Muon. |
| bitsandbytes | No Muon in 0.49.2 (installed) or the [optimizer docs](https://huggingface.co/docs/bitsandbytes/main/en/optimizers). [Issue #1973](https://github.com/bitsandbytes-foundation/bitsandbytes/issues/1973) requesting `Muon8bit` is open. Latest release is 0.50.2. |

## 6. Difficulties specific to model-lab

**Memory.** PEFT casts adapters to fp32 (`autocast_adapter_dtype=True` default), and torch Muon's momentum is `zeros_like(p)`, so 4 bytes/param. bnb 8-bit AdamW keeps two 1-byte states, the "75% less" than fp32 Adam's 8 bytes ([bnb docs](https://huggingface.co/docs/bitsandbytes/main/en/optimizers)). Muon is half of fp32 AdamW but double the current 8-bit state. With trainable counts from this repo's logs:

| Run (log) | Trainable | 8-bit AdamW | Muon fp32 | Delta |
| --- | --- | --- | --- | --- |
| Gemma 4 12B SFT/DPO (`logs/dpo-12b-full.log`) | 131.1M | 0.26 GB | 0.52 GB | +0.26 GB |
| Gemma 4 12B CPT with embed/lm_head LoRA (`logs/cpt-12b-it-kb-v2.log`) | 296.3M | 0.59 GB | 1.19 GB | +0.59 GB |
| 35B fused-MoE probe (`logs/qwen36-vram-probe-fla.log`) | 965.1M | 1.93 GB | 3.86 GB | +1.93 GB |

The dense 12B delta is affordable. The 35B delta is not: a length probe left about 120 MB spare at the 7850-token ceiling. There is also no paging fallback. 8-bit Muon matches full Muon in a 2.7B study ([arXiv 2509.23106](https://arxiv.org/abs/2509.23106)), but no maintained library ships it.

**Newton-Schulz cost.** Per NS step an n x m matrix (m <= n) costs 2(2nm^2 + m^3) FLOPs ([blog](https://kellerjordan.github.io/posts/muon/)). For a LoRA factor m = r, so 5 steps cost about 20 r FLOPs per trainable param. At r = 32 and 131M params that is roughly 84 GFLOP per optimizer step, trivial against a 12B forward/backward. The real cost is launch overhead: torch's Muon loops tensor by tensor ("Foreach is not supported for Muon yet") with several matmuls per iteration over hundreds of small adapters. Not measured here.

**Learning rate.** Muon's LR is not AdamW's. Moonlight's rule scales each matrix update by 0.2 * sqrt(max(A, B)) so its RMS matches AdamW's typical 0.2-0.4, "Muon can directly reuse the learning rate and weight decay tuned for AdamW" ([2502.16982, Sec 2.2](https://arxiv.org/abs/2502.16982)). This transfers exactly to LoRA factors. An r x d orthogonalized update has r unit singular values, so RMS = 1/sqrt(d), and the 0.2 * sqrt(d) factor restores 0.2 * lr per element. Torch's default `adjust_lr_fn="original"` scales by sqrt(max(1, A/B)). That gives 1 for the wide A factor and sqrt(d_out/r) for the tall B factor, so it needs Muon-native LRs around 0.02 ([README](https://github.com/KellerJordan/Muon)). Use `match_rms_adamw`. Even with it, two fine-tuning studies find Muon's optimum about 3x below AdamW's ([2609.01244](https://arxiv.org/abs/2609.01244)) and both LRs needing tuning ([NeurIPS 2026](https://neurips.cc/virtual/2026/161532)).

**Weight decay.** Torch applies decoupled decay `p *= 1 - lr * wd` with the unadjusted LR (installed `_muon.py:317`), matching Moonlight's formula. Moonlight added decay because weights grew without it over 100B-token runs. Few-hundred-step LoRA runs have no evidence either way. Current values are 0.01 (SFT), 0.1 (CPT), 0.0 (DPO), and can carry over.

**Gradient checkpointing and accumulation.** No interaction. Muon only sees the accumulated `.grad` at step time. `max_grad_norm` matters less, because NS normalizes the update.

**Multi-GPU pods.** DDP is fine: every rank holds full grads and redundantly runs NS, or Keller's `Muon` spreads NS across ranks with `all_gather`. ZeRO/FSDP sharding breaks it, because "Muon requires the full gradient matrix" and vanilla ZeRO-1 "is not directly applicable" ([2502.16982, Sec 2.3](https://arxiv.org/abs/2502.16982)). The torch class is single-device by its own PR title.

**QLoRA.** The 4-bit NF4 base is frozen, so only adapter factors are ever optimized. Every argument about full-matrix updates to pretrained weights (Moonlight's scaling laws, MuonClip) applies only indirectly.

## 7. The hypothesis: whole-matrix updates would have made the domain fine-tunes more effective

**Where it holds.**

- Jordan's observation that Adam updates are near-low-rank applies inside an adapter too. A rank-32 adapter trained with Adam may concentrate its learned delta in a few of its 32 directions.
- Muon on the factors produces near-uniform singular-value growth of BA ([2602.06385](https://arxiv.org/abs/2602.06385)), using the rank budget more evenly. For a corpus of many discrete facts (payer rules, codes), that plausibly helps capacity.
- The "Muon memorizes more" finding ([2605.06654](https://arxiv.org/abs/2605.06654)) could even favor CPT-style fact absorption.

**Where it does not obviously help.**

- The update is not whole-matrix under LoRA. Factor-wise Muon orthogonalizes A and B, not ΔW = BA ([2608.14492](https://arxiv.org/abs/2608.14492)), and ΔW is rank r regardless. The "all singular directions move equally" picture applies to at most r directions per layer.
- Per-factor Muon "does not consistently improve over Adam" on instruction tuning ([2607.17620](https://arxiv.org/abs/2607.17620)). The best positive result ([2605.10468](https://arxiv.org/abs/2605.10468)) is parity to small gains, and it shrinks as rank grows.
- The models are almost certainly not Muon-pretrained. Mismatch evidence runs against Muon for full fine-tuning ([2502.16982](https://arxiv.org/abs/2502.16982), [2605.06654](https://arxiv.org/abs/2605.06654)), and LoRA only narrows that gap.
- The same "memorizes more" property is reported to hurt pattern learning from small SFT sets ([2605.06654](https://arxiv.org/abs/2605.06654)). That is the regime of the SFT and DPO stages here.
- Effect sizes are small. Tuned full fine-tuning gains top out around 0.012 nats ([2609.01244](https://arxiv.org/abs/2609.01244)), and the RL gain vanishes when update RMS is matched ([2607.16169](https://arxiv.org/abs/2607.16169)). Part of what looks like a geometry win is step size, which AdamW's LR can also buy.
- The registry eval cannot see small effects. v0.4 scores 50/196 synthetic; a binomial at 25.5% over 196 tasks has a standard error of about 3 points.

**Assessment.** The hypothesis is plausible in mechanism and unsupported in magnitude. Nothing in the literature suggests the past CPT/SFT/DPO runs left a large optimizer-shaped gain on the table. A small one is possible and only measurable with a deliberate A/B.

## 8. Recommended experiment

**Target:** `src/model_lab/gemma4_unified/train_sft.py` (dense Gemma 4 12B, the served gnosis-medpolicy line). It has only 2D LoRA factors, so `torch.optim.Muon` is a drop-in with no aux AdamW and no 3D handling. The state delta is +0.26 GB.

**Change** (about 10 lines; leave `optim="paged_adamw_8bit"` at line 193, because the Trainer only uses it when no optimizer is passed, `trainer.py:1164`):

```python
# make_parser(), after line 98
ap.add_argument(
    "--optim", choices=["paged_adamw_8bit", "muon"], default="paged_adamw_8bit"
)

# main(), replacing the SFTTrainer construction at line 218
optimizers = (None, None)
if args.optim == "muon":
    params = [p for p in model.parameters() if p.requires_grad]
    assert all(p.ndim == 2 for p in params), "torch Muon needs 2D params"
    optimizers = (
        torch.optim.Muon(
            params, lr=args.lr, weight_decay=0.01, adjust_lr_fn="match_rms_adamw"
        ),
        None,
    )
trainer = SFTTrainer(
    model=model,
    args=sft_config,
    train_dataset=dataset,
    processing_class=tokenizer,
    optimizers=optimizers,
    callbacks=[watchdog.as_trainer_callback(), metrics_cb],
)
```

With `(opt, None)` the Trainer still builds the linear warmup schedule from `SFTConfig` (`trainer.py:1241`), so the schedule is identical across arms.

**Arms** (same data, seed, steps, rank 32/alpha 32, grad-accum 8):

1. Baseline: `--optim paged_adamw_8bit --lr 2e-4` (current default, line 95).
2. Muon at the Moonlight-matched LR: `--optim muon --lr 2e-4`.
3. Muon at the empirically lower optimum: `--optim muon --lr 7e-5`, about 3x lower per [2609.01244](https://arxiv.org/abs/2609.01244).

**Measure:**

- **Primary:** the registry eval (synthetic grounded-correct plus `icd10_niah`, degradation score), paired McNemar against baseline. Adopt only on a significant paired win with no degradation regression.
- **Secondary:** training-loss curve at matched steps, step time (NS overhead), peak VRAM from `VRAMWatchdog` and `scripts/ops/gpu_telemetry.sh`, and adapter singular-value spread of BA per layer. The last one tests the "rare directions" mechanism directly.

**Constraints:** each arm is a GPU training run, and the registry eval serves vLLM on :8080, which means stopping `localai-llama-server.service`. Both need per-task GPU confirmation. Only if arm 2 or 3 wins: extend to CPT with an aux AdamW group for embed/lm_head, then to fused MoE via Keller's batched NS. MoE is memory-blocked at the 35B ceiling unless the momentum is held in bf16.
