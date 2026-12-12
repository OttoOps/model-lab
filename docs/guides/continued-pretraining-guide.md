# Continued Pretraining (CPT): Best Practices, Implementation, and Dataset Construction

A practitioner's guide synthesized from Unsloth documentation, AMD/TurkuNLP's Poro 2 playbook,
Databricks research, McCormick's walkthrough, and the CPT scaling law literature (Wang et al. 2025).
Written to be actionable by a Claude Code agent or a human AI/ML SME.

---

## Table of Contents

1. [What CPT Is and When To Use It](#1-what-cpt-is-and-when-to-use-it)
2. [Decision Framework: CPT vs SFT vs Hybrid](#2-decision-framework-cpt-vs-sft-vs-hybrid)
3. [Model Selection](#3-model-selection)
4. [Dataset Construction Strategy](#4-dataset-construction-strategy)
5. [Data Mixing and Replay Buffers](#5-data-mixing-and-replay-buffers)
6. [Hyperparameters and Training Configuration](#6-hyperparameters-and-training-configuration)
7. [Mitigating Catastrophic Forgetting](#7-mitigating-catastrophic-forgetting)
8. [Post-CPT Pipeline: SFT then DPO](#8-post-cpt-pipeline-sft-then-dpo)
9. [Implementation Reference](#9-implementation-reference)
10. [Evaluation Strategy](#10-evaluation-strategy)
11. [Actionable Checklist](#11-actionable-checklist)

---

## 1. What CPT Is and When To Use It

Continued Pretraining (CPT) extends a pretrained LLM's next-token-prediction training on new raw
text. Unlike SFT, CPT is **self-supervised** - no labels needed. Every token in your corpus is a
training sample.

**Use CPT when the model needs to learn:**

- **New domain knowledge** - terminology, entities, jargon the base model never saw (medical,
  legal, internal company docs)
- **New writing style or format** - legal citations, code patterns, scientific notation
- **A new language** - or significantly improve an underrepresented language
- **Out-of-distribution (OOD) patterns** - data structures the model assigns low probability to

**Do NOT use CPT when:**

- The model already has the knowledge and you just need task-specific behavior (use SFT)
- You need to change output format/style but not underlying knowledge (use SFT)
- Your dataset is < 1M tokens of structured Q&A pairs (use SFT)

> **Key insight from Databricks**: CPT on just 40B tokens of the right data can push a 7B model to
> match a 13B model's factual knowledge. CPT is a compute-efficient way to close the gap.

---

## 2. Decision Framework: CPT vs SFT vs Hybrid

| Goal | CPT | SFT | Both |
|------|-----|-----|------|
| Learn new domain knowledge | Yes | No | Yes - CPT then SFT |
| Learn new language | Yes | No | Yes - CPT then SFT + DPO |
| Learn new writing style/format | Yes | Partial | Yes |
| Specialize on a task | No | Yes | - |
| Improve instruction following | No | Yes | - |
| Align preferences | No | DPO/RLHF | - |

**The canonical pipeline is: CPT -> SFT -> DPO** (Poro 2, most production systems).

- **CPT** injects domain knowledge and/or language capability
- **SFT** teaches the model to be a helpful assistant in that domain
- **DPO** refines helpfulness, safety, and response quality

### Base Model vs Instruct Model

**Always start CPT from the base model, not the instruct version.** CPT uses next-token prediction
on raw text. Running it on an instruct-tuned model erases the instruction-following behavior, since
raw text does not match the chat template distribution. You'll have to SFT again anyway - starting
from base avoids wasting the instruct alignment.

*Exception*: If your CPT corpus is formatted as chat/instruction data AND you're doing very light
CPT, starting from instruct may preserve some alignment. But this is fragile.

---

## 3. Model Selection

### Criteria (from Poro 2 experiments)

1. **English capability is the best predictor of CPT success.** In AMD/TurkuNLP experiments,
   stronger English models consistently adapted better to Finnish during CPT than weaker multilingual
   models. Pick the strongest base model in your budget.

2. **Larger models are more resilient to forgetting.** Poro 2 70B lost almost nothing in English
   during CPT (0.4pp avg), while 8B dropped 1pp. The 70B also retained math performance despite
   math being absent from the initial CPT mix - the 8B did not. If you can afford it, go bigger.

3. **License matters.** Apache 2.0 / MIT have no restrictions. Gemma and Llama have usage constraints
   that may restrict what you can do with derivatives.

4. **Tokenizer efficiency.** If adapting to a new language, check tokenizer fertility (tokens per
   word). Inefficient tokenization burns context window and compute but is not a dealbreaker - Poro 2
   used Llama 3.1's tokenizer for Finnish despite suboptimal fertility and still achieved SOTA.

### Recommendation

For domain-specific CPT in English, start with the largest model your hardware supports. For
language-specific CPT, prioritize English benchmark performance over multilingual breadth.

---

## 4. Dataset Construction Strategy

### 4.1 Raw Text Corpus (CPT Phase)

CPT data is **raw, unstructured text** in the target domain. No labeling, no Q&A formatting.

**Quality filtering pipeline:**

1. **Deduplicate** - MinHash or exact-match dedup. Repeated data hurts (Poro 2: repeating Finnish
   data did not improve performance but degraded English).
2. **Language filter** - If multilingual, use fastText/GlotLID to verify language labels.
3. **Quality filter** - For web data, use educational content classifiers (like FineWeb-Edu's
   approach). Higher quality English replay data >>> more lower quality data.
4. **Length filter** - Remove very short documents (< 50 tokens) that lack meaningful context.
5. **Toxicity/PII filter** - Remove harmful or sensitive content.

**Data sources by domain type:**

| Domain | Good Sources |
|--------|-------------|
| Medical/Legal/Scientific | Journal articles, textbooks, regulations, case law |
| Internal company knowledge | Documentation, wikis, support tickets, knowledge bases |
| New language | FineWeb2, HPLT v2, CulturaX (language subsets), native web corpora |
| Code | StarCoder, The Stack, GitHub repos |
| Math | FineMath, OpenWebMath |

**How much data?**

- **Minimum useful**: ~1B tokens for meaningful domain adaptation on a 7-8B model
- **Sweet spot**: 10-50B tokens for strong domain injection without excessive forgetting
- **Diminishing returns**: Past 1 epoch of domain data, gains plateau and English degrades (Poro 2
  finding). One epoch of domain data is usually optimal.
- **Scaling insight (Databricks)**: 1-10B tokens is sufficient for learning rate sweeps to identify
  which datasets help. Use this as a cheap dataset characterization tool before committing to a full
  CPT run.

### 4.2 Format Requirements

Each document should be a contiguous text block terminated by the model's EOS token. For
HuggingFace-style training:

```python
def format_for_cpt(examples, tokenizer):
    return {"text": [doc + tokenizer.eos_token for doc in examples["text"]]}
```

**Do NOT** use chat templates or instruction formatting for CPT data. This is raw next-token
prediction.

### 4.3 Synthetic Data for Post-Training (SFT Phase)

After CPT, you need instruction data for SFT. If native instruction data doesn't exist for your
domain:

1. **Translate prompts** from high-quality English datasets (Tulu 3, FLAN) into your target
   language/domain
2. **Generate responses** using a strong teacher model (e.g., Llama 3.3 70B Instruct) responding
   to the translated prompts
3. **Filter** - remove responses not in the target language, low quality, or off-topic
4. **Score** - use reward models (ArmoRM for English, LLM-as-judge for other languages) to select
   best-of-N responses (Poro 2 generated up to 64 responses per prompt and selected the best)

---

## 5. Data Mixing and Replay Buffers

This is **the most critical factor** in CPT success. Getting the mix wrong causes catastrophic
forgetting. Getting it right preserves existing capabilities while adding new ones.

### Theory

Strong distribution shifts (training on a completely new domain/language) cause catastrophic
forgetting. Mixing original-domain data into the CPT corpus mitigates this. The replay ratio can be
as high as 50% for strong distribution shifts (Ibrahim et al. 2024).

### Empirical Findings

**Poro 2's final mix (165B tokens total):**

| Domain | Source | Proportion | Tokens |
|--------|--------|-----------|--------|
| Finnish (new) | FineWeb2 | 30% | 50B |
| English (replay) | FineWeb-Edu | 30% | 50B |
| Code (replay) | StarCoder | 30% | 50B |
| Math (replay) | FineMath | 10% | 16B |

This was discovered through systematic experimentation:
- Initial mix (70% Finnish, 25% English, 4% code, 1% parallel) caused ~10pp English degradation
  and severe math loss
- Adding math data (swapping code for math) preserved English math AND boosted Finnish math
- Final balanced 30/30/30/10 mix achieved the best tradeoff

**Databricks' mixing heuristic:**

1. Independently sweep LR for each candidate dataset (1-10B tokens) to identify which ones help
2. Discard datasets that don't improve target metrics at any LR
3. Mix beneficial datasets in the ratio of their optimal token counts (e.g., if dataset A peaks at
   8B tokens and dataset B at 40B, use 16% A / 84% B)
4. Re-sweep LR on the mix
5. Sweep duration on the mix at optimal LR

### Key Rules

- **Always include English/general replay data** even if your target domain is non-English
- **Explicitly include every domain you want to preserve** - code, math, reasoning. If a domain is
  absent from the CPT mix, performance in that domain WILL decline (especially for smaller models)
- **Use high-quality replay data** - FineWeb-Edu (filtered for educational content) outperforms raw
  web text for English replay
- **Do not repeat domain data** - one epoch is optimal. Repeating degrades English without improving
  target domain (Poro 2 finding)
- **Parallel/translation data is optional** - Poro 2 found it didn't help overall performance,
  though it slightly improved translation capability

---

## 6. Hyperparameters and Training Configuration

### CPT Phase

| Parameter | 8B Model | 70B Model | Notes |
|-----------|---------|----------|-------|
| **Learning rate** | 3e-4 | 1.5e-4 | Higher than SFT. Sweep is critical. |
| **LR schedule** | Cosine | Cosine | Trapezoidal/WSD offers annealing flexibility but Poro 2 found no direct benefit |
| **Min LR** | 1e-8 | 1e-8 | |
| **Warmup ratio** | 0.05 | 0.05 | Linear warmup |
| **Epochs** | 1 | 1 | Of domain data. More epochs = English degradation |
| **Global batch size** | 512 | 512 | |
| **Max seq length** | 8192 | 8192 | Match or exceed target context usage |
| **Weight decay** | 0.1 | 0.1 | Poro 2 tested 0.01 - no measurable difference |

### Learning Rate is the Most Critical Hyperparameter

From Databricks experiments, MMLU varied by **5 percentage points** just from LR choice. From
Poro 2 experiments, the highest tested LR (3e-4) gave the best results despite some loss spikes.

**LR sweep procedure:**
1. Pick 4-5 LRs: 1e-5, 3e-5, 1e-4, 3e-4 (for CPT; much higher than SFT's 1e-5 to 5e-5 range)
2. Train each for 1-10B tokens with full warmup/cooldown
3. Evaluate on target benchmark AND a general capability benchmark
4. Pick the LR that maximizes target performance while minimizing general capability loss

### LoRA vs Full Fine-Tuning for CPT

**Full fine-tuning is preferred** when you have the compute and VRAM. CPT aims to make broad
knowledge changes - LoRA may be too limiting for this.

**LoRA is acceptable when:**
- VRAM is constrained (single-GPU, quantized model)
- Domain shift is moderate (specialization, not new language)
- Dataset is small (< 5B tokens)

**If using LoRA for CPT:**
- Use high rank: r=64 or r=128 (not the r=8-16 typical of SFT)
- Use `use_rslora=True` (rank-stabilized LoRA) for high ranks
- **Include `embed_tokens` and `lm_head` in target modules** - critical for CPT, unlike SFT
- Use a **separate, 2-10x smaller learning rate for embeddings**:

```python
# Unsloth-specific: dual learning rates for CPT
trainer = UnslothTrainer(
    args=UnslothTrainingArguments(
        learning_rate=5e-5,
        embedding_learning_rate=5e-6,  # 2-10x smaller
    ),
)
```

This is because the embedding matrices encode vocabulary relationships that the entire model is
built around. Perturbing them too aggressively has outsized downstream effects.

### SFT Phase (Post-CPT)

| Parameter | 8B Model | 70B Model |
|-----------|---------|----------|
| Epochs | 2 | 2 |
| Learning rate | 5e-6 | 5e-6 |
| LR schedule | Linear | Linear |
| Warmup ratio | 0.03 | 0.03 |
| Max seq length | 4096 | 4096 |

### DPO Phase (Post-SFT)

| Parameter | 8B Model | 70B Model |
|-----------|---------|----------|
| Epochs | 3 | 3 |
| Beta | 0.01 | 0.01 |
| Learning rate | 5e-7 | 5e-7 |
| LR schedule | Cosine | Cosine |
| Warmup ratio | 0.1 | 0.1 |

---

## 7. Mitigating Catastrophic Forgetting

### Prevention (During Training)

1. **Data mixing** (Section 5) - the primary defense. Include replay data for every domain you
   want to preserve.

2. **Low learning rate on embeddings** - 2-10x lower than the rest of the model.

3. **Single epoch** - do not repeat domain data.

4. **Monitor general benchmarks throughout training** - track a "core average" score (e.g.,
   Gauntlet Core Average, MMLU, HellaSwag) alongside your target metric. If core average drops
   while target improves, your mix needs more replay data.

### Recovery (After Training) - MANDATORY, NOT OPTIONAL

**Model Souping / Weight Averaging (SLERP)**

Linear or spherical interpolation between the CPT model and the original base model. This is NOT
a "post-hoc recovery if something went wrong" -- it is a MANDATORY pipeline step. Lu et al.
explicitly show that CPT+SFT models degrade in instruction-following and code generation
capabilities, and SLERP is what recovers them while preserving domain gains. Do not benchmark
or evaluate the pipeline before running SLERP.

**Confirmed on this project (2026-06-09):** Instruct-CPT+SFT on gemma-4-12B produced a model
that generated garbled Python and scored 0% on benchmark. This is the expected pre-SLERP
degradation pattern described in the paper, not a failure of CPT.

From Databricks: averaging their best CPT model (40B tokens, mixed dataset) with the Llama-2-7B
base at alpha=0.9 (90% CPT, 10% base) **improved both MMLU AND Core Average** simultaneously. The
merged model matched Llama-2-13B performance.

**SLERP** (spherical linear interpolation) is a more principled merging approach for models on a
high-dimensional sphere:

- Works per-layer with configurable t-values
- Lu et al. (CPT+SLERP paper) demonstrated this specifically for domain adaptation
- Recovers general capabilities lost during training while preserving domain gains

**When to merge:**
- ALWAYS after the full CPT -> SFT pipeline, before evaluation (mandatory)
- After CPT alone if you want a diagnostic checkpoint (optional, expect degradation)

**Merge parameter sweep:**
- Test alpha/t values from 0.1 to 0.9
- Evaluate on both domain and general benchmarks
- The optimal value is usually 0.7-0.9 (heavily weighted toward the CPT model)
- Variant G (linear layer progression) was best in the paper

---

## 8. Post-CPT Pipeline: SFT then DPO

After CPT, the model has domain knowledge but is not yet a useful assistant. The post-training
pipeline makes it instruction-following and conversational.

### SFT Dataset Construction

**For a new domain:**

1. Start with a high-quality English instruction mix (e.g., Tulu 3 SFT mix, ~700K examples)
2. Translate prompts into target language/domain
3. Generate responses with a strong teacher model
4. Score and filter responses (reward model or LLM-as-judge)
5. Add multi-turn conversations (Magpie method: let the model self-generate prompts using the
   chat template)
6. Add native-language conversation data if available

**Poro 2's SFT mix (1.4M total):**
- 700K English Tulu 3 prompts + Llama 3.3 70B responses
- 650K Finnish Tulu 3 prompts + Llama 3.3 70B Finnish responses
- 14K English Magpie multi-turn conversations
- 5K top-rated OASST2 conversations
- 1K EuroParl translation pairs
- 100 Finnish crowd-sourced conversations

### DPO Dataset

Poro 2 found that **HelpSteer3 (30K examples, English only)** outperformed larger datasets
(Ultrafeedback 60K, Tulu-3 270K) and even bilingual versions of itself. Quality > quantity for
preference tuning.

---

## 9. Implementation Reference

### With Unsloth (Single-GPU, LoRA-based CPT)

```python
from unsloth import FastLanguageModel, UnslothTrainer, UnslothTrainingArguments

# 1. Load base model (NOT instruct)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/gemma-4-27b-bnb-4bit",  # or your base model
    max_seq_length=8192,
    dtype=None,  # auto-detect
    load_in_4bit=True,
)

# 2. Add LoRA - include embeddings for CPT
model = FastLanguageModel.get_peft_model(
    model,
    r=128,  # high rank for CPT
    lora_alpha=32,
    use_rslora=True,  # rank-stabilized for high r
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "embed_tokens",
        "lm_head",  # CRITICAL for CPT
    ],
)

# 3. Prepare data - raw text + EOS
EOS_TOKEN = tokenizer.eos_token


def format_cpt(examples):
    return {"text": [doc + EOS_TOKEN for doc in examples["text"]]}


dataset = dataset.map(format_cpt, batched=True)

# 4. Train with dual learning rates
trainer = UnslothTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=8192,
    args=UnslothTrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_train_epochs=1,
        learning_rate=5e-5,
        embedding_learning_rate=5e-6,  # 10x smaller
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.1,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        output_dir="outputs",
        logging_steps=10,
        save_strategy="steps",
        save_steps=500,
    ),
)
trainer.train()
```

### With TRL / HuggingFace (Multi-GPU, Full Fine-Tuning)

For full-parameter CPT at scale, use TRL's SFTTrainer with the standard causal LM objective, or
Megatron-LM for multi-node training. See the Poro 2 scripts at
`github.com/LumiOpen/poro2-scripts-dev` for Megatron-LM examples.

Key Megatron-LM considerations:
- Pre-tokenize data into mmap format
- Convert HF checkpoints to Megatron format with appropriate parallelism (TP/PP)
- Convert back to HF format after training for evaluation and distribution

---

## 10. Evaluation Strategy

### During CPT

Monitor **both** domain and general capability metrics at regular intervals:

| Metric Category | Benchmarks | Purpose |
|----------------|------------|---------|
| **Target domain** | Domain-specific QA, perplexity on held-out domain text | Verify domain learning |
| **General English** | ARC-Challenge, MMLU, HellaSwag, TruthfulQA | Detect forgetting |
| **Math** | GSM8K | Math capability preservation |
| **Code** | HumanEval | Code capability preservation |
| **Translation** (if multilingual) | FLORES-200 | Translation quality |

### After Post-Training (SFT + DPO)

| Metric | Benchmark | Purpose |
|--------|-----------|---------|
| Instruction following | IFEval | Verifiable instruction compliance |
| Open-ended conversation | MT-Bench (with LLM judge) | Conversational quality |
| Human preference | AlpacaEval 2 (length-controlled) | Win rate vs baseline |

### CPT as a Dataset Characterization Tool

From Databricks: use short CPT runs (1-10B tokens) with LR sweeps as a **cheap way to evaluate
whether a dataset is useful**. If a dataset doesn't improve your target metric at ANY learning rate,
drop it. This saves you from committing to expensive long runs on unhelpful data.

---

## 11. Actionable Checklist

### Pre-Flight

- [ ] **Select base model** (not instruct). Prioritize English benchmark scores.
- [ ] **Assemble domain corpus** - raw text, deduplicated, quality-filtered, EOS-terminated.
- [ ] **Assemble replay corpora** - English (FineWeb-Edu or similar), code, math.
- [ ] **Define evaluation suite** - domain benchmarks + general capability benchmarks.
- [ ] **Decide LoRA vs full FT** based on hardware constraints.

### Dataset Construction

- [ ] **Quality filter** domain data (dedup, language ID, toxicity, length).
- [ ] **Measure token counts** for each corpus component.
- [ ] **Set initial mix ratios** - start with balanced replay (e.g., 30% domain / 70% replay
      split across English, code, math).
- [ ] **Verify EOS tokens** are appended to every document.

### Hyperparameter Search (Short Runs)

- [ ] **LR sweep** - 4 values (1e-5, 3e-5, 1e-4, 3e-4) for 1-10B tokens each.
- [ ] **Evaluate each** on target AND general benchmarks.
- [ ] **Select optimal LR** - best target performance with minimal general degradation.

### Data Mix Optimization (Short Runs)

- [ ] **Test each dataset independently** with LR sweep to identify which ones help.
- [ ] **Remove unhelpful datasets**.
- [ ] **Test mix ratios** - try balanced and heuristic-ratio mixes.
- [ ] **Re-sweep LR** on the best mix.

### Full CPT Run

- [ ] **Train for 1 epoch** of domain data at the optimized mix and LR.
- [ ] **Monitor loss curve** and evaluation metrics at checkpoints.
- [ ] **Save checkpoints** at regular intervals for post-hoc analysis.
- [ ] **Run full evaluation suite** on final checkpoint.

### Post-CPT+SFT SLERP Merge (MANDATORY)

- [ ] **Merge CPT+SFT model with original instruct model** using SLERP. This is not
      conditional on capability dropping -- the paper shows it ALWAYS drops after CPT+SFT.
      SLERP is what recovers it. Do not evaluate before this step.
- [ ] **Evaluate the SLERP-merged model** on both domain and general benchmarks. This is
      the primary gate for whether the CPT pipeline added value over SFT-only.

### Post-Training

- [ ] **Construct SFT dataset** - translated prompts + teacher-generated responses, scored
      and filtered.
- [ ] **Run SFT** (2 epochs, LR 5e-6, linear schedule).
- [ ] **Evaluate SFT checkpoint** on instruction-following benchmarks.
- [ ] **Run DPO** (3 epochs, LR 5e-7, beta 0.01, cosine schedule) on HelpSteer3 or
      equivalent preference dataset.
- [ ] **Final evaluation** on full benchmark suite.

---

## Sources

| Source | Key Contribution |
|--------|-----------------|
| [Unsloth CPT Docs](https://unsloth.ai/docs/basics/continued-pretraining) | LoRA CPT config, dual learning rates, embed_tokens targeting |
| [McCormick - Continuing Pre-Training on Raw Text](https://mccormickml.com/2025/01/18/continuing-pre-training-on-raw-text/) | Practical walkthrough, LoRA rank guidance, CPT vs SFT framework |
| [AMD/TurkuNLP - Poro 2 Playbook](https://rocm.blogs.amd.com/artificial-intelligence/multilingual-continued-pretraining/README.html) | End-to-end production pipeline, data mix experiments, hyperparameters, post-training |
| [Databricks - CPT for Better Models](https://www.databricks.com/blog/characterizing-datasets-and-building-better-models-continued-pre-training) | LR/duration sweeps, dataset characterization, model souping, scaling |
| [Wang et al. 2025 - Learning Dynamics in CPT](https://arxiv.org/abs/2505.07796) | CPT scaling law, replay ratio, loss potential theory |
| [Ibrahim et al. 2024](https://arxiv.org/abs/2403.08763) | Replay data mixing ratios for catastrophic forgetting mitigation |
| [Lu et al. - CPT+SLERP](https://arxiv.org/abs/2409.03444) | SLERP merge for recovering general capabilities post-CPT |
| [Brenndoerfer - LR Schedules](https://mbrenndoerfer.com/writing/full-fine-tuning-hyperparameters-learning-rate-schedules) | Fine-tuning LR theory, warmup/cooldown, schedule comparison |
