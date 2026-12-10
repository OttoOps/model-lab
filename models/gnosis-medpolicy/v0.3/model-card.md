---
license: apache-2.0
base_model:
  - google/gemma-4-12B-it
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
tags:
  - gnosis
  - rlm
  - recursive-language-model
  - medical-policy
  - dpo
  - slerp
  - gemma4
---

# Gnosis-MedPolicy-12B

**Gnosis** is a family of custom models trained to operate in the **RLM (Recursive Language Model)
pattern** inside the [prehend](https://github.com/potto007/prehend) harness: long context is offloaded
into a variable in a REPL and the model writes programs that slice, search, and recursively query it
instead of attending over it directly. **Gnosis-MedPolicy** is the medical-policy / billing
decomposition specialty.

This repo's current release is **`v0.3`** (tag). Address a specific version with
`revision="v0.3"`.

## What v0.3 is

`v0.3` reduces confabulation / improves retrieval-grounded answering on offloaded-corpus
needle-in-a-haystack (NIAH) tasks **without** regressing real-ICD performance or Python-syntax
validity. Lineage:

```
google/gemma-4-12B-it  ->  (SFT)  v13  ->  (KTO, rendered-prompt fix)  0.2  ->  (on-policy DPO + SLERP)  0.3
```

`v0.3` = `0.2` + an **84-pair on-policy DPO** step (chosen = grounded trajectory, rejected =
confabulated, mined from the model's own samples over corpus-NIAH tasks), then a **SLERP merge** with
`google/gemma-4-12B-it-qat-q4_0-unquantized` (variant-g per-layer schedule) to recover instruct /
tool-use behavior. This is the `late` candidate (final DPO adapter), chosen over an earlier-epoch
candidate for its better real-ICD score and far lower output-degradation rate.

## Evaluation (full held-out, baseline arm, prehend RLM harness on vLLM)

Eval set: 200 fresh synthetic corpus-NIAH tasks (needle codes disjoint from training) + 40 real
ICD-10 tasks. `grounded_correct` = grounded **and** exact-label-correct. Counts are correct/scored.

| Metric | 0.2 (prior) | **v0.3 (this model)** |
|---|---|---|
| Synthetic grounded-correct | 29/199 (14.6%) | **43/197 (21.8%)** |
| Synthetic tool-misuse (code_err) | 21 | **14** |
| Synthetic degraded-trajectories | - | **2.5%** |
| ICD-10 grounded-correct | 3/40 (7.5%) | **7/40 (17.5%)** |
| ICD-10 grounding-rate | 17.5% | **35.0%** |

**Honest read:** the synthetic gain (+7.3pp) is ~1.9 SE (marginal); the 84-pair on-policy DPO is what
lifted it above 0.2's sub-significant gain. The ICD-10 gain (grounding-rate doubled) is small-n (n=40),
so directional rather than individually significant, but it is a consistent *further* reversal of the
0.1 over-grounding regression, not a return of it. Tool-misuse drops again, consistent with the
SLERP-with-QAT recovering instruct behavior. Absolute grounded-correct remains modest; confabulation
is still the dominant failure mode.

## This repo & quantizations

This repo holds the **full-precision (bf16) weights** (`Gemma4ForConditionalGeneration`). Quantized
builds live in **separate per-format repos** (the standard HF layout):

| Repo | Format | Use |
|---|---|---|
| **`gnosis-lm/Gnosis-MedPolicy-12B`** (here) | bf16 safetensors | canonical weights; load with `transformers`, re-quantize from here |
| [`gnosis-lm/Gnosis-MedPolicy-12B-W4A16`](https://huggingface.co/gnosis-lm/Gnosis-MedPolicy-12B-W4A16) | W4A16 compressed-tensors (g32, symmetric int4, Google-exact) | vLLM serving (~8GB); the quant served on our inference server as `gnosis-medpolicy` |
| [`gnosis-lm/Gnosis-MedPolicy-12B-GGUF`](https://huggingface.co/gnosis-lm/Gnosis-MedPolicy-12B-GGUF) | GGUF Q4_0 + Q8_0 | llama.cpp / LM Studio / Ollama |

### Load (transformers, full precision)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
m = AutoModelForCausalLM.from_pretrained("gnosis-lm/Gnosis-MedPolicy-12B", revision="v0.3")
tok = AutoTokenizer.from_pretrained("gnosis-lm/Gnosis-MedPolicy-12B", revision="v0.3")
```

### Serve the W4A16 quant (vLLM)

gemma-4's heterogeneous head dims require the TRITON_ATTN backend; fp8 KV is recommended.

```bash
vllm serve gnosis-lm/Gnosis-MedPolicy-12B-W4A16 --revision v0.3 \
  --quantization compressed-tensors --kv-cache-dtype fp8_e4m3 \
  --attention-config '{"backend":"TRITON_ATTN"}' --max-model-len 65536
```

## Intended use & limitations

Built to run as the inference/orchestrator inside the prehend RLM harness over offloaded long context;
it is not a general chat model and is evaluated on retrieval-grounded decomposition. Absolute
grounded-correct is still modest and confabulation remains the dominant failure mode. Eval used the
`baseline` arm only (no retrieval-steering); arm ranking is known to invert between synthetic and real
ICD tasks. Medical outputs are research artifacts, not clinical or billing advice.

## License

`apache-2.0`, inherited from the `google/gemma-4` lineage (the Gemma 4 family is released under
Apache-2.0).

## Citation / provenance

Trained with the [model-lab](https://github.com/potto007/model-lab) stack; evaluated with
[prehend](https://github.com/potto007/prehend). Family naming and packaging convention: org
`gnosis-lm`, one repo per specialty+size, version as a git tag.
