# Weights lab: research survey

Date: 2026-12-09. Part of the weights-lab epic.

This survey covers published papers and GitHub projects on improving a quantized model with targeted weight edits, read against one setup: Qwen4-35B-A3B as Unsloth's UD-Q4_K_XL GGUF, served by our llama.cpp fork, with the BF16 checkpoint as the teacher. It covers the eight Scope topics of the survey's brief, one section each, and ends with the questions the design ADR has to settle. It makes no design decisions. The ADR records those.

The seed leads in the survey's brief came from memory. Each one was checked against its primary source: the arXiv abstract page or PDF, the official repository, or official docs. Facts about llama.cpp come from the fork at `qwen4-speed`, commit [`8e0ada4d3`][fork], read without building or running anything. No GPU was used and no model was loaded. Every arXiv id cited here was checked against arXiv's own metadata on 2026-12-09, and all 83 resolve to the titles given.

This survey builds on two files in this folder and does not repeat them:
- [`sources-methods.md`](sources-methods.md) covers the statistics, the three 2025-2026 papers on quantization and reasoning, and the llama.cpp tool facts.
- [`sources-suites.md`](sources-suites.md) covers the model card, Unsloth's quants and published KLD, and the eval suites.

## Status key

Every claim carries one of four tags, as in the files above:
- **VERIFIED** means it was read in the primary source. "Abstract" after the tag means only the abstract was read.
- **NOT FOUND** means it was looked for and not found.
- **CONFLICTING** means the sources disagree. Both sides are given.
- **DERIVED** means it is our inference from verified facts, and the basis is stated.

## Two baseline facts that apply to every section

These come from the weights-lab epic and the logs in [`baseline-kld/`](baseline-kld/).

1. **PPL cannot tell the quant from BF16.** On wikitext-2 at c=512 over 100 chunks, UD-Q4_K_XL has a PPL ratio of 1.000086 against BF16, while its mean KLD is 0.0443 and its top token matches BF16 at 91.5% of positions ([`udxl.log`](baseline-kld/udxl.log)). So a method whose evidence is PPL alone tells us little here. This survey weights KLD, flips and task accuracy over PPL, and says which metrics each paper reports.
2. **Traces run to 200k+ tokens at temperature 1.0** with top_k 20 and top_p 0.95. For each method, the survey says whether it still works at that length and why. Where the source does not say, the answer is DERIVED.

The KLD tail matters for topic 5. The same log gives a median KLD of 0.0153, a 99.9th percentile of 1.76 and a maximum of 5.38, over 25,500 scored positions.

## Summary of findings

1. **Almost all of the quant's 4-bit error sits in the routed experts.** In UD-Q4_K_XL, every attention, Gated DeltaNet, shared-expert and gated-residual matrix is Q8_0 or wider, the router is F32, and the routed-expert tensors are 88.8% of the bytes in shard 1. Their gate and up projections are Q4_K in layers 0-23 and Q5_K after, and their down projections are Q5_K in layers 0-15 and Q6_K after. [DERIVED, from the GGUF header; section 6.1]
2. **llama.cpp's quantizer has no error feedback.** It fits each 256-weight super-block on its own, weighted by a diagonal importance matrix. GPTQ-style feedback written into K-quant blocks keeps the file a plain GGUF and has been done three times, but the one MoE result is small: on a 35B-A3B MoE it took KLD from 0.0183 to 0.0167. [VERIFIED; section 1]
3. **Low-rank corrections are the only published repair that leaves the existing GGUF bytes untouched.** The fork can run one today as a LoRA adapter on any matmul, the routed experts included. A merge back into the base writes F16, so the correction stays a separate file. [VERIFIED; sections 1 and 7]
4. **Teacher-forced KL can improve while free-running behaviour gets worse.** On Qwen3.6-35B-A3B, a recipe that cut KL on reference traces by 30% raised length-limit cutoffs from 3 to 12 of 191 answers. [VERIFIED; section 3]
5. **Ending the reasoning depends on a few experts.** On Qwen3.6-35B-A3B, about 2% of routed experts fire at 80% or more of the positions just before `</think>`, and blocking them in BF16 drops GPQA termination from 98.0% to 60%. [VERIFIED; sections 3 and 6]
6. **No source studies quantized reasoning traces anywhere near 200k tokens.** The longest budgets found are 100K and 81,920 tokens, and most work stops at 16k-32k. [NOT FOUND; section 4]
7. **At 4 bits, expect longer traces before broken ones.** Mild compression rescales the token budget by 0.76x-1.25x, and loops, when they come, start late: median onset 4k-12k tokens. Temperature 1.0 cuts verbatim loops and leaves excess length. [VERIFIED; section 4]
8. **The positions that decide a trace are a few percent of tokens, and the mean hides them.** On the wikitext baseline, the top 10% of positions carry at least 39.5% of total KLD. Resampling methods that find these positions cost 1e9-1e12 tokens per 200k trace, while teacher-forced KL costs one BF16 prefill. [VERIFIED and DERIVED; section 5]
9. **Gated DeltaNet weight error plateaus up to 32K tokens and is already at Q8_0 here.** The only direct study measured recurrent-state error at 12.96% at token 256 and 12.31% at token 32,768. [VERIFIED; section 6]
10. **Only HF transformers 5.26.0 or later can load Qwen4-35B-A3B, and only the BF16 weights.** TransformerLens cannot load it, nnsight can through transformers only, and nothing on the HF side reads the GGUF. The 113.6 GB checkpoint does not fit this machine's 61 GiB RAM plus 32 GB VRAM. Trace capture from the quant needs a new tool in the fork. [VERIFIED and DERIVED; section 8]

---

## 1. Quantization error compensation

The question for the lab is which of these methods can edit a fixed GGUF K-quant, and which need a different format or runtime.

### 1.0 What llama.cpp's K-quant quantizer does

- **Q4_K with an importance matrix** ([`quantize_row_q4_K_impl`][q4k-impl]). Each 32-weight sub-block gets per-weight weights `qw[l] * sqrt(sigma2 + x[l]^2)`, where `qw` is the imatrix value for that input column and `sigma2 = 2*sum(x^2)/256` over the super-block. `make_qkx3_quants` tries 37 candidate scales, refits scale and min by weighted least squares for each, and keeps the lowest weighted error. `make_qp_quants` then rounds the eight sub-block scales and mins to 6 bits. [VERIFIED]
- **The imatrix is diagonal.** `llama-imatrix` accumulates `x[j]^2` per input column ([imatrix.cpp][imatrix-acc]), per expert for MoE tensors. That is the diagonal of GPTQ's Hessian `2XX^T`. Kawrakow's PR that added it says so: "we can greatly simplify things by computing just the diagonal elements" ([llama.cpp #4861][pr4861]). [VERIFIED]
- **There is no error feedback.** Each super-block is solved independently, and rounding error never moves to columns not yet quantized. A search of the fork for `gptq` and `hessian` finds only the converter that imports GPTQ checkpoints. No upstream PR adds GPTQ-style feedback. [VERIFIED for the fork; NOT FOUND upstream]

### 1.1 Methods

| Method | Source | Works on the fixed GGUF without re-quantizing? | Expressible in this fork | Metrics in the paper | MoE result | Status |
|---|---|---|---|---|---|---|
| OBQ | [arXiv 2208.11580][obc] | No | Too slow at LLM scale, cubic cost | Vision and BERT accuracy | No | VERIFIED |
| GPTQ | [arXiv 2210.17323][gptq] | No, it re-quantizes whole tensors to the same type and size | Yes, on the K-quant grid | PPL, zero-shot | Through MoEQuant and the three GGUF projects below | VERIFIED |
| AWQ | [arXiv 2306.00978][awq] | No | Folded into norms, constrained in MoE | PPL, GSM8K, MBPP | Mixtral PPL | VERIFIED |
| SpQR | [arXiv 2306.03078][spqr] | No | No: GGUF has no sparse fp16 outlier type | PPL, zero-shot | No | VERIFIED |
| QuIP# | [arXiv 2402.04396][quipsharp] | No | No: E8 lattice and Hadamard input | PPL, zero-shot | Mixtral 2-bit | VERIFIED |
| AQLM | [arXiv 2401.06118][aqlm] | No | No: additive codebooks | PPL, zero-shot | Mixtral 2-bit | VERIFIED |
| PV-tuning | [arXiv 2405.14852][pvtuning] | Yes for the continuous step | Yes if codes stay on the K-quant grid | PPL, zero-shot; KL is the training loss | No | VERIFIED |
| ZeroQuant-V2 LoRC | [arXiv 2303.08302][zqv2] | Yes | As a LoRA GGUF | PPL | No | VERIFIED |
| LoftQ | [arXiv 2310.08659][loftq] | Only with one iteration, where it equals LoRC | As a LoRA GGUF | Fine-tuned tasks, GSM8K | No | VERIFIED |
| LQER and L2QER | [arXiv 2402.02446][lqer] | Yes | As a LoRA GGUF | PPL, zero-shot | No | VERIFIED |
| QERA | [arXiv 2410.06040][qera] | Yes | As a LoRA GGUF | PPL, MMLU, BBH, GSM8K | No | VERIFIED |
| CALDERA | [arXiv 2405.18886][caldera] | No | No as published | PPL, zero-shot | No | VERIFIED |
| EoRA | [arXiv 2410.21271][eora] | Yes | As a LoRA GGUF | ARC-C, MathQA, GSM8K, MMLU | No | VERIFIED |
| MiLo | [arXiv 2504.02658][milo] | Partly | As a LoRA GGUF with Q8_0 factors | PPL, MMLU | Mixtral, DeepSeek-MoE | VERIFIED |
| MoEQuant | [arXiv 2505.03804][moequant] | No | Yes, it is GPTQ or AWQ | PPL, GSM8K, HumanEval | Three MoEs | VERIFIED |
| GPTAQ, QEP | [arXiv 2504.02692][gptaq], [arXiv 2504.09629][qep] | No | Same as GPTQ | Not read past the abstracts | Not read | VERIFIED, abstract |
| AutoRound | [arXiv 2309.05516][autoround], [repo][autoround-repo] | No | Native GGUF export | No GGUF accuracy numbers | Tooling only | VERIFIED |

Notes on the methods that matter most here:

- **GPTQ** propagates each column's rounding error to the remaining columns through the inverse Hessian, calibrated on C4 with 128 segments of 2048 tokens ([GPTQ §3-5][gptq]). It is "compatible with essentially any choice of quantization grid". [VERIFIED] The K-quant block grid runs along the input dimension, which is the axis GPTQ walks, so GPTQ maps onto Q4_K by running llama.cpp's own scale fit on each 256-column super-block as the walk reaches it, then quantizing those columns against that grid. [DERIVED, from GPTQ §4-5 and the code in 1.0] Two published results bear on calibration: switching GPTQ's calibration from WikiText2 to math reasoning text gave +9.8% average accuracy on reasoning benchmarks ([sources-methods.md 7a](sources-methods.md)), and GPTQ inflated reasoning tokens by only 3.7% on Qwen3-30B-A3B at INT4, against 43.0% for RTN ([sources-methods.md 7c](sources-methods.md)). [VERIFIED]
- **PV-tuning** alternates a continuous step, backprop on scales and other unquantized parameters, with a discrete step on the codes, and minimizes "Kullback-Leibler divergence" to the unquantized model ([PV-tuning §3, App. K][pvtuning]). It is the closest published frame for editing a GGUF against the BF16 teacher. For Q4_K, the continuous parameters are the fp16 `d` and `dmin` per super-block plus norms and biases, and the discrete ones are the 4-bit codes and the 6-bit sub-block scales and mins. [VERIFIED for the method; DERIVED for the Q4_K mapping] Its venue was NOT FOUND on the arXiv page.
- **The low-rank family** fits a correction to `W - W_quant` with the quantized weight held fixed. LoRC is a plain SVD of the weight error ([ZeroQuant-V2 §5][zqv2]). L2QER scales the error by activation magnitudes first ([LQER Eq. 10-12][lqer]); L2QER is a variant inside the LQER paper. QERA argues that minimizing weight error "does not guarantee a reduced model output error" and gives the closed-form fix using the input autocorrelation `R = E[x^T x]` ([QERA Thm. 1-2][qera]). EoRA projects the error into the eigenspace of the activation covariance and reports, for LLaMA3-8B at 3 bits with rank 128, GSM8K going from 0.45 to 11.90 and MathQA from 22.37 to 29.11 ([EoRA][eora]). [VERIFIED] L2QER's diagonal scale is the square root of what `llama-imatrix` already stores, so it needs no new collector. QERA's exact form and EoRA need a full covariance per tensor; collected per expert in fp32 for the gate and up inputs, that is about 160 GiB. [DERIVED]
- **MoEQuant** fixes two MoE problems: experts that see too few calibration tokens, by having the model generate its own balanced calibration text, and token weighting, by weighting each token's Hessian contribution by its gate score ([MoEQuant][moequant]). On 4-bit Mixtral, GSM8K goes FP 65.88, GPTQ 57.92, MoEQuant++ 61.79. It also shows GPTQ winning WikiText-2 PPL while losing C4 PPL and HumanEval, a direct case of PPL ranking methods wrongly. [VERIFIED] **CONFLICTING:** the abstract claims "more than 10 points accuracy gain in the HumanEval for DeepSeekMoE-16B under 4-bit", while Table 1 shows 22.56 to 25.00 against GPTQ.
- **AutoRound** has a torch emulation of the Q4_K and Q5_K layout (`int_asym_dq` in [`auto_round/data_type/gguf.py`][autoround-repo]) and exports GGUF. It is the only maintained tool found that tunes K-quant codes and ranges with gradients. It starts from HF weights, and end-to-end export for Qwen4 was NOT FOUND. [VERIFIED]

### 1.2 Error feedback written into GGUF K-quants

Three projects have done what section 1.0 says llama.cpp does not:

- **inference.rs PR #1027** ([PR][infrs1027], merged 2026-11-20) collects `X^T X` per linear layer and quantizes "in column blocks, each block's error carried onto the columns not yet quantized", using each type's own quantizer. "The output stays an ordinary GGUF; only which bytes are chosen changes." On Qwen3.6-35B-A3B, KLD was 0.01672 with feedback, 0.01718 with the same Hessians and no feedback, and 0.01829 for Unsloth's imatrix GGUF. On a dense 2B model the same method cut KLD by 60-64%. The author names "the gate/up experts' pooled Hessians" as the suspect for the smaller MoE gain. [VERIFIED; calibration size not given]
- **dfed24's Qwen2.5-1.5B Q4_K** ([model card][dfed24]) used GPTQ feedback for the codes, then a 300-step KL fine-tune of "the 16-bit super-scales, RMSNorm weights, and attention biases" against the fp16 model "with the 4-bit codes held fixed". Against bartowski's Q4_K_M at nearly the same size, wiki KL went from 0.0287 to 0.0242 and top-1 agreement from 90.61% to 92.31%. [VERIFIED as the author's claims] The second step edits only the fp16 fields of an existing GGUF, so it applies to our fixed file. [DERIVED]
- **cmod's Qwen4-35B-A3B-Unbound GGUF** ([model card][cmod]) uses per-expert Hessians shrunk toward a shared prior for experts with few routed tokens, extra compensation on `down_proj` for those experts, and "full Cholesky error-feedback quantization on `output.weight`". It reports KLD 0.0360 for its HQ4_K_XL against its own BF16. The base model is an abliterated and fine-tuned Qwen4, its calibration data is not named, and its KLD is measured on different text than ours, so the number does not compare with our 0.0443. [VERIFIED as the author's claims]

### 1.3 At 200k+ tokens, temperature 1.0

Every method in this section produces static weights or a static adapter, so none adds cost that grows with trace length. A LoRA adds two small matmuls per targeted weight per token. [DERIVED] The open problem is coverage. Every paper calibrates at 512-8192 tokens, so none samples late-trace states, long-range Gated DeltaNet state or the `</think>` decision. GPTQ's Hessian and QERA's covariance are running sums, so calibrating on teacher-forced 200k-token traces costs time and no extra memory. [DERIVED] No paper here reports KLD on reasoning traces or any result past 8k tokens. [NOT FOUND]

---

## 2. Locate-then-edit

The question for the lab is how to find where the quant's output first departs from BF16, and whether any editing method from interpretability work fits our edit types.

Every method below swaps activations between two runs, so both runs must see the same token at every position. At temperature 1.0, two free-sampled traces part ways at the first token they sample differently. So at 200k tokens the protocol is to sample one trace, then run both models teacher-forced on its tokens. Lotfi et al. measure KL "under identical prefixes" the same way ([sources-methods.md 7b](sources-methods.md)). [DERIVED]

| Method | Source | What it localizes | Cost | At 200k tokens | Status |
|---|---|---|---|---|---|
| Causal tracing | [Meng et al., arXiv 2202.05262][rome] | Token and layer, by restoring clean states into a noised run | One forward per site and noise sample, about 10 samples per prompt | No as a full sweep: 200k positions x 40 layers is 8M forwards of a 200k context | VERIFIED |
| ROME | [arXiv 2202.05262][rome] | Writes one fact into one MLP with a rank-one update | Closed form | Length-independent, but the wrong target | VERIFIED |
| MEMIT | [arXiv 2210.07229][memit] | Thousands of facts across a layer range, by covariance-weighted least squares | Closed form | Length-independent, inputs must come from long traces | VERIFIED |
| Activation patching best practice | [Zhang & Nanda, arXiv 2309.16042][zhangnanda] | Metric and corruption choices | Methodology | Not length-specific | VERIFIED |
| Patching interpretation | [Heimersheim & Nanda, arXiv 2404.15255][heimersheim] | Denoising shows sufficiency, noising shows necessity | Methodology | NOT FOUND in the paper | VERIFIED |
| Attribution patching | [Nanda blog][atp-blog], [Syed et al., arXiv 2310.10348][eap] | All sites at once, by first-order Taylor | Two forwards and one backward | Needs a backward pass through 200k tokens | VERIFIED |
| AtP* | [Kramár et al., arXiv 2403.00745][atpstar] | Same, with fixes for attention saturation and cancellation | About 20 extra backwards for 40 layers | Same obstacle | VERIFIED |
| Logit lens | [nostalgebraist][logitlens] | Per-layer next-token distribution | One unembedding matmul per token per layer | Yes if reduced to KL on the fly | VERIFIED |
| Tuned lens | [Belrose et al., arXiv 2303.08112][tunedlens] | Same, with a trained affine probe per layer | Training under an hour on 8xA40; readout as logit lens | Readout yes; lenses trained on 2048-token chunks | VERIFIED |
| Cross-model patching for quantization | [Chang et al., arXiv 2506.12044][chang] | Module outputs, by patching FP activations into the quantized model | One quantized forward per site | Yes, one site at all positions | VERIFIED |
| Logit lens plus FP patching on 4-bit models | [Zhou et al., arXiv 2604.19884][zhou] | Layer where quantized predictions fall behind | Per site | Single-position patching does not scale | VERIFIED |
| TaCQ | [Xiao et al., arXiv 2504.07389][tacq] | Per-weight score `|∂L/∂W| x |Q(W) - W|`, attribution patching on weights | One backward per calibration example; 138 GB peak for a 32B model | Backward-pass obstacle | VERIFIED |
| MoEEdit | [arXiv 2602.10965][moeedit] | Expert edits projected so router inputs do not change | Not read | Not read | VERIFIED, abstract |

Findings that bear on the lab:

- **Chang et al. is the closest prior work, and its main result is a warning.** Patching full-precision MLP-down outputs into the upper half of a 3-bit model brings the PPL gap "below 0.5 across all LLMs". Restoring the last 7 layers' weights of Mistral-12B to 16 bits moves PPL only from 8.67 to 8.05, against 5.60 for full precision ([Chang et al. §6][chang]). Activation patching shows where accumulated error becomes visible. Choosing which tensor to edit needs the weight-side test as well: dequantize one tensor group, or quantize one, and measure KL. [VERIFIED; the edit-choice conclusion is DERIVED] Chang et al. used dense models only, at 512 and 2048 tokens, with no GGUF.
- **Heimersheim and Nanda give the reading rule.** Patching the residual stream at a late layer "restores" everything because it overwrites all upstream error ([§3.1][heimersheim]). Patch module outputs, which the fork names `hc_mixed` and `ffn_out`, instead of the residual. [VERIFIED for the rule; DERIVED for the tensor names, from the fork's [`qwen4exp.cpp`][hc]]
- **TaCQ turns attribution patching into a quantization score.** Summed over a K-quant block, `∂L/∂W · (Q(W) - W)` is a first-order estimate of how much that block's rounding moves the loss, which is the ranking that block scale edits need ([TaCQ][tacq]). [DERIVED] It needs gradients at the quantized weights, and llama.cpp has no backward pass, so it needs a PyTorch copy of the dequantized model. [DERIVED]
- **ROME and MEMIT fix facts, and our defect is a spread-out drift.** Mean KLD is 0.044, with peaks on "Wait" and "But" ([sources-methods.md 7b](sources-methods.md)), and there is no single key to edit. MEMIT's solver `Δ = R K^T (C₀ + K K^T)^-1` ([MEMIT Eq. 14][memit]) is still useful. With the residuals R taken against BF16 outputs, it is a ridge-regularized, covariance-weighted correction of quantization error, which is the error-compensation problem of section 1. [VERIFIED for the formula; DERIVED for the use] The seed lead said MEMIT's covariance comes from Wikipedia. It comes from Wikitext, and ROME's comes from Wikipedia.
- **The gated residual changes the lens.** The fork's Qwen4 graph keeps four parallel residual streams, mixes them with an input-dependent sigmoid gate before each block, and uses a gated mixer as the output norm, with no separate final norm ([`qwen4exp.cpp` lines 370-606][hc]). A logit lens has to read through that head mixer, which was trained only on the last layer's stream statistics. Comparing BF16 and the quant at the same layer through the same readout is still valid as a relative signal. [VERIFIED for the code; DERIVED for the lens] Each token's residual is 4 x 2048 = 8192 values, which affects capture size in section 7.
- **Gaps.** No paper applies patching or attribution to quantization error in an MoE model, a GGUF K-quant, a hybrid linear-attention model, or a context longer than 2048 tokens. [NOT FOUND]

---

## 3. The full-precision model as teacher

The question for the lab is what signal from the BF16 model should guide edits, and what current tools already use.

- **The imatrix is a second-moment statistic of activations.** It is the mean `x^2` per input column, used as weights in each block's local fit ([llama.cpp #4861][pr4861], [code][imatrix-acc]). It never looks at the model output, so it carries no signal about termination or looping. It averages over tokens, so a rare deciding position such as the one before `</think>` gets almost no weight. Batches under 16 tokens are skipped. [VERIFIED for the code; DERIVED for the consequences]
- **`--target-bpw` is upstream llama.cpp and uses a weight-space proxy.** [PR #15550][pr15550] by Ed Addario, merged 2026-11-23, picks per-tensor types by Lagrangian relaxation over an error estimated from sampled rows weighted by the imatrix ([llama-quant.cpp][target-bpw-err]). The PR lists its own limit: "The process minimizes a per-tensor estimated error computed from sampled rows, not actual perplexity or divergence of output distributions." It reports matching or beating standard mixes on KLD "in 93% of cases" over 238 tests. [VERIFIED] `sources-methods.md` item 11 calls these flags fork extras, which is wrong.
- **Unsloth's selection aims at KLD, and the algorithm is unpublished.** Its Dynamic 2.0 page states the goal: "reduce the mean KL Divergence whilst increasing the disk space" ([Dynamic 3.0 page][unsloth-d3]). The 3.1 page names a "V3.1 (preview) algorithm" with no criterion ([Dynamic 3.1 page][unsloth-d31]). Unsloth warns of looping only below UD-Q2_K_XL and in the IQ1 and IQ2 Qwen4 quants ([Qwen4 guide][unsloth-qwen4]). [VERIFIED] So the shipped mix carries no evidence about 200k-token free-running behaviour. [DERIVED]
- **EvoPress searches per-layer types with KL as the fitness.** It shows that a lower sum of per-layer errors does not imply a better model, and that 64K tokens of calibration are enough to rank candidates. On Llama-3-8B at 3 bits average, WikiText-2 PPL is 12.19 uniform, 29.00 for an error-based dynamic program, and 7.49 for EvoPress ([arXiv 2410.14649][evopress]). It maps onto `llama-quantize --tensor-type`, and its result warns against trusting a local-error allocator such as `--target-bpw`. [VERIFIED; mapping DERIVED]
- **QDA is the most reusable design, and it shows teacher-forced KL missing a failure.** It scores candidates by KL to BF16 on held-out reasoning traces, keeps only the teacher's top 128 tokens plus one residual bucket, which measured 0-0.4% below full KL, and runs long generations on promising candidates "to catch failures such as repetition loops". On Qwen3.6-35B-A3B at W4A16, GPTQ calibrated on self-generated data "lowered the KL by 30%", and in the long-generation check "cut off 12 of 191 answers at the length limit, against 3 for the original model" ([arXiv 2611.23388 §4.3][qda]). KL ordered 82% of checkpoint pairs as accuracy did, against 73% for layer-wise error. Its final recipe ends with "two rounds of 200 steps of scale distillation". [VERIFIED] The top-k cache costs about 1 KiB per position, so about 0.2 GB per 200k-token trace. [DERIVED]
- **RTAQ finds termination in about 2% of experts.** On Qwen3.6-35B-A3B it collects BF16 generations, takes the position before `</think>`, and marks experts active there at least 80% of the time ([arXiv 2611.37751][rtaq]). With budgets of 100K tokens on LiveCodeBench and 70K on GPQA-Diamond:

  | Method | Bits | LCB accuracy | LCB terminated | LCB loops | GPQA terminated | GPQA loops |
  |---|---|---|---|---|---|---|
  | BF16 | 16 | 77.6% | 97.2% | 1.5% | 98.7% | 0.7% |
  | GPTQ | 2.25 | 50.1% | 75.3% | 23.2% | 87.5% | 12.5% |
  | RTAQ | 2.022 | 70.2% | 90.1% | 9.4% | 95.1% | 4.7% |

  Holding those experts at higher precision beat random and Fisher-selected sets (exact McNemar p < 1e-3) but not routing-frequency selection (p = 0.06). Blocking routing to them in BF16 dropped GPQA termination from 98.0% to 60%. "A large share of the remaining errors (up to 47% for GPTQ) come from reasoning traces that never close." [VERIFIED] RTAQ works near 2 bits, and the effect at 4.5 bits is unmeasured. Its sampling temperature was NOT FOUND in the text.
- **On-policy work names exposure bias.** Training on fixed prefixes misses "quantization-induced deviations [that] compound along the model's own autoregressive trajectories" ([arXiv 2609.26708][opd]). OnQ reports low-bit students that "often fail to terminate within a token budget that suffices for the full-precision model", with teacher-student misalignment concentrated "at high-entropy prefixes" ([arXiv 2610.29378][onq]). [VERIFIED] The edit-compatible form is BF16 scoring prefixes the quant generated, with no gradient training. [DERIVED]
- **Scale-only tuning against the teacher has precedent.** EfficientQAT trains "only the quantization parameters (step sizes) end-to-end" in its second stage ([arXiv 2407.11062][efficientqat], abstract). TesseraQ tunes rounding and dequantization scales on block outputs and takes LLaMA-2-7B W2A16 WikiText-2 PPL from 14.65 to 6.82 ([arXiv 2410.19103][tesseraq], abstract). BitDistiller mixes forward and reverse KL by the teacher's confidence ([arXiv 2402.10631][bitdistiller] Eq. 5). [VERIFIED] OmniQuant ([arXiv 2308.13137][omniquant]) and BRECQ ([arXiv 2102.05426][brecq]) are the block-reconstruction ancestors, read for method only. [VERIFIED]
- **Published work on quantization hurting reasoning,** beyond the three papers in [sources-methods.md 7](sources-methods.md):
  - Li et al. report AWQ and GPTQ costing up to 32.39% accuracy on Llama-3 math reasoning ([arXiv 2501.03035][qmr1]), and in a follow-up that "the first vulnerable step flipping" cascades, with 332 curated examples recovering 4-bit math reasoning ([arXiv 2505.11574][qmr2]). Both use small models without long thinking. [VERIFIED, abstract]
  - A systematic study of QAT for reasoning finds distillation "a robust objective" and 4-bit group-128 weights "near-lossless", with generation capped at 32,768 tokens ([arXiv 2601.14888][rqat]). [VERIFIED, abstract]
  - The Qwen3 quantization study ([arXiv 2505.02214][qwen3q]) tests PPL and short tasks only, with no thinking-mode reasoning. [VERIFIED]
  - Seed corrections: no paper named "QuantR1" or "Q-R1" exists [NOT FOUND]. "Accurate LoRA-finetuning quantization via KD" is IR-QLoRA ([arXiv 2402.05445][irqlora]), and its abstract describes information retention with no distillation. [VERIFIED]

---

## 4. Long reasoning traces

The question for the lab is how quantization changes chain-of-thought length and quality, including stopping too early and never stopping.

- **The best single source is Felicio 2026** ([arXiv 2612.11997][felicio]), on Qwen3 1.7B-14B in thinking mode and two other reasoning models, at temperature 0.6 with a 16,384-token budget and paired bootstrap intervals. [VERIFIED for every point below]
  - "Severe compression (3-bit weights or 50% sparsity) raises non-termination in 48 of 49 combinations."
  - "Mild compression mainly rescales the budget axis": accuracy fits `acc_Q(b) ≈ α acc_D(b/κ)`, with α from 0.84 to 1.01 and κ from 0.76 to 1.25 for mild Qwen3 variants. The author says this is consistent with both Liu et al. and Lotfi et al., which settles the CONFLICTING length results in [sources-methods.md 7](sources-methods.md).
  - "Loops mostly begin late (median onsets 4k-12k tokens, against a dense median length of 3.8k)", and the hazard of entering a loop rises along the trace.
  - "Compressed models start loops from states that the dense model leaves." Compression does not make repetition more self-reinforcing.
  - The dense model is insensitive to temperature from 0.3 to 1.3. Wanda-50% scores 0.27, 0.43 and 0.58 at 0.3, 0.6 and 1.0.
  - Real llama.cpp kernels reproduce the simulated results in six formats of Qwen3-4B and 1.7B. Only Q2_K and IQ1_S appear in the table read, so no Q4_K result is confirmed.
  - It gives a causal loop detector: the last 2,048 tokens match a shift of themselves by some period of 1024 or less on at least 90% of positions, checked every 256 tokens from 3,072 on. It fires about 1.8k tokens after onset, fires on at most 0.16% of traces that would have ended correctly, and costs 1.9 ms of CPU per check.
- **Termination delay without loops.** On Qwen3.6-27B at W4A4, all 9 truncated GPQA responses had `<|im_end|>` ranked beyond 20, against rank 1 on naturally ending responses, and "prolonged reasoning does not necessarily take the form of a repetition loop" ([Fan et al., arXiv 2612.12635][fan]). BF16 closed thinking on 198 of 198 and W4A4 on 190, with mean tokens 7,068 against 9,924. [VERIFIED] At top_k 20, a terminator pushed below rank 20 cannot be sampled at all. [DERIVED]
- **Temperature helps loops and leaves length.** Pipis et al. find "looping is common at low temperature" and that higher temperature "does not fix the errors in learning, so generations remain much longer than necessary" ([arXiv 2512.12895][pipis]). Alimaskina et al. find at 2 bits that "temperature can improve borderline regimes, but it does not by itself fix severe low-bit collapse", and loop rate correlates with accuracy loss at Pearson -0.85 ([arXiv 2606.02011][alimaskina]). [VERIFIED] At our temperature of 1.0, the expected 200k failure is a long trace with no loop and no `</think>`. [DERIVED]
- **Most budget hits in unquantized models are loops.** SEER reports 86.4% of code-generation truncations as loops under a 16K budget ([arXiv 2509.14093][seer]). Felicio finds GPTQ at 3 bits produces mostly long traces without loops, so the loop share alone cannot attribute truncations to quantization. [VERIFIED; comparison DERIVED]
- **Long inputs.** Mekala et al. find that 8-bit quantization loses about 0.8% at 64K+ input tokens, while 4-bit methods lose up to 59% on long-context inputs, depending on method, model and task ([arXiv 2505.20276][mekala], abstract). These are long inputs, and the paper tests no generated traces. [VERIFIED]
- **Other detectors.** Pipis et al. flag any 30-gram seen 20 times; Alimaskina et al. flag any 20-gram seen 4 times in a 1,024-token window; Word Salad Chopper flags `\n\n`-separated chunks whose embeddings have cosine 0.99 or more with an earlier chunk ([arXiv 2511.00536][wsc]). [VERIFIED] A whole-trace n-gram count gets more permissive as a trace grows, so windowed detectors suit 200k traces. [DERIVED]
- **Nothing covers 200k tokens.** [NOT FOUND]

  | Source | Longest budget | Temperature |
  |---|---|---|
  | RTAQ | 100K on LCB, 70K on GPQA | NOT FOUND |
  | QDA | 81,920 | Model card settings; 1.0 for GLM |
  | Liu et al. ([sources-methods.md 7a](sources-methods.md)) | 32,768 | 0.6 |
  | Alimaskina et al. | 32K | 0.6, plus 0.0 |
  | Fan et al. | 32k Qwen, 64k DeepSeek-V4-Flash | Greedy, 0.6 |
  | OnQ | 32,768 | 0.6 eval, 1.0 rollouts |
  | Pipis et al. | 30K | 0 to 1.0 |
  | Felicio | 16,384, some 32k | 0.6, with a 0.3-1.3 ablation |

  What follows for 200k is DERIVED. Failures cluster late and the loop hazard rises along the trace, so short-budget studies understate them. A κ of 1.25 matters most for the traces already near the cap, and our 200k traces are that population. No one has measured UD-Q4_K_XL at long length.

---

## 5. Picking the critical token

The question for the lab is how to find the few positions in a long trace that decide its outcome, instead of averaging KLD over all of them.

| Method | How a position is scored | Needs BF16 logits at every position? | At 200k tokens, T=1.0 | Status |
|---|---|---|---|---|
| Forking Paths ([arXiv 2412.07961][forking]) | Outcome change after resampling 30 times per alternate token | No | No: about 1e12 decoded tokens per trace | VERIFIED |
| High-entropy minority tokens ([arXiv 2506.01939][wang8020]) | One model's entropy | One model only | Yes | VERIFIED |
| Critical Tokens, rollouts ([arXiv 2411.19943][critical]) | 64 rollouts per token | No | No | VERIFIED |
| Critical Tokens, contrastive | Log-prob gap between two fine-tuned models | Two extra models | Yes for compute | VERIFIED |
| Pivotal Token Search ([Phi-4 §4.3][phi4]) | Success-probability jump, found by bisection | No | About 1e9 tokens per trace | VERIFIED |
| Thought Anchors ([arXiv 2506.19143][anchors]) | KL of answer distributions, 100 rollouts per sentence | Suppression variant: yes | No | VERIFIED |
| Lotfi et al. KL hot spots ([sources-methods.md 7b](sources-methods.md)) | KL(BF16 ‖ quant) per position | Yes | Yes, with new tooling | VERIFIED |
| RATIO ([arXiv 2609.39801][ratio]) | Log-prob shift over top-p candidates, BF16 teacher-forced on the quant's own trace | Yes, top-p sets | Yes, with new tooling | VERIFIED |
| R2R ([arXiv 2505.21600][r2r]) | Top-1 disagreement, then a sentence-length continuation and a verifier | For labelling | Labelling is about 20k short continuations | VERIFIED |
| Rho-1 ([arXiv 2404.07965][rho1]) | Excess loss against a reference model | Loss on the sampled token only | Yes | VERIFIED |
| Token-Scaled Logit Distillation ([arXiv 2308.06744][tsld]) | Softmax weight over teacher cross-entropy | Yes | Yes | VERIFIED |
| TIP ([arXiv 2604.14084][tip]) and TA-OPD ([arXiv 2605.26844][taopd]) | Student entropy against teacher-student KL | Yes | Yes | VERIFIED; TA-OPD abstract |
| MI peaks ([arXiv 2506.02867][mipeaks]) | Hidden-state information about the gold answer | No; needs the answer | Partly | VERIFIED |

What fraction of positions is high-stakes:
- Wang et al., on Qwen3-8B at temperature 1.0: 50.64% of tokens have entropy below 0.01 nats and 20% exceed 0.672 nats. Raising temperature only on the low-entropy tokens wrecks accuracy, falling to 0.14 average AIME at T=5. [VERIFIED]
- R2R: a 1.5B model's top token differs from a 32B model's on 11% of tokens, and only 4.9% change the reasoning path. [VERIFIED]
- TIP: the "overconfident and wrong" quadrant, low student entropy with high KL, is 3-15% of tokens. Entropy alone misses it. [VERIFIED]
- MI peaks: at most 5% of steps, and 0.51% for R1-Distill-Qwen-7B. [VERIFIED]
- Critical Tokens: about one per failed trace, found in 199 of 200. [VERIFIED]
- Forking Paths: "token logit probability ... is not strongly predictive" of a change point, so confidence alone does not find the forks ([App. C.2][forking]). [VERIFIED]

So on reasoning traces, the positions that change the outcome are about 1-5% of tokens, inside a high-entropy band of about 20%, with a separate 3-15% band where the student is confident and wrong. [DERIVED from the above]

The trace-averaged KLD hides them. From the baseline percentiles, each band contributes at least its width times its lower edge, so the top 1% of positions carry at least 13.9% of total KLD, the top 10% at least 39.5%, and the bottom half at most 17.3%. Two quants with equal mean KLD can differ several-fold in the tail. [DERIVED from [`udxl.log`](baseline-kld/udxl.log)] The baseline is wikitext at 512 tokens. Lotfi et al.'s Spearman 0.92 between KL and BF16 entropy predicts that on reasoning traces the KL concentrates on the branch tokens, but that was measured at 3-bit AWQ and has to be measured for our quant. [VERIFIED for the correlation; DERIVED for the prediction]

Full-vocabulary KLD also counts differences the sampler never sees. llama.cpp's top-p keeps tokens until the running sum reaches p ([`llama_sampler_top_p_apply`][top-p]), so where BF16 puts 0.95 or more on one token, sampling is effectively greedy, and tail mass that top_k 20 and top_p 0.95 cut away never reaches the output. A sampler-aware divergence over BF16's kept tokens, plus a count of positions where the quant crosses the top-p threshold, measures what the sampler acts on. [VERIFIED for the code; DERIVED for the consequence]

At 200k tokens, teacher forcing is the only affordable way to score every position, at one BF16 prefill per quant trace, as Lotfi et al. and RATIO do. Resampling suits validating a few hundred selected positions on shorter traces, and R2R's sentence-length continuations keep that cost independent of trace length. [DERIVED]

---

## 6. MoE and hybrid linear attention

### 6.1 What UD-Q4_K_XL stores

Read from the header of [shard 1][udxl-shard1] with `gguf.GGUFReader`, nothing loaded. The shard's sha256 is `c70ce391...97cb8`, at repo commit `3260a77d`. Architecture `qwen4exp`, 41 blocks counting the MTP layer, 256 experts with 8 active, 4 hyper-connection streams with rank 256. [VERIFIED from the file]

| Role | Tensor | Type |
|---|---|---|
| Gated DeltaNet input projection (q, k, v and output gate, fused) | `attn_qkv_gate` | Q8_0 |
| Gated DeltaNet beta and alpha projections | `ssm_beta_alpha` | Q8_0 |
| Gated DeltaNet output projection | `ssm_out` | Q8_0 |
| Gated DeltaNet conv, A, dt bias, norm | `ssm_conv1d`, `ssm_a`, `ssm_dt.bias`, `ssm_norm` | F32 |
| Sparse attention q, k, v, o | `attn_q/k/v/output` | Q8_0 |
| Sparse attention indexer | `indexer.q_proj`, `indexer.k_proj` | BF16 |
| Router | `ffn_gate_inp` | F32 |
| Shared expert | `ffn_*_shexp` | Q8_0 |
| Routed experts gate and up | `ffn_gate_exps`, `ffn_up_exps` | Q4_K in layers 0-23, Q5_K in 24-39 |
| Routed experts down | `ffn_down_exps` | Q5_K in layers 0-15, Q6_K in 16-39 |
| Gated-residual mixers | `hc_*` | Q8_0 |
| Token embedding, output | `token_embd`, `output` | IQ4_NL, Q6_K |
| MTP layer | `blk.40.*` | Q5_K, no imatrix data |

Routed experts are 88.8% of shard 1's bytes. [DERIVED from the file] llama.cpp never quantizes the router ([`llama-quant.cpp:305`][quant-router]) or the conv kernel ([`:354`][quant-conv]), and keeps the recurrent state in F32 ([`llama-model.cpp:3229-3230`][recurrent-f32]). [VERIFIED] So router drift here comes only from upstream activation error, and state-quantization error does not occur. [DERIVED]

Every expert of a layer shares one type, because `ffn_*_exps` is a single 3-D tensor. Per-expert bit widths, as in RTAQ, MxMoE or GEMQ, need the tensor split and loader changes. Per-expert block edits are local, since each expert's rows are a contiguous slice and quantization chunks "never cross an expert boundary" ([`llama-quant.cpp:826`][quant-expert-slice]). [VERIFIED for the code; DERIVED for the consequence]

### 6.2 Calibration starvation in this file

Unsloth's published [`imatrix_unsloth.gguf_file`][udxl-imatrix] holds 93 chunks of 4096 tokens, so 380,928 tokens. The mean per expert is 11,905 tokens. No expert has zero, but 6 have fewer than 10, 18 fewer than 100, and 152 fewer than 1,000. Three experts saw one token each: layer 1 expert 2, layer 9 expert 131, layer 10 expert 8. [DERIVED from the file] `llama-quantize` divides sums by counts with no shrinkage toward the layer mean ([`quantize.cpp:231-241`][quantize-counts]), so an expert seen once gets its whole importance from one token. [VERIFIED] QMoE named this problem first, finding that GPTQ on MoE "needs > 100x more data" because each expert sees a small subset of inputs ([arXiv 2310.16795 §3.1][qmoe]). [VERIFIED]

Known repairs: MoEQuant's self-generated balanced calibration ([arXiv 2505.03804][moequant]), EAQuant's oversampling of rare experts to twice the mean ([arXiv 2506.13329][eaquant]), RTAQ's coverage-greedy calibration set re-answered by the BF16 model ([arXiv 2611.37751][rtaq] App. A.1), and llm-compressor's `moe_calibrate_all_experts`, which runs every expert on every token for statistics only ([llm-compressor][llmcompressor]). `llama-imatrix` has no such option. [VERIFIED]

### 6.3 Per-expert sensitivity and router drift

- QuantMoE-Bench, formerly titled "Examining Post-Training Quantization for Mixture-of-Experts", finds "attention layers require higher precision than FFNNs, shared experts need more bits than token-conditioned experts ... and earlier MoE layers demand higher precision compared to later ones" ([arXiv 2406.08155][quantmoebench]). Unsloth gives later layers more bits. **CONFLICTING** as a general rule; neither tested Qwen4. [VERIFIED]
- MxMoE finds one expert's down projection needing more bits than another's gate projection in the same layer, and keeps attention at full precision ([arXiv 2505.05799][mxmoe]). MoQE finds expert weights "much more robust to the quantization" than dense FFNs ([arXiv 2310.02410][moqe]). [VERIFIED] Unsloth's mix gives down projections one K-type more than gate and up in every layer, which matches. [DERIVED]
- Router precision across sources: Unsloth's MLX quant, llm-compressor's Qwen3-30B-A3B example and RTAQ keep the router at high precision; MC quantizes it to 4 bits ([arXiv 2410.06270][mc]); EAQuant to 8 bits or lower ([arXiv 2506.13329][eaquant]). No paper runs a controlled full-precision against quantized router ablation. [VERIFIED; ablation NOT FOUND]
- GEMQ finds that copying recorded full-precision router logits into a 1.5-bit Mixtral moves WikiText-2 PPL only from 9.66 to 9.29, while fine-tuning the routers for the quantized experts brings it to 7.69 ([arXiv 2605.23078][gemq] Table 5). [VERIFIED] Our routers are F32, about 21M parameters across 41 tensors, and editable in place. Whether that helps at 4.5 bits is unknown. [DERIVED]
- A router-only update to the final layer's router shifts pass@K on AIME and HMMT for Qwen3-30B-A3B ([arXiv 2605.07260][misrouted]). [VERIFIED]
- Router drift metrics in use: KL over top-k routing probabilities ([EAQuant][eaquant]), per-layer cosine of routing probabilities ([MoBiE, arXiv 2604.06798][mobie]), a router change ratio ([GEMQ][gemq]). Top-8 overlap per layer under teacher forcing is the plain form. The fork names the needed tensors `ffn_moe_logits`, `ffn_moe_probs` and `ffn_moe_topk` ([`llama-graph.cpp`][moe-cb]), and top-8 ids and weights for 40 layers cost about 0.5 GB per 200k-token trace. [VERIFIED for the names; DERIVED for the size]

### 6.4 Gated DeltaNet

- The update rule is `S_t = S_{t-1} (α_t (I - β_t k_t k_t^T)) + β_t v_t k_t^T` ([Yang, Kautz, Hatamizadeh, arXiv 2412.06464][gdn], ICLR 2025). The paper has no quantization result. [VERIFIED] With unit-norm keys and β in (0, 1), the transition never grows a perturbation, so weight error enters the state as a bounded injection. Heads with α near 1 are the weak spot. [DERIVED from the rule]
- **Kozyrev and Maiboroda quantized every GDN projection of Qwen3.8-27B to NVFP4 W4A4** ([arXiv 2609.04098][gdn4bit]). [VERIFIED for every point below]
  - Tasks stayed within seed noise of BF16 on MMLU-Pro, GSM8K, AIME'25, GPQA-D and LCB v6, with a 32K generation cap. RULER needle tests passed at 32K and 64K.
  - Single-projection sensitivity on layer output: alpha 2.1%, beta 2.6%, output gate 9.9%, qkv 10.4%, out 12.7%. "The supposedly fragile gate projections are the least sensitive."
  - The real fragility is the decay itself: "0.1% multiplicative noise [directly on alpha] yields a 22% state error", while 1% noise on beta gives 0.4%.
  - State error "12.96% at token 256 and 12.31% at token 32,768 (plateau 12.6%, max 14.9%)", because "every write overwrites the state along the current key direction".
  - PPL is the only metric that separated recipes, and the paper reports no KLD.
- In UD-Q4_K_XL, all those projections are Q8_0 and A and dt bias are F32, so Gated DeltaNet is a low-priority edit target. A and dt bias should not be edited at all, since a small relative change to alpha becomes a much larger state error. [DERIVED from 6.1 and the paper] The plateau has no length term, so state error should stay bounded at 200k, but that extrapolates a 32K measurement on a different model and format. [DERIVED]
- Papers that quantize the recurrent state itself find that per-step state rounding compounds ([arXiv 2610.15139][jiang]; [STEPQuant, arXiv 2609.38169][stepquant]; [arXiv 2609.30950][chenhe]; [PACE, arXiv 2610.29545][pace]). llama.cpp keeps the state in F32, so this error source does not apply here. [VERIFIED for the papers; DERIVED for the consequence]
- Mamba and RWKV quantization work finds the input to the recurrence most sensitive ([Quamba, arXiv 2410.13229][quamba]; [Quamba2, arXiv 2503.22879][quamba2]; [MambaQuant, arXiv 2501.13484][mambaquant]; [Mamba-PTQ, arXiv 2407.12397][mambaptq]; [RWKVQuant, arXiv 2505.03803][rwkvquant]). All are short-context weight-activation studies. [VERIFIED]

### 6.5 Qwen-specific results

| Model | Sources | Measured |
|---|---|---|
| Qwen1.5-MoE-A2.7B | MoEQuant, MxMoE, GEMQ, MoBiE | 4-bit GSM8K and HumanEval, mixed precision, PPL |
| Qwen2-57B-A14B | MxMoE | GPTQ beats MxMoE at 3.25 bits on this model only |
| Qwen3-30B-A3B | GEMQ, MoBiE, misrouting study, Lian et al. | Router fine-tuning, binarization, token inflation |
| Qwen3.6-35B-A3B | RTAQ, QDA, inference.rs #1027 | Termination experts, KL vs truncation, GGUF error feedback |
| Qwen3-Next-80B-A3B | RTAQ, MoBiE | Termination, binarization |
| Qwen3.8-27B | Kozyrev and Maiboroda, STEPQuant | GDN weight and state quantization |
| Qwen4-35B-A3B | cmod model card only | Author-reported KLD on a fine-tuned derivative |

No paper studies Qwen4-35B-A3B. [NOT FOUND]

---

## 7. GGUF tooling for edits

Everything here is read from the fork at [`8e0ada4d3`][fork]. [VERIFIED unless marked] [`sources-methods.md` items 10-14](sources-methods.md) already covers `llama-quantize --tensor-type`, `llama-imatrix`, `llama-perplexity` and `gguf_dump`.

### 7.1 gguf-py as an editor

- `GGUFReader(path, mode='r+')` memory-maps the file writable, and each tensor's `data` is a view into that map ([`gguf_reader.py:137-138`][gguf-reader]). Writing into it changes the file on disk. `gguf_convert_endian.py` already edits blocks in place this way and flushes ([script][gguf-endian]).
- In-place edits must keep the byte size. A block edit inside a Q4_K tensor fits. A type change shifts every later offset and needs a new file. [DERIVED]
- `gguf_new_metadata.py` shows the copy pattern, and `GGUFWriter.add_tensor_info` accepts raw bytes of any type ([script][gguf-newmeta], [writer][gguf-writer]). A copy-with-one-tensor-replaced tool is short. [DERIVED]
- gguf-py dequantizes every type in this file, and quantizes only Q8_0 and simpler formats. Q4_K, Q5_K, Q6_K and IQ4_NL raise `NotImplementedError` ([`quants.py`][gguf-quants]).
- The fork's built `libggml-base.so` exports `ggml_quantize_chunk` ([`ggml.h:2835-2842`][ggml-quantize-chunk]), and gguf-py's own tests call it through `ctypes` ([`test_quants.py`][test-quants]). Calling it gives byte-identical output to `llama-quantize`. [VERIFIED for the export; DERIVED for identity, since `llama-quant.cpp` calls the same function per slab]

### 7.2 Block layouts and what an edit can change

| Type | Layout | Bytes per weight block | Dequantized weight |
|---|---|---|---|
| Q4_K ([struct][q4k-block]) | fp16 `d`, fp16 `dmin`, 12 bytes of 6-bit scales and mins, 128 bytes of 4-bit codes; 8 sub-blocks of 32 | 144 per 256, 4.5 bpw | `d * sc_j * q - dmin * m_j`, q in 0..15 |
| Q5_K ([struct][q5k-block]) | Q4_K plus 32 bytes of high bits | 176 per 256, 5.5 bpw | Same, q in 0..31 |
| Q6_K ([struct][q6k-block]) | 128 + 64 bytes of codes, 16 int8 scales, fp16 `d`; 16 sub-blocks of 16, no min | 210 per 256, 6.5625 bpw | `d * sc_j * (q - 32)` |
| Q8_0 ([struct][q80-block]) | fp16 `d`, 32 int8 | 34 per 32, 8.5 bpw | `d * q` |
| IQ4_NL ([struct][iq4nl-block]) | fp16 `d`, 16 bytes of 4-bit indices | 18 per 32, 4.5 bpw | `d * table[q]` with a fixed 16-entry table |

The 6-bit unpacking is in [`get_scale_min_k4`][scale-min-k4] and the dequantization in [`dequantize_row_q4_K`][deq-q4k].

In one Q4_K super-block, an edit can change:
- `d`, which scales every sub-block's step together;
- `dmin`, which scales every sub-block's offset together;
- each 6-bit `sc_j`, where +1 moves sub-block j's step by `d`;
- each 6-bit `m_j`, which shifts all 32 weights of sub-block j by `dmin`;
- each 4-bit code, where ±1 moves one weight by `d * sc_j`.

Round-to-nearest error per weight is at most `d * sc_j / 2`. [DERIVED from the formula] The quantizer always writes `d` and `dmin` at zero or above. The CPU dot product computes with signed floats ([`quants.c:783`][vec-dot]), so a negative value is representable. The CUDA kernels were not checked, so sign flips are untested. [VERIFIED for CPU; NOT FOUND for CUDA] Rows are validated at load only with `--check-tensors` ([`llama-model-loader.cpp:1730`][loader-check]), so a non-finite fp16 from an edit loads silently by default.

### 7.3 How scales are chosen, and existing fix-up paths

- Section 1.0 covers Q4_K. Q5_K is the same with 32 levels. Q6_K uses `make_qx_quants` on 16-weight sub-blocks with the raw imatrix values as weights ([`quantize_row_q6_K_impl`][q6k-impl]). IQ4_NL tries 16 candidate scales against its fixed table.
- `llama-quantize --allow-requantize` dequantizes and re-runs the quantizer on whole tensors. A tensor whose requested type matches its current type is copied byte for byte ([`llama-quant.cpp:3630`][quant-same]). So a `--tensor-type-file` that lists every tensor at its current type except the ones being changed re-quantizes only those. [VERIFIED; the recipe is DERIVED] Re-quantizing should start from the BF16 GGUF, as the usage text warns.
- No per-block fix-up, no error feedback, and no routine that refits `d` and `dmin` for fixed codes exist in `ggml-quants.c` or `llama-quant.cpp`. The closed-form refit inside `make_qkx3_quants` ([code][make-qkx]) is the building block for one. [VERIFIED; building block DERIVED]
- `--target-bpw` scores candidate types by an "Expected Output Error MSE", `Σ w_j e_j² + (Σ a_j e_j)²` per row, from the imatrix's mean squares and mean activations, then solves `min Σ error + μ·bits` ([`llama-quant.cpp`][target-bpw-err], [selection][target-bpw-select]). Its `ffn_down` boost and cap match `blk.N.ffn_down.weight` and miss `ffn_down_exps`. [VERIFIED for the code; DERIVED for the regex miss]

### 7.4 Runtime LoRA on this architecture

- `build_lora_mm` adds `scale · B(A·x)` to any dense matmul with an adapter, and `build_lora_mm_id` does the same per expert using the routing ids ([`llama-graph.cpp`][lora-mm], [MoE][lora-mm-id]).
- In the Qwen4 graph these cover the routed experts, the router, the shared expert, all Gated DeltaNet projections, sparse attention and its indexer, the gated-residual matrices and the output head. They do not cover `ssm_conv1d`, `ssm_a`, `ssm_dt`, any norm, or `ple_conv1d` ([`qwen4exp.cpp`][hc]).
- The loader requires `general.architecture` to match `qwen4exp` and each base tensor to exist by exact name. It has no MoE-specific rejection, so 3-D expert adapters load ([`llama-adapter.cpp`][adapter]). Adapter tensors may be F32, F16, BF16 or Q8_0.
- `convert_lora_to_gguf.py` maps PEFT `.lora_A.weight` names ([script][convert-lora]). HF Qwen4 stores routed experts as bare 3-D parameters with no `.weight`, so an expert adapter has to be written with `GGUFWriter`. [DERIVED from the HF index and the script]
- `llama-export-lora` refuses split models and quantized adapters, and writes merged tensors as F16 unless the base was F32 or BF16 ([`export-lora.cpp:182-190`][export-lora]). Merging into the Q4 file makes the patched expert tensors about 3.6 times larger, and re-quantizing them would round away a correction smaller than the quant step. [VERIFIED for the code; DERIVED for the consequences]
- A rank-16 adapter on one layer's `ffn_gate_exps` is 10.5M parameters, 21 MB in F16. Per token, it adds two small matmuls for the 8 active experts only. [DERIVED]

### 7.5 Tensor taps and logprobs

- The scheduler's eval callback asks per graph node, computes up to the requested node, synchronizes, and calls back before computing the rest ([`ggml-backend.cpp:2349-2384`][sched-cb], [`llama.h:403-404`][llama-h-cb]). `llama-eval-callback` prints node names, shapes and the first values ([source][eval-callback]); `llama-debug` saves only the last token's logits ([`debug.cpp:90`][debug]). `llama-imatrix` accumulates through the same callback. No tool writes per-token activations to disk.
- The Qwen4 graph names `l_last`, which is each layer's 4-stream output, and `hc_mixed`, `ffn_moe_out`, `ffn_out`, `linear_attn_out` and the routing tensors ([`qwen4exp.cpp`][hc]). `llama-cvector-generator` filters on `l_out` ([source][cvector-gen]), which this architecture does not emit, so it would capture nothing here. [VERIFIED; consequence DERIVED]
- Writing into a tapped tensor before the rest of the graph runs would implement activation patching inside the fork. Fused gated-residual ops and buffer reuse may break it, so it needs a prototype. [DERIVED, untested] Control vectors are added to the 4-stream residual after each layer ([`qwen4exp.cpp:581`][cvec-qwen4], [`llama.h:768`][cvec-api]), which can correct mean drift per layer with no weight change. [VERIFIED; use DERIVED]
- Capture size per 200k-token trace, from the config widths [DERIVED]:

  | Tap | Per token, all 40 layers | Per 200k-token trace |
  |---|---|---|
  | `l_last`, F32 | 1.25 MiB | 244 GiB; 122 GiB in BF16 |
  | One 2048-wide tap per layer, F32 | 320 KiB | 61 GiB; 30.5 GiB in BF16 |
  | Routing, 8 ids and 8 weights | 2.5 KiB | 0.5 GB |
  | Full logits, F32 | 970 KiB | 199 GB |
  | `llama-perplexity` KLD base format | 485 KiB | 99 GB |
  | Top 64 logprobs | about 0.5 KiB | about 100 MB |

- llama-server returns top-N logprobs per generated token from a plain softmax over raw logits, before temperature, top-k and top-p, unless `post_sampling_probs` is set ([`server-common.cpp:1915-1964`][server-probs], [schema][server-schema]). It cannot score prompt tokens: `echo` throws "Only no echo is supported" ([`server-common.cpp:1345-1348`][server-echo]). `llama-perplexity` scores only the second half of each chunk ([`perplexity.cpp:1776`][ppl-first]). Per-token KL against BF16 on a 200k-token trace therefore needs a small new tool that teacher-forces the trace with outputs on every token. [VERIFIED; consequence DERIVED]

---

## 8. Loading Qwen4-35B-A3B in HF transformers, TransformerLens and nnsight

Settled from source and configs, with nothing loaded.

- **The model.** [`config.json`][qwen4-config] at repo commit `c93e56b8` gives `architectures: ["Qwen4MoeForConditionalGeneration"]`, `model_type: "qwen4_moe"`, text and vision sub-configs `qwen4_moe_text` and `qwen4_moe_vision`, and no `auto_map`. The repo ships no modeling code. Its remote-code files are tokenizer and processor only, and the card says the reference tokenizer needs `trust_remote_code=True` ([snapshot](https://huggingface.co/Qwen/Qwen4-35B-A3B)). The BF16 checkpoint is 113,646,523,896 bytes in 33 shards, including the n-gram table and MTP ([index][qwen4-index]). [VERIFIED]
- **transformers loads it, from v5.26.0.** `models/qwen4_moe/` is on main, registered in [`auto_mappings.py:669-671`][tf-automap], from [PR #51678][tf-pr], first released in [v5.26.0][tf-526] on 2026-12-04. [v5.27.0][tf-527] fixes CPU and disk offload and MTP for this model, so 5.27.0 or later is the version to use. transformers' GGUF loader knows qwen2, qwen2_moe, qwen3 and qwen3_moe only, so it cannot read the `qwen4exp` GGUF. [VERIFIED]
- **TransformerLens cannot load it.** Version 4.x dropped `HookedTransformer` for `TransformerBridge`, which picks an adapter by architecture class and raises on unknown names ([factory][tl-factory]). Its supported list has `Qwen3NextForCausalLM` and the Qwen3.5 MoE classes and no Qwen4 class, and no PR or issue mentions Qwen4. It pins `transformers>=5.9.0,<5.24` ([`pyproject.toml`][tl-pyproject]), which excludes 5.26. A custom adapter would also have to model the 4-stream gated residual, which no existing adapter does. [VERIFIED; adapter work DERIVED]
- **nnsight loads it through transformers.** `LanguageModel` is now an alias for `TransformersModel`, which builds from `config.architectures` with transformers unpinned ([`language.py`][nnsight-lm], [`transformers.py`][nnsight-tf]). Its vLLM backend pins `vllm>=0.33,<0.34` ([`pyproject.toml`][nnsight-pyproject]), and no vLLM release supports this model; only vLLM main registers it ([registry][vllm-registry]). [VERIFIED; the nnsight load itself is DERIVED and not run]
- **Hardware.** 113.6 GB of BF16 exceeds this machine's 61 GiB of RAM plus 32 GB of VRAM, so an HF teacher here needs disk offload and will be slow, and memory at 200k tokens is unchecked. [DERIVED]
- **What trace capture through the fork needs.** The quantized model runs only in llama.cpp. A new tool would prefill the trace in micro-batches with outputs on every token, use the eval callback to copy chosen tensors to host and stream them to disk, for example `l_last` for a few layers, `ffn_moe_out` and routing, and write per-token top-k logprobs from `llama_get_logits_ith`. At 200k tokens that is 6.4 GB per tapped layer of 4-stream residual in F32, 0.5 GB of routing for all layers, and about 100 MB of top-64 logprobs. Comparing against BF16 in HF would need a fake-quant student, dequantized with gguf-py and mapped back to HF names, at another 113.6 GB in BF16. [DERIVED from sections 7.5 and above]

---

## Corrections to the research record and the seed leads

- `--target-bpw`, `--target-size`, `--target-exclude` and `--state-file` are upstream llama.cpp from [PR #15550][pr15550], merged 2026-11-23. [`sources-methods.md`](sources-methods.md) item 11 lists them as fork extras.
- "Examining Post-Training Quantization for Mixture-of-Experts" is now titled QuantMoE-Bench ([arXiv 2406.08155][quantmoebench]).
- "MoE-Quant" is MoEQuant ([arXiv 2505.03804][moequant]), and its expert-balanced calibration is EBSS.
- L2QER is a variant inside the LQER paper ([arXiv 2402.02446][lqer]).
- MEMIT's covariance comes from Wikitext ([arXiv 2210.07229][memit]).
- "Accurate LoRA-finetuning quantization via KD" is IR-QLoRA, which is not a distillation method ([arXiv 2402.05445][irqlora]).
- No paper named "QuantR1" or "Q-R1" was found.
- The Qwen3 quantization study ([arXiv 2505.02214][qwen3q]) has no MoE and no thinking-mode results.

## What the design ADR must decide

The lab's design ADR records these decisions alongside Paul's seven scoping decisions. This section lists the open questions and the findings that bear on each, and takes no position.

### Trace sources

- Whose traces: BF16-generated traces, quant-generated traces scored by BF16, or both. QDA uses BF16 reference traces and missed a truncation regression (section 3). On-policy work, OnQ and RATIO score the quant's own prefixes (sections 3 and 5).
- Which prompts and lengths: the free-running failures cluster late, and no study reaches 200k (section 4). RTAQ's closing positions need traces that close (section 3).
- How BF16 runs at all: HF transformers 5.27.0 or later with disk offload, a rented GPU, or the llama.cpp BF16 GGUF with expert offload as the baseline KLD run did (section 8, [`baseline-kld/`](baseline-kld/)).
- What to store per position: top-k logprobs plus a residual bucket at about 1 KiB per position as QDA does, routing at 0.5 GB per trace, and which activation taps, given 61-244 GiB per trace for full layers (section 7.5).
- Tooling: llama-server cannot score prompt tokens, and `llama-perplexity` scores half of each chunk, so a new teacher-forcing tool is needed (section 7.5). Whether it lives in the fork or in Python is open.

### Localization

- Signal: mean KLD, KLD by BF16-entropy band, tail percentiles, a sampler-aware divergence, `</think>` margin at closing positions, router top-8 overlap, or a mix (sections 3, 5, 6.3).
- Method: activation patching of module outputs through the eval callback, weight swaps per tensor group with `--tensor-type`, lens readouts through the gated head mixer, or gradient triage, which needs a PyTorch copy (section 2). Chang et al. show the first two can disagree.
- Unit: tensor, layer, expert, or K-quant block. Per-expert types are not expressible in GGUF and per-expert block edits are (section 6.1).
- Where to look first: routed experts carry the 4-bit error (6.1). Starved experts (6.2) and termination experts (section 3) are specific candidates. Gated DeltaNet is already at Q8_0 and F32 (6.4).

### Edit operations to support

Each is expressible today, per sections 1 and 7:
- per-tensor type change with `--tensor-type`;
- re-quantizing chosen tensors with a different imatrix, such as one rebuilt from reasoning traces, balanced across experts, or shrunk toward the layer mean;
- GPTQ-style error feedback into K-quant blocks;
- in-place block edits of `d`, `dmin`, 6-bit scales and mins, and codes;
- KL tuning of fp16 super-scales with codes fixed;
- router weight edits on the F32 routers;
- a low-rank adapter as a separate LoRA GGUF;
- a control vector.

Facts that bear on the choice:
- Which keep the file size fixed: block edits, scale tuning, router edits and same-type re-quantization. Type changes and adapters add bytes, and the scoping decision lets file size grow while speed and fit must hold.
- Which add per-token cost: adapters and control vectors. All others are free at runtime.
- Which need the BF16 weights in memory: GPTQ feedback, QERA and EoRA covariances, and any gradient method.
- Which are untested in this fork: negative `d` or `dmin` on CUDA (7.2), and patching through the eval callback (7.5).

### Keep/revert rule

The keep/revert step writes the statistical rule. The findings that bear on what it measures:
- Teacher-forced KL can improve while free-running truncation gets worse, so a long-generation check that counts length cutoffs, loops and unclosed thinking against BF16 on the same prompts is the free-running evidence (QDA, Felicio, section 4).
- Loops start late and their hazard rises, so a check at 16k-32k understates the 200k failure rate (section 4).
- Detectors that scale to 200k: Felicio's periodic-shift test and Alimaskina's windowed n-gram test (section 4).
- Thinking length shifts by a scale factor at 4 bits, which is the tokens-per-solved-problem number the scope already requires (section 4).
- PPL ranked methods wrongly in MoEQuant and is flat in our baseline (section 1, baseline facts).
- EvoPress needed about 64K tokens to rank candidates reliably, and QDA measured a σ of 0.0047 in ln KL across calibration redraws on Qwen3.6-35B-A3B, which bounds how small a KL gain is measurable (section 3).

## Could not verify

- Any study of quantized or unquantized reasoning traces at or beyond 128k generated tokens, or of GGUF K-quants on long reasoning at temperature 1.0.
- Any patching or attribution study on an MoE model, a GGUF, a hybrid linear-attention model, or contexts over 2048 tokens.
- Any paper on Qwen4-35B-A3B quantization. Unsloth's per-tensor selection algorithm and the content of its calibration file.
- A controlled ablation of a full-precision router against a quantized router.
- Felicio's Q4_K and Q3_K llama.cpp results; only Q2_K and IQ1_S appear in the table read.
- RTAQ's sampling temperature.
- MoEQuant's ">10 points" HumanEval claim against its Table 1.
- PV-tuning's venue. GPTAQ and QEP numbers beyond their abstracts. MoEEdit beyond its abstract; a search snippet says ICLR 2026, unconfirmed.
- Whether inference.rs #1027's GGUFs were tested in llama.cpp, and its calibration size. cmod's calibration data and code.
- Whether AutoRound can export a `qwen4exp` GGUF end to end.
- CUDA kernel behaviour with negative `d` or `dmin`.
- Whether patching through the eval callback works with fused gated-residual ops.
- The engram table shard's tensor types from a header read; it was not on disk, and its IQ4_NL type comes from `sources-suites.md`.
- The layer-11 expert count sum in Unsloth's imatrix, 3,057,522 against an expected 3,047,424.
- Whether transformers' Qwen4 implementation runs at 200k tokens on this hardware.
- MoBiE's code repository, which returns 404.

[fork]: https://github.com/potto007/llama.cpp/tree/8e0ada4d3a1fd96d24d327634b6e03d0172760a8
[q4k-impl]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/ggml/src/ggml-quants.c#L1563-L1634
[make-qkx]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/ggml/src/ggml-quants.c#L1002-L1084
[q6k-impl]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/ggml/src/ggml-quants.c#L1980-L2062
[scale-min-k4]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/ggml/src/ggml-quants.c#L889-L896
[deq-q4k]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/ggml/src/ggml-quants.c#L1539-L1561
[q4k-block]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/ggml/src/ggml-common.h#L322-L337
[q5k-block]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/ggml/src/ggml-common.h#L339-L355
[q6k-block]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/ggml/src/ggml-common.h#L357-L367
[q80-block]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/ggml/src/ggml-common.h#L251-L255
[iq4nl-block]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/ggml/src/ggml-common.h#L447-L451
[vec-dot]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/ggml/src/ggml-cpu/quants.c#L783
[imatrix-acc]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/tools/imatrix/imatrix.cpp#L560-L745
[quantize-counts]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/tools/quantize/quantize.cpp#L231-L241
[quant-router]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/src/llama-quant.cpp#L305
[quant-conv]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/src/llama-quant.cpp#L354
[quant-expert-slice]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/src/llama-quant.cpp#L826
[quant-same]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/src/llama-quant.cpp#L3630
[target-bpw-err]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/src/llama-quant.cpp#L1315-L1545
[target-bpw-select]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/src/llama-quant.cpp#L2737-L2975
[recurrent-f32]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/src/llama-model.cpp#L3229-L3230
[loader-check]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/src/llama-model-loader.cpp#L1730
[lora-mm]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/src/llama-graph.cpp#L1927-L1960
[lora-mm-id]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/src/llama-graph.cpp#L1998-L2041
[moe-cb]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/src/llama-graph.cpp#L2461-L2544
[adapter]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/src/llama-adapter.cpp#L207-L375
[export-lora]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/tools/export-lora/export-lora.cpp#L182-L190
[convert-lora]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/convert_lora_to_gguf.py#L237-L290
[hc]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/src/models/qwen4exp.cpp#L370-L606
[cvec-qwen4]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/src/models/qwen4exp.cpp#L581
[cvec-api]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/include/llama.h#L768
[llama-h-cb]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/include/llama.h#L403-L404
[sched-cb]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/ggml/src/ggml-backend.cpp#L2349-L2384
[eval-callback]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/examples/eval-callback/eval-callback.cpp
[debug]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/examples/debug/debug.cpp#L90
[cvector-gen]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/tools/cvector-generator/cvector-generator.cpp#L331
[top-p]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/src/llama-sampler.cpp#L1557-L1590
[server-probs]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/tools/server/server-common.cpp#L1915-L1964
[server-echo]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/tools/server/server-common.cpp#L1345-L1348
[server-schema]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/tools/server/server-schema.cpp#L182-L194
[ppl-first]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/tools/perplexity/perplexity.cpp#L1776
[gguf-reader]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/gguf-py/gguf/gguf_reader.py#L137-L138
[gguf-endian]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/gguf-py/gguf/scripts/gguf_convert_endian.py#L107-L147
[gguf-newmeta]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/gguf-py/gguf/scripts/gguf_new_metadata.py#L45-L101
[gguf-writer]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/gguf-py/gguf/gguf_writer.py#L338-L368
[gguf-quants]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/gguf-py/gguf/quants.py#L60-L131
[test-quants]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/gguf-py/tests/test_quants.py#L14-L79
[ggml-quantize-chunk]: https://github.com/potto007/llama.cpp/blob/8e0ada4d3a1fd96d24d327634b6e03d0172760a8/ggml/include/ggml.h#L2835-L2842
[pr4861]: https://github.com/ggml-org/llama.cpp/pull/4861
[pr15550]: https://github.com/ggml-org/llama.cpp/pull/15550
[udxl-shard1]: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
[udxl-imatrix]: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/imatrix_unsloth.gguf_file
[unsloth-d3]: https://unsloth.ai/docs/basics/dynamic-3.0-ggufs
[unsloth-d31]: https://unsloth.ai/docs/basics/dynamic-3.0-ggufs/dynamic-3.1-ggufs
[unsloth-qwen4]: https://unsloth.ai/docs/models/qwen4
[qwen4-config]: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json
[qwen4-index]: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model.safetensors.index.json
[tf-automap]: https://github.com/huggingface/transformers/blob/3117ef2dfacf2f2056474db8661944767f1f113a/src/transformers/models/auto/auto_mappings.py#L669-L671
[tf-pr]: https://github.com/huggingface/transformers/pull/51678
[tf-526]: https://github.com/huggingface/transformers/releases/tag/v5.26.0
[tf-527]: https://github.com/huggingface/transformers/releases/tag/v5.27.0
[tl-factory]: https://github.com/TransformerLensOrg/TransformerLens/blob/aa539fde9b03003f26986b7f406ac59779066c60/transformer_lens/factories/architecture_adapter_factory.py#L296-L309
[tl-pyproject]: https://github.com/TransformerLensOrg/TransformerLens/blob/aa539fde9b03003f26986b7f406ac59779066c60/pyproject.toml#L23
[nnsight-lm]: https://github.com/ndif-team/nnsight/blob/362198085a8d51db4dec4766b0f76ceae3499170/src/nnsight/modeling/language.py#L20-L48
[nnsight-tf]: https://github.com/ndif-team/nnsight/blob/362198085a8d51db4dec4766b0f76ceae3499170/src/nnsight/modeling/transformers.py#L89-L151
[nnsight-pyproject]: https://github.com/ndif-team/nnsight/blob/362198085a8d51db4dec4766b0f76ceae3499170/pyproject.toml#L61-L65
[vllm-registry]: https://github.com/vllm-project/vllm/blob/542a4ceb5d25e61c720cfd99b11b05896e64677b/vllm/model_executor/models/registry.py#L652-L655
[infrs1027]: https://github.com/christopherthompson81/inference.rs/pull/1027
[dfed24]: https://huggingface.co/dfed24/Qwen2.5-1.5B-Instruct-Q4_K-GGUF
[cmod]: https://huggingface.co/cmod/Qwen4-35B-A3B-Unbound-GGUF
[autoround-repo]: https://github.com/intel/auto-round
[llmcompressor]: https://github.com/vllm-project/llm-compressor/blob/de5430ea5de314effa532d6f154eeede1b34470f/src/llmcompressor/modeling/restructures/moe/linear_experts.py
[atp-blog]: https://www.neelnanda.io/mechanistic-interpretability/attribution-patching
[logitlens]: https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens
[obc]: https://arxiv.org/abs/2208.11580
[gptq]: https://arxiv.org/abs/2210.17323
[awq]: https://arxiv.org/abs/2306.00978
[spqr]: https://arxiv.org/abs/2306.03078
[quipsharp]: https://arxiv.org/abs/2402.04396
[aqlm]: https://arxiv.org/abs/2401.06118
[pvtuning]: https://arxiv.org/abs/2405.14852
[zqv2]: https://arxiv.org/abs/2303.08302
[loftq]: https://arxiv.org/abs/2310.08659
[lqer]: https://arxiv.org/abs/2402.02446
[qera]: https://arxiv.org/abs/2410.06040
[caldera]: https://arxiv.org/abs/2405.18886
[eora]: https://arxiv.org/abs/2410.21271
[milo]: https://arxiv.org/abs/2504.02658
[moequant]: https://arxiv.org/abs/2505.03804
[gptaq]: https://arxiv.org/abs/2504.02692
[qep]: https://arxiv.org/abs/2504.09629
[autoround]: https://arxiv.org/abs/2309.05516
[rome]: https://arxiv.org/abs/2202.05262
[memit]: https://arxiv.org/abs/2210.07229
[zhangnanda]: https://arxiv.org/abs/2309.16042
[heimersheim]: https://arxiv.org/abs/2404.15255
[eap]: https://arxiv.org/abs/2310.10348
[atpstar]: https://arxiv.org/abs/2403.00745
[tunedlens]: https://arxiv.org/abs/2303.08112
[chang]: https://arxiv.org/abs/2506.12044
[zhou]: https://arxiv.org/abs/2604.19884
[tacq]: https://arxiv.org/abs/2504.07389
[moeedit]: https://arxiv.org/abs/2602.10965
[evopress]: https://arxiv.org/abs/2410.14649
[qda]: https://arxiv.org/abs/2611.23388
[rtaq]: https://arxiv.org/abs/2611.37751
[opd]: https://arxiv.org/abs/2609.26708
[onq]: https://arxiv.org/abs/2610.29378
[efficientqat]: https://arxiv.org/abs/2407.11062
[tesseraq]: https://arxiv.org/abs/2410.19103
[bitdistiller]: https://arxiv.org/abs/2402.10631
[omniquant]: https://arxiv.org/abs/2308.13137
[brecq]: https://arxiv.org/abs/2102.05426
[qmr1]: https://arxiv.org/abs/2501.03035
[qmr2]: https://arxiv.org/abs/2505.11574
[rqat]: https://arxiv.org/abs/2601.14888
[qwen3q]: https://arxiv.org/abs/2505.02214
[irqlora]: https://arxiv.org/abs/2402.05445
[felicio]: https://arxiv.org/abs/2612.11997
[fan]: https://arxiv.org/abs/2612.12635
[pipis]: https://arxiv.org/abs/2512.12895
[alimaskina]: https://arxiv.org/abs/2606.02011
[seer]: https://arxiv.org/abs/2509.14093
[mekala]: https://arxiv.org/abs/2505.20276
[wsc]: https://arxiv.org/abs/2511.00536
[forking]: https://arxiv.org/abs/2412.07961
[wang8020]: https://arxiv.org/abs/2506.01939
[critical]: https://arxiv.org/abs/2411.19943
[phi4]: https://arxiv.org/abs/2412.08905
[anchors]: https://arxiv.org/abs/2506.19143
[ratio]: https://arxiv.org/abs/2609.39801
[r2r]: https://arxiv.org/abs/2505.21600
[rho1]: https://arxiv.org/abs/2404.07965
[tsld]: https://arxiv.org/abs/2308.06744
[tip]: https://arxiv.org/abs/2604.14084
[taopd]: https://arxiv.org/abs/2605.26844
[mipeaks]: https://arxiv.org/abs/2506.02867
[qmoe]: https://arxiv.org/abs/2310.16795
[eaquant]: https://arxiv.org/abs/2506.13329
[quantmoebench]: https://arxiv.org/abs/2406.08155
[mxmoe]: https://arxiv.org/abs/2505.05799
[moqe]: https://arxiv.org/abs/2310.02410
[mc]: https://arxiv.org/abs/2410.06270
[gemq]: https://arxiv.org/abs/2605.23078
[misrouted]: https://arxiv.org/abs/2605.07260
[mobie]: https://arxiv.org/abs/2604.06798
[gdn]: https://arxiv.org/abs/2412.06464
[gdn4bit]: https://arxiv.org/abs/2609.04098
[jiang]: https://arxiv.org/abs/2610.15139
[stepquant]: https://arxiv.org/abs/2609.38169
[chenhe]: https://arxiv.org/abs/2609.30950
[pace]: https://arxiv.org/abs/2610.29545
[quamba]: https://arxiv.org/abs/2410.13229
[quamba2]: https://arxiv.org/abs/2503.22879
[mambaquant]: https://arxiv.org/abs/2501.13484
[mambaptq]: https://arxiv.org/abs/2407.12397
[rwkvquant]: https://arxiv.org/abs/2505.03803
