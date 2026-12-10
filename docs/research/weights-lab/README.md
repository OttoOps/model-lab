# Weights lab: research record

This folder holds the source research behind the weights-lab epic. It was gathered on 2026-12-09 so the facts behind the issues never have to be researched again.

| Part |
|---|
| Epic: model weights improvement lab (Qwen4-35B-A3B) |
| Research survey and design ADR. The decisions and the citation list are in its body. |
| Baseline: speed and fit, easy alternatives, suites, harness, splits, divergence set |
| Trace diff and edit-site ranking |
| GGUF weight-edit toolkit |
| Edit/eval micro-experiment loop and the keep/revert rule |

## Contents
- **`survey.md`** is the weights-lab research survey. It covers published methods for improving a quantized model with targeted weight edits, one section for each Scope topic, and lists what the design ADR has to decide. It builds on the two source reports below.
- **`sources-suites.md`** covers four things:
  - the Qwen4-35B-A3B card: eval chart, sampling, cutoff and architecture
  - Unsloth's quants and their published KLD
  - every candidate eval suite: paper, repo, current version, grading, dated items, counts and pins
  - the suites peer model cards report, and harness support (EvalScope, lm-evaluation-harness, lighteval, Harbor) against llama-server

  Each fact carries its primary-source URL, a quote and a status: VERIFIED, NOT FOUND, CONFLICTING or DERIVED.
- **`sources-methods.md`** covers:
  - the statistical methods: pass@k, clustered and paired error bars, flips, the reusable holdout, the Ladder, FDR and e-BH, anytime-valid tests
  - the 2025-2026 papers on quantization and reasoning
  - llama.cpp tool facts, verified from local source: `llama-bench`, `gguf_dump.py`, `llama-quantize`, `llama-imatrix`, `llama-perplexity` and llama-server `timings`
- **`snapshots/`**:
  - the Qwen4-35B-A3B model card as fetched on 2026-12-09
  - its benchmark chart (from `https://qianwen-res.oss-cn-beijing.aliyuncs.com/qwen4-35ba3b/score.png`, downscaled)

  Cards change, so these are the versions the issues were written against.
- **`baseline-kld/`**: the `llama-perplexity` logs and `kld.sh` behind the weights-lab KLD table. They hold BF16 against UD-Q4_K_XL and against Q4_K_S-hcq8, measured on wikitext-2 at c=512 over 100 chunks. The 12.7 GB BF16 logits file stays at `~/qwen4-bench/eval/kld/ref-bf16.kld`.
- **`scripts/`**: the scripts behind the DERIVED counts in `sources-suites.md`:
  - BFCL v4 item counts
  - the LongBench v2 and MRCR fit under the Qwen4 tokenizer at 262,144 tokens
  - tau-bench task counts

  Each takes a local copy of the dataset as its argument.

## Not saved
- Paper PDFs: fetch them again by the arXiv id or DOI cited in the reports.
- Raw dataset and harness downloads (about 2.4 GB): every one is pinned to a revision or date in the reports.

## Other sources
- **Evals already run:** `~/qwen4-bench/eval/`
  - LiveCodeBench completions with full reasoning and seeds
  - the BF16 pod scripts
- **Threads the epic draws on:**
  - [Delta Gated Attention GPU Idle Time](https://app.t3.codes/threads/c3961869-5f7f-4cf2-9a88-fe3345296d0d/mcp%3Alaunch%3A81d09f855190935908f9abb2809b9cb8c2d56e036c14435b3e2b46f74a7fe75d)
  - [Recursive Self-Improvement Roadblocks](https://app.t3.codes/threads/c3961869-5f7f-4cf2-9a88-fe3345296d0d/26019c4f-0e03-4d27-8be7-4451c1cb005e)
