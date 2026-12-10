# Research: statistical methods and llama.cpp tooling for the quantization-recovery lab

Date: 2026-12-09. Read-only research. Papers were read from the arXiv PDFs (pdftotext), publisher landing pages, Crossref metadata, and PubMed. Where a paper was paywalled, this says so. llama.cpp facts come from local source only:

- `/srv/src/llama.cpp`, branch `qwen4-speed`, HEAD `8e0ada4d3` (serving fork, origin `potto007/llama.cpp`).
- `/srv/src/llama.cpp-eval`, detached HEAD at `d91df3633`, two commits behind the serving fork; only `build/bin/llama-perplexity` is built there. `tools/perplexity/perplexity.cpp` and `gguf_dump.py` are byte-identical between the two checkouts.

Status key: VERIFIED = read in the primary source; PARTIAL = bibliographic data verified but the specific content could not be read; NOT FOUND; CONFLICTING.

---

## Part A: methods

### 1. Chen et al. 2021 (Codex): unbiased pass@k - VERIFIED

- Source: https://arxiv.org/abs/2107.03374 (arXiv:2107.03374, v1 7 Jul 2021, v2 14 Jul 2021).
- Title: "Evaluating Large Language Models Trained on Code". Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, and 53 others (58 authors). 2021.
- Fact (Section 2.1 "Functional Correctness", Equation 1): "we generate n >= k samples per task (in this paper, we use n = 200 and k <= 100), count the number of correct samples c <= n which pass unit tests, and calculate the unbiased estimator" pass@k := E_Problems[1 - C(n-c, k) / C(n, k)]   (1).
- Numerically stable form (Figure 3): `if n - c < k: return 1.0` then `1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))`.
- Why not 1-(1-p)^k (Section 2.1 and Appendix A "Estimating pass@k"): "One may be tempted to estimate pass@k with 1-(1-p̂)^k ... but we show that it is biased in Appendix A." Appendix A: it "results in a consistent underestimate ... The gap doesn't fully close even when n > 5k". Equation (1) "is unbiased, because it estimates the fail probability (1-pass@1)^k as the probability of drawing k failed samples without replacement."

### 2. Evan Miller 2024, "Adding Error Bars to Evals" - VERIFIED

- Source: https://arxiv.org/abs/2411.00640 (arXiv:2411.00640v1, stat.AP, 1 Nov 2024). Single version.
- Title: "Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations". Evan Miller (Anthropic). 2024.
- Framing (Section 2): questions are drawn from "a (hypothetical, infinite, unseen) super-population of questions"; score s_i = x_i + eps_i (conditional mean plus zero-mean noise).
- CLT standard error: Eq. 1 (SE = sqrt(Var(s)/n)), Eq. 2 Bernoulli case, Eq. 3 95% CI = mean +/- 1.96 SE. Notes bootstrapping is "unnecessary unless a complicated sampling scheme or estimator is being used."
- Clustered SEs (Section 2.2, Eq. 4; derivation Appendix A): needed when questions are drawn in groups; "a naive application of Equation 1 will yield inconsistent standard errors." Table 4 shows clustered SEs "can be over 3X larger than naive standard errors."
- Resampling / multiple samples per question (Section 3.1): score each question as the mean of K samples, Var(s_i) = sigma_i^2 / K; "Once E[sigma_i^2]/K << Var(x), increasing K further will have little effect." Warning: "computing a pooled standard error across all KN answers will be inconsistent." Section 3.2: use next-token probabilities when there is no chain of thought. Section 3.3 "Don't touch the thermostat!": do not lower temperature to reduce variance.
- Paired differences (Section 4.2, Eq. 7; clustered-paired Eq. 8): SE_{A-B,paired} = sqrt(Var(s_A - s_B)/n). "Because eval question scores are likely to be positively correlated, even across unrelated models, paired differences represent a 'free' reduction in estimator variance ... We therefore recommend using the paired version of the standard error estimate wherever practicable." Also SE_paired = sqrt(SE_A^2 + SE_B^2 - 2 SE_A SE_B Corr(s_A, s_B)).
- Power analysis (Section 5, Eq. 9 and 10; cluster-adjusted versions in Appendix C): n = (z_{alpha/2} + z_beta)^2 (omega^2 + sigma_A^2/K_A + sigma_B^2/K_B) / delta^2, with omega^2 = Var(x_A) + Var(x_B) - 2Cov(x_A, x_B). Worked example: detecting delta = 0.03 at 80% power, alpha = 0.05, omega^2 = 1/9 needs about 969 independent questions. Eq. 10 inverts to the Minimum Detectable Effect; example: raising K from 1 to 10 at n = 198 cuts MDE "from 13.2% to 7.5%."
- Gap for us: the paper does not treat multiple comparisons across many candidate models; that comes from items 5 and 6.

### 3. Dutta et al. 2024, "Accuracy is Not All You Need" - VERIFIED

- Source: https://arxiv.org/abs/2407.09141 (arXiv:2407.09141v1, 12 Jul 2024); NeurIPS 2024 poster https://neurips.cc/virtual/2024/poster/95234.
- Title: "Accuracy is Not All You Need". Abhinav Dutta, Sanjeev Krishnan, Nipun Kwatra, Ramachandran Ramjee (Microsoft Research India). NeurIPS 2024.
- Flips definition (Section 2): "measures the % of answers that changed from correct -> incorrect and incorrect -> correct, between baseline and quantized model". Wrong-to-wrong changes are excluded; including them for MCQ would raise flips "by another 20-40%".
- KL divergence (Section 2, Eq. 1): mean token-level KL(P_baseline || P_quantized) over answer-option tokens and samples.
- Core argument (Section 2, end): "The target of a compression scheme is to create a more efficient model that mimics the baseline model as closely as possible and not necessarily to create a more capable model ... Hence, we argue that distance metrics are more suitable for judging the effectiveness of quantization or compression schemes."
- Evidence (Section 1 and 4.1): accuracy differences are mostly <= 2% while flips are >= 5% (up to 13.6%); "Lower bit quantization schemes have greater %flips"; KLD and flips "are well correlated ... Spearman correlation on the MMLU benchmark is 0.981"; harder tasks show more flips; MMLU flips correlate with MT-Bench degradation (Section 6).
- Perplexity (Section 4.3): per-token gains and losses cancel, so "perplexity alone is also inadequate ... along with perplexity, KL-Divergence between the distributions generated by the baseline and optimized models should also be reported."
- Limitation they state (Section 7): "Flips is only a warning that the behaviour of a model and its compressed version is different - this may or may not materialize as visible degradation."

### 4. Kurtic et al. 2024, "Give Me BF16 or Give Me Death" - VERIFIED

- Source: https://arxiv.org/abs/2411.02355 (arXiv:2411.02355; PDF read is v4, 26 May 2026); ACL 2025 Long Papers, pp. 26872-26886, DOI 10.18653/v1/2025.acl-long.1304, https://aclanthology.org/2025.acl-long.1304/.
- Title: "'Give Me BF16 or Give Me Death'? Accuracy-Performance Trade-Offs in LLM Quantization". Eldar Kurtic, Alexandre Marques, Shubhra Pandit, Mark Kurtz, Dan Alistarh (Red Hat AI; ISTA). Preprint 2024, ACL 2025.
- How it evaluates (Section 3.1, 4.x): Llama-3.1 8B/70B/405B Instruct in W8A8-FP, W8A8-INT, W4A16-INT; academic benchmarks (Open LLM Leaderboard V1 and V2), real-world (Arena-Hard-Auto-v0.1 averaged over two runs, HumanEval/HumanEval+ pass@1 via EvalPlus, RULER 4k-128k), reasoning (DeepSeek-R1-Distill on AIME 2024, MATH-500, GPQA-Diamond with temperature 0.6, top-p 0.95, "generating 20 responses per query to estimate the pass@1 score"), plus text similarity to BF16 outputs (ROUGE-1, ROUGE-L, BERTScore, STS) under greedy decoding. Results reported as "recovery" relative to the BF16 baseline (not given a formal formula in the text; used as quantized score as a % of BF16 score). "over 500,000 evaluations" (abstract).
- Holdout discipline we should copy (Section 4.1): "ensuring generalization by optimizing quantization hyperparameters on V1 while validating results on V2."
- Noise point (Section 4.3): "The repetitive sampling was important to estimate an accurate average performance for the benchmarks due to high variance across the relatively small datasets." Section 4.1: on GPQA and MuSR, near-random baselines are "reducing the reliability of accuracy recovery signals."
- Findings (abstract, Section 1): "(1) FP8 (W8A8-FP) is effectively lossless across all model scales, (2) well-tuned INT8 (W8A8-INT) achieves surprisingly low (1-3%) accuracy degradation, and (3) INT4 weight-only (W4A16-INT) is more competitive than expected, rivaling 8-bit quantization." Leaderboard V1: 8-bit averages 99.75% recovery, W4A16 99.36%. Reasoning: >99% recovery on average "except for the smallest models at INT4". GPTQ with MSE-optimal clipping beat AWQ on real-world tasks (Table 1).
- Caveat for us: their formats are GPTQ/AWQ/RTN in vLLM, not GGUF k-quants; the evaluation design transfers, the numbers do not.

### 5. Adaptive overfitting to a reused holdout

#### 5a. Dwork et al. 2015, "The reusable holdout" (Science) - VERIFIED (abstract); body via companion paper

- Source: https://doi.org/10.1126/science.aaa9375 (science.org returned 403; metadata from Crossref, abstract from PubMed PMID 26250683, https://pubmed.ncbi.nlm.nih.gov/26250683/).
- Title: "The reusable holdout: Preserving validity in adaptive data analysis". Cynthia Dwork, Vitaly Feldman, Moritz Hardt, Toniann Pitassi, Omer Reingold, Aaron Roth. Science 349(6248):636-638, 7 Aug 2015.
- Fact (abstract): "In common practice, however, data analysis is an intrinsically adaptive process, with new analyses generated on the basis of data exploration, as well as the results of previous analyses on the same data ... we show how to safely reuse a holdout data set many times to validate the results of adaptively chosen analyses."
- Mechanism (from the companion full paper, arXiv:1506.02629, "Generalization in Adaptive Data Analysis and Holdout Reuse", same six authors, NIPS 2015, Section 1): "in practice the holdout dataset is rarely used only once, and as a result the predictor may not be independent of the holdout set, resulting in overfitting to the holdout set." Static multiple-testing fixes "do not apply if the estimates or hypotheses tested on the holdout are chosen adaptively" (hyperparameter tuning is named as the prime example). Thresholdout (Section 1.1.1) answers with the training-set value unless it differs from the holdout value by more than a noisy threshold, so the analyst usually learns "just a single bit"; queries answerable are "exponential in n as long as the number of times that the analyst overfits is at most quadratic in n."

#### 5b. Blum and Hardt 2015, "The Ladder" - VERIFIED

- Source: https://arxiv.org/abs/1502.04585 (arXiv:1502.04585v1, 16 Feb 2015); ICML 2015, PMLR 37:1006-1014, https://proceedings.mlr.press/v37/blum15.html.
- Title: "The Ladder: A Reliable Leaderboard for Machine Learning Competitions". Avrim Blum, Moritz Hardt. 2015.
- Problem (abstract): "As participants are allowed to repeatedly evaluate their submissions on the leaderboard, they may begin to overfit to the holdout data that supports the leaderboard."
- Ladder (Section 3, Figure 1): release a new score only if it beats the previous best by more than a step eta; otherwise re-release the previous best. Error bound O((log(k)/n)^{1/3}) for k submissions and holdout size n (Section 1.1), versus error that scales with sqrt(k) for the plain Kaggle mechanism; lower bound Omega(sqrt(log(k)/n)).
- Parameter-free Ladder (Section 4, Figure 2): accept a submission only if R_S(f_t) < R_{t-1} - s/sqrt(n), where s = std(l_t - l_{t-1}) of per-example loss differences, i.e. a one-sided paired t-test ("A paired test has substantially more statistical power in settings where the loss vectors that are being compared are highly correlated"). Section 4.1: this "corresponds to refuting the null hypothesis roughly at the 0.15 significance level", and its use "is primarily heuristic" because of adaptivity.
- Boosting attack (Section 5, Theorem 5.1): an analyst who keeps random submissions that score better and takes a coordinate-wise majority can drive the public score to 1/2 - Omega(sqrt(k/n)) with no real skill. This is the exact failure mode of keep/revert loops on a fixed eval set.
- Relevance: the parameter-free Ladder is close to a ready-made keep/revert rule for our edit loop (paired per-question differences, keep only if improvement > 1 paired SE, never re-report a non-improving score).

### 6. Classical tests and sequential testing

#### 6a. McNemar 1947 - PARTIAL

- Source: https://doi.org/10.1007/BF02295996 (Springer, paywalled). PubMed PMID 20254758.
- Title: "Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages". Quinn McNemar. Psychometrika 12(2):153-157, June 1947 (Crossref and PubMed).
- Fact we rely on: the test for a difference between two correlated (paired) proportions, i.e. the same items scored correct/incorrect under two conditions, which uses only the discordant pairs. This is the right test for "BF16 vs candidate on the same questions" with binary scores, and the discordant counts are exactly Dutta et al.'s flips (correct->incorrect vs incorrect->correct).
- Not verified from the primary text: the exact form of McNemar's statistic (commonly given as (b - c)^2 / (b + c), chi-square with 1 df) - full text is paywalled; only bibliographic data were confirmed.

#### 6b. Benjamini and Hochberg 1995 - VERIFIED

- Source: https://doi.org/10.1111/j.2517-6161.1995.tb02031.x (OUP landing page read; full text read from the author scan at http://www.math.tau.ac.il/~ybenja/MyPapers/benjamini_hochberg1995.pdf).
- Title: "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing". Yoav Benjamini, Yosef Hochberg. JRSS Series B 57(1):289-300, 1995.
- Definition (Section 2.1): Q = V/(V+S), FDR Q_e = E(Q) = E{V/(V+S)}.
- Procedure (Section 3.1, procedure (1)): with ordered p-values P_(1) <= ... <= P_(m), "let k be the largest i for which P_(i) <= (i/m) q*; then reject all H_(i) i = 1, 2, ..., k."
- Theorem 1: "For independent test statistics and for any configuration of false null hypotheses, the above procedure controls the FDR at q*."
- Caveat for us: our candidate edits are scored on the same questions, so their test statistics are dependent. BH also holds under PRDS (positive regression dependence), and Benjamini and Yekutieli 2001 gives a version for arbitrary dependence ("The control of the false discovery rate in multiple testing under dependency", Annals of Statistics 29(4):1165-1188, doi 10.1214/aos/1013699998; bibliographic data verified via Crossref only).

#### 6c. Anytime-valid / sequential testing - VERIFIED

Recommended canonical citation for "many A/B comparisons with peeking": Johari et al. 2022, with Howard et al. 2021 for the confidence-sequence machinery and Wang and Ramdas 2022 for FDR across many such tests.

- Johari, Koomen, Pekelis, Walsh, "Always Valid Inference: Continuous Monitoring of A/B Tests", Operations Research 70(3):1806-1821, 2022, doi 10.1287/opre.2021.2135; arXiv:1512.04922 (v3, 16 Jul 2019). Abstract: fixed-horizon p-values "are wholly unreliable if users endogenously choose samples sizes by continuously monitoring their tests." Definition 1 (Section 4): an always-valid p-value process satisfies P_theta0(p_T <= s) <= s for any stopping time T. Built on the mixture SPRT (mSPRT, Section 5). Section 1 item 4: always-valid p-values plug into FWER and FDR control "in the sequential setting under some assumptions on the user's stopping time."
- Howard, Ramdas, McAuliffe, Sekhon, "Time-uniform, nonparametric, nonasymptotic confidence sequences", Annals of Statistics 49(2):1055-1080, 2021, doi 10.1214/20-AOS1991; arXiv:1810.08240. Abstract: "A confidence sequence is a sequence of confidence intervals that is uniformly valid over an unbounded time horizon"; Section 1: continuous monitoring with fixed-sample methods "inflates Type I error substantially."
- Ramdas, Grunwald, Vovk, Shafer, "Game-Theoretic Statistics and Safe Anytime-Valid Inference", Statistical Science 38(4):576-601, 2023, doi 10.1214/23-STS894; arXiv:2210.01948 (survey).
- Wang and Ramdas, "False Discovery Rate Control with E-values", JRSS B 84(3):822-852, 2022, doi 10.1111/rssb.12489; arXiv:2009.02824. Abstract: "unlike the usual BH procedure, the e-BH procedure controls the FDR at the desired level - with no correction - for any dependence structure between the e-values." Directly useful because our candidate comparisons share questions and are therefore dependent.

### 7. Quantization and reasoning models (2025-2026)

#### 7a. Liu et al. 2025, "Quantization Hurts Reasoning?" - VERIFIED (arXiv id 2504.04823 is correct)

- Source: https://arxiv.org/abs/2504.04823 (v2, 18 Aug 2025). "Published as a conference paper at COLM 2025" (PDF header).
- Title: "Quantization Hurts Reasoning? An Empirical Study on Quantized Reasoning Models". Ruikang Liu, Yuxuan Sun, Manyi Zhang, Haoli Bai, Xianzhi Yu, Tiezheng Yu, Chun Yuan, Lu Hou (Tsinghua SIGS; Huawei Noah's Ark). 2025.
- Setup (Section 3.1): DeepSeek-R1-Distill Qwen/Llama 1.5B-70B, QwQ-32B, Qwen3-8B; AIME-120, MATH-500, GSM8K, GPQA-Diamond, LiveCodeBench; temperature 0.6, top-p 0.95, max 32,768 generated tokens, "we repeat the experiments with three different seeds to reduce the evaluation variations."
- Findings (Section 1 list): "8-bit weight-activation quantization preserves accuracy ... 4-bit weight-only quantization or KV cache quantization also achieves near-lossless results (<=1% drop)"; "Harder tasks (e.g., AIME-120) suffer up to 4x greater degradation than simpler ones (e.g., GSM8K)"; model origin (distilled vs RL) changes sensitivity.
- Output length (Section 4.1): "for various quantization configurations (e.g., W4G128, W8A8KV8, and KV4), the generated output lengths closely align with those of the BF16 models. However, under more aggressive low-bit quantization (e.g., W3G128 and W4A4KV4), LLMs tend to produce longer outputs", most in small models. Abstract: "Contrary to expectations, quantized models do not exhibit increased output lengths."
- Early termination (Section 4.4): used as a test-time-scaling control ("For suppression, early termination forces partial reasoning integration; for promotion, 'wait' tokens extend reasoning"). Longer reasoning helps quantized models, but "the increasing rates of quantized LLMs are generally lower than that of BF16."
- Calibration data (Section 4.2): "using reasoning data for calibration is crucial for quantization methods that rely heavily on the calibration data for quantization error compensation (e.g. GPTQ)"; switching GPTQ calibration from WikiText2 to Numina-Math-1.5 gave "an average accuracy gain of 9.8%". Directly relevant to building our imatrix from reasoning text (item 12).

#### 7b. Lotfi et al. 2026, "Quantized Reasoning Models Think They Need to Think Longer, but They Do Not" - VERIFIED

- Source: https://arxiv.org/abs/2606.00206 (v1, 29 May 2026). A separate Meta paper, not a retitled 2504.04823 (a web-search summary claimed otherwise; the PDFs show different authors).
- Authors: Sanae Lotfi, Polina Kirichenko, Steven Li, Zechun Liu (FAIR at Meta; Meta AI). 2026.
- Findings: aggressive PTQ "reduces accuracy while increasing chain-of-thought (CoT) length" (abstract). Mild quantization (W8A8KV8, 4-bit AWQ/GPTQ) "largely preserves accuracy, with CoT lengths remaining close to the BF16 baseline" (Section 4); 3-bit AWQ on R1-Distill-Qwen-1.5B MATH-500: accuracy 85.6% -> 47.0%, mean CoT 5.2K -> 23.4K tokens.
- Termination failure (Section 1): "in up to 52% of failures, the quantized model does produce the correct answer at some intermediate reasoning step, but then abandons it ... they fail because they cannot stop thinking." Overthinking is 52% of errors under AWQ 3-bit vs 26% in BF16.
- Mechanism (Section 1): token-level KL between quantized and BF16 under identical prefixes is highest on "Wait", "But", "Alternatively" and correlates with BF16 next-token entropy; mathematical tokens have the lowest KL. This supports per-token KLD measured on reasoning traces (item 13) rather than on wiki text.

#### 7c. Lian et al. 2026, "Quantization Inflates Reasoning" - VERIFIED

- Source: https://arxiv.org/abs/2606.25519 (v2, 29 Jun 2026).
- Title: "Quantization Inflates Reasoning: Token Inflation as a Hidden Cost of Low-Bit Reasoning Models". Xinyu Lian, Walid Krichene, Beichen Huang, Masahiro Tanaka, Olatunji Ruwase, Li Zhang, Minjia Zhang. 2026.
- Setup (Section 3): Qwen3-4B-Thinking-2507, Phi-4-Reasoning-Plus, and the MoE Qwen3-30B-A3B-Thinking; INT4 and INT3 weight-only (RTN, GPTQ, AWQ, HQQ, ParoQuant, group 128); vLLM at temperature 0; 100 questions per benchmark (seed 42), AIME25 full 30.
- Findings (abstract, Section 5): "INT4/INT3 quantization can preserve accuracy but increase reasoning-token usage"; "INT4 usually leads to mild but measurable inflation, while INT3 produces substantially larger increases." Metric CTIR = relative change in mean CoT tokens vs BF16 (Eq. 3). For Qwen3-30B-A3B at INT4 (Table 2): RTN +43.0%, AWQ +14.4%, GPTQ +3.7%, HQQ +3.9% average CTIR. Inflation comes with more steps and more step-level repetition (Section 6).
- CONFLICTING (mild) with 7a: Liu et al. report W4G128 output lengths aligned with BF16; Lian et al. report measurable INT4 inflation, strongly method-dependent (RTN and AWQ inflate, GPTQ barely). Both agree that 3-bit and W4A4 inflate length. Note Lian et al. use greedy decoding on 100-question subsets, so single cells are noisy.
- Implication for us: track CoT length and finish reason ("length" vs "stop", item 14) per question as first-class metrics, not only accuracy.

### 8. LiveCodeBench: contamination-free evaluation by release date - VERIFIED

- Source: https://arxiv.org/abs/2403.07974 (v2, 6 Jun 2024); ICLR 2025, https://proceedings.iclr.cc/paper_files/paper/2025/hash/94074dd5a072d28ff75a76dabed43767-Abstract-Conference.html.
- Title: "LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code". Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida I. Wang, Armando Solar-Lezama, Koushik Sen, Ion Stoica. 2024 (ICLR 2025).
- Argument (Section 1, principle 1 "Live updates to prevent contamination"): decontamination by exact or fuzzy matching "can be a non-trivial task ... and can be evaded using simple strategies like rephrasing." So "we collect problems from weekly contests on competition platforms and tag them with a release date. Next, for newer models, we only consider problems released after the model's cutoff date to ensure that the model has not encountered the exact problem in the training dataset."
- Mechanism (Section 3.1 "Scrolling through time"): each problem carries its contest date; for a model's cutoff date (or release date if unpublished) "we can measure the performance of the model on benchmark problems released after the cutoff date."
- Evidence (Section 5.1 "Avoiding Contamination", Figure 1): "a stark drop in the performance of DS-Ins-33B model after Aug. 2023 (right before its release date)", and GPT-4-O drops on problems after its November cutoff. ICLR abstract: "time-segmented evaluations serve as a robust approach to evade contamination."
- Also relevant (Section 1 finding 3, Section 5.2): models that do well on HumanEval but not LiveCodeBench "might be overfitting on the benchmark."

---

## Part B: llama.cpp tooling (local source)

### 9. llama-bench depth flag - VERIFIED

File: `/srv/src/llama.cpp/tools/llama-bench/llama-bench.cpp` (same in the eval checkout).

- Flag: `-d, --n-depth <n>` (usage line 464, parsed at 585-591, default `{ 0 }` at 390). Comma lists and ranges accepted ("Multiple values can be given ... Ranges can be given as 'first-last' or 'first-last+step' or 'first-last*mult'").
- Related: `-p, --n-prompt` (default 512), `-n, --n-gen` (default 128), `-pg <pp,tg>` (line 463), `-r, --repetitions` (default 5, line 434), `--no-warmup`, `-o, --output <csv|json|jsonl|md|sql>` (line 437), `-oe` for stderr.
- What it measures (lines 2432-2471): for each rep the KV cache is cleared, then `n_depth` tokens are prefilled (or the saved state for that depth is restored, `is_cached`), and only then `t_start = get_time_ns()` (line 2471) starts the timer. So `pp512 @ d32768` is prefill throughput of 512 new tokens with 32768 tokens already in KV, and `tg128 @ d32768` is single-token decode throughput at that depth. The depth prefill is excluded from timing. Label format `" @ d%d"` (lines 2064-2066). Context is sized `n_ctx = n_prompt + n_gen + n_depth` (line 1279).
- t/s = 1e9 * (n_prompt + n_gen) / sample_ns per rep, reported as mean +/- stdev (lines 1535-1545); raw `samples_ts` and `samples_ns` appear in json/jsonl output.
- Caveats from the code: tokens are `std::rand() % n_vocab` (test_prompt line 2139, test_gen line 2169), so MoE expert routing sees random tokens, not real text, and there is no speculative/MTP draft option in llama-bench (no draft flags found). Decode speed with MTP must be measured through llama-server timings (item 14). The MoE-routing point is my inference from the code, not a documented claim.

### 10. gguf_dump - VERIFIED

- Path: `/srv/src/llama.cpp/gguf-py/gguf/scripts/gguf_dump.py` (identical in the eval checkout); console entry point `gguf-dump = "gguf.scripts.gguf_dump:main"` in `gguf-py/pyproject.toml`.
- Options (lines 446-453): `model`, `--no-tensors`, `--json`, `--json-array`, `--data-offset`, `--data-alignment`, `--markdown`, `--verbose`.
- Default text output per tensor (line 66): index, `n_elements`, shape padded to 4 dims, type name, tensor name. No byte size.
- `--json` (lines 69-101): emits `{"filename", "endian", "metadata", "tensors"}`; each tensor has `index`, `shape`, `type`, `offset`. No byte size, and `offset` is `tensor.field.offset` (the position of the tensor-info record in the header), not the tensor data offset. Array metadata values are omitted unless `--json-array`.
- `--markdown` (lines 357-430): has a "Tensor Data Offset" table with real `data_offset` and `Data Size (B)` (`tensor.n_bytes`, in hex), plus per-tensor Elements, Shape, Type, BPW, and per-group and whole-model BPW.
- For per-tensor byte sizes in machine-readable form, use `gguf.GGUFReader` directly: `ReaderTensor` has `name, tensor_type, shape, n_elements, n_bytes, data_offset, data, field` (`gguf-py/gguf/gguf_reader.py` lines 105-113).

### 11. llama-quantize per-tensor overrides and imatrix filters - VERIFIED

File: `/srv/src/llama.cpp/tools/quantize/quantize.cpp` (usage lines 124-183; identical usage block in the eval checkout).

- `--tensor-type tensor_name=ggml_type` (line 147), repeatable, example `--tensor-type attn_q=q8_0`. The name part is lower-cased (line 414) and matched with `std::regex_search` against each tensor name, first matching pattern wins (`src/llama-quant.cpp` lines 177-216, match at 213). So patterns are regex substrings, e.g. `blk\.1[0-9]\.ffn_down_exps=q6_k`.
- `--tensor-type-file tensor_types.txt` (line 151): same `name=type` entries separated by spaces or newlines.
- `--output-tensor-type ggml_type`, `--token-embedding-type ggml_type`, `--leave-output-tensor`, `--pure` (no k-quant mixtures), `--prune-layers L0,L1,...`, `--keep-split`, `--override-kv KEY=TYPE:VALUE`, `--dry-run`, `--max-buffer-size MiB`.
- `--imatrix file_name` (line 137): load importance matrix (gguf or legacy dat).
- `--include-weights tensor_name` / `--exclude-weights tensor_name` (lines 139-141): filter which tensors receive imatrix data; matching is plain substring (`std::string::find`, `prepare_imatrix` lines 324-375), not regex. "--include-weights and --exclude-weights cannot be used together" (line 181).
- Fork extras present here: `--target-bpw n`, `--target-size n`, `--target-exclude type[,...]`, `--state-file` (automatic per-tensor type selection to a size or bpw budget).
- `--allow-requantize` is required to quantize an already-quantized tensor (`src/llama-quant.cpp` line 3694 throws "requantizing from type %s is disabled"); usage warns it "can severely reduce quality compared to quantizing from 16bit or 32bit". For per-tensor experiments, start from the BF16 GGUF.

### 12. llama-imatrix on custom (reasoning-domain) text - VERIFIED

Files: `/srv/src/llama.cpp/tools/imatrix/imatrix.cpp`, options in `common/arg.cpp`.

- Inputs: `-m model.gguf -f some-text.txt [-o imatrix.gguf]` (usage lines 25-31). Defaults set in main: `out_file = "imatrix.gguf"`, `n_ctx = 512` (lines 1824-1826).
- Text handling: the whole `-f` file is tokenized as raw text, `common_tokenize(ctx, params.prompt, true, params.parse_special)` (line 1435). No chat template is applied. Special tokens such as `<|im_start|>` or `<think>` are only parsed as specials with `--parse-special` (arg.cpp 3231). So a reasoning corpus should be pre-rendered with the model's chat template and run with `--parse-special`.
- Chunking: split into chunks of `-c` tokens; BOS inserted at the start of each chunk if the vocab adds BOS (line 1515); needs at least `2*n_ctx` tokens (line 1450).
- Options: `-c/--ctx-size`, `--chunks N` (max chunks, arg.cpp 1740), `--chunk/--from-chunk N` (skip first N), `--output-format {gguf,dat}` (default gguf), `-ofreq/--output-frequency N` (default 10), `--save-frequency N` (default 0), `--in-file FNAME` (comma list; combine or continue existing imatrices, arg.cpp 1815), `--process-output` (collect for `output.weight`, default false), `--ppl/--no-ppl` (default on), `--show-statistics` (print stats then exit), and in this fork `--nextn` (collect for MTP/NextN layers, arg.cpp 3202) and `--model-draft` (sets `load_mtp`, forces draft `n_max = 0`, needs `--batch-size` <= `--ctx-size`; lines 1835-1838 and 1859-1866).
- MoE: expert matmuls (`GGML_OP_MUL_MAT_ID`) are collected per expert with per-expert counts (lines 597-680). Experts never routed by the corpus produce "has partial data (x%)" warnings, and tensors with no data are skipped (lines 769-808). A narrow reasoning corpus can therefore leave some of Qwen4-35B-A3B's experts without imatrix data, so check those warnings.

### 13. llama-perplexity KL divergence - VERIFIED; per-token KLD is NOT saved

Files: `/srv/src/llama.cpp-eval/tools/perplexity/perplexity.cpp`, `common/arg.cpp`, `tools/perplexity/README.md`.

- Flags (arg.cpp 2501-2512): `--kl-divergence-base FNAME` (alias `--save-all-logits`) sets the logits file; `--kl-divergence` computes KLD against it.
- Workflow (README lines 16-23): run the BF16 model with `--kl-divergence-base file.kld -f text` to save logits (file is very large: "37 GiB for LLaMA 3 when using the Wikitext-2 test set"), then run the quantized model with `--kl-divergence-base file.kld --kl-divergence`. The second run reads the tokens from the file (lines 1716-1720), so `-f` is not needed there; `-c` must be at least the base run's n_ctx.
- What is stored: per token, log-probs quantized to uint16 with a per-token scale and minimum, covering only logits within 16 nats of the max (lines 79-106). KLD sums only base tokens with log-prob > -16 (line 230). Only the second half of each chunk is scored (`first = n_ctx/2`, line 1776).
- Outputs: a per-chunk table "chunk PPL ln(PPL(Q)/PPL(base)) KL Divergence Δp RMS Same top p" (line 1841). These per-chunk values are running cumulative means, because `kld` accumulates across chunks. Final summary (lines 1891-1990): Mean PPL(Q), PPL(base), correlation, ln-ratio, ratio, difference; Mean KLD +/- uncertainty, Maximum, 99.9/99/95/90%, Median, 10/5/1/0.1%, Minimum KLD; Δp mean and percentiles, RMS Δp, "Same top p".
- Per-token KLD: computed into the in-memory `kld_values` array (line 283) and then sorted for percentiles (line 1893). It is never written to disk: the only file writes are the base logits file (lines 459-523 and 172). Not available without a code change. Workaround without code changes: per-chunk means can be recovered by differencing the printed running means (chunk k mean = k*m_k - (k-1)*m_{k-1}, since every chunk scores the same token count), limited to the 5 printed decimals.
- Statistical caveat: the "+/-" on Mean KLD assumes independent Gaussian per-token values (README line 23; `mean_and_uncertainty`, lines 1754-1762). Tokens within a chunk are correlated, so in Miller's terms (item 2) this SE is unclustered and likely too narrow; chunk-level clustering is the defensible unit.

### 14. llama-server per-request timings and draft acceptance - VERIFIED

Files: `/srv/src/llama.cpp/tools/server/server-common.cpp`, `server-common.h`, `server-task.cpp`, `server-context.cpp`.

- `timings` object (`server_slot_stats::to_json`, server-common.cpp lines 149-170): `cache_n`, `prompt_n`, `prompt_ms`, `prompt_per_token_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms`, `predicted_per_token_ms`, `predicted_per_second`, and when speculative drafting ran (`n_draft_tokens > 0`) `draft_n` and `draft_n_accepted`.
- Definitions (server-common.h lines 451-530): `prompt_ms` = prompt-start to last prompt batch; `predicted_ms` = last prompt batch to last generated token; `predicted_per_token_ms` and `predicted_per_second` divide by `n_gen - 1` decode steps ("the first token is free, it comes from the logits of the last prompt batch").
- Where it appears: top-level `timings` in the OAI-compatible chat/completions response when stats are set (server-task.cpp lines 398-400 and others), and in the native `/completion` final response next to `tokens_predicted`, `tokens_evaluated`, `truncated`, `stop_type` (`eos`, `word`, `limit`, `none`), `stopping_word`, `tokens_cached` (lines 332-350). Sent on the final response, or on every chunk with request field `timings_per_token: true` (server-context.cpp lines 2438-2441).
- Truncation detection: OAI `finish_reason` is `"length"` unless the stop was a stop word or EOS (`"stop"`, or `"tool_calls"`); the native field is `stop_type: "limit"`. This is the per-request signal for reasoning runs that hit the max-token budget (item 7).
- Not in the per-request JSON: the number of verification steps (`n_draft_verif_steps`). It appears only in the slot log line "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f" (server-context.cpp 814-834, per-position rates at trace level) and in Prometheus `/metrics` as `spec_decode_num_draft_tokens_total`, `spec_decode_num_accepted_tokens_total`, `spec_decode_num_drafts_total` (server-task.cpp 1612-1623).

---

## Could not verify

- McNemar 1947: full text is paywalled (Springer redirects to login; no free copy found). Bibliographic data verified via Crossref and PubMed; the exact statistic and the continuity correction were not read from the primary source.
- Dwork et al. 2015 Science full text: science.org returned HTTP 403. Only the PubMed abstract and Crossref metadata were read; the mechanism quotes come from the companion arXiv:1506.02629 (NIPS 2015), not from the Science article itself.
- Benjamini and Yekutieli 2001: bibliographic data only (Crossref); content cited second-hand through Wang and Ramdas 2022, Section 2.
- Kurtic et al.: "recovery" is used throughout but not given an explicit formula in the text I read; I describe it as quantized score as a % of BF16 score from usage ("recover approximately 99% of the unquantized BF16 baseline").
- Output-length effect at 4-bit is CONFLICTING across papers (Liu et al. 2025 "closely align" vs Lian et al. 2026 "mild but measurable inflation"). None of the three papers tested GGUF k-quants or llama.cpp, so no paper result transfers directly to Unsloth UD-Q4_K_XL.
- No primary source found that measures non-termination specifically (runs hitting the token cap) under quantization; the closest are Lotfi et al.'s "cannot stop thinking" overthinking analysis and Liu et al.'s use of early termination as a budget control.
- llama-bench on random tokens and MoE routing: whether this biases Qwen4-35B-A3B decode speed is my inference from the code, not a measured or documented fact.
