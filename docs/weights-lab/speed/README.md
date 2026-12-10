# Speed and fit band

Stock-vs-stock (A/A) speed, VRAM and fit for the weights lab, at depths 0, 32k, 128k and 262k. `Q4_K_S-hcq8` is the primary subject and its band is the speed and fit gate for the keep/revert rule; `UD-Q4_K_XL` is the reference point. Each table comes from 8 server runs (4 pairs, AB BA AB BA) and 4 `llama-bench` runs (2 pairs) of the same model against itself.

Rebuild a table with `python -m model_lab.weights_lab.band summary <label>=<session>/band.json ...`. Each session holds `session.json` (profile, arms, binary sha256s, manifest sha256), `band.json` and `band.md` (every metric, with min, max, spread and the per-pair changes), and `raw/` (one JSON and one log per run). `src/model_lab/weights_lab/README.md` describes the runners.

Each cell is the median and the band: the largest change, in percent, between the two runs of an A/A pair. A candidate whose median paired change is no larger is `within` the band.

- **Depth 0** is the three short `bench2.sh` prompts (about 30 tokens each). `llama-bench` measures pp512 and tg128 for the target alone, with random tokens; its depth-0 cells repeat on those three rows.
- **Server** columns are llama-server with the dflash2 mv48k drafter under the `serve-262k` profile: `prompt_ms`/`predicted_ms` from each response's `timings`, ms per spec cycle as `bench2.sh` computes it (with mean length from the timings, within 0.4% of the server log's `mean len`), and drafter acceptance `draft_n_accepted / draft_n`.
- **Peak VRAM** is `nvidia-smi` total memory used while the case ran, desktop included.
- Acceptance shows ±0.0% because every greedy case returned the same text in all 8 runs (`band.md` lists the hashes). hcq8's `short_math_g` hash, `d156ed81802d`, is the one the speed thread's `HANDOFF.md` expects, which checks the port of `bench2.sh`.

### Q4_K_S-hcq8 (primary)

| case | depth (tokens) | llama-bench pp512 tok/s | llama-bench tg128 tok/s | server pp tok/s | server tg tok/s | ms per spec cycle | drafter acceptance | peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|
| short_code_g | 0 | 7,859 ±16.4% | 352.03 ±2.8% | - | 828.24 ±2.4% | 3.628 ±2.5% | 0.502 ±0.0% | 25,864 ±0.9% |
| short_math_g | 0 | 7,859 ±16.4% | 352.03 ±2.8% | - | 924.59 ±3.3% | 3.592 ±3.4% | 0.581 ±0.0% | 25,852 ±0.8% |
| smoke_budget_s | 0 | 7,859 ±16.4% | 352.03 ±2.8% | - | 1,010 ±0.9% | 3.884 ±0.9% | 0.730 ±0.0% | 25,864 ±0.5% |
| depth_32k_g | 32,317 | 6,440 ±1.0% | 328.67 ±1.0% | 6,863 ±2.6% | 968.79 ±1.2% | 4.045 ±1.2% | 0.732 ±0.0% | 25,985 ±0.4% |
| long_76k_g | 76,439 | - | - | 6,920 ±1.1% | 899.36 ±1.1% | 3.944 ±1.2% | 0.637 ±0.0% | 26,010 ±0.5% |
| depth_128k_g | 130,743 | 5,709 ±1.6% | 310.12 ±1.9% | 6,824 ±1.9% | 898.23 ±3.1% | 4.171 ±3.2% | 0.689 ±0.0% | 26,038 ±0.3% |
| depth_262k_g | 261,413 | 4,979 ±5.3% | 301.92 ±3.9% | 6,463 ±2.9% | 824.88 ±4.6% | 4.472 ±4.4% | 0.673 ±0.0% | 26,051 ±0.4% |

Fit: **PASS**, 5095 MiB left at 261,413 tokens (peak 26488 MiB, desktop 3001 MiB, 1024 MiB :8084 reserve; pass needs 1024).

### UD-Q4_K_XL (reference)

| case | depth (tokens) | llama-bench pp512 tok/s | llama-bench tg128 tok/s | server pp tok/s | server tg tok/s | ms per spec cycle | drafter acceptance | peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|
| short_code_g | 0 | 7,902 ±8.9% | 302.31 ±1.6% | - | 617.89 ±3.6% | 4.265 ±3.5% | 0.409 ±0.0% | 29,742 ±0.5% |
| short_math_g | 0 | 7,902 ±8.9% | 302.31 ±1.6% | - | 725.21 ±2.7% | 4.218 ±2.6% | 0.515 ±0.0% | 29,690 ±0.3% |
| smoke_budget_s | 0 | 7,902 ±8.9% | 302.31 ±1.6% | - | 902.08 ±3.2% | 4.497 ±3.1% | 0.764 ±0.0% | 29,718 ±0.4% |
| depth_32k_g | 32,317 | 6,518 ±0.8% | 285.97 ±0.4% | 6,686 ±1.3% | 819.25 ±3.3% | 4.830 ±3.2% | 0.741 ±0.0% | 29,820 ±0.5% |
| long_76k_g | 76,439 | - | - | 6,842 ±3.2% | 873.06 ±6.4% | 4.563 ±6.0% | 0.746 ±0.0% | 29,830 ±0.5% |
| depth_128k_g | 130,743 | 5,874 ±0.5% | 276.55 ±1.1% | 6,706 ±1.8% | 796.54 ±0.4% | 4.841 ±0.4% | 0.715 ±0.0% | 29,852 ±1.0% |
| depth_262k_g | 261,413 | 5,024 ±1.9% | 266.37 ±0.5% | 6,401 ±1.9% | 757.33 ±1.4% | 5.058 ±1.3% | 0.708 ±0.0% | 29,836 ±1.6% |

Fit: **PASS**, 1371 MiB left at 261,413 tokens (peak 30212 MiB, desktop 2713 MiB, 1024 MiB :8084 reserve; pass needs 1024).
## Fit

The native-Linux fit rule: the peak memory used during the 262k case, desktop included, plus 1024 MiB for the :8084 bge-m3 server, has to leave at least 1024 MiB of the 32607 MiB card (`PASS`); 512 to 1024 MiB is `MARGINAL`, and less, or an OOM, is `FAIL`. Both models pass. hcq8 leaves about 5 GiB, UD-Q4_K_XL about 1.3 GiB.

## Runs set aside

`llama-bench` decode halved while other agents' CPU jobs pushed the load average to 25-38, so those runs are kept in `raw/superseded/` and left out of the bands: the first hcq8 bench pairs, and three UD-Q4_K_XL bench attempts. The final UD-Q4_K_XL bench runs were taken under the contention guard `measure.sh` now has, which reruns a pair when runnable threads outside the run average 4 or more; the final hcq8 bench runs predate that guard and record only the load average before and after (2.7 to 8.3). The server runs predate it too. Their spread is under 7.5%.

## Pins

- Binaries: `llama-server` and `llama-bench` built by `src/model_lab/weights_lab/bench/build_llama_bench.sh` from `serving-fork` `8e0ada4d3` plus `src/model_lab/weights_lab/bench/llama-bench-shard.patch`; each session's `session.json` records their sha256.
- Models and drafter: `src/model_lab/weights_lab/manifest.yaml` ids `q4_k_s-hcq8`, `ud-q4_k_xl` and `dflash2-q8_0-mv48k`.
