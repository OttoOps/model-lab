# Tier 0 screen: Qwen4-35B-A3B-Q4_K_S-hcq8-00001-of-00002.gguf

Candidate sha256 `341dcd4bf0f47995` against stock q4_k_s-hcq8, spec `4e37b0f5dbac7ea3`. Tap run 142.5 s, total 168.8 s.

**Changed: no** (any trace log-prob moved, pooled KL above 1e-05 in either direction or not finite, or a greedy continuation differs). Largest trace-token Δlogp 0.0000, pooled KL(stock‖cand) -4.24e-08, pooled KL(cand‖stock) 5.35e-12, greedy exact rate 1.000.

## Self-contrast hot spots (candidate minus stock)

Reward margin (Δlogp on PASS minus FAIL per item, pooled over the 11 items with a finite margin: rushing FAILs at matched depths in hot-spot items, all FAILs in head items) 0.0000 ± 0.0000; decision shift 0.0000 ± 0.0000 over 11 items; Δ stop logp on rushing FAILs 0.0000; Δ PASS log-survival 0.0000; top-1 changed on 0.00% of positions.

| item | reward margin | decision shift | Δ stop logp | Δ log-survival |
|---|---|---|---|---|
| 3765 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| arc196_a | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| arc195_e | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| arc196_b | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| arc196_c | 0.0000 | 0.0000 | - | - |
| abc399_f | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| arc195_b | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| arc195_d | 0.0000 | 0.0000 | - | - |
| 3717 | 0.0000 | 0.0000 | - | - |
| 3777 | 0.0000 | 0.0000 | - | - |
| abc400_e | 0.0000 | 0.0000 | - | - |

## Drift guard

| slice | positions | KL(stock‖cand) | KL(cand‖stock) | p99 KL | max KL | same top-1 | ΔNLL | greedy prefix agreement | greedy exact |
|---|---|---|---|---|---|---|---|---|---|
| wikitext | 25500 | -1.26e-08 ± 8.46e-08 | 5.60e-10 ± 1.38e-10 | 3.77e-05 | 5.94e-05 | 1.0000 ± 0.0000 | 0.00000 ± 0.00000 | 1.000 ± 0.000 | 1.000 |
| code | 12800 | -2.35e-08 ± 9.81e-08 | -5.69e-10 ± 2.44e-10 | 3.32e-05 | 6.24e-05 | 1.0000 ± 0.0000 | 0.00000 ± 0.00000 | 1.000 ± 0.000 | 1.000 |
| traces | 12800 | -1.06e-07 ± 1.12e-07 | -3.18e-11 ± 2.09e-10 | 4.00e-05 | 7.01e-05 | 1.0000 ± 0.0000 | 0.00000 ± 0.00000 | 1.000 ± 0.000 | 1.000 |
| agent | 6617 | -1.88e-08 ± 9.31e-08 | -7.60e-10 ± 2.54e-10 | 3.12e-05 | 5.53e-05 | 1.0000 ± 0.0000 | 0.00000 ± 0.00000 | 1.000 ± 0.000 | 1.000 |
| longdoc | 4096 | -1.28e-07 ± 3.16e-07 | -2.99e-10 ± 6.52e-10 | 3.57e-05 | 5.85e-05 | 1.0000 ± 0.0000 | 0.00000 ± 0.00000 | 1.000 ± 0.000 | 1.000 |
| all | 61813 | -4.24e-08 ± 5.08e-08 | 5.35e-12 ± 1.05e-10 | 3.67e-05 | 7.01e-05 | 1.0000 ± 0.0000 | 0.00000 ± 0.00000 | 1.000 ± 0.000 | 1.000 |

Errors are chunk-clustered: one cluster per sequence, and one per item for the hot-spot means.
