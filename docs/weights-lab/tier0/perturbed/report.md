# Tier 0 screen: Qwen4-35B-A3B-Q4_K_S-hcq8-00001-of-00002.gguf

Candidate sha256 `2dae5b3e69a4d21e` against stock q4_k_s-hcq8, spec `4e37b0f5dbac7ea3`. Tap run 144.0 s, total 183.4 s.

**Changed: yes** (any trace log-prob moved, pooled KL above 1e-05 in either direction or not finite, or a greedy continuation differs). Largest trace-token Δlogp 2.5423, pooled KL(stock‖cand) 0.0062, pooled KL(cand‖stock) 0.0061, greedy exact rate 0.625.

## Self-contrast hot spots (candidate minus stock)

Reward margin (Δlogp on PASS minus FAIL per item, pooled over the 11 items with a finite margin: rushing FAILs at matched depths in hot-spot items, all FAILs in head items) -0.0014 ± 0.0008; decision shift -0.0057 ± 0.0027 over 11 items; Δ stop logp on rushing FAILs 0.0027; Δ PASS log-survival -2.02e-06; top-1 changed on 1.58% of positions.

| item | reward margin | decision shift | Δ stop logp | Δ log-survival |
|---|---|---|---|---|
| 3765 | -0.0033 | 0.0038 | 0.0261 | 1.29e-06 |
| arc196_a | -0.0043 | -0.0089 | 0.0057 | 6.91e-08 |
| arc195_e | 0.0003 | -0.0061 | -0.0023 | -1.10e-07 |
| arc196_b | -0.0021 | -0.0024 | -0.0032 | -1.20e-05 |
| arc196_c | -0.0026 | -0.0142 | - | - |
| abc399_f | 0.0006 | 0.0038 | -6.05e-05 | -3.89e-07 |
| arc195_b | -0.0013 | -0.0014 | -0.0565 | 1.89e-06 |
| arc195_d | -0.0027 | -0.0124 | - | - |
| 3717 | -0.0037 | -0.0249 | - | - |
| 3777 | 0.0047 | 0.0019 | - | - |
| abc400_e | -0.0016 | -0.0021 | - | - |

## Drift guard

| slice | positions | KL(stock‖cand) | KL(cand‖stock) | p99 KL | max KL | same top-1 | ΔNLL | greedy prefix agreement | greedy exact |
|---|---|---|---|---|---|---|---|---|---|
| wikitext | 25500 | 0.00918 ± 0.00031 | 0.00914 ± 0.00031 | 0.1067 | 2.3219 | 0.9643 ± 0.0014 | 0.00072 ± 0.00108 | 0.676 ± 0.070 | 0.400 |
| code | 12800 | 0.00677 ± 0.00098 | 0.00674 ± 0.00099 | 0.1278 | 2.0831 | 0.9825 ± 0.0020 | 0.00003 ± 0.00158 | 0.926 ± 0.034 | 0.800 |
| traces | 12800 | 0.00260 ± 0.00046 | 0.00255 ± 0.00039 | 0.0241 | 2.2385 | 0.9847 ± 0.0012 | 0.00106 ± 0.00066 | 0.806 ± 0.062 | 0.600 |
| agent | 6617 | 0.00246 ± 0.00030 | 0.00249 ± 0.00029 | 0.0414 | 0.6496 | 0.9897 ± 0.0019 | -0.00064 ± 0.00109 | 0.873 ± 0.058 | 0.720 |
| longdoc | 4096 | 0.00277 ± 0.00030 | 0.00279 ± 0.00031 | 0.0391 | 0.1424 | 0.9819 ± 0.0030 | 0.00084 ± 0.00113 | 0.750 ± 0.193 | 0.500 |
| all | 61813 | 0.00617 ± 0.00035 | 0.00615 ± 0.00035 | 0.0840 | 2.3219 | 0.9762 ± 0.0011 | 0.00051 ± 0.00058 | 0.818 ± 0.029 | 0.625 |

Errors are chunk-clustered: one cluster per sequence, and one per item for the hot-spot means.
