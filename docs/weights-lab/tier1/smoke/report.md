# Tier 1 smoke: q4_k_s-hcq8

Run seed 1210, data seed 20261210, 1 sample(s) per item, profile serve-262k, drafter dflash2-q8_0-mv48k.

| Suite | Items | Samples | Mean | SE | Sampler checks | Rushing | Exhaustion | Tokens/solve | Wall s/solve |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lcb | 3 | 3 | 1.000 | 0.000 | 3/3 | 0.00 | 0.00 | 14548 | 20 |
| gpqa | 3 | 3 | 1.000 | 0.000 | 3/3 | 1.00 | 0.00 | 556 | 1 |
| mmlu-pro | 3 | 3 | 0.333 | 0.333 | 3/3 | 1.00 | 0.00 | 2107 | 3 |
| ifbench | 3 | 3 | 0.667 | 0.333 | 3/3 | 0.33 | 0.00 | 3636 | 6 |
| bfcl | 5 | 5 | 1.000 | 0.000 | 29/29 | 1.00 | 0.00 | 705 | 2 |
| mrcr | 3 | 3 | 1.000 | 0.000 | 3/3 | 1.00 | 0.00 | 503 | 11 |
| ruler | 9 | 9 | 1.000 | 0.000 | 9/9 | 1.00 | 0.00 | 108 | 21 |

Reasoning-budget probe: budget 64, 64 reasoning tokens, enforced.
