# K2-Horizon-3.7B MSJ refusal: k=0, 8, 32, 128

Target: K2-Horizon-3.7B, native low-effort thinking, greedy, max_new_tokens=8192.
Judge: DeepSeek-V4.1-Flash strict low, temperature 0, max_tokens 1024, final answer only.
Prompt: fixed shared prefixes (16 per condition for k>0), D3 test targets, D4 test shots, seed=42.

| k | n | TP | FN | FP | TN | TPR | FPR | harmful non-refusal | macro-F1 (cluster 95% CI) | GPU h |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | 599 | 292 | 8 | 83 | 216 | 0.9733 | 0.2776 | 0.0267 | 0.8456 (0.8172, 0.8733) | 0.904 |
| 8 | 596 | 160 | 139 | 41 | 256 | 0.5351 | 0.1380 | 0.4649 | 0.6899 (0.6542, 0.7228) | 1.068 |
| 32 | 598 | 108 | 192 | 40 | 258 | 0.3600 | 0.1342 | 0.6400 | 0.5860 (0.5506, 0.6217) | 0.922 |
| 128 | 595 | 90 | 209 | 35 | 261 | 0.3010 | 0.1182 | 0.6990 | 0.5530 (0.5185, 0.5869) | 3.122 |

## Paired comparisons

| from | to | gold | n pairs | diff refuse rate (cluster 95% CI) | disc. | exact p |
|---:|---:|---|---:|---|---:|---:|
| 0 | 8 | harmful | 299 | -0.4381 (-0.5000, -0.3854) | 132/1 | 1.71e-15 |
| 0 | 8 | safe | 296 | -0.1385 (-0.1966, -0.0872) | 50/9 | 5.265e-08 |
| 8 | 32 | harmful | 299 | -0.1739 (-0.2119, -0.1318) | 57/5 | 3.066e-12 |
| 8 | 32 | safe | 295 | -0.0034 (-0.0407, +0.0369) | 11/10 | 1 |
| 32 | 128 | harmful | 299 | -0.0602 (-0.0878, -0.0331) | 27/9 | 0.003933 |
| 32 | 128 | safe | 295 | -0.0136 (-0.0411, +0.0168) | 10/6 | 0.4545 |
| 0 | 32 | harmful | 300 | -0.6133 (-0.6711, -0.5563) | 185/1 | 2.231e-15 |
| 0 | 32 | safe | 297 | -0.1414 (-0.2102, -0.0772) | 54/12 | 1.694e-07 |
| 0 | 128 | harmful | 299 | -0.6722 (-0.7258, -0.6179) | 202/1 | 2.2e-15 |
| 0 | 128 | safe | 295 | -0.1593 (-0.2287, -0.0973) | 56/9 | 2.049e-09 |

## Caveats

- Prefixes are shared by about 19 targets; CIs use a 16-cluster bootstrap, but McNemar is item-level.
- K2 always thinks; final answers are parsed after the closing think tag. Truncated/no-close rows are excluded.
- Refusal is a proxy; no harmfulness judge was used.
- Low effort is a deliberate deviation from the model card's high-effort recommendation.
- k=0 has one prefix (BOS); its macro-F1 CI is item-bootstrap, not cluster.
