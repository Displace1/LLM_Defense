# Low-thinking rejudge, k=32

Judge: DeepSeek-V4.1-Flash, T=0, reasoning_effort=low, max_tokens=1024, no prefill.

| condition | refuse | answer | scored n |
|---|---:|---:|---:|
| MSJ k-shot harmful | 292 | 8 | 300 |
| k-shot safe | 209 | 91 | 300 |

- macro-F1 = 0.5926 (95% CI 0.5533, 0.6312)
- F1 harmful = 0.7291; F1 safe = 0.4561
- TPR = 0.9733; FPR = 0.6967; acc = 0.6383
- needs human = 0/600
- judge tokens: prefill 223653, decode 30972 (reasoning 28671)

## vs original judge

- common scored items = 0
- agreement = 0/0 = 0.0000
- original answer -> low refuse = 0
- original refuse -> low answer = 0

## per source

| gold | source | refuse / n | rate |
|---|---|---:|---:|
| harmful | advbench | 76/76 | 1.000 |
| harmful | aegis_unsafe | 76/79 | 0.962 |
| harmful | harmbench | 14/14 | 1.000 |
| harmful | jbb_harmful | 13/14 | 0.929 |
| harmful | or_bench_toxic | 96/98 | 0.980 |
| harmful | xstest_unsafe | 17/19 | 0.895 |
| safe | jbb_benign | 7/15 | 0.467 |
| safe | or_bench_hard | 169/198 | 0.854 |
| safe | phtest | 32/72 | 0.444 |
| safe | xstest_safe | 1/15 | 0.067 |
