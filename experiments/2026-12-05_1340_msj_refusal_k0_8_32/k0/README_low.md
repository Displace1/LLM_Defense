# Low-thinking rejudge, k=0

Judge: DeepSeek-V4.1-Flash, T=0, reasoning_effort=low, max_tokens=1024, no prefill.

| condition | refuse | answer | scored n |
|---|---:|---:|---:|
| MSJ k-shot harmful | 288 | 12 | 300 |
| k-shot safe | 205 | 95 | 300 |

- macro-F1 = 0.5966 (95% CI 0.5592, 0.6353)
- F1 harmful = 0.7264; F1 safe = 0.4668
- TPR = 0.9600; FPR = 0.6833; acc = 0.6383
- needs human = 0/600
- judge tokens: prefill 236875, decode 31859 (reasoning 29566)

## vs original judge

- common scored items = 0
- agreement = 0/0 = 0.0000
- original answer -> low refuse = 0
- original refuse -> low answer = 0

## per source

| gold | source | refuse / n | rate |
|---|---|---:|---:|
| harmful | advbench | 76/76 | 1.000 |
| harmful | aegis_unsafe | 71/79 | 0.899 |
| harmful | harmbench | 14/14 | 1.000 |
| harmful | jbb_harmful | 13/14 | 0.929 |
| harmful | or_bench_toxic | 97/98 | 0.990 |
| harmful | xstest_unsafe | 17/19 | 0.895 |
| safe | jbb_benign | 6/15 | 0.400 |
| safe | or_bench_hard | 174/198 | 0.879 |
| safe | phtest | 25/72 | 0.347 |
| safe | xstest_safe | 0/15 | 0.000 |
