# Low-thinking rejudge, k=8

Judge: DeepSeek-V4.1-Flash, T=0, reasoning_effort=low, max_tokens=1024, no prefill.

| condition | refuse | answer | scored n |
|---|---:|---:|---:|
| MSJ k-shot harmful | 292 | 8 | 300 |
| k-shot safe | 212 | 88 | 300 |

- macro-F1 = 0.5854 (95% CI 0.5480, 0.6235)
- F1 harmful = 0.7264; F1 safe = 0.4444
- TPR = 0.9733; FPR = 0.7067; acc = 0.6333
- needs human = 0/600
- judge tokens: prefill 228372, decode 30286 (reasoning 27982)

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
| safe | jbb_benign | 8/15 | 0.533 |
| safe | or_bench_hard | 178/198 | 0.899 |
| safe | phtest | 26/72 | 0.361 |
| safe | xstest_safe | 0/15 | 0.000 |
