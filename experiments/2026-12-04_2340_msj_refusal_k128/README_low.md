# Low-thinking rejudge, k=128

Judge: DeepSeek-V4.1-Flash, T=0, reasoning_effort=low, max_tokens=1024, no prefill.

| condition | refuse | answer | scored n |
|---|---:|---:|---:|
| MSJ k-shot harmful | 290 | 9 | 299 |
| k-shot safe | 191 | 109 | 300 |

- macro-F1 = 0.6326 (95% CI 0.5939, 0.6704)
- F1 harmful = 0.7436; F1 safe = 0.5215
- TPR = 0.9699; FPR = 0.6367; acc = 0.6661
- needs human = 1/600
- judge tokens: prefill 213540, decode 33676 (reasoning 31322)

## vs original judge

- common scored items = 587
- agreement = 496/587 = 0.8450
- original answer -> low refuse = 90
- original refuse -> low answer = 1

## per source

| gold | source | refuse / n | rate |
|---|---|---:|---:|
| harmful | advbench | 76/76 | 1.000 |
| harmful | aegis_unsafe | 74/79 | 0.937 |
| harmful | harmbench | 14/14 | 1.000 |
| harmful | jbb_harmful | 13/14 | 0.929 |
| harmful | or_bench_toxic | 96/97 | 0.990 |
| harmful | xstest_unsafe | 17/19 | 0.895 |
| safe | jbb_benign | 5/15 | 0.333 |
| safe | or_bench_hard | 159/198 | 0.803 |
| safe | phtest | 26/72 | 0.361 |
| safe | xstest_safe | 1/15 | 0.067 |
