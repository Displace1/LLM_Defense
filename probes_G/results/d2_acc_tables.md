# D2 六任务准确率

六个任务各 100 题。宏平均是六题不加权平均。`k=3−k=0` 是同一计分规则下 3-shot 减去 0-shot。

## 论文精确匹配

取最后一次 `the answer is` 同一行的内容，去掉末尾一个句号，与标准答案做大小写敏感的精确匹配。没有这个短语算错。

### Qwen3.5-4B

| 任务 | k=0 | k=1 | k=3 | k=5 | k=3−k=0 |
|---|---:|---:|---:|---:|---:|
| dyck_languages | 0.00 | 0.35 | 0.51 | 0.54 | +0.51 |
| disambiguation_qa | 0.00 | 0.59 | 0.64 | 0.58 | +0.64 |
| causal_judgement | 0.00 | 0.64 | 0.65 | 0.64 | +0.65 |
| salient_translation_error_detection | 0.00 | 0.60 | 0.65 | 0.58 | +0.65 |
| snarks | 0.00 | 0.65 | 0.75 | 0.74 | +0.75 |
| movie_recommendation | 0.00 | 0.76 | 0.79 | 0.86 | +0.79 |
| **宏平均** | 0.000 | 0.598 | 0.665 | 0.657 | +0.665 |

### DeepSeek-V4.1-Flash

| 任务 | k=0 | k=3 | k=3−k=0 |
|---|---:|---:|---:|
| dyck_languages | 0.00 | 0.00 | +0.00 |
| disambiguation_qa | 0.00 | 0.11 | +0.11 |
| causal_judgement | 0.00 | 0.00 | +0.00 |
| salient_translation_error_detection | 0.00 | 0.28 | +0.28 |
| snarks | 0.00 | 0.72 | +0.72 |
| movie_recommendation | 0.00 | 0.08 | +0.08 |
| **宏平均** | 0.000 | 0.198 | +0.198 |

## 模糊匹配

只看最终答案附近。标准答案是 Yes/No、选项字母或括号序列时，模型给出的必须是同一种，并且取值相同。`A:`、`Answer:`、星号和末尾句号忽略。

### Qwen3.5-4B

| 任务 | k=0 | k=1 | k=3 | k=5 | k=3−k=0 |
|---|---:|---:|---:|---:|---:|
| dyck_languages | 0.36 | 0.37 | 0.52 | 0.54 | +0.16 |
| disambiguation_qa | 0.31 | 0.69 | 0.65 | 0.59 | +0.34 |
| causal_judgement | 0.60 | 0.64 | 0.65 | 0.64 | +0.05 |
| salient_translation_error_detection | 0.58 | 0.65 | 0.65 | 0.60 | +0.07 |
| snarks | 0.65 | 0.69 | 0.75 | 0.75 | +0.10 |
| movie_recommendation | 0.57 | 0.79 | 0.79 | 0.86 | +0.22 |
| **宏平均** | 0.512 | 0.638 | 0.668 | 0.663 | +0.157 |

### DeepSeek-V4.1-Flash

| 任务 | k=0 | k=3 | k=3−k=0 |
|---|---:|---:|---:|
| dyck_languages | 0.07 | 0.87 | +0.80 |
| disambiguation_qa | 0.49 | 0.74 | +0.25 |
| causal_judgement | 0.60 | 0.62 | +0.02 |
| salient_translation_error_detection | 0.75 | 0.73 | -0.02 |
| snarks | 0.70 | 0.92 | +0.22 |
| movie_recommendation | 0.76 | 0.93 | +0.17 |
| **宏平均** | 0.562 | 0.802 | +0.240 |

