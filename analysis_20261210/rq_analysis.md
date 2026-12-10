# Controlled Layer-Block Ablation: RQ1–RQ3 Analysis

## 1. Overview and evaluation protocol

This analysis covers all **105 completed runs**: five input representations (S, P, R, M, and F), seven layer conditions (`Full`, three `No-*` conditions, and three `Only-*` conditions), and three random seeds (42, 43, and 44).

- **Primary metric:** test Macro-F1.
- **Aggregation:** mean ± sample standard deviation over three seeds.
- **Paired comparisons:** each ablated run is compared with the `Full` run using the same input and random seed.
- **Ablation mechanism:** selected Transformer layers are replaced by identity mappings. The backbone remains frozen, and only the linear classification head is trained.
- **Completion check:** 105/105 result files and 210/210 prediction files passed validation, with no validation errors.
- **Recorded runtime:** 4.271 aggregate GPU-hours.

The comparisons below are descriptive. No inferential significance tests were conducted, and the three-seed design limits the strength of statistical conclusions.

## 2. Main results

### 2.1 Test Macro-F1 for all conditions

Each cell reports **mean ± sample standard deviation over seeds 42, 43, and 44**.

| Input | Full | No-L1-4 | No-L5-8 | No-L9-12 | Only-L1-4 | Only-L5-8 | Only-L9-12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| S | 0.3544 ± 0.0306 | 0.4397 ± 0.0704 | **0.6669 ± 0.0350** | 0.1422 ± 0.0122 | 0.0743 ± 0.0178 | 0.3046 ± 0.0272 | 0.4572 ± 0.0507 |
| P | 0.0778 ± 0.0105 | 0.1007 ± 0.0192 | 0.0744 ± 0.0121 | 0.0506 ± 0.0091 | 0.0405 ± 0.0080 | 0.1015 ± 0.0154 | **0.4077 ± 0.0162** |
| R | 0.0730 ± 0.0083 | 0.0658 ± 0.0044 | 0.0831 ± 0.0082 | 0.0506 ± 0.0065 | 0.0504 ± 0.0024 | 0.0568 ± 0.0082 | **0.1067 ± 0.0035** |
| M | 0.1073 ± 0.0070 | 0.1000 ± 0.0053 | 0.0952 ± 0.0037 | 0.0710 ± 0.0116 | 0.0465 ± 0.0106 | 0.0769 ± 0.0037 | **0.4560 ± 0.0141** |
| F | 0.2309 ± 0.0214 | 0.2583 ± 0.0228 | 0.3160 ± 0.0140 | 0.1009 ± 0.0126 | 0.0661 ± 0.0112 | 0.1939 ± 0.0207 | **0.3998 ± 0.0154** |

The highest mean Macro-F1 in the full matrix is **S × No-L5-8 (0.6669 ± 0.0350)**. For P, R, M, and F, the highest mean occurs under `Only-L9-12`.

### 2.2 Best condition for each input

| Input | Best condition | Test Accuracy | Test Macro-F1 | Test ECE |
|---|---|---:|---:|---:|
| S | No-L5-8 | 0.8342 | 0.6669 ± 0.0350 | 0.1236 |
| P | Only-L9-12 | 0.6389 | 0.4077 ± 0.0162 | 0.0690 |
| R | Only-L9-12 | 0.2326 | 0.1067 ± 0.0035 | 0.0427 |
| M | Only-L9-12 | 0.6344 | 0.4560 ± 0.0141 | 0.0717 |
| F | Only-L9-12 | 0.6111 | 0.3998 ± 0.0154 | 0.0695 |

Accuracy and ECE are means over the same three seeds. Macro-F1 also includes the sample standard deviation.

![Mean test Macro-F1 across inputs and layer conditions](fig1_macro_f1_heatmap.png)

## 3. RQ1: Layer-position effects depend on input representation

### 3.1 Paired effects of removing one block

The table reports the mean paired change in test Macro-F1, calculated as **`No-* − Full` within each seed** and then averaged over the three seeds. Positive values favor block removal.

| Input | No-L1-4 − Full | No-L5-8 − Full | No-L9-12 − Full |
|---|---:|---:|---:|
| S | +0.0853 | **+0.3125** | −0.2122 |
| P | +0.0229 | −0.0034 | −0.0272 |
| R | −0.0072 | +0.0101 | −0.0224 |
| M | −0.0073 | −0.0122 | −0.0364 |
| F | +0.0274 | +0.0851 | −0.1299 |

Three observations support an interaction between layer position and input representation:

1. **The late block is consistently important for preserving Full-model performance.** `No-L9-12` lowers Macro-F1 in all **15 input-by-seed paired comparisons**. The largest mean decreases occur for S (−0.2122) and F (−0.1299).
2. **The effect of removing L5–8 changes substantially across inputs.** For S, `No-L5-8` improves Macro-F1 by +0.3125 on average, with positive changes for all three seeds. F also improves by +0.0851 for all three seeds, whereas M decreases by −0.0122 for all three seeds.
3. **The early-block effect is input-dependent.** `No-L1-4` is positive for S and P in all three paired comparisons but negative for R in all three. F has two positive and one negative seed-level differences; M has one positive and two negative differences.

Thus, a block's effect cannot be described by layer position alone: the direction and magnitude depend on the input representation. These are results for direct block bypassing with a frozen backbone, not estimates of how much information each layer contains in general.

![Paired change in Macro-F1 after removing each layer block](fig2_no_delta_heatmap.png)

## 4. RQ2: Controlled inputs exhibit distinct sensitivity patterns

### S: line count and line-length structure

S has the strongest overall classification performance and the largest positive response to middle-block removal. `No-L5-8` raises mean Macro-F1 from 0.3544 to 0.6669, while `No-L1-4` also improves it to 0.4397. In contrast, removing L9–12 lowers it to 0.1422. This pattern indicates that the effect of the middle block differs markedly from that of the late block for structural input.

### P: pinyin-derived tone sequences

P has low performance under `Full` (0.0778) and relatively small changes under the `No-*` conditions. Its largest improvement occurs when only L9–12 remains active, reaching 0.4077. `Only-L5-8` also exceeds `Full`, whereas `Only-L1-4` is lower. The P results therefore distinguish late-block retention from the limited effects of removing a single block.

### R: line-final rhyme finals

R shows the smallest absolute variation among the `No-*` conditions: mean changes range from −0.0224 to +0.0101. `Only-L9-12` again gives the best result (0.1067), but the absolute improvement over `Full` is only +0.0338. The consistent direction across seeds should not be confused with a large effect size.

### M: full poem text

M is a mixed form-and-semantic input, not a semantic-only control. Its `No-*` changes are all negative on average, although the early- and middle-block effects are small. `Only-L9-12` produces a much larger increase, from 0.1073 to 0.4560. This result shows that the retention analysis reveals behavior not apparent from single-block removal alone.

### F: concatenated controlled and full-text input

F combines S, P, R, and M. Its pattern most closely resembles a mixture of the S and M behavior: removing L1–4 or L5–8 improves mean Macro-F1, removing L9–12 causes a large decrease, and `Only-L9-12` gives the best mean performance (0.3998). However, F does not exceed the best S-only condition, so concatenating all inputs does not automatically improve classification.

**RQ2 conclusion:** the five inputs exhibit different magnitudes and, for some blocks, different directions of ablation response. Nevertheless, the results do not isolate a pure semantic contribution from M or F; additional semantic-perturbation controls would be required for that claim.

## 5. RQ3: Task capability retained by individual blocks

The table compares each `Only-*` condition with `Full` using paired differences within the same seed.

| Input | Only block | Only Macro-F1 | Only − Full | Positive seeds |
|---|---|---:|---:|---:|
| S | L1–4 | 0.0743 ± 0.0178 | −0.2801 | 0/3 |
| S | L5–8 | 0.3046 ± 0.0272 | −0.0497 | 0/3 |
| S | L9–12 | **0.4572 ± 0.0507** | **+0.1029** | 3/3 |
| P | L1–4 | 0.0405 ± 0.0080 | −0.0373 | 0/3 |
| P | L5–8 | 0.1015 ± 0.0154 | +0.0237 | 3/3 |
| P | L9–12 | **0.4077 ± 0.0162** | **+0.3299** | 3/3 |
| R | L1–4 | 0.0504 ± 0.0024 | −0.0226 | 0/3 |
| R | L5–8 | 0.0568 ± 0.0082 | −0.0162 | 0/3 |
| R | L9–12 | **0.1067 ± 0.0035** | **+0.0338** | 3/3 |
| M | L1–4 | 0.0465 ± 0.0106 | −0.0608 | 0/3 |
| M | L5–8 | 0.0769 ± 0.0037 | −0.0304 | 0/3 |
| M | L9–12 | **0.4560 ± 0.0141** | **+0.3486** | 3/3 |
| F | L1–4 | 0.0661 ± 0.0112 | −0.1647 | 0/3 |
| F | L5–8 | 0.1939 ± 0.0207 | −0.0369 | 0/3 |
| F | L9–12 | **0.3998 ± 0.0154** | **+0.1690** | 3/3 |

`Only-L9-12` is the strongest `Only-*` condition for every input. It improves over `Full` in **all 15 input-by-seed paired comparisons**, with mean gains of +0.1029 for S, +0.3299 for P, +0.0338 for R, +0.3486 for M, and +0.1690 for F.

By contrast, `Only-L1-4` is below `Full` for every input and every seed. `Only-L5-8` is above `Full` for P in all three seeds but below `Full` in all three seeds for S, R, M, and F.

**RQ3 conclusion:** under the present dataset, frozen-backbone, and linear-head setting, retaining only L9–12 preserves substantial task-relevant capability and often yields better classification than the Full model. This does **not** show that earlier blocks are universally unnecessary, nor does it demonstrate active compensation or reorganization within the frozen network. Directly bypassing earlier blocks changes the inputs received by later blocks, so the result characterizes the complete modified computation path rather than an isolated layer representation.

![Task capability retained by individual layer blocks](fig3_only_task_capability.png)

## 6. Prediction diversity and calibration

### 6.1 Prediction coverage

No run collapsed to a single predicted class. The minimum was **six unique test predictions**, observed for **P × Only-L1-4 × seed 44**. This still represents a highly restricted prediction set relative to the 74-class label space.

The mean number of unique test predictions changed as follows:

| Input | Full | Only-L9-12 | Change |
|---|---:|---:|---:|
| S | 35.0 | 46.0 | +11.0 |
| P | 18.3 | 45.3 | +27.0 |
| R | 31.7 | 43.0 | +11.3 |
| M | 40.3 | 59.3 | +19.0 |
| F | 50.7 | 55.0 | +4.3 |

The broader prediction coverage under `Only-L9-12` is consistent with its improved Macro-F1, but the number of unique predicted classes is only an auxiliary behavioral measure. It does not establish improvement for every class.

### 6.2 Calibration does not always track Macro-F1

| Input | Full ECE | ECE of best-Macro-F1 condition | Direction |
|---|---:|---:|---|
| S | 0.2251 | 0.1236 (`No-L5-8`) | Lower; improved |
| P | 0.0599 | 0.0690 (`Only-L9-12`) | Higher; worsened |
| R | 0.0550 | 0.0427 (`Only-L9-12`) | Lower; improved |
| M | 0.0365 | 0.0717 (`Only-L9-12`) | Higher; worsened |
| F | 0.0854 | 0.0695 (`Only-L9-12`) | Lower; improved |

A higher Macro-F1 therefore does not imply better calibration. The clearest divergence occurs for M: its best-Macro-F1 condition raises mean ECE from 0.0365 to 0.0717. P also shows a smaller increase in ECE. Model selection should consequently report Macro-F1 and ECE separately rather than treating either as a complete measure of model quality.

## 7. Comparison with the logistic-regression baseline

The verified S logistic-regression baseline remains stronger than the best BERT configuration in the ablation matrix:

| Model | Input | Test Accuracy | Test Macro-F1 |
|---|---|---:|---:|
| Logistic regression | S | **0.8727** | **0.8072** |
| Best BERT condition: No-L5-8 | S | 0.8342 | 0.6669 |

The best BERT condition trails the S logistic-regression baseline by **0.1403 Macro-F1**. Consequently, the results do not support presenting BERT classification performance itself as the main advantage or contribution. The supported contribution is the controlled experimental framework and its empirical findings about how block-bypass effects vary with input representation and layer position.

## 8. Scope and limitations

1. **Descriptive three-seed evidence.** Consistency across seeds is reported, but no inferential claims are made.
2. **One backbone and one task.** The findings concern `bert-base-chinese` on 74-class ci-pai classification and should not be generalized to other architectures or Chinese language tasks without further experiments.
3. **Frozen-backbone interpretation.** Only the classification head is trained. The results may differ when the backbone is fine-tuned or otherwise adapted.
4. **Modified computation paths.** `No-*` and `Only-*` conditions alter the hidden states received by downstream layers. They measure task behavior under intervention, not the intrinsic usefulness or information content of an isolated layer.
5. **Controlled-input approximation.** P uses tones derived from modern Mandarin pinyin, which only approximate traditional tonal rules. Input construction can also introduce distribution shifts.
6. **No pure semantic isolation.** M contains full poem text and mixes formal and semantic information. F concatenates all representations. Neither condition isolates semantics by itself.
7. **Calibration and class-level behavior.** ECE does not consistently improve with Macro-F1, and prediction diversity is not a substitute for a complete per-class error analysis.
8. **Strong classical baseline.** The S logistic-regression baseline outperforms the best tested BERT condition, limiting claims about downstream classification advantage.

## 9. Result artifacts

- [Main results table: mean and standard deviation](main_macro_f1_mean_std.csv)
- [LaTeX main-results table](main_macro_f1_table.tex)
- [Per-run metrics for all 105 runs](per_run_metrics.csv)
- [Paired No-* differences per seed](paired_no_deltas_per_seed.csv)
- [Paired Only-* retention per seed](paired_only_retention_per_seed.csv)
- [Full-model metrics](full_model_metrics.csv)
- [Prediction diversity](prediction_diversity.csv)
- [Machine-readable analysis summary](analysis_summary.json)
