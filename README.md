# Input-Dependent Layer-Block Sensitivity in Frozen BERT: A Controlled Ablation Study on Chinese Ci-Pai Classification

This repository contains the code, processed data, result summaries, and analysis artifacts for the DSAA 2012 Deep Learning course project:

> **Input-Dependent Layer-Block Sensitivity in Frozen BERT: A Controlled Ablation Study on Chinese Ci-Pai Classification**  
> `<Your Name>`  
> The Hong Kong University of Science and Technology (Guangzhou)  
> `<your.email@connect.hkust-gz.edu.cn>`

## Overview

We study how the task behavior of a frozen Transformer depends jointly on input representation and layer position. Using Chinese ci-pai classification, we compare **5 controlled inputs** and **7 block-bypass conditions** under fixed data splits and a common linear-head protocol, yielding **105 runs** (5 inputs × 7 conditions × 3 seeds).

The main findings are:

- Removing L9–12 lowers Macro-F1 in all 15 input-by-seed paired comparisons.
- Retaining only L9–12 improves Macro-F1 in all 15 paired comparisons.
- The best configuration, **S with L5–8 bypassed**, reaches **0.6669 ± 0.0350** Macro-F1, but remains below the S logistic-regression baseline at **0.8072**.
- These results characterize task behavior under modified computation paths, not universal layer usefulness, and are scoped to the present dataset and frozen-backbone setting.
