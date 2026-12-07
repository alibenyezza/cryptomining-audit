# 06_cnn1d

## Question / hypothesis

Can a 1D CNN that reads the raw sequence of the first 30 packets (no port, no summary features) detect miners as well as the tree models, and does it generalise better to a mining port it never saw?

## Motivation

- Course step 3: "Choose an algorithm outside the scope of the course" and justify it with a scientific paper.
- Reference: Wang et al. (2017), end-to-end encrypted traffic classification with one-dimensional convolutional neural networks (specification, reference [8]).
- Their architecture, read in the authors' public code (GitHub repository `echowei/DeepTraffic`, 1D CNN script): 784 input bytes, a convolution with 32 filters of size 25, max pooling of size 3, a convolution with 64 filters of size 25, max pooling of size 3, a dense layer of 1024 units with dropout 0.5, then the output layer. The paper text itself still has to be checked.
- Our adaptation keeps the same structure (two convolution + pooling blocks, then a dense layer) but smaller: the input is 30 packets × 3 values (size, direction, gap) instead of 784 bytes, so kernels of size 3, pooling of size 2, and a dense layer of 64 units without dropout.

## Method

- Network: Conv1D(32, 3) → MaxPooling(2) → Conv1D(64, 3) → MaxPooling(2) → Dense(64) → sigmoid; Adam, binary cross-entropy, batch 256.
- Inputs: log size, direction (+1 / -1), log gap; missing packets set to 0; standardisation fitted on the training part only.
- Early stopping (patience 3) on the last 20% of the tuning set in time, without the sessions seen in training. February is only used to report.
- Compared on the same February flows with the baseline (logistic regression) and the tuned random forest.

## Status

- **State:** done
- **Headline result:**

  | Model | Feb PR-AUC [95% CI] | Feb recall at 0.1% FPR |
  |---|---|---|
  | baseline (logistic regression) | 0.9965 [0.9947, 0.9979] | 0.732 |
  | random forest | 1.0000 [1.0000, 1.0000] | 0.998 |
  | 1D CNN | 0.9993 [0.9987, 0.9998] | 0.987 |

  Held-out port 3333 (recall at 0.1% FPR on the February miners of 3333): 0.918 [0.852, 0.970] with standard training, 0.027 [0.004, 0.075] with the port held out.
- **Reading:**
  - The CNN beats the baseline clearly but not the forest, and it only learns on 80% of the tuning set (the rest is used for early stopping).
  - It collapses on port 3333 exactly like the forest (0.031 in 05): the problem comes from the data, not from one model. Reading the packet sequence directly does not help on a kind of miner never seen in training.
