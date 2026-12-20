# The ZeroDrift model

This section describes the neural detector, how we trained it, and how it compares with LightGBM. The data splits and metrics are defined in the data and evaluation sections. In short: weeks 1-48 are for training, 49-52 for validation and 53-64 for testing. TPR at 1% FPR is the share of malware caught when at most 1% of clean files are flagged.

## Architecture

Each file is a vector of 2,568 numbers. Many of them are sizes and counts that reach into the billions, so we apply a signed logarithm, standardize each feature, and clip it to 10 standard deviations. The scaler is fitted on the training weeks only.

The network is a residual multilayer perceptron with 2.80 million parameters. It follows the tabular ResNet of Gorishniy et al. [1], with blocks that get narrower.

| Stage | Output size |
|---|---|
| Input | 2,568 |
| Linear layer | 512 |
| Residual block 1 | 512 |
| Residual block 2 | 512 |
| Residual block 3 | 256 |
| Residual block 4 | 128 |
| BatchNorm, ReLU, linear layer (embedding) | 128 |
| Linear layer (classifier) | 1 |

Each residual block applies BatchNorm, a linear layer, ReLU, dropout, a second linear layer and dropout again, then adds its input to the result. Where the width changes, a linear map on the shortcut matches the sizes.

The model has two outputs. The classifier output is a score, and a higher score means the file is more likely to be malware. The 128-number embedding describes the file and can be used to compare files with each other.

## Training

We minimize binary cross-entropy with AdamW, a weight decay of 0.0001, batches of 1,024 files and a cosine learning rate schedule over at most 30 epochs. All random seeds are fixed. Repeating the .NET run with the same settings gave identical metrics for every epoch.

After each epoch we measure TPR at 1% and at 0.1% FPR on the validation weeks. We keep the epoch with the best average of the two, and stop after 10 epochs without improvement. The decision threshold is the score that gives 1% FPR on the validation weeks.

**A change to our plan.** We first selected the epoch by TPR at 1% FPR alone. In the best tuning run, that rule chose epoch 26, with a TPR of 0.9458 at 1% FPR but only 0.4712 at 0.1%. By then the training loss had fallen to 0.011 while the validation loss had risen to 0.116, a clear sign of overfitting. We switched to the average after seeing these validation results, and before scoring ZeroDrift on any test data.

## Choosing the settings

We ran six tuning experiments on .NET, judged on validation data only. The table shows the epoch with the best average for each run.

| Learning rate | Dropout | Width | Epoch | TPR at 1% FPR | TPR at 0.1% FPR | Average |
|---|---|---|---|---|---|---|
| 0.001 | 0.25 | normal | 3 | 0.9263 | 0.7518 | 0.8391 |
| 0.001 | 0.5 | normal | 8 | 0.9285 | 0.7458 | 0.8372 |
| **0.0003** | **0.25** | **normal** | **3** | **0.9358** | **0.7936** | **0.8647** |
| 0.0003 | 0.5 | normal | 8 | 0.9355 | 0.7778 | 0.8567 |
| 0.0003 | 0.5 | double | 9 | 0.9369 | 0.7606 | 0.8488 |
| 0.0001 | 0.25 | normal | 4 | 0.9248 | 0.7648 | 0.8448 |

Lowering the learning rate to 0.0003 helped most. More dropout and a wider network did not improve the average. In every run, the validation loss reached its lowest point between epochs 5 and 11 and then rose, so longer training would not help.

We also trained once on only the most recent half of the training weeks (25-48). The best average fell from 0.8647 to 0.8302, which suggests that ZeroDrift benefits from more data.

The Win64 model uses the settings chosen on .NET. Nothing was tuned on Win64.

## Results

Our LightGBM is trained on the same weeks as ZeroDrift, with the settings published for EMBER2024 [2].

| Test metric | .NET: ZeroDrift | .NET: LightGBM | Win64: ZeroDrift | Win64: LightGBM |
|---|---|---|---|---|
| TPR at 1% FPR | 0.9094 | **0.9562** | 0.9684 | **0.9808** |
| TPR at 0.1% FPR | 0.6300 | **0.8442** | 0.8921 | **0.9131** |
| ROC-AUC | 0.9956 | **0.9979** | 0.9975 | **0.9987** |
| FPR at the validation threshold (target 0.01) | 0.0141 | **0.0116** | 0.0096 | **0.0075** |
| Challenge malware detected | 0.7407 | **0.8118** | 0.4410 | **0.5258** |

**LightGBM is better on every metric, for both file types.** It also leads in each of the 12 test weeks. The gap at 1% FPR is 4.7 percentage points on .NET and 1.2 on Win64. Win64 has twice as many training files, which may explain part of the difference, but the two file types also differ in other ways.

**We see no steady decline over the 12 test weeks.** On .NET, both models drop in week 59 (ZeroDrift to 0.8292, LightGBM to 0.9004) and then recover. On Win64, ZeroDrift stays between 0.9550 and 0.9826. Twelve weeks may be too short to show how these models age, so we also ran a longer experiment.

**The challenge set remains hard.** At the validation threshold, ZeroDrift misses about a quarter of the .NET challenge files and more than half of the Win64 ones. These files were not detected by any antivirus product when they were first scanned [2].

## How the models age over a year

We trained both models on .NET weeks 1-12 and tested them on weeks 17-64, with weeks 13-16 for validation. These old models also have less training data than our main models. To separate the two effects, we trained a second pair on weeks 37-48, a window of the same size, and compared both pairs on weeks 53-64. The settings are those of the main experiment.

| Training weeks | Test weeks | ZeroDrift: TPR at 1% FPR | LightGBM: TPR at 1% FPR | ZeroDrift: FPR at the validation threshold | LightGBM: FPR at the validation threshold |
|---|---|---|---|---|---|
| 1-12 | 17-28 | 0.9372 | **0.9630** | **0.0156** | 0.0165 |
| 1-12 | 29-40 | **0.7420** | 0.7335 | **0.0542** | 0.0630 |
| 1-12 | 41-52 | 0.7633 | **0.8063** | **0.0516** | 0.0594 |
| 1-12 | 53-64 | 0.8459 | **0.8811** | **0.0387** | 0.0451 |
| 37-48 | 53-64 | 0.8912 | **0.9459** | 0.0148 | **0.0137** |

**Both models age.** On weeks 53-64, the models trained on recent weeks catch more malware at 1% FPR than the old ones: 4.5 percentage points more for ZeroDrift and 6.5 for LightGBM. This holds in each of the 12 weeks.

**The decline is not steady.** The old models hold up for about three months, drop sharply in week 31, and partly recover towards the end.

**Ageing shows up as false alarms.** With the threshold fixed on validation, the old models still catch at least 95% of malware in every block of weeks. However, they flag up to 5.4% (ZeroDrift) and 6.3% (LightGBM) of clean files, against a target of 1%. A detector in use would therefore need its threshold checked, and the model updated, as time passes.

**ZeroDrift does not age clearly better than LightGBM.** The old ZeroDrift raises slightly fewer false alarms, but it also catches slightly less malware at that threshold.

## Discussion and limits

Our goal was to beat LightGBM, and ZeroDrift does not. This fits earlier work: Gorishniy et al. [1] found no method that is always best between gradient-boosted trees and deep networks on tabular data. ZeroDrift does come close on Win64, and it provides an embedding that can be used to compare files.

These limits apply to the results:

- Each result is one run with one seed, so we have no error bars. Small differences between tuning runs should not be read as real improvements.
- The validation weeks were used to choose the settings, the epoch and the threshold, so validation scores are slightly optimistic. The test results are the ones to rely on.
- The year-long experiment covers .NET only, with one old and one recent window.
- We tuned ZeroDrift with six runs and used the published settings for LightGBM. Tuning LightGBM could widen the gap.

## References

1. Y. Gorishniy, I. Rubachev, V. Khrulkov, A. Babenko. "Revisiting Deep Learning Models for Tabular Data." NeurIPS 2021. https://arxiv.org/abs/2106.11959
2. R. J. Joyce, G. Miller, P. Roth, R. Zak, E. Zaresky-Williams, H. Anderson, E. Raff, J. Holt. "EMBER2024 - A Benchmark Dataset for Holistic Evaluation of Malware Classifiers." KDD 2025. https://arxiv.org/abs/2506.05074
