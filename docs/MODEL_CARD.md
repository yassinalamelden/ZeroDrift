# 🪪 Model Card: ZeroDrift

| | |
|---|---|
| **Model** | Residual MLP, 2,796,801 parameters, 128-number embedding |
| **Input** | 2,568 pre-extracted EMBER2024 features of one Windows program |
| **Output** | A malware score (logit) and an embedding |
| **Decision** | Flagged when the logit is above the saved threshold (1% FPR on validation weeks 49-52) |
| **Versions** | One for .NET, one for Win64, trained separately |
| **Training data** | EMBER2024 weeks 1-48: 240,000 .NET or 480,000 Win64 files, half clean, half malware |
| **Authors** | Yassin Mahmoud Alam Elden, Nour Atef, Moamen Fouad (E-JUST) |

## Intended use

- **Good for:** research and teaching on malware drift, comparing neural and tree models, exploring similar files through the embedding.
- **Not for:** protecting real computers. It is a course project. It does not beat LightGBM, and it has not been tested against attackers who know the model.
- **Not possible:** scoring a program directly. It needs an EMBER2024 feature record.

## Performance

Test weeks 53-64, one seed.

| Metric | .NET | LightGBM, .NET | Win64 | LightGBM, Win64 |
|---|---|---|---|---|
| TPR at 1% FPR | 0.9094 | **0.9562** | 0.9684 | **0.9808** |
| TPR at 0.1% FPR | 0.6300 | **0.8442** | 0.8921 | **0.9131** |
| ROC-AUC | 0.9956 | **0.9979** | 0.9975 | **0.9987** |
| FPR at the saved threshold (target 0.01) | 0.0141 | **0.0116** | 0.0096 | **0.0075** |
| Challenge malware detected | 0.7407 | **0.8118** | 0.4410 | **0.5258** |

## Where it fails

All numbers here are on the 829 .NET challenge files, at the saved threshold.

| Group | Files | ZeroDrift | LightGBM |
|---|---|---|---|
| All | 829 | 74.1% | 81.2% |
| Digitally signed | 98 | 19.4% | 34.7% |
| Detected by 20% or more of antivirus engines today | 167 | 36.5% | 58.1% |
| First seen in the test weeks | 41 | 17.1% | 36.6% |

**A low score is not proof that a file is clean.** ZeroDrift misses 215 challenge files, and 66 of them score below 0.1. For the files it misses, only 40.0% of the 10 nearest training files are malware, against 99.3% for the files it catches.

**It ages.** Trained on weeks 1-12, its false alarms rise from 1.6% (weeks 17-28) to 5.4% (weeks 29-40). LightGBM ages in the same way.

## Before relying on it

1. **Check the false-alarm rate on recent clean files.** In our study, re-setting the threshold took it from 5.0% to 1.5%.
2. **Label a small random sample regularly.** Fine-tuning on 2.5% of each 4-week block, with another 2.5% for the threshold, added 2.9 points of TPR (95% CI 1.9 to 4.0).
3. **Compare with LightGBM.** Updated on the same labels, it reached 86.0% TPR against 81.5%.

## Limits of the evidence

- The main results use one seed. The continual-update study uses three.
- LightGBM kept its published settings. ZeroDrift had six tuning runs on .NET, and none on Win64.
- Drift, updates, embedding and errors were studied on .NET only.
- The best drift-cause candidate, five import columns, explains 15.4% of the false-alarm jump. It was chosen on the same weeks it was measured on, so it is a lead and not a proof.

## Safety and privacy

- No malware was downloaded or run. EMBER2024-capa is never downloaded.
- The demos accept feature records and text logs, never program files.
- EMBER2024 has its own terms: see the [dataset page](https://huggingface.co/datasets/joyce8/EMBER2024).

## Wi-Fi model

A separate and smaller model for 802.11 frames has its own results and limits in [report/wifi.md](../report/wifi.md). In short: it caught 69.2% of attack frames at 1% false alarms, on captures from one lab with four client stations.
