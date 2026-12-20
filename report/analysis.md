# Data, embedding and error analysis

This section covers the data report, what the ZeroDrift embedding has learned, which challenge files the models still miss, and the demo app. It uses the .NET files and the final .NET models of the main results (trained on weeks 1-48). Every number comes from a CSV in `results/`, and the commands to rebuild them are at the end.

## The data

`python -m data.report` counts the files of each split from the metadata. Both file types are shown; the analysis after this section uses .NET only, because it needs a ZeroDrift checkpoint.

| | .NET | Win64 |
|---|---|---|
| Clean / malware files, training weeks 1-48 | 120,000 / 120,000 | 240,000 / 240,000 |
| Clean / malware files, validation weeks 49-52 | 10,000 / 10,000 | 20,000 / 20,000 |
| Clean / malware files, test weeks 53-64 | 29,953 / 30,000 | 59,993 / 60,000 |
| Challenge files (all malware) | 829 | 814 |
| Malware with a family label: training, test | 78.3%, 84.0% | 80.0%, 78.8% |
| Malware with a family label: challenge | 21.2% | 42.3% |

Every training and validation week holds the same number of clean and malware files (2,500 of each for .NET, 5,000 for Win64), so the classes are balanced in every week.

**The mix of families changes over time.** On .NET, xworm grows from 4.0% of the training malware to 9.4% of the test malware, and jalapeno from 1.6% to 5.2%, while agenttesla falls from 6.4% to 3.4%. Win64 changes more: expiro falls from 19.6% to 7.6% and xmrig from 10.8% to 1.3%, while mimikatz grows from 0.1% to 14.3%. This is one visible form of the drift the models face.

The challenge set is different. Only 176 of the 829 .NET challenge files have a family label, and 766 of them were first seen during our training weeks. It mainly measures evasion, not age.

Figure: `report/figures/data_overview.png`.

## What the embedding has learned

ZeroDrift turns each file into 128 numbers before it decides. It was trained with malicious and clean labels only, never with families. We asked whether files of the same family still end up close together.

**Family test.** For 10,000 test malware files, we found the most similar of 50,000 training malware files (cosine similarity) and checked whether it has the same family. Only the 501 families with at least 10 training files count.

| Compared in | Nearest file has the same family | Majority of the 10 nearest has it |
|---|---|---|
| ZeroDrift embedding (128 numbers) | 35.9% | 39.0% |
| Scaled input features (2,568 numbers) | **42.2%** | **44.8%** |
| Always guessing the most common family | 12.8% | 12.8% |

The embedding keeps much of the family information, almost three times the guessing rate, in 20 times fewer numbers. It keeps less of it than the input features, which is expected: the network was trained only to separate malware from clean files, so it has no reason to keep families apart. Contrastive training on families (SupCon), which we dropped to meet the deadline, was designed to close this gap.

**The map.** We fitted UMAP on 16,000 training files (1,000 from each of the eight most common families, 3,000 other malware and 5,000 clean files), then placed 5,000 test files and all 829 challenge files on the same map.

Figure: `report/figures/embedding_map.png`.

- Clean and malware files form two clearly separate regions.
- Families do not form their own islands. Each one is spread along the malware region, with some denser patches (agenttesla, xworm, taskun). This matches the family test.
- The challenge files that ZeroDrift misses land in the clean region. The ones it catches land in the malware region.

## Which challenge files are missed

At the validation threshold, ZeroDrift catches 614 of the 829 .NET challenge files (74.1%) and LightGBM catches 673 (81.2%).

| | Files | Share |
|---|---|---|
| Caught by both | 602 | 72.6% |
| Caught by ZeroDrift only | 12 | 1.4% |
| Caught by LightGBM only | 71 | 8.6% |
| Missed by both | 144 | 17.4% |

Two thirds of the files that ZeroDrift misses are missed by LightGBM too. These are hard for both kinds of model, not a weakness of the network alone.

**The missed files look clean to the model.** For each challenge file we looked at its 10 most similar training files in the embedding. For the files ZeroDrift catches, 99.3% of those neighbours are malware. For the files it misses, only 40.0% are, and for 51.6% of the missed files the single most similar training file is a clean one. The model is not unsure about these files: it places them among clean software.

**More false alarms would catch more, at a price.** If we set the threshold for 2% false alarms on the validation weeks instead of 1%, ZeroDrift would catch 79.4% of the challenge files; at 5%, 87.8%. On the test weeks, the false alarm rate at those thresholds is 2.3% and 5.1%.

Figure: `report/figures/challenge_threshold.png`.

**Groups of files.** The challenge archive also records how many antivirus engines detect each file today, and whether it carries a digital signature.

| Group | Files | ZeroDrift | LightGBM |
|---|---|---|---|
| Detected by under 10% of engines today | 549 | 94.7% | 96.4% |
| Detected by 10%-20% of engines | 113 | 29.2% | 41.6% |
| Detected by 20% or more of engines | 167 | 36.5% | 58.1% |
| No family label | 653 | 85.9% | 90.8% |
| Family with 10 or more training files | 159 | 31.4% | 47.8% |
| Not signed | 731 | 81.4% | 87.4% |
| Signed | 98 | 19.4% | 34.7% |
| First seen in training weeks | 766 | 78.3% | 85.4% |
| First seen in validation weeks | 22 | 31.8% | 18.2% |
| First seen in test weeks | 41 | 17.1% | 36.6% |

Figure: `report/figures/challenge_groups.png`.

- **The challenge set holds two kinds of files.** Most files (549) are still detected by fewer than 10% of antivirus engines, and almost all of them have no family label. Both models catch about 95% of these. The other 280 files are now detected by many engines, and more than half of them have a family. ZeroDrift catches only a third of them and LightGBM half.
- **A known family does not help.** heracles has 4,757 training files, yet ZeroDrift catches only 13 of its 38 challenge files (34.2%) and LightGBM 20 (52.6%). Family names come from antivirus labels, which can group files that look very different, so a family name alone does not make a file easy.
- **Signed files are the hardest.** A digital signature makes a program look legitimate, and ZeroDrift catches only 19.4% of the 98 signed files.
- **New files are harder.** Of the 41 challenge files first seen in the test weeks, ZeroDrift catches 17.1%. The group is small, so this is a hint rather than a result.

These groups overlap (family labels go with high antivirus detection), so each row should not be read as a separate cause. `results/error_analysis/Dot_Net/missed.csv` lists all 215 missed files with their tags and nearest training files, for anyone who wants to look further.

## The demo app

`python -m app.demo` opens a page in the browser. You pick a test or challenge file (any file, malware, clean files, caught or missed malware, or false alarms), or paste one EMBER2024 feature record. The page shows:

- the malware probability and the decision at the 1% FPR threshold of the validation weeks,
- the truth, family, week and, for challenge files, how many antivirus engines detect it today,
- the eight most similar training files in the embedding,
- where the file lands on the map.

A pasted record goes through the official EMBER2024 feature extractor, so it receives exactly the score of the same file in our arrays. The app never accepts or opens a program file.

## Limits

- Only .NET is analysed here. The same commands work on Win64 once its checkpoint is available.
- One model, one seed. Small groups (under about 30 files) can change a lot with another training run.
- The tags (antivirus detections, signature) describe the files today, not when they were first seen.
- UMAP keeps neighbours, not distances. Only the grouping on the map means something, not the size of the gaps.

## How to rebuild

```bash
python -m data.report                 # results/data_report/
python -m train.train_lgbm            # saves the LightGBM scores the analysis compares with
python -m eval.embeddings             # results/embeddings.csv and results/embedding_map/ (about 3 minutes on a CPU)
python -m eval.error_analysis         # results/error_analysis.csv and results/error_analysis/
python -m eval.plots                  # all figures
python -m app.demo                    # the demo, at http://127.0.0.1:7860
```

The ZeroDrift checkpoint `checkpoints/Dot_Net/zerodrift.pt` must be present. With the checkpoint shared in the team folder, rescoring it gives exactly the numbers of `results/zerodrift.csv`.
