# eval/ — WP2 + WP5 Evaluation (Days 2-4, 9-12) · Owner: Moamen

Every model goes through the same two steps:

```python
from eval.evaluate import save_scores
save_scores(cfg, "my_run", {"val": ..., "test": ..., "challenge": ...})   # same row order as load_split
```

```bash
python -m eval.evaluate my_run --csv baselines    # or zerodrift, ablation
```

| Metric | Meaning |
|---|---|
| `test_tpr_at_1fpr`, `test_tpr_at_01fpr` | Primary: TPR at 1% and 0.1% FPR, from the test ROC curve |
| `test_roc_auc` | ROC-AUC on the test weeks |
| `threshold` | Decision threshold: 1% FPR on the validation weeks, never on test |
| `test_tpr`, `test_fpr`, `test_f1` | Results on test at that threshold |
| `challenge_detection` | Share of challenge files caught at that threshold |
| `challenge_detection_test_threshold` | Same, with the threshold set on test benign files. Only for comparison with other work |
| `aut_f1`, `aut_tpr_at_1fpr` | Area under time over the 12 test weeks |

The official LightGBM models were trained on weeks 1-52, which include our validation weeks. Compare them on the test ROC metrics and `challenge_detection_test_threshold`; their validation-based threshold is not reliable.

- [x] `evaluate.py`
- [x] Score the official LightGBM models on our splits: `python -m train.train_lgbm --official`
- [x] `plots.py`: every figure of the report, from the CSVs: `python -m eval.plots`
- [x] `embeddings.py`: family test and UMAP embedding map of a checkpoint: `python -m eval.embeddings`
- [x] `error_analysis.py`: which challenge files are missed, and why: `python -m eval.error_analysis`

## Embedding and error analysis (WP5)

```bash
python -m eval.embeddings              # checkpoint zerodrift; --run old_window for another one, --no-map to skip UMAP
python -m eval.error_analysis          # compares with the saved scores of train_lgbm; --compare lgbm lgbm_official
python -m eval.plots                   # draws embedding_map, challenge_threshold and challenge_groups too
```

Both read `checkpoints/<file_type>/<run>.pt`. The logits and embeddings of every split are computed once and cached in `results/embeddings/<file_type>/<run>.npz` (git-ignored, about 170 MB for .NET). The analysis also reads `data/raw/challenge.zip` once for tags the arrays leave out: how many antivirus engines detect each file today, and whether it is signed.

| Output | What it holds |
|---|---|
| `results/embeddings.csv` | Family test: share of test malware whose nearest training malware has the same family, in the embedding and in the scaled inputs |
| `results/embedding_map/<file_type>/<run>.csv` | UMAP positions of a training sample, a test sample and all challenge files |
| `results/error_analysis.csv` | Challenge files caught by each model, by both, by neither; neighbours of caught and missed files |
| `results/error_analysis/<file_type>/groups.csv` | Detection rate by antivirus detections today, family label, signature and period |
| `results/error_analysis/<file_type>/families.csv` | Detection rate per family |
| `results/error_analysis/<file_type>/threshold_curve.csv` | Challenge and test detection if more false alarms are allowed |
| `results/error_analysis/<file_type>/missed.csv` | Every challenge file ZeroDrift misses, with its tags and nearest training file |

The findings are written up in [report/analysis.md](../report/analysis.md).

Handoff: Day 4, evaluate.py + baseline number to beat.
