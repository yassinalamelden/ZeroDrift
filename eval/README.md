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
- [ ] UMAP/t-SNE embedding map, added to `plots.py`
- [ ] Error analysis of the missed challenge files

Handoff: Day 4, evaluate.py + baseline number to beat.
