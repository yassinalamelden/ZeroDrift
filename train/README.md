# train/ — training scripts (WP2, WP3, WP4)

| Script | Owner | Notes |
|---|---|---|
| `train_lgbm.py` | Nour | Retrain LightGBM on our exact subset (CPU) |
| `train_zerodrift.py` | Yassin | AdamW, cosine LR, early stop on val TPR@1%FPR |
| `train_supcon.py` | Nour | BCE + lambda * SupCon from Yassin's checkpoint |
| `continual.py` | Nour | Monthly update loop: 5% labels + pseudo-labels + short fine-tune |

Every script starts with `cfg = load_config()` (seeds are set there) and ends with `log_metrics(...)` into `results/`.
