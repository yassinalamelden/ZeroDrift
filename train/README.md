# train/ — training scripts (WP2, WP3, WP4)

| Script | Owner | Notes |
|---|---|---|
| `train_lgbm.py` | Nour | LightGBM with the official settings on weeks 1-48 (CPU). `--official` scores the published model, `--rounds 10` checks the speed |
| `train_zerodrift.py` | Yassin | AdamW, cosine LR, early stop on the average of val TPR at 1% and 0.1% FPR |
| `drift_horizon.py` | Yassin | Trains both models on an old and a recent 12-week window, to show how they age over a year |
| `continual.py` | Nour | Scores each four-week block before updating ZeroDrift or retraining LightGBM on the start window plus the arrived training pool |

## ZeroDrift

```bash
python -m train.train_zerodrift --tune --run lr3 --set train.lr=0.0003   # compare settings, validation only
python -m train.train_zerodrift                                          # final run, also scores test and challenge
```

- Both training scripts use the .NET files by default. Add `--set data.file_type=Win64` for Win64.
- `--set` changes any existing setting for one run. `--tune` never reads test or challenge data.
- The run keeps the epoch with the best average of validation TPR at 1% and 0.1% FPR, and stops when it no longer improves.
- The checkpoint `checkpoints/<file_type>/<run>.pt` holds the weights, settings, scaler and threshold:

```python
from models.checkpoint import checkpoint_path, load_checkpoint

model, scaler, ckpt = load_checkpoint(checkpoint_path(cfg, "zerodrift"), device="cuda")
logit, z = model(x)                       # x from make_loader(cfg, split, scaler)
flagged = logit > ckpt["threshold"]       # the threshold is a logit, not a probability
```

Every script starts with `cfg = load_config()` (seeds are set there) and ends with `log_metrics(...)` into `results/`.

## Continual learning

```bash
python -m train.continual
python -m train.continual --runs frozen
python -m train.continual --runs random --shares 0.025 --seeds 42
```

`--set` overrides are not recorded in the result rows, only the file type is. By default the experiment runs all nine arms with their configured training shares and seeds. The frozen and LightGBM controls use only the first selected seed. Each model starts with its own 1% FPR threshold from the clean files in validation weeks 13-16.

On the full stream (weeks 17-64), the frozen run compares its weekly TPR at 1% FPR and fixed-threshold FPR with `weekly/<file_type>/horizon_old_zerodrift.csv` in the results directory. A gap larger than two files stops the experiment.

During a run the terminal shows the plan (device and every `run share seed`), a `[n/total]` header per combination, one line per block (TPR at 1% FPR, FPR, threshold, labels used, then the update time), a transient fine-tune or LightGBM bar while a block updates, and per combination the weeks 33-64 mean TPR and FPR plus its time, the total elapsed time and an ETA. Printing changes no numbers or CSV rows.
