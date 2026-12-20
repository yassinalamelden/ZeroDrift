# models/ — WP3 ZeroDrift model (Days 3-8) · Owner: Yassin

```python
from models.resmlp import build_model

model = build_model(cfg, in_dim=2568)
logit, z = model(x)                # x is scaled, from make_loader; torch.sigmoid(logit) is P(malicious)
```

- [x] `resmlp.py`: residual MLP encoder (blocks of 512, 512, 256 and 128, BatchNorm, Dropout), 128-d embedding `z`
- [x] Head 1: classifier, returns a logit. Use `binary_cross_entropy_with_logits`
- [x] Head 2: `ProjectionHead` for SupCon (WP4, training only). It is a separate module, so checkpoints hold only the detector

Handoff: Day 6, early checkpoint to Nour.
