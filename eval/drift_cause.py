"""Explain the old detector's false-alarm jump on the configured .NET weeks.

1. Score the baseline and after windows at the frozen validation logit. Compare
   raw metadata of after-window false positives with sampled clean training files.
   Rank values present in at least 20 false alarms and at least 1% of them.
2. Compute column PSI in scaled space, separately within each class. Average
   non-constant reference columns within each thrember group.
3. Fit five clean-file old/new domain classifiers on raw features. Report held-out
   AUC and each group's share of split gain across the five fits.
4. Sum signed old-window LightGBM contributions within groups on raw features.
   Subtract the clean reference average from the false-positive average.
5. Replace each group with its measured post-clipping training mean and rescore.
   Inside the group removing most excess FPR, compare highest-PSI columns with
   random sets of equal size. Measure malware recall at a fresh 1% FPR operating
   point each time. The verdict tests the model intervention on these weeks.
"""
from collections import Counter, defaultdict
from time import monotonic

import lightgbm as lgb
import numpy as np
import polars as pl
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from data.dataset import load_split
from data.feature_groups import feature_groups
from data.raw_records import flatten, raw_records
from eval.evaluate import rates, tpr_at_fpr
from train import train_lgbm
from train.continual import load_start_model, predict_array, start_config
from utils.config import REPO_ROOT, load_config


def _count_files(records):
    counts = defaultdict(Counter)
    present = Counter()  # files with at least one value for the field
    size = 0
    for record in records:
        fields = flatten(record)
        fields["import_function"] = [
            f"{dll.lower()}!{function}" for dll, functions in (record.get("imports") or {}).items()
            for function in functions
        ]
        for field, values in fields.items():
            counts[field].update(set(values))
            present[field] += bool(values)
        size += 1
    return size, counts, present


def _minimum_count(n_fp):
    return max(20, (n_fp + 99) // 100)  # Round 1% up to a whole file.


def presence_line(field, fp_have, n_fp, ref_have, n_ref):
    """Say how often a field is filled, for fields where no value had enough support."""
    empty = ("empty in every clean reference file" if ref_have == 0
             else f"empty in {1 - ref_have / n_ref:.1%} of clean reference files")
    return (f"{field} is non-empty in {fp_have / n_fp:.1%} of false positives and "
            f"{ref_have / n_ref:.1%} of reference files; it is {empty}.")


def fp_profile(fp, ref, top=15, min_count=None, presence=None):
    """Rank supported values within each field. An explicit min_count overrides the floor.

    If a dict is passed as `presence`, it receives for every field
    (false positives with a value, false positives, reference with a value, reference).
    """
    n_fp, fp_counts, fp_present = _count_files(fp)
    n_ref, ref_counts, ref_present = _count_files(ref)
    if presence is not None:
        for field in fp_counts.keys() | ref_counts.keys():
            presence[field] = (fp_present[field], n_fp, ref_present[field], n_ref)
    if min_count is None:
        min_count = _minimum_count(n_fp)
    if not n_ref:
        raise ValueError("Empty clean reference")
    rows = []
    for field, counts in fp_counts.items():
        field_rows = []
        for value, count in counts.items():
            if count < min_count:
                continue
            ref_count = ref_counts[field][value]
            share, ref_share = count / n_fp, ref_count / n_ref
            field_rows.append((field, value, count, share, ref_count, ref_share,
                               share / max(ref_share, 1 / n_ref)))
        rows.extend(sorted(field_rows, key=lambda row: (-row[-1], -row[2], row[1]))[:top])
    return pl.DataFrame(rows, orient="row", schema={
        "field": pl.String, "value": pl.String, "count_fp": pl.Int64, "share_fp": pl.Float64,
        "count_ref": pl.Int64, "share_ref": pl.Float64, "lift": pl.Float64})


def column_psi(ref, cur, bins=10):
    result = np.full(ref.shape[1], np.nan)
    quantiles = np.arange(1, bins) / bins
    for col in range(ref.shape[1]):
        old = np.ascontiguousarray(ref[:, col])
        if old.min() == old.max():
            continue
        cuts = np.unique(np.quantile(old, quantiles))
        # If repeated upper quantiles equal the maximum, put that mass in the
        # last bin. Otherwise a rare negative value and a common zero merge.
        if len(cuts) and cuts[-1] == old.max():
            cuts[-1] = np.nextafter(cuts[-1], -np.inf)
        # Right-closed bins keep a point mass at the minimum separate from larger values.
        def shares(values):
            ids = np.searchsorted(cuts, values, side="left")
            return np.maximum(np.bincount(ids, minlength=len(cuts) + 1) / len(ids), 1e-4)
        p, q = shares(old), shares(cur[:, col])
        result[col] = np.sum((q - p) * np.log(q / p))
    return result


def _group_means(values, groups):
    result = {}
    for name, span in groups.items():
        valid = values[span]
        valid = valid[np.isfinite(valid)]
        result[name] = float(valid.mean()) if valid.size else np.nan
    return result


def group_shift(ref, cur, groups):
    return _group_means(column_psi(ref, cur), groups)


def domain_classifier(old, new, groups, seed, rounds):
    x = np.concatenate((old, new))
    y = np.repeat([0, 1], [len(old), len(new)])
    gain = np.zeros(x.shape[1])
    auc = []
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    params = dict(objective="binary", verbosity=-1, seed=seed, deterministic=True,
                  force_col_wise=True, num_threads=4)
    for train, test in folds.split(x, y):
        data = lgb.Dataset(x[train], label=y[train])
        model = lgb.train(params, data, rounds)
        auc.append(roc_auc_score(y[test], model.predict(x[test], num_threads=4)))
        gain += model.feature_importance(importance_type="gain")
    total = gain.sum()
    return float(np.mean(auc)), {name: float(gain[s].sum() / total) if total else 0.
                                 for name, s in groups.items()}


def shap_by_group(booster, X, groups):
    total = np.zeros(X.shape[1])
    for i in range(0, len(X), 256):
        contrib = booster.predict(X[i:i + 256], pred_contrib=True)
        total += contrib[:, :-1].sum(axis=0)
    return {name: float(total[s].sum() / len(X)) for name, s in groups.items()}


def neutralize(X_scaled, cols, mean=None):
    result = X_scaled.copy()
    result[:, cols] = 0 if mean is None else mean[cols]
    return result


def fraction_removed(fpr_shock, fpr_neutral, fpr_before):
    jump = fpr_shock - fpr_before
    return (fpr_shock - fpr_neutral) / jump if jump > 0 else np.nan


def _measure(score, x, y, threshold, before, mean):
    original = score(x)
    shock = rates(y, original, threshold)["fpr"]
    recall = tpr_at_fpr(y, original, .01)

    def measure(cols):
        scores = score(neutralize(x, cols, mean))
        fpr = rates(y, scores, threshold)["fpr"]
        tpr = tpr_at_fpr(y, scores, .01)
        return dict(fpr=fpr, tpr_at_1fpr=tpr, tpr_at_threshold=rates(y, scores, threshold)["tpr"],
                    fraction_removed=fraction_removed(shock, fpr, before),
                    tpr_drop=recall - tpr)
    return measure


def stage_a(score, X_after, y_after, threshold, fpr_before, groups, mean=None):
    measure = _measure(score, X_after, y_after, threshold, fpr_before, mean)
    return pl.DataFrame([dict(group=name, **measure(span)) for name, span in groups.items()])


def _rank_cols(cols, col_psi):
    order = np.argsort(-col_psi, kind="stable")
    return cols[order[np.isfinite(col_psi[order])]]


def stage_b(score, X_after, y_after, threshold, fpr_before, cols, col_psi, top_k,
            n_controls, seed, mean=None):
    measure = _measure(score, X_after, y_after, threshold, fpr_before, mean)
    ranked = _rank_cols(cols, col_psi)
    pool = cols[np.isfinite(col_psi)]
    rows = []
    for k in sorted({min(k, len(pool)) for k in top_k}):
        rows.append(dict(kind="top", k=k, control=None, **measure(ranked[:k])))
        for control in range(n_controls):
            rng = np.random.default_rng([seed, k, control])
            selected = rng.choice(pool, size=k, replace=False)
            rows.append(dict(kind="random", k=k, control=control, **measure(selected)))
    return pl.DataFrame(rows)


def verdict(stage_b, max_tpr_drop):
    for k in sorted(set(stage_b["k"])):
        subset = stage_b.filter(pl.col("k") == k)
        top = subset.filter(pl.col("kind") == "top").row(0, named=True)
        controls = subset.filter(pl.col("kind") == "random")["fraction_removed"]
        p95 = float(np.percentile(controls, 95))
        if top["fraction_removed"] > p95 and top["tpr_drop"] <= max_tpr_drop:
            wins, empirical_p = control_comparison(top["fraction_removed"], controls.to_numpy())
            return dict(proven=True, k=k, fraction=top["fraction_removed"], control_p95=p95,
                        wins=wins, empirical_p=empirical_p)
    return dict(proven=False, k=None, fraction=None, control_p95=None)


def control_comparison(top, controls):
    """Count strict wins and include tied controls in the empirical upper tail."""
    wins = int(np.count_nonzero(controls < top))
    return wins, (1 + len(controls) - wins) / (1 + len(controls))


def verdict_sentence(decision, winner, n_controls):
    """State the result with its in-sample caveat: the group and k were picked on the same weeks."""
    if not decision["proven"]:
        return "No cause proven."
    fraction, k = decision["fraction"], decision["k"]
    wins, p = decision["wins"], decision["empirical_p"]
    smallest = f", the smallest {n_controls} controls allow" if wins == n_controls else ""
    beats = (f"it beats {wins}/{n_controls} random controls (empirical p = "
             f"{round(p * (n_controls + 1))}/{n_controls + 1} ≈ {p:.3f}{smallest}), but the group and k "
             "were chosen on these same weeks, ")
    removed = f"neutralizing {k} {winner} columns removes {fraction:.1%} of the FPR jump; "
    remaining = f"{max(0., 1 - fraction):.1%} of the jump is unexplained."
    if fraction >= .5:
        return f"Cause proven at k={k}: {removed}{beats}so confirm it on other weeks. {remaining}"
    return (f"In-sample partial cause at k={k}: {removed}{beats}"
            f"so treat this as a lead, not a proof. {remaining}")


def _selected_records(cfg, weeks, hashes):
    seen = 0
    for record in raw_records(cfg, weeks, hashes):
        seen += 1
        yield record
    if seen != len(hashes):
        raise ValueError(f"Found {seen} of {len(hashes)} requested hashes in {weeks}")


def _train_weeks(cfg, weeks):
    data = dict(cfg["data"], train_weeks=weeks)
    return load_split(dict(cfg, data=data), "train")


def _scaled(scaler, raw):
    scaled = np.empty(raw.shape, np.float32)
    for i in range(0, len(raw), 2048):
        scaled[i:i + 2048] = scaler.transform(raw[i:i + 2048])
    return scaled


def main():
    started = monotonic()
    def log(message):
        print(f"[{monotonic() - started:.1f}s] {message}", flush=True)

    cfg = load_config()
    c, seed = cfg["drift_cause"], cfg["seed"]
    rng = np.random.default_rng(seed)
    groups = feature_groups()
    folder = REPO_ROOT / cfg["paths"]["results"] / "drift_cause"
    folder.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Loading frozen model on {device}")
    model, scaler, threshold = load_start_model(cfg, device)
    old_cfg = start_config(cfg)
    if tuple(c["before"]) != tuple(scaler.weeks) or c["before"] != old_cfg["data"]["train_weeks"]:
        raise ValueError("Reference weeks must match the old training window")
    old = load_split(old_cfg, "train")
    baseline = _train_weeks(cfg, c["baseline"])
    after = _train_weeks(cfg, c["after"])

    def score(x):
        return predict_array(model, x, device)

    base_scores = score(_scaled(scaler, baseline.X))
    before = rates(baseline.y, base_scores, threshold)["fpr"]
    x = _scaled(scaler, after.X)
    scores = score(x)
    shock = rates(after.y, scores, threshold)["fpr"]
    fp = np.flatnonzero((after.y == 0) & (scores > threshold))
    ref_clean = np.flatnonzero(old.y == 0)
    new_clean = np.flatnonzero(after.y == 0)
    ref = np.sort(rng.choice(ref_clean, 5000, replace=False))
    def records(split, rows, weeks):
        return _selected_records(cfg, weeks, set(split.meta["sha256"][rows].to_list()))

    log(f"Streaming {len(fp)} false positives and {len(ref)} references")
    presence = {}
    profile = fp_profile(records(after, fp, c["after"]), records(old, ref, c["before"]),
                         presence=presence)
    profile.write_csv(folder / "fp_profile.csv")

    log("Measuring scaled training mean and class-specific PSI")
    old_scaled = _scaled(scaler, old.X)
    mean = old_scaled.mean(axis=0, dtype=np.float64).astype(np.float32)
    psi = column_psi(old_scaled[ref_clean], x[new_clean])
    clean = _group_means(psi, groups)
    malware = group_shift(old_scaled[old.y == 1], x[after.y == 1], groups)
    del old_scaled

    log("Stage A: neutralizing each group")
    a = stage_a(score, x, after.y, threshold, before, groups, mean)
    a.write_csv(folder / "intervention_groups.csv")
    winner = a.sort("fraction_removed", descending=True)["group"][0]
    span = groups[winner]
    cols = np.arange(span.start, span.stop)
    ranked = _rank_cols(cols, psi[span])
    log(f"Stage B: {winner}, {len(ranked)} eligible columns")
    b = stage_b(score, x, after.y, threshold, before, cols, psi[span], c["top_k"],
                c["n_controls"], seed, mean)
    b.write_csv(folder / "intervention_columns.csv")
    decision = verdict(b, c["max_tpr_drop"])
    del x

    log("Training five old/new domain classifiers")
    def sample(rows):
        return np.sort(rng.choice(rows, min(20000, len(rows)), replace=False))
    auc, gain = domain_classifier(old.X[sample(ref_clean)], after.X[sample(new_clean)],
                                  groups, seed, c["domain_rounds"])
    path = train_lgbm.model_path(cfg).with_name("lgbm_old_window.model")
    if path.exists():
        booster = lgb.Booster(model_file=str(path))
    else:
        log("Training old-window LightGBM")
        booster = train_lgbm.fit(old_cfg, *train_lgbm.prepare(old_cfg))
        booster.save_model(str(path))
    log("Computing grouped SHAP")
    fp_shap = shap_by_group(booster, after.X[fp], groups)
    ref_shap = shap_by_group(booster, old.X[ref], groups)
    shift = pl.DataFrame([dict(group=g, psi_clean=clean[g], psi_malware=malware[g],
                               domain_gain=gain[g], shap_fp_minus_ref=fp_shap[g] - ref_shap[g],
                               domain_auc=auc) for g in groups])
    shift.write_csv(folder / "group_shift.csv")
    lines = ["# Frozen detector drift", "",
             f"Validation logit {threshold:.8g}. Baseline FPR {before:.6f} "
             f"({sum(base_scores[baseline.y == 0] > threshold)}/{sum(baseline.y == 0)}). "
             f"Shock FPR {shock:.6f} ({len(fp)}/{len(new_clean)}).",
             f"Unchanged after TPR at 1% FPR {tpr_at_fpr(after.y, scores, .01):.6f}.",
             f"Maximum absolute post-clipping training mean {np.abs(mean).max():.8g} "
             f"over {len(mean)} columns. Neutralization uses measured scaled means.",
             "", "## Highest lift per field", "",
             f"Minimum support: {_minimum_count(len(fp))} of {len(fp)} false positives.", "",
             "Field | Value | FP count/share | Reference count/share | Lift",
             "---|---|---:|---:|---:"]
    for row in profile.unique("field", keep="first", maintain_order=True).iter_rows(named=True):
        lines.append("{field} | {value} | {count_fp}/{share_fp:.4f} | {count_ref}/{share_ref:.4f} | {lift:.3f}".format(**row))
    expected_fields = set(flatten({})) | {"import_function"}
    for field in sorted(expected_fields - set(profile["field"])):
        lines.extend(["", f"No {field} value reached the minimum support. "
                      + presence_line(field, *presence[field])])
    lines.extend(["", f"## Group rankings (domain AUC {auc:.5f})", ""])
    ranks = []
    agreements = 0
    for metric in ("psi_clean", "psi_malware", "domain_gain", "shap_fp_minus_ref"):
        ordered = shift.fill_nan(None).sort(metric, descending=True, nulls_last=True)
        lines.append(f"- {metric}: " + ", ".join(f"{g} {v:.4f}" if v is not None else f"{g} n/a"
                     for g, v in ordered.select("group", metric).iter_rows()))
        if metric != "psi_malware":
            value = ordered.filter(pl.col("group") == winner)[metric].item()
            rank = None if value is None else 1 + (ordered[metric] > value).sum()
            ranks.append(f"{metric} {rank if rank is not None else 'unranked'}")
            agreements += int(rank is not None and rank <= 3)
    lines.extend(["", f"Stage A winner {winner} ranks in steps 2–4: " + ", ".join(ranks) + ".",
                  f"{agreements} of 3 descriptive rankings agree with the intervention "
                  f"under the top-three criterion for {winner}."])
    lines.extend(["", "## Stage A", "", "Group | FPR | TPR at 1% FPR | TPR at fixed threshold | Fraction removed | TPR drop",
                  "---|---:|---:|---:|---:|---:"])
    for row in a.sort("fraction_removed", descending=True).iter_rows(named=True):
        lines.append("{group} | {fpr:.5f} | {tpr_at_1fpr:.5f} | {tpr_at_threshold:.5f} | "
                     "{fraction_removed:.5f} | {tpr_drop:.5f}".format(**row))
    lines.extend(["", f"Stage A selected {winner} from {a.height} groups on the same weeks used for "
                  "evaluation, so its estimated fraction removed is optimistic.",
                  "", f"## Stage B within {winner}", "",
                  f"Requested k {c['top_k']}. Eligible columns {len(ranked)}. "
                  f"Effective k {sorted(set(b['k']))}. Controls per k {c['n_controls']}.", "",
                  "Empirical p = (1 + controls matching or exceeding the top fraction) / (1 + controls).", "",
                  "k | FPR | TPR at 1% FPR | TPR at fixed threshold | Fraction removed | Control p95 | TPR drop | Controls beaten | Empirical p",
                  "---:|---:|---:|---:|---:|---:|---:|---:|---:"])
    for row in b.filter(pl.col("kind") == "top").iter_rows(named=True):
        controls = b.filter((pl.col("kind") == "random") & (pl.col("k") == row["k"]))["fraction_removed"].to_numpy()
        wins, empirical_p = control_comparison(row["fraction_removed"], controls)
        lines.append("{k} | {fpr:.5f} | {tpr_at_1fpr:.5f} | {tpr_at_threshold:.5f} | {fraction_removed:.5f} | {p95:.5f} | {tpr_drop:.5f}".format(
            **row, p95=np.percentile(controls, 95)) + f" | {wins}/{len(controls)} | {empirical_p:.5f}")
    lines.extend(["", f"Highest-PSI column indices in order: {ranked[:max(c['top_k'])].tolist()}.",
                  "", f"Top five columns in {winner} (global index → zero-based group offset): "
                  + ", ".join(f"{col} → {col - span.start}" for col in ranked[:5]) + "."])
    if winner == "imports":
        lines.append("In thrember ImportsInfo, offsets 0 and 1 count imported functions and distinct DLLs, "
                     "2–257 count hashed DLL names, and 258–1281 count hashed DLL-qualified function names.")
    lines.extend(["", verdict_sentence(decision, winner, c["n_controls"])])
    (folder / "findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(lines[-1])


if __name__ == "__main__":
    main()
