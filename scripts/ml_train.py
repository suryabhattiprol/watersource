#!/usr/bin/env python3
"""Watersource Step 4: spatially honest evaluation of water point failure models.

Single process. Reads ml/features.csv.gz, writes ml/metrics.json, ml/calibration.png,
ml/oof_predictions.csv.gz. Every number in metrics.json is produced here.

Splits
  spatial : GroupKFold(5) over 1 degree grid cells, 3 repeats with different group shuffles
  loco    : leave-one-country-out (country column used ONLY to define groups; training rows that
            share a grid cell with the held-out country are also removed)
  random  : plain shuffled KFold(5), CONTRAST ONLY, to show spatial leakage inflation
Models: majority, age-only logistic, logistic regression, small LightGBM (fixed hyperparameters,
chosen in advance, see ml_common.py; no outer-fold tuning). Platt calibration is fit on inner
grouped out-of-fold predictions inside each training fold.
"""
import json
import sys
import time
import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import GroupKFold, KFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ml_common as mc

W = Path(__file__).resolve().parent.parent
N_BOOT = 1000
REPEATS = 3
MIN_MINORITY = 10  # per-country AUC only when both classes present with at least this many of the minority class
T0 = time.time()


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


df = mc.load_features(W / "ml" / "features.csv.gz")
y = df["label"].to_numpy()
cells = df["cell"].astype(str).to_numpy()
country = df["country_ablation_only"].astype(str).to_numpy()  # ONLY used to define LOCO groups and reports
cell_codes, cell_idx = np.unique(cells, return_inverse=True)
N = len(df)
MAIN = list(mc.FEATURES)
assert not any(f in MAIN for f in ["country_ablation_only", "org_ablation_only", "row_id", "lat", "lng", "cell", "label"])
ABL = MAIN + ["country_ablation_only", "org_ablation_only"]
log("rows", N, "cells", len(cell_codes), "countries", len(set(country)), "prevalence", y.mean().round(4))


# ------------------------------------------------------------------ splits
def spatial_splits(rep):
    out = []
    for tr, te in GroupKFold(n_splits=5, shuffle=True, random_state=rep).split(df, y, cells):
        assert not (set(cells[tr]) & set(cells[te])), "grid cell leakage between train and test"
        out.append((tr, te))
    return out


def loco_splits():
    out = []
    for c in sorted(set(country)):
        te = np.where(country == c)[0]
        tcells = set(cells[te])
        tr = np.where((country != c) & ~np.isin(cells, list(tcells)))[0]
        assert not (set(cells[tr]) & set(cells[te])), "grid cell leakage in LOCO"
        assert not (set(country[tr]) & {c}), "country leakage in LOCO"
        out.append((tr, te))
    return out


def random_splits(rep):
    return list(KFold(n_splits=5, shuffle=True, random_state=100 + rep).split(df))


# ------------------------------------------------------------------ evaluation
def run_cv(kind, feats, splits, seed, want_contrib=False, want_perm=False, perm_rng=None):
    """Return dict with out-of-fold raw and calibrated predictions (+ contributions, permutation importance)."""
    raw = np.full(N, np.nan); cal = np.full(N, np.nan)
    contrib = np.zeros((N, len(feats))) if want_contrib else None
    perm = {f: [] for f in feats} if want_perm else None
    for tr, te in splits:
        m, ab = mc.fit_calibrated(kind, feats, df.iloc[tr], y[tr], cells[tr], seed)
        p = m.predict(df.iloc[te])
        raw[te] = p
        cal[te] = mc.apply_platt(p, ab) if ab is not None else p
        if want_contrib:
            contrib[te] = m.contributions(df.iloc[te])
        if want_perm and len(np.unique(y[te])) == 2:
            base = roc_auc_score(y[te], p)
            for f in feats:
                drops = []
                for _ in range(5):
                    d2 = df.iloc[te].copy()
                    d2[f] = perm_rng.permutation(d2[f].to_numpy())
                    drops.append(base - roc_auc_score(y[te], m.predict(d2)))
                perm[f].append(float(np.mean(drops)))
    assert not np.isnan(cal).any()
    return {"raw": raw, "cal": cal, "contrib": contrib, "perm": perm}


MAJ = {"on": False}  # majority baseline: rank metrics use a constant score (always predict the majority class)


def point_metrics(yy, p, w=None):
    rank_p = np.ones_like(p) if MAJ["on"] else p
    if w is not None:
        keep = w > 0
        yy, p, w, rank_p = yy[keep], p[keep], w[keep], rank_p[keep]
    if len(np.unique(yy)) < 2:
        return (np.nan, np.nan, np.nan)
    return (roc_auc_score(yy, rank_p, sample_weight=w), average_precision_score(yy, rank_p, sample_weight=w),
            float(np.average((p - yy) ** 2, weights=w)))


def summarize(preds_list, boot=True, seed=12345):
    """preds_list: list of calibrated OOF vectors (one per repeat). Metric = mean over repeats of pooled metric.
    CI: grouped bootstrap, resample grid cells with replacement, same draw applied to every repeat."""
    pm = np.array([point_metrics(y, p) for p in preds_list]).mean(axis=0)
    out = {"auc": float(pm[0]), "pr_auc": float(pm[1]), "brier": float(pm[2]),
           "auc_by_repeat": [float(point_metrics(y, p)[0]) for p in preds_list]}
    if not boot:
        return out, None
    rng = np.random.default_rng(seed)
    B = np.zeros((N_BOOT, 3))
    for b in range(N_BOOT):
        counts = np.bincount(rng.integers(0, len(cell_codes), len(cell_codes)), minlength=len(cell_codes))
        w = counts[cell_idx].astype(float)
        B[b] = np.array([point_metrics(y, p, w) for p in preds_list]).mean(axis=0)
    for i, k in enumerate(["auc", "pr_auc", "brier"]):
        lo, hi = np.nanpercentile(B[:, i], [2.5, 97.5])
        out[k + "_ci95"] = [float(lo), float(hi)]
    return out, B


def calib_bins(preds_list):
    p = np.concatenate(preds_list); yy = np.concatenate([y] * len(preds_list))
    edges = np.linspace(0, 1, 11)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
    bins = []
    for b in range(10):
        m = which == b
        bins.append({"bin": f"{edges[b]:.1f}-{edges[b+1]:.1f}", "n": int(m.sum()),
                     "mean_pred": float(p[m].mean()) if m.any() else None,
                     "observed_failure_rate": float(yy[m].mean()) if m.any() else None})
    ece = float(sum(bn["n"] * abs(bn["mean_pred"] - bn["observed_failure_rate"]) for bn in bins if bn["n"]) / len(p))
    return bins, ece


def per_country(preds_list):
    rows = []
    for c in sorted(set(country)):
        m = country == c
        n1 = int(y[m].sum()); n0 = int((1 - y[m]).sum())
        auc = None
        if min(n1, n0) >= MIN_MINORITY:
            auc = float(np.mean([roc_auc_score(y[m], np.ones(m.sum()) if MAJ["on"] else p[m]) for p in preds_list]))
        rows.append({"country": c, "n": int(m.sum()), "n_failed": n1, "n_working": n0,
                     "failure_rate": n1 / m.sum(), "mean_predicted_risk": float(np.mean([p[m].mean() for p in preds_list])),
                     "auc": auc})
    return rows


results = {}      # (model, split) -> summary dict
oofs = {}         # (model, split) -> list of calibrated vectors
raws = {}
boots = {}
contribs = {}
perms = {}
MODELS = [("majority", "majority", []), ("age_only_logistic", "logistic", ["age_at_survey"]),
          ("logistic", "logistic", MAIN), ("lightgbm", "lgbm", MAIN)]
prem_rng = np.random.default_rng(777)

# ---- spatial CV
for name, kind, feats in MODELS:
    cal_l, raw_l, con_l = [], [], []
    for rep in range(REPEATS):
        r = run_cv(kind, feats, spatial_splits(rep), seed=rep, want_contrib=(name in ("logistic", "lightgbm")),
                   want_perm=(name in ("logistic", "lightgbm") and rep == 0), perm_rng=prem_rng)
        cal_l.append(r["cal"]); raw_l.append(r["raw"])
        if r["contrib"] is not None: con_l.append(r["contrib"])
        if r["perm"] is not None: perms[name] = r["perm"]
        log(name, "spatial rep", rep, "AUC(cal)", round(roc_auc_score(y, r["cal"]), 4) if name != "majority" else 0.5)
    oofs[(name, "spatial")] = cal_l; raws[(name, "spatial")] = raw_l
    if con_l: contribs[name] = con_l
    MAJ["on"] = (name == "majority")
    results[(name, "spatial")], boots[(name, "spatial")] = summarize(cal_l)
    results[(name, "spatial")]["auc_raw_uncalibrated"] = float(np.mean([point_metrics(y, p)[0] for p in raw_l]))
    results[(name, "spatial")]["brier_raw_uncalibrated"] = float(np.mean([point_metrics(y, p)[2] for p in raw_l]))
    MAJ["on"] = False
    log(name, "spatial summary", {k: v for k, v in results[(name, "spatial")].items() if k != "auc_by_repeat"})

# ---- leave-one-country-out
loco = loco_splits()
for name, kind, feats in MODELS:
    r = run_cv(kind, feats, loco, seed=0)
    oofs[(name, "loco")] = [r["cal"]]; raws[(name, "loco")] = [r["raw"]]
    MAJ["on"] = (name == "majority")
    results[(name, "loco")], boots[(name, "loco")] = summarize([r["cal"]])
    per = per_country([r["cal"]])
    MAJ["on"] = False
    aucs = [x["auc"] for x in per if x["auc"] is not None]
    results[(name, "loco")]["macro_mean_per_country_auc"] = float(np.mean(aucs)) if aucs else None
    results[(name, "loco")]["n_countries_with_auc"] = len(aucs)
    log(name, "loco summary", {k: v for k, v in results[(name, "loco")].items() if k != "auc_by_repeat"})

# ---- ablation (shortcuts) and random-split contrast, labeled as such, never shipped
extra = {}
for name, kind, feats, split_name, key in [
        ("logistic", "logistic", ABL, "spatial", "ABLATION_country_and_publisher_logistic_spatial"),
        ("lightgbm", "lgbm", ABL, "spatial", "ABLATION_country_and_publisher_lightgbm_spatial"),
        ("logistic", "logistic", MAIN, "random", "CONTRAST_random_split_logistic_main_features"),
        ("lightgbm", "lgbm", MAIN, "random", "CONTRAST_random_split_lightgbm_main_features"),
        ("logistic", "logistic", ABL, "random", "CONTRAST_random_split_logistic_with_country_and_publisher"),
        ("lightgbm", "lgbm", ABL, "random", "CONTRAST_random_split_lightgbm_with_country_and_publisher")]:
    cal_l = []
    for rep in range(REPEATS):
        sp = spatial_splits(rep) if split_name == "spatial" else random_splits(rep)
        cal_l.append(run_cv(kind, feats, sp, seed=rep)["cal"])
    s, _ = summarize(cal_l)
    s["split"] = "GroupKFold over grid cells" if split_name == "spatial" else "random shuffled KFold (leaks neighbours, contrast only)"
    s["features"] = "main 16 + country + publisher" if feats is ABL else "main 16"
    extra[key] = s
    log(key, {k: round(v, 4) for k, v in s.items() if k in ("auc", "pr_auc", "brier")})

# ---- shipping decision (rule fixed in the plan)
auc_lr = results[("logistic", "spatial")]["auc"]; auc_gb = results[("lightgbm", "spatial")]["auc"]
shipped = "lightgbm" if auc_gb >= auc_lr + 0.01 else "logistic"
dB = boots[("lightgbm", "spatial")][:, 0] - boots[("logistic", "spatial")][:, 0]
delta = {"lightgbm_minus_logistic_pooled_spatial_auc": float(auc_gb - auc_lr),
         "ci95_grouped_bootstrap": [float(np.percentile(dB, 2.5)), float(np.percentile(dB, 97.5))],
         "rule": "ship LightGBM only if it beats logistic regression by at least 0.01 pooled spatial-CV AUC"}
log("shipped:", shipped, delta)

# ---- explanations
feat_names = MAIN
importance = {}
for name in ("logistic", "lightgbm"):
    perm_mean = {f: float(np.mean(perms[name][f])) for f in MAIN}
    perm_sd = {f: float(np.std(perms[name][f])) for f in MAIN}
    ma = np.mean([np.abs(c).mean(axis=0) for c in contribs[name]], axis=0)
    importance[name] = [{"feature": f, "label": mc.FEATURE_LABELS[f], "permutation_auc_drop": perm_mean[f],
                         "permutation_auc_drop_sd_over_folds": perm_sd[f],
                         "mean_abs_contribution_logodds": float(ma[i])} for i, f in enumerate(MAIN)]
    importance[name].sort(key=lambda r: -r["mean_abs_contribution_logodds"])

# ---- assemble metrics.json
def clean(d):
    return {k: v for k, v in d.items()}

models_tbl = {}
for (name, split), s in results.items():
    models_tbl.setdefault(name, {})[split] = clean(s)
cal_info = {}
for name, _, _ in MODELS:
    bins, ece = calib_bins(oofs[(name, "spatial")])
    cal_info[name] = {"bins": bins, "ece": ece}
cty = {}
for name, _, _ in MODELS:
    MAJ["on"] = (name == "majority")
    sp = per_country(oofs[(name, "spatial")]); lo = per_country(oofs[(name, "loco")])
    MAJ["on"] = False
    cty[name] = [{**a, "loco_auc": b["auc"], "loco_mean_predicted_risk": b["mean_predicted_risk"]} for a, b in zip(sp, lo)]

sa = results[(shipped, "spatial")]; sl = results[(shipped, "loco")]
ab_best = extra["ABLATION_country_and_publisher_" + ("lightgbm" if shipped == "lightgbm" else "logistic") + "_spatial"]
rs = extra["CONTRAST_random_split_" + ("lightgbm" if shipped == "lightgbm" else "logistic") + "_main_features"]
headline = (f"The shipped model ({shipped}) reaches a pooled spatial cross-validated ROC-AUC of {sa['auc']:.3f} "
            f"(95% CI {sa['auc_ci95'][0]:.3f} to {sa['auc_ci95'][1]:.3f}) on water points in grid cells it never saw, "
            f"versus 0.500 for always predicting the majority class. "
            f"Under leave-one-country-out the mean per-country AUC is {sl['macro_mean_per_country_auc']:.3f} over {sl['n_countries_with_auc']} countries with both outcomes "
            f"(pooled AUC {sl['auc']:.3f} is distorted by large differences in failure rate between countries). "
            f"Adding country and publisher as features would raise spatial AUC to {ab_best['auc']:.3f}, and a random split "
            f"of the same main features gives {rs['auc']:.3f}; those higher numbers reflect shortcuts and spatial leakage, not usable skill. ")
if sa["auc"] < 0.6:
    headline += "This is weak: the model ranks risk only slightly better than chance and should be read as a coarse screening aid."
elif sa["auc"] < 0.7:
    headline += "This is modest: useful as a screening aid for prioritising inspection, not as a verdict on any single water point."
else:
    headline += "This is a reasonable ranking signal for screening, but individual predictions remain uncertain."

metrics = {
    "trained_on": datetime.date.today().isoformat(),
    "dataset": {"n_rows": int(N), "n_failed": int(y.sum()), "n_working": int((1 - y).sum()),
                "failure_rate": float(y.mean()), "n_grid_cells": int(len(cell_codes)),
                "n_countries": int(len(set(country))), "grid_cell_size_degrees": 1,
                "label": "1 = Non-Functional / dry season / Abandoned, 0 = any Functional status; Others dropped",
                "features": MAIN, "feature_labels": mc.FEATURE_LABELS},
    "protocol": {"spatial": f"GroupKFold(5) over 1 degree grid cells, {REPEATS} repeats with different group shuffles; metric = mean over repeats of pooled out-of-fold metric",
                 "loco": "leave-one-country-out; training rows sharing a grid cell with the held-out country are removed",
                 "ci": f"grouped bootstrap, {N_BOOT} resamples of grid cells, percentile 95% interval",
                 "calibration": "Platt scaling fit on inner GroupKFold(4) out-of-fold predictions of each training fold; metrics are on calibrated predictions",
                 "per_country_auc_min_minority_class": MIN_MINORITY,
                 "hyperparameters": {"logistic_C": mc.LOGREG_C, "lightgbm": {k: v for k, v in mc.LGB_PARAMS.items()}},
                 "tuning": "none; hyperparameters were fixed in advance, outer folds never used for tuning"},
    "models": models_tbl,
    "shipping_decision": {"shipped_model": shipped, **delta},
    "ablation_and_contrast": extra,
    "calibration_spatial_oof": cal_info,
    "per_country": cty,
    "importance": importance,
    "headline": headline,
    "caveats": [
        "Pooled leave-one-country-out AUC mixes countries with very different failure rates, so it can fall below 0.5; the mean per-country AUC is the fairer LOCO summary.",
        "The payment (pay) field holds free-text conventions that differ by survey publisher, so part of its signal may be an indirect publisher proxy even though publisher itself is excluded.",
        "Labels are single-visit status reports, not verified long-run failure; coverage is uneven across countries and the sample is not representative of all water points.",
        "Scores are for screening and prioritising inspection, not a diagnosis of any individual water point.",
    ],
}
(W / "ml" / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))

# ---- oof predictions (shipped model raw/contrib for the exporter)
o = pd.DataFrame({"row_id": df["row_id"], "label": y, "cell": cells, "country": country})
for name, _, _ in MODELS:
    o[f"risk_spatial_{name}"] = np.mean(oofs[(name, "spatial")], axis=0).round(5)
    o[f"risk_loco_{name}"] = oofs[(name, "loco")][0].round(5)
for k in range(REPEATS):
    o[f"shipped_raw_r{k}"] = raws[(shipped, "spatial")][k].round(6)
    o[f"shipped_cal_r{k}"] = oofs[(shipped, "spatial")][k].round(6)
cm = np.mean(contribs[shipped], axis=0)
for i, f in enumerate(MAIN):
    o[f"contrib_{f}"] = cm[:, i].round(4)
o.to_csv(W / "ml" / "oof_predictions.csv.gz", index=False, compression="gzip")

# ---- calibration plot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [3, 2]})
ax[0].plot([0, 1], [0, 1], "--", color="#888", label="perfect calibration")
for name, col in [("logistic", "#1f6feb"), ("lightgbm", "#d97706")]:
    b = [x for x in cal_info[name]["bins"] if x["n"] >= 20]
    ax[0].plot([x["mean_pred"] for x in b], [x["observed_failure_rate"] for x in b], "o-", color=col,
               lw=2 if name == shipped else 1, label=f"{name}{' (shipped)' if name == shipped else ''}  ECE {cal_info[name]['ece']:.3f}")
ax[0].set_xlabel("Mean predicted failure probability (spatial out-of-fold)"); ax[0].set_ylabel("Observed failure rate")
ax[0].set_title("Calibration, 10 bins, bins with n >= 20"); ax[0].legend(fontsize=8); ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1)
ax[1].bar([x["bin"] for x in cal_info[shipped]["bins"]], [x["n"] for x in cal_info[shipped]["bins"]], color="#1f6feb")
ax[1].set_title("Predictions per bin (shipped)"); ax[1].tick_params(axis="x", rotation=60, labelsize=7)
fig.tight_layout(); fig.savefig(W / "ml" / "calibration.png", dpi=110); plt.close(fig)

log("DONE. shipped", shipped, "spatial AUC", round(sa["auc"], 4), sa["auc_ci95"])
