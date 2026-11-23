#!/usr/bin/env python3
"""Leakage audit for ml/features.csv.gz. Writes ml/audit.json and ml/audit.md.

Per feature: coverage, missingness by class, single-feature spatial grouped-CV AUC
(GroupKFold over 1 degree grid cells). Drops a feature when single-feature AUC > 0.85,
or missingness is defined by status, or coverage is too low (pay < 20 percent).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

W = Path(__file__).resolve().parent.parent
df = pd.read_csv(W / "ml" / "features.csv.gz")
y = df["label"].values
groups = df["cell"].values

CAT = ["source_type", "tech", "management", "pay", "facility_type"]
NUM = ["install_year_missing", "age_at_survey", "log_served", "is_urban", "log_dist_primary",
       "log_dist_secondary", "log_dist_tertiary", "log_dist_city", "log_dist_town",
       "log_local_pop", "usage_cap"]
FEATS = CAT + NUM
AUC_MAX = 0.85
COV_MIN = {"pay": 0.20}
MISS_GAP = 0.30  # absolute gap in missing share between classes that we treat as status-defined

print("rows", len(df), "label counts", df["label"].value_counts().to_dict())
print("\nlabel counts per country (1 = failed):")
ct = df.groupby("country_ablation_only")["label"].agg(failed="sum", total="size")
ct["working"] = ct["total"] - ct["failed"]
ct = ct[["failed", "working", "total"]].sort_values("total", ascending=False)
print(ct.to_string())

def fold_auc(oof):
    """Mean of per-test-fold AUC. Pooled out-of-fold AUC is biased below 0.5 for weak
    features because class prevalence differs across spatial folds, so per-fold is used."""
    aucs = []
    for tr, te in GroupKFold(n_splits=5).split(oof.reshape(-1, 1), y, groups):
        ok = ~np.isnan(oof[te])
        if ok.sum() and len(np.unique(y[te][ok])) == 2:
            aucs.append(roc_auc_score(y[te][ok], oof[te][ok]))
    return float(np.mean(aucs))

def one_feature_auc(col):
    s = df[col]
    if col in CAT:
        X = s.astype("category").cat.codes.values.reshape(-1, 1).astype(float)
        X[X < 0] = np.nan
        cat_mask = [True]
    else:
        X = s.values.reshape(-1, 1).astype(float); cat_mask = [False]
    if np.isnan(X).all() or len(np.unique(X[~np.isnan(X)])) < 2:
        return None
    oof = np.full(len(df), np.nan)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        m = HistGradientBoostingClassifier(max_iter=60, max_depth=3, learning_rate=0.1,
                                           categorical_features=cat_mask, random_state=0)
        m.fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
    return fold_auc(oof)

report, dropped, kept = {}, {}, []
for c in FEATS:
    cov = float(df[c].notna().mean())
    miss_f = float(df.loc[df.label == 1, c].isna().mean())
    miss_w = float(df.loc[df.label == 0, c].isna().mean())
    auc = one_feature_auc(c)
    report[c] = {"coverage": round(cov, 4), "missing_failed": round(miss_f, 4),
                 "missing_working": round(miss_w, 4), "single_feature_spatial_auc": None if auc is None else round(auc, 4)}
    reasons = []
    if c in COV_MIN and cov < COV_MIN[c]:
        reasons.append(f"coverage {cov:.1%} below required {COV_MIN[c]:.0%}")
    if auc is not None and auc > AUC_MAX:
        reasons.append(f"single-feature spatial AUC {auc:.3f} above {AUC_MAX}")
    if abs(miss_f - miss_w) > MISS_GAP:
        reasons.append(f"missingness differs by class ({miss_f:.1%} failed vs {miss_w:.1%} working), status-defined")
    if cov == 0:
        reasons.append("no coverage")
    if reasons:
        dropped[c] = "; ".join(reasons)
    else:
        kept.append(c)

# enrichment coverage bookkeeping
match_rate = float(df["matched"].mean())
print(f"\nenrichment match rate among labeled rows: {match_rate:.1%}")
print(f"\n{'feature':24s} {'cov':>6s} {'miss_f':>7s} {'miss_w':>7s} {'AUC':>6s}")
for c, r in report.items():
    a = r["single_feature_spatial_auc"]
    print(f"{c:24s} {r['coverage']:6.1%} {r['missing_failed']:7.1%} {r['missing_working']:7.1%} {a if a is None else format(a,'.3f'):>6}")
print("\nkept:", kept); print("dropped:", dropped)

# ablation-only columns: single-feature AUC, for the record (never in main feature list)
abl = {}
for c in ["country_ablation_only", "org_ablation_only"]:
    X = df[c].astype("category").cat.codes.values.reshape(-1, 1).astype(float)
    oof = np.full(len(df), np.nan)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        m = HistGradientBoostingClassifier(max_iter=60, max_depth=3, categorical_features=[True], random_state=0)
        m.fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
    abl[c] = round(fold_auc(oof), 4)
print("ablation-only single-feature spatial AUC:", abl)

out = {"n_rows": int(len(df)), "label_counts": {"failed": int(y.sum()), "working": int((1 - y).sum())},
       "enrichment_match_rate_labeled": round(match_rate, 4),
       "thresholds": {"max_single_feature_auc": AUC_MAX, "min_coverage": COV_MIN, "status_missingness_gap": MISS_GAP},
       "final_features": kept, "dropped_features": dropped, "per_feature": report,
       "ablation_only_columns_single_feature_auc": abl,
       "label_counts_by_country": {k: {"failed": int(v.failed), "working": int(v.working)} for k, v in ct.iterrows()},
       "cv": "5-fold GroupKFold over floor(lat)_floor(lng) cells; HistGradientBoosting depth 3, 60 iterations"}
json.dump(out, open(W / "ml" / "audit.json", "w"), indent=2)

L = ["# Leakage audit", "",
     f"Rows: {len(df)} (failed {int(y.sum())}, working {int((1-y).sum())}). Enrichment match rate: {match_rate:.1%}.", "",
     "Single-feature AUC is the mean per-fold AUC under 5-fold GroupKFold over 1 degree grid cells (pooled AUC is biased below 0.5 for weak features because class prevalence differs by fold). A feature is dropped if its AUC exceeds "
     f"{AUC_MAX}, if its missingness differs by class by more than {MISS_GAP:.0%}, or if coverage is too low (pay needs 20 percent).", "",
     "| feature | coverage | missing (failed) | missing (working) | single-feature AUC | decision |", "|---|---|---|---|---|---|"]
for c, r in report.items():
    a = r["single_feature_spatial_auc"]
    L.append(f"| {c} | {r['coverage']:.1%} | {r['missing_failed']:.1%} | {r['missing_working']:.1%} | "
             f"{'n/a' if a is None else format(a, '.3f')} | {'dropped: ' + dropped[c] if c in dropped else 'kept'} |")
L += ["", f"Final features: {', '.join(kept)}.", "",
      "Country and publisher (org) are stored as ablation-only columns and are excluded from the main model. "
      f"Their single-feature spatial AUC: {json.dumps(abl)}.", "",
      "## Label counts per country (shortcut check)", "", "| country | failed | working |", "|---|---|---|"]
for k, v in ct.iterrows():
    L.append(f"| {k} | {int(v.failed)} | {int(v.working)} |")
L += ["", "Many countries are almost single-class, so country and publisher would act as label proxies. "
      "They are kept out of the main feature set."]
(W / "ml" / "audit.md").write_text("\n".join(L) + "\n")
