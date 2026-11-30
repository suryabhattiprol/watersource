#!/usr/bin/env python3
"""Shared modelling code for Watersource: feature matrix builder, models, Platt calibration.

Used by ml_train.py (evaluation) and ml_export.py (browser export), so the exported
model is exactly the one that was evaluated.
"""
import json
import math
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
import lightgbm as lgb

FEATURES = ["source_type", "tech", "management", "pay", "facility_type", "install_year_missing",
            "age_at_survey", "log_served", "is_urban", "log_dist_primary", "log_dist_secondary",
            "log_dist_tertiary", "log_dist_city", "log_dist_town", "log_local_pop", "usage_cap"]
CAT_FEATURES = {"source_type", "tech", "management", "pay", "facility_type",
                "country_ablation_only", "org_ablation_only"}
# numeric features that have missing values in the data; linear models get a missing flag for them
MISS_FLAG = ["age_at_survey", "log_served", "log_dist_city", "log_local_pop", "usage_cap"]
MIN_CAT = 30
MISSING = "__missing__"
OTHER = "__other__"

FEATURE_LABELS = {
    "source_type": "Water source type", "tech": "Pump technology", "management": "Who manages it",
    "pay": "Payment arrangement", "facility_type": "Facility type",
    "install_year_missing": "Install year not recorded", "age_at_survey": "Age of the water point (years)",
    "log_served": "People served (log)", "is_urban": "Urban location",
    "log_dist_primary": "Distance to primary road (log m)", "log_dist_secondary": "Distance to secondary road (log m)",
    "log_dist_tertiary": "Distance to tertiary road (log m)", "log_dist_city": "Distance to city (log m)",
    "log_dist_town": "Distance to town (log m)", "log_local_pop": "Local population (log)",
    "usage_cap": "Design usage capacity (people)",
}

LOGREG_C = 0.5
LGB_PARAMS = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, max_depth=-1, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=4,
                  random_state=0, verbose=-1, deterministic=True, force_row_wise=True)


# ---------------------------------------------------------------- feature matrix
def fit_prep(df, feats, linear):
    """Learn vocabularies, medians and scaling from df (a training set)."""
    st = {"feats": list(feats), "linear": bool(linear), "cat": {}, "num": {}, "columns": [], "col_feat": [], "col_kind": []}
    for fi, f in enumerate(feats):
        if f in CAT_FEATURES:
            s = df[f].astype(object).where(df[f].notna(), MISSING).astype(str)
            vc = s.value_counts()
            keep = sorted(v for v in vc.index if vc[v] >= MIN_CAT)
            other = bool((~s.isin(keep)).any())
            st["cat"][f] = {"vocab": keep, "other": other}
            for v in keep:
                st["columns"].append(f"{f}={v}"); st["col_feat"].append(fi); st["col_kind"].append("cat")
            if other:
                st["columns"].append(f"{f}={OTHER}"); st["col_feat"].append(fi); st["col_kind"].append("cat")
        else:
            col = pd.to_numeric(df[f], errors="coerce")
            ent = {"median": float(col.median()), "flag": bool(linear and f in MISS_FLAG)}
            st["columns"].append(f); st["col_feat"].append(fi); st["col_kind"].append("num")
            if ent["flag"]:
                st["columns"].append(f + "__missing"); st["col_feat"].append(fi); st["col_kind"].append("flag")
            st["num"][f] = ent
    X = _raw_matrix(df, st)
    mu = X.mean(axis=0); sd = X.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    if linear:
        scale = [(k != "cat") for k in st["col_kind"]]  # standardize numerics and flags, leave one-hot raw
        st["mu"] = [float(m) if s else 0.0 for m, s in zip(mu, scale)]
        st["sd"] = [float(v) if s else 1.0 for v, s in zip(sd, scale)]
    else:
        st["mu"] = [0.0] * len(mu); st["sd"] = [1.0] * len(mu)
    Xs = (X - np.array(st["mu"])) / np.array(st["sd"]) if linear else X
    st["col_mean"] = [float(v) for v in np.nanmean(Xs, axis=0)]
    return st


def _raw_matrix(df, st):
    n = len(df); cols = []
    for f in st["feats"]:
        if f in st["cat"]:
            c = st["cat"][f]
            s = df[f].astype(object).where(df[f].notna(), MISSING).astype(str).to_numpy()
            known = set(c["vocab"])
            for v in c["vocab"]:
                cols.append((s == v).astype(float))
            if c["other"]:
                cols.append(np.array([x not in known for x in s], dtype=float))
        else:
            e = st["num"][f]
            x = pd.to_numeric(df[f], errors="coerce").to_numpy(dtype=float)
            miss = np.isnan(x)
            if st["linear"]:
                cols.append(np.where(miss, e["median"], x))
                if e["flag"]:
                    cols.append(miss.astype(float))
            else:
                cols.append(x)
    return np.column_stack(cols) if cols else np.zeros((n, 0))


def transform(df, st):
    X = _raw_matrix(df, st)
    if st["linear"]:
        X = (X - np.array(st["mu"])) / np.array(st["sd"])
    return X


# ---------------------------------------------------------------- models
class Model:
    """kind in {'majority','logistic','lgbm'}. predict() returns raw (uncalibrated) probability."""

    def __init__(self, kind, feats):
        self.kind = kind; self.feats = list(feats); self.st = None; self.est = None; self.prev = None

    def fit(self, df, y):
        y = np.asarray(y)
        if self.kind == "majority":
            self.prev = float(y.mean()); return self
        self.st = fit_prep(df, self.feats, linear=(self.kind == "logistic"))
        X = transform(df, self.st)
        if self.kind == "logistic":
            self.est = LogisticRegression(C=LOGREG_C, max_iter=3000).fit(X, y)
        else:
            self.est = lgb.LGBMClassifier(**LGB_PARAMS).fit(X, y)
        return self

    def predict(self, df):
        if self.kind == "majority":
            return np.full(len(df), self.prev)
        return self.est.predict_proba(transform(df, self.st))[:, 1]

    def contributions(self, df):
        """Per-feature log-odds contributions relative to the training average, shape (n, n_feats)."""
        if self.kind == "majority":
            return np.zeros((len(df), len(self.feats)))
        X = transform(df, self.st)
        cf = np.array(self.st["col_feat"])
        if self.kind == "logistic":
            C = self.est.coef_[0] * (X - np.array(self.st["col_mean"]))
        else:
            C = self.est.booster_.predict(X, pred_contrib=True)[:, :-1]
        out = np.zeros((len(df), len(self.feats)))
        for j in range(X.shape[1]):
            out[:, cf[j]] += C[:, j]
        return out


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_platt(p_raw, y):
    lr = LogisticRegression(C=1e4, max_iter=1000).fit(logit(p_raw).reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def apply_platt(p_raw, ab):
    return sigmoid(ab[0] * logit(p_raw) + ab[1])


def fit_calibrated(kind, feats, df, y, groups, seed, inner_splits=4):
    """Fit model on df and a Platt map from inner grouped OOF predictions (training data only)."""
    y = np.asarray(y)
    if kind == "majority":
        return Model(kind, feats).fit(df, y), None
    inner = np.zeros(len(df))
    gkf = GroupKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    for tr, te in gkf.split(df, y, groups):
        m = Model(kind, feats).fit(df.iloc[tr], y[tr])
        inner[te] = m.predict(df.iloc[te])
    ab = fit_platt(inner, y)
    return Model(kind, feats).fit(df, y), ab


def load_features(path):
    df = pd.read_csv(path)
    for c in df.columns:
        if str(df[c].dtype) in ("str", "object", "string"):
            df[c] = df[c].where(df[c].notna(), None)
    return df
