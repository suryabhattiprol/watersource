#!/usr/bin/env python3
"""Watersource Step 5: export scores, explanations and the browser model.

Writes data/points.json and data/wpdx_cities.json (adds `risk`, `why`), data/model.json,
data/metrics.json, js/scorer.js is hand written, tests/parity_fixture.json.
Originals are copied to .cache/backup/ first and always re-read from there, so the script is idempotent.
"""
import io
import json
import math
import shutil
import sys
import datetime
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ml_common as mc
import ml_enrich as me

W = Path(__file__).resolve().parent.parent
BK = W / ".cache" / "backup"
BK.mkdir(parents=True, exist_ok=True)
for fn in ["points.json", "wpdx_cities.json"]:
    if not (BK / fn).exists():
        shutil.copy2(W / "data" / fn, BK / fn)

metrics = json.load(open(W / "ml" / "metrics.json"))
shipped = metrics["shipping_decision"]["shipped_model"]
kind = "lgbm" if shipped == "lightgbm" else "logistic"
FEATS = list(mc.FEATURES)
df = mc.load_features(W / "ml" / "features.csv.gz")
y = df["label"].to_numpy()
oof = pd.read_csv(W / "ml" / "oof_predictions.csv.gz")
assert (oof["row_id"].to_numpy() == df["row_id"].to_numpy()).all()

# ------------------------------------------------------------ features for unlabeled (Others) WPdx rows
def engineer(recs, ext, ids):
    rows = []
    for k in ids:
        a = recs[k]; e = ext.get(k, {})
        d = {"row_id": k, "survey_status": a["survey"], "source_type": a["source"], "tech": a["tech"],
             "installed": a["installed"], "reported": a["reported"], "served": a["served"]}
        for c in me.EXTRA:
            d[c] = e.get(c)
        rows.append(d)
    t = pd.DataFrame(rows)
    inst = pd.to_numeric(t.pop("installed"), errors="coerce")
    rep = pd.to_datetime(t.pop("reported"), errors="coerce").dt.year
    t["install_year_missing"] = inst.isna().astype(int)
    age = rep - inst
    t["age_at_survey"] = age.where(age >= 0).clip(upper=60)
    t["log_served"] = me.lg(t.pop("served"))
    t["management"] = t.pop("management_clean")
    t["is_urban"] = t["is_urban"].map({"True": 1, "False": 0, True: 1, False: 0})
    for c in ["primary", "secondary", "tertiary", "city", "town"]:
        t[f"log_dist_{c}"] = me.lg(t.pop(f"distance_to_{c}"))
    t["log_local_pop"] = me.lg(t.pop("local_population"))
    t["usage_cap"] = pd.to_numeric(t["usage_cap"], errors="coerce")
    # round trip through CSV so NA-string semantics (e.g. the literal "None") match how features.csv.gz is read in training
    return pd.read_csv(io.StringIO(t.to_csv(index=False)))


me.W = W
recs = me.load_app()
ids = sorted(recs)
ext = {}
for i in range(0, len(ids), me.BATCH):
    for row in me.fetch(ids[i:i + me.BATCH], i // me.BATCH):  # served from .cache/wpdx, no network when cached
        if isinstance(row, dict) and "row_id" in row:
            ext.setdefault(int(row["row_id"]), row)
allf = engineer(recs, ext, ids)
# self-check: the re-engineered features must reproduce features.csv on the labeled rows
chk = allf.set_index("row_id").loc[df["row_id"]]
for c in FEATS:
    a = chk[c].reset_index(drop=True); b = df[c].reset_index(drop=True)
    if c in mc.CAT_FEATURES:
        sa = a.astype(object).where(a.notna(), "NA").astype(str); sb = b.astype(object).where(b.notna(), "NA").astype(str)
        bad = sa != sb
        assert not bad.any(), (c, int(bad.sum()), list(zip(sa[bad][:5], sb[bad][:5])))
    else:
        assert np.allclose(pd.to_numeric(a, errors="coerce").to_numpy(float), pd.to_numeric(b, errors="coerce").to_numpy(float),
                           equal_nan=True), c
unl = allf[~allf["row_id"].isin(df["row_id"])].copy()
print("unlabeled WPdx rows to score with the full model:", len(unl))

# ------------------------------------------------------------ full model and calibration map
full = mc.Model(kind, FEATS).fit(df, y)
raw_stack = np.concatenate([oof[f"shipped_raw_r{k}"].to_numpy() for k in range(3)])
ab = mc.fit_platt(raw_stack, np.concatenate([y] * 3))
print("Platt map (a, b):", ab)

def score(frame):
    raw = full.predict(frame)
    return raw, mc.apply_platt(raw, ab), full.contributions(frame)

# ------------------------------------------------------------ per-row risk and why
def top3(c):
    idx = np.argsort(-np.abs(c))[:3]
    return [[int(i), round(float(c[i]), 2)] for i in idx]

risk_by_id, why_by_id = {}, {}
cal_cols = [f"shipped_cal_r{k}" for k in range(3)]
cmat = oof[[f"contrib_{f}" for f in FEATS]].to_numpy()
rk = oof[cal_cols].mean(axis=1).to_numpy()
for i, rid in enumerate(oof["row_id"].to_numpy()):
    risk_by_id[int(rid)] = round(float(rk[i]), 3)
    why_by_id[int(rid)] = top3(cmat[i])
if len(unl):
    raw_u, cal_u, con_u = score(unl)
    for i, rid in enumerate(unl["row_id"].to_numpy()):
        risk_by_id[int(rid)] = round(float(cal_u[i]), 3)
        why_by_id[int(rid)] = top3(con_u[i])

n_scored = 0
for fn in ["points.json", "wpdx_cities.json"]:
    d = json.load(open(BK / fn))
    assert "risk" not in d["fields"]
    d["fields"] = d["fields"] + ["risk", "why"]
    iid = d["fields"].index("id")
    for r in d["rows"]:
        k = int(r[iid])
        assert k in risk_by_id, f"no score for id {k}"
        r.extend([risk_by_id[k], why_by_id[k]])
        n_scored += 1
    d["featureOrderNote"] = "why = top 3 [featureIndex, signedLogOddsContribution]; index into data/model.json features"
    with open(W / "data" / fn, "w") as f:
        json.dump(d, f, separators=(",", ":"), ensure_ascii=False)
print("rows scored:", n_scored)

# ------------------------------------------------------------ model.json
def fnum(x, nd=None):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else (round(float(x), nd) if nd is not None else float(x))

st = full.st
cat_spec, num_spec = {}, {}
for f in FEATS:
    if f in st["cat"]:
        s = df[f].astype(object).where(df[f].notna(), mc.MISSING).astype(str)
        mode = s.value_counts().index[0]
        allowed = list(st["cat"][f]["vocab"]) + ([mc.OTHER] if st["cat"][f]["other"] else [])
        cat_spec[f] = {"allowed": allowed, "default": mode}
    else:
        col = pd.to_numeric(df[f], errors="coerce")
        num_spec[f] = {"min": fnum(col.min(), 4), "p05": fnum(col.quantile(.05), 4), "median": fnum(col.median(), 4),
                       "p95": fnum(col.quantile(.95), 4), "max": fnum(col.max(), 4), "share_missing": fnum(col.isna().mean(), 4)}
LOGS = {"log_served", "log_dist_primary", "log_dist_secondary", "log_dist_tertiary", "log_dist_city", "log_dist_town", "log_local_pop"}
RAWNAME = {"log_served": ("served", "People served", "people"), "log_local_pop": ("local_population", "Local population", "people"),
           "log_dist_primary": ("distance_to_primary", "Distance to primary road", "metres"),
           "log_dist_secondary": ("distance_to_secondary", "Distance to secondary road", "metres"),
           "log_dist_tertiary": ("distance_to_tertiary", "Distance to tertiary road", "metres"),
           "log_dist_city": ("distance_to_city", "Distance to nearest city", "metres"),
           "log_dist_town": ("distance_to_town", "Distance to nearest town", "metres")}
inputs = []
for f in FEATS:
    lab = mc.FEATURE_LABELS[f]
    if f in cat_spec:
        allowed_ui = [{"value": v, "label": ("Not recorded" if v == mc.MISSING else "Other / any other value" if v == mc.OTHER else v)}
                      for v in cat_spec[f]["allowed"]]
        if mc.MISSING not in cat_spec[f]["allowed"] and f in ("management", "pay"):
            allowed_ui.append({"value": mc.MISSING, "label": "Not recorded"})
        inputs.append({"feature": f, "label": lab, "type": "select", "allowed": allowed_ui, "default": cat_spec[f]["default"],
                       "note": "Any value not listed is scored as 'Other / any other value'; null or missing is scored as 'Not recorded'."})
    elif f in LOGS:
        rn, rl, unit = RAWNAME[f]
        ns = num_spec[f]
        inputs.append({"feature": f, "label": rl, "type": "number", "unit": unit, "rawInput": rn, "transform": "log1p",
                       "note": f"UI enters {unit}; the model feature is log1p(value). null is imputed with the training median and flagged missing where the model has a missing flag.",
                       "range": [ns["min"], ns["max"]], "default": fnum(ns["median"], 4), "defaultRawValue": fnum(math.expm1(ns["median"]), 1)})
    elif f == "age_at_survey":
        inputs.append({"feature": f, "label": "Age of the water point (years)", "type": "number", "unit": "years", "transform": "none",
                       "range": [0, 60], "default": num_spec[f]["median"], "allowNull": True,
                       "note": "Survey year minus install year, clipped to 60. Leave empty if the install year is unknown (then also set install_year_missing = 1)."})
    elif f == "install_year_missing":
        inputs.append({"feature": f, "label": "Install year not recorded", "type": "boolean", "default": 0,
                       "note": "1 if the install year is unknown; set to 1 whenever age is left empty."})
    elif f == "is_urban":
        inputs.append({"feature": f, "label": "Urban location", "type": "boolean", "default": 0})
    elif f == "usage_cap":
        inputs.append({"feature": f, "label": "Design usage capacity (people)", "type": "select-number", "allowed": [50, 100, 250, 300], "default": 300,
                       "transform": "none", "note": "WPdx design capacity categories; any number is accepted by the scorer."})

model = {
    "format": "watersource-model-v1",
    "trained": datetime.date.today().isoformat(),
    "type": "lightgbm" if kind == "lgbm" else "logistic",
    "features": FEATS,
    "featureLabels": [mc.FEATURE_LABELS[f] for f in FEATS],
    "whyFormat": "why = top 3 features by absolute contribution, each [featureIndex, signedLogOddsContribution]; featureIndex indexes features/featureLabels. Positive pushes toward failure.",
    "inputs": inputs,
    "scorerInput": "Object keyed by feature name: categorical features as strings (null = not recorded), numeric features as numbers (null = missing), exactly as listed in inputs[].feature after applying inputs[].transform.",
    "prep": {"linear": st["linear"], "cat": st["cat"], "num": st["num"], "columns": st["columns"], "colFeat": st["col_feat"],
             "colKind": st["col_kind"], "mu": [round(v, 10) for v in st["mu"]], "sd": [round(v, 10) for v in st["sd"]],
             "missingToken": mc.MISSING, "otherToken": mc.OTHER},
    "calibration": {"type": "platt", "a": ab[0], "b": ab[1], "clip": 1e-6,
                    "formula": "risk = sigmoid(a * logit(clip(raw, clip, 1 - clip)) + b)",
                    "fitOn": "pooled spatial out-of-fold raw scores of the shipped model (3 repeats)",
                    "bins": metrics["calibration_spatial_oof"][shipped]["bins"]},
}
if kind == "logistic":
    model["logistic"] = {"intercept": float(full.est.intercept_[0]), "coef": [float(v) for v in full.est.coef_[0]],
                         "colMean": [round(v, 10) for v in st["col_mean"]]}
else:
    b = full.est.booster_
    dump = b.dump_model()
    colmt = {}
    trees = []
    def walk(node, acc):
        if "leaf_index" in node:
            acc["leaf"][node["leaf_index"]] = (node["leaf_value"], node.get("leaf_count", 0)); return ~node["leaf_index"]
        idx = node["split_index"]
        assert node["decision_type"] == "<=", node["decision_type"]
        mt = node["missing_type"]; assert mt in ("None", "NaN"), mt
        colmt[node["split_feature"]] = mt
        l = walk(node["left_child"], acc); r = walk(node["right_child"], acc)
        acc["node"][idx] = (node["split_feature"], float(node["threshold"]), l, r, 1 if node["default_left"] else 0, node["internal_count"])
        return idx
    for t in dump["tree_info"]:
        acc = {"node": {}, "leaf": {}}
        root = walk(t["tree_structure"], acc)
        nn = len(acc["node"]); nl = len(acc["leaf"])
        if nn == 0:
            trees.append({"sf": [], "th": [], "lc": [], "rc": [], "dl": [], "ic": [], "lv": [round(acc["leaf"][0][0], 9)], "lcnt": [acc["leaf"][0][1]]}); continue
        assert root == 0
        N = [acc["node"][i] for i in range(nn)]; L = [acc["leaf"][i] for i in range(nl)]
        trees.append({"sf": [n[0] for n in N], "th": [float(f"{n[1]:.9g}") for n in N], "lc": [n[2] for n in N], "rc": [n[3] for n in N],
                      "dl": [n[4] for n in N], "ic": [n[5] for n in N], "lv": [float(f"{v[0]:.9g}") for v in L], "lcnt": [v[1] for v in L]})
    ncol = len(st["columns"])
    model["lightgbm"] = {"nTrees": len(trees), "colMissingType": [colmt.get(j, "None") for j in range(ncol)],
                         "leafChild": "negative child c means leaf index (~c); node arrays are indexed by split index",
                         "contributions": "exact TreeSHAP (path dependent) using ic / lcnt as cover, identical to LightGBM pred_contrib, summed over one-hot columns per feature",
                         "trees": trees}
(W / "data" / "model.json").write_text(json.dumps(model, separators=(",", ":"), ensure_ascii=False))

# ------------------------------------------------------------ parity fixture (200 random labeled rows)
rng = np.random.default_rng(2026)
pick = np.sort(rng.choice(len(df), 200, replace=False))
sub = df.iloc[pick].reset_index(drop=True)
raw_s, cal_s, con_s = score(sub)
fx = []
for i in range(len(sub)):
    feat = {}
    for f in FEATS:
        v = sub.at[i, f]
        feat[f] = None if (v is None or (isinstance(v, float) and math.isnan(v))) else (str(v) if f in mc.CAT_FEATURES else float(v))
    fx.append({"features": feat, "raw": float(raw_s[i]), "risk": float(cal_s[i]), "contrib": [round(float(c), 9) for c in con_s[i]]})
(W / "tests").mkdir(exist_ok=True)
(W / "tests" / "parity_fixture.json").write_text(json.dumps({"note": "Python full-model predictions for 200 random labeled rows (seed 2026)", "rows": fx}, separators=(",", ":")))

# ------------------------------------------------------------ data/metrics.json (subset for the methodology page)
keep_models = {m: {s: {k: v for k, v in x.items() if k not in ("auc_by_repeat",)} for s, x in d.items()} for m, d in metrics["models"].items()}
out = {
    "trained": metrics["trained_on"], "shippedModel": shipped, "headline": metrics["headline"],
    "dataset": {k: v for k, v in metrics["dataset"].items() if k != "feature_labels"},
    "featureLabels": mc.FEATURE_LABELS,
    "protocol": metrics["protocol"], "models": keep_models, "shippingDecision": metrics["shipping_decision"],
    "ablation": metrics["ablation_and_contrast"],
    "calibration": {m: metrics["calibration_spatial_oof"][m] for m in ("logistic", "lightgbm")},
    "perCountry": {m: metrics["per_country"][m] for m in (shipped, "logistic" if shipped != "logistic" else "lightgbm")},
    "importance": {m: metrics["importance"][m] for m in ("logistic", "lightgbm")},
    "caveats": metrics["caveats"],
}
(W / "data" / "metrics.json").write_text(json.dumps(out, separators=(",", ":"), default=float))
print("export done; shipped:", shipped)
