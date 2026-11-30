#!/usr/bin/env python3
"""Build ml/features.csv.gz: app fields + extra WPdx attributes joined by row_id.

Reads data/points.json and data/wpdx_cities.json (read only), queries the public
WPdx API (data.waterpointdata.org) in batches, caches raw responses under .cache/wpdx/.
All downloaded JSON is treated strictly as data.
"""
import json, math, sys, time, urllib.parse, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

W = Path(__file__).resolve().parent.parent
CACHE = W / ".cache" / "wpdx"
OUT = W / "ml" / "features.csv.gz"
API = "https://data.waterpointdata.org/resource/eqje-vguj.json"
SEL = ("row_id,management_clean,pay,is_urban,distance_to_primary,distance_to_secondary,"
       "distance_to_tertiary,distance_to_city,distance_to_town,local_population,usage_cap,"
       "water_tech_clean,facility_type")
EXTRA = [c for c in SEL.split(",") if c != "row_id"]
BATCH = 100
FAILED = {"Non-Functional", "Non-Functional, dry season", "Abandoned/Decommissioned"}
WORKING = {"Functional", "Functional, not in use", "Functional, needs repair"}


def load_app():
    recs = {}
    for fn in ["points.json", "wpdx_cities.json"]:
        d = json.load(open(W / "data" / fn))
        f = d["fields"]; T = d["tables"]
        for r in d["rows"]:
            x = dict(zip(f, r))
            for k, tab in T.items():
                if k in x and x[k] is not None:
                    x[k] = tab[x[k]]
            x["_file"] = fn
            recs.setdefault(x["id"], x)  # first occurrence wins (points.json)
    return recs


def fetch(ids, i):
    cf = CACHE / f"b{i:04d}.json"
    if cf.exists():
        return json.load(open(cf))
    q = {"$select": SEL, "$where": "row_id in (%s)" % ",".join(str(int(x)) for x in ids), "$limit": "1000"}
    url = API + "?" + urllib.parse.urlencode(q, safe="(),$")
    for a in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "watersource-ml-enrich"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.load(r)
            json.dump(data, open(cf, "w"))
            return data
        except Exception as e:
            print(f"batch {i} attempt {a+1} failed: {e}", file=sys.stderr)
            time.sleep(2 * (a + 1))
    raise SystemExit(f"batch {i} failed permanently")


def lg(s):
    s = pd.to_numeric(s, errors="coerce")
    return np.log1p(s.clip(lower=0))


def main():
    CACHE.mkdir(parents=True, exist_ok=True); OUT.parent.mkdir(exist_ok=True)
    recs = load_app()
    ids = sorted(recs)
    print("unique WPdx ids:", len(ids))
    ext = {}
    for i in range(0, len(ids), BATCH):
        cached = (CACHE / f"b{i // BATCH:04d}.json").exists()
        data = fetch(ids[i:i + BATCH], i // BATCH)
        for row in data:
            if isinstance(row, dict) and "row_id" in row:
                ext.setdefault(int(row["row_id"]), row)
        if not cached:
            time.sleep(1)
    matched = sum(1 for k in ids if k in ext)
    print(f"enrichment match rate: {matched}/{len(ids)} = {matched/len(ids):.1%}")

    rows = []
    for k in ids:
        a = recs[k]; e = ext.get(k, {})
        d = {"row_id": k, "lat": a["lat"], "lng": a["lng"],
             "cell": f"{math.floor(a['lat'])}_{math.floor(a['lng'])}",
             "survey_status": a["survey"],
             "source_type": a["source"], "tech": a["tech"],
             "installed": a["installed"], "reported": a["reported"], "served": a["served"],
             "country_ablation_only": a["country"], "org_ablation_only": a["org"],
             "matched": int(k in ext)}
        for c in EXTRA:
            d[c] = e.get(c)
        rows.append(d)
    df = pd.DataFrame(rows)

    st = df.pop("survey_status")
    df["label"] = np.where(st.isin(FAILED), 1, np.where(st.isin(WORKING), 0, np.nan))
    print("dropped Others/unlabeled:", int(df["label"].isna().sum()))
    df = df[df["label"].notna()].copy(); df["label"] = df["label"].astype(int)

    inst = pd.to_numeric(df.pop("installed"), errors="coerce")
    rep = pd.to_datetime(df.pop("reported"), errors="coerce").dt.year
    df["install_year_missing"] = inst.isna().astype(int)
    age = rep - inst
    df["age_at_survey"] = age.where((age >= 0)).clip(upper=60)
    df["log_served"] = lg(df.pop("served"))
    df["management"] = df.pop("management_clean")
    df["pay"] = df["pay"]
    df["is_urban"] = df["is_urban"].map({"True": 1, "False": 0, True: 1, False: 0})
    for c in ["primary", "secondary", "tertiary", "city", "town"]:
        df[f"log_dist_{c}"] = lg(df.pop(f"distance_to_{c}"))
    df["log_local_pop"] = lg(df.pop("local_population"))
    df["usage_cap"] = pd.to_numeric(df["usage_cap"], errors="coerce")
    df = df.drop(columns=["water_tech_clean"])  # redundant with app 'tech'; kept only in raw cache

    cols = ["row_id", "lat", "lng", "cell", "label", "matched", "source_type", "tech",
            "install_year_missing", "age_at_survey", "log_served", "management", "pay", "is_urban",
            "log_dist_primary", "log_dist_secondary", "log_dist_tertiary", "log_dist_city",
            "log_dist_town", "log_local_pop", "usage_cap", "facility_type",
            "country_ablation_only", "org_ablation_only"]
    df = df[cols]
    df.to_csv(OUT, index=False, compression="gzip")
    print("rows:", len(df), "class counts:", df["label"].value_counts().to_dict(),
          "size KB:", OUT.stat().st_size // 1024)


if __name__ == "__main__":
    main()
