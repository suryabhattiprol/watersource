"""Build data/points.json from the Water Point Data Exchange (WPdx+) public API.

Source: https://data.waterpointdata.org/dataset/eqje-vguj (CC BY 4.0)
Takes a stratified, seeded sample per country so every country is represented,
and over-samples points whose survey notes a water quality problem.

Usage: python3 scripts/build_data.py
"""
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://data.waterpointdata.org/resource/eqje-vguj.json"
PER_COUNTRY = 460        # general sample per country
UNSAFE_PER_COUNTRY = 40  # extra points with a recorded water-quality issue
CHUNKS, CHUNK = 8, 150   # pages pulled per country before sampling, from random offsets
FIELDS = ("row_id,lat_deg,lon_deg,status_clean,status,water_source_clean,_water_tech_category,"
          "clean_country_name,clean_country_id,clean_adm1,clean_adm2,install_year,report_date,served_population,source")
UNSAFE_RE = re.compile(r"water quality|polluted|poor water quality|contaminat|quality:(salty|milky|coloured)", re.I)
OUT = Path(__file__).resolve().parent.parent / "data" / "points.json"


def get(params, tries=5):
    url = API + "?" + urllib.parse.urlencode(params)
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = json.load(r)
            time.sleep(1)
            return data
        except Exception as e:  # network resets from the public API
            if i == tries - 1:
                raise
            print(f"  retry {i + 1} after {e}")
            time.sleep(5 * (i + 1))


def category(row):
    raw = (row.get("status") or "")
    if UNSAFE_RE.search(raw) and "no contamination" not in raw.lower():
        return "unsafe"
    s = (row.get("status_clean") or "").lower()
    if s.startswith("non-functional") or s.startswith("abandoned"):
        return "broken"
    if s.startswith("functional"):
        return "working"
    return "unknown"


def main():
    rnd = random.Random(2026)
    countries = [r["clean_country_name"] for r in get({
        "$select": "clean_country_name,count(*)", "$group": "clean_country_name",
        "$where": "is_latest=true", "$order": "count(*) desc"}) if r.get("clean_country_name")]
    def fetch_country(c):
        crnd = random.Random(f"2026-{c}")  # per-country seed keeps results stable under threading
        cq = c.replace("'", "''")
        base = f"is_latest=true AND clean_country_name='{cq}' AND lat_deg IS NOT NULL"
        # pull pages from offsets spread across the country's full record set, so the sample
        # is not dominated by whichever survey batch happens to come first by row_id
        total = int(get({"$select": "count(*)", "$where": base})[0].popitem()[1])
        offsets = sorted(crnd.sample(range(max(1, total - CHUNK)), min(CHUNKS, max(1, total // CHUNK))))
        pool = []
        for off in offsets:
            pool += get({"$select": FIELDS, "$where": base, "$limit": CHUNK, "$offset": off, "$order": "row_id"})
        unsafe = get({"$select": FIELDS, "$limit": 400, "$where": base + " AND (lower(status) like '%quality%' OR "
                      "lower(status) like '%polluted%' OR lower(status) like '%contamin%')"})
        unsafe = [u for u in unsafe if category(u) == "unsafe"]
        print(f"fetched {c} (total {total})", flush=True)
        return crnd.sample(pool, min(PER_COUNTRY, len(pool))) + crnd.sample(unsafe, min(UNSAFE_PER_COUNTRY, len(unsafe)))

    with ThreadPoolExecutor(max_workers=4) as ex:  # network-bound; 4 parallel requests is polite to the API
        picks = list(ex.map(fetch_country, countries))

    rows, seen = [], set()
    for c, pick in zip(countries, picks):
        n = 0
        for r in pick:
            if r["row_id"] in seen:
                continue
            seen.add(r["row_id"])
            rows.append(r)
            n += 1
        print(f"{c}: {n}")

    # string tables keep the file small
    tables = {k: [] for k in ("country", "iso", "adm1", "adm2", "source", "tech", "survey", "org")}
    idx = {k: {} for k in tables}

    def t(k, v):
        v = (v or "").strip() or "Unknown"
        if v not in idx[k]:
            idx[k][v] = len(tables[k])
            tables[k].append(v)
        return idx[k][v]

    out = []
    for r in rows:
        out.append([
            int(r["row_id"]), round(float(r["lat_deg"]), 5), round(float(r["lon_deg"]), 5), category(r),
            t("survey", r.get("status_clean")), t("country", r.get("clean_country_name")), t("iso", r.get("clean_country_id")),
            t("adm1", r.get("clean_adm1")), t("adm2", r.get("clean_adm2")), t("source", r.get("water_source_clean")),
            t("tech", r.get("_water_tech_category")), int(r["install_year"]) if (r.get("install_year") or "").isdigit() else None,
            (r.get("report_date") or "")[:10] or None, int(float(r["served_population"])) if r.get("served_population") else None,
            t("org", r.get("source")),
        ])
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({
        "source": "Water Point Data Exchange (WPdx+), CC BY 4.0, https://www.waterpointdata.org",
        "fields": ["id", "lat", "lng", "cat", "survey", "country", "iso", "adm1", "adm2", "source", "tech",
                   "installed", "reported", "served", "org"],
        "tables": tables, "rows": out}, separators=(",", ":")))
    print(f"wrote {len(out)} points, {OUT.stat().st_size/1e6:.2f} MB")


if __name__ == "__main__":
    main()
