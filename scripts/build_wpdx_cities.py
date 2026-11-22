"""Build data/wpdx_cities.json: surveyed water points in and around cities of highly affected countries.

Source: Water Point Data Exchange (WPdx+), CC BY 4.0. For each city, pulls points within 25 km of the
city centre and keeps up to PER_CITY of them, spread over a grid so one neighbourhood does not dominate.
Output uses the same compact schema as data/points.json.

Usage: python3 -u scripts/build_wpdx_cities.py
"""
import json
import random
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from build_data import FIELDS, category  # same field list and status mapping as the country sample

API = "https://data.waterpointdata.org/resource/eqje-vguj.json"
OUT = Path(__file__).resolve().parent.parent / "data" / "wpdx_cities.json"
PER_CITY, RADIUS_M, POOL = 40, 25000, 600

CITIES = [
    ("Lagos", 6.5244, 3.3792), ("Kano", 12.0022, 8.5920), ("Abuja", 9.0765, 7.3986), ("Ibadan", 7.3775, 3.9470),
    ("Port Harcourt", 4.8156, 7.0498), ("Enugu", 6.4584, 7.5464), ("Nairobi", -1.2921, 36.8219), ("Mombasa", -4.0435, 39.6682),
    ("Kisumu", -0.0917, 34.7680), ("Kampala", 0.3476, 32.5825), ("Gulu", 2.7724, 32.2881), ("Mbarara", -0.6072, 30.6545),
    ("Dar es Salaam", -6.7924, 39.2083), ("Dodoma", -6.1630, 35.7516), ("Mwanza", -2.5164, 32.9175), ("Accra", 5.6037, -0.1870),
    ("Kumasi", 6.6885, -1.6244), ("Tamale", 9.4075, -0.8533), ("Addis Ababa", 9.0300, 38.7400), ("Mekelle", 13.4967, 39.4753),
    ("Freetown", 8.4657, -13.2317), ("Bo", 7.9647, -11.7383), ("Monrovia", 6.3156, -10.8074), ("Gbarnga", 6.9956, -9.4722),
    ("Lusaka", -15.3875, 28.3228), ("Ndola", -12.9587, 28.6366), ("Harare", -17.8252, 31.0335), ("Bulawayo", -20.1325, 28.6265),
    ("Juba", 4.8594, 31.5713), ("Lilongwe", -13.9626, 33.7741), ("Blantyre", -15.7861, 35.0058), ("Kigali", -1.9441, 30.0619),
    ("Bangui", 4.3947, 18.5582), ("Mbabane", -26.3054, 31.1367), ("Manzini", -26.4988, 31.3800), ("Dhaka", 23.8103, 90.4125),
    ("Chattogram", 22.3569, 91.7832), ("Cox's Bazar", 21.4272, 92.0058), ("Patna", 25.5941, 85.1376), ("Ranchi", 23.3441, 85.3096),
    ("Port-au-Prince", 18.5944, -72.3074), ("Cap-Haïtien", 19.7578, -72.2042), ("Guatemala City", 14.6349, -90.5069),
]


def get(params, tries=5):
    url = API + "?" + urllib.parse.urlencode(params)
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return json.load(r)
        except Exception as e:
            print(f"  retry {i + 1} after {e}", flush=True)
            time.sleep(5 * (i + 1))
    return []


def spread(rows, k, rnd, cell=0.02):
    rnd.shuffle(rows)
    seen, first, rest = set(), [], []
    for r in rows:
        key = (round(float(r["lat_deg"]) / cell), round(float(r["lon_deg"]) / cell))
        (rest if key in seen else first).append(r)
        seen.add(key)
    return (first + rest)[:k]


def fetch(city):
    name, lat, lon = city
    rows = get({"$select": FIELDS, "$limit": POOL,
                "$where": f"is_latest=true AND within_circle(new_georeferenced_column_, {lat}, {lon}, {RADIUS_M})"})
    rows = [r for r in rows if r.get("lat_deg") and r.get("lon_deg")]
    pick = spread(rows, PER_CITY, random.Random(f"{name}-2026"))
    print(f"{name}: {len(pick)} of {len(rows)}", flush=True)
    return name, pick


def main():
    with ThreadPoolExecutor(max_workers=4) as ex:  # network-bound; 4 parallel requests
        results = list(ex.map(fetch, CITIES))
    tables = {k: [] for k in ("country", "iso", "adm1", "adm2", "source", "tech", "survey", "org", "city")}
    idx = {k: {} for k in tables}

    def t(k, v):
        v = (v or "").strip() or "Unknown"
        if v not in idx[k]:
            idx[k][v] = len(tables[k])
            tables[k].append(v)
        return idx[k][v]

    out, seen = [], set()
    for name, pick in results:
        for r in pick:
            if r["row_id"] in seen:
                continue
            seen.add(r["row_id"])
            out.append([
                int(r["row_id"]), round(float(r["lat_deg"]), 5), round(float(r["lon_deg"]), 5), category(r),
                t("survey", r.get("status_clean")), t("country", r.get("clean_country_name")), t("iso", r.get("clean_country_id")),
                t("adm1", r.get("clean_adm1")), t("adm2", r.get("clean_adm2")), t("source", r.get("water_source_clean")),
                t("tech", r.get("_water_tech_category")), int(r["install_year"]) if (r.get("install_year") or "").isdigit() else None,
                (r.get("report_date") or "")[:10] or None, int(float(r["served_population"])) if r.get("served_population") else None,
                t("org", r.get("source")), t("city", name),
            ])
    OUT.write_text(json.dumps({
        "source": "Water Point Data Exchange (WPdx+), CC BY 4.0, points within 25 km of city centres",
        "fields": ["id", "lat", "lng", "cat", "survey", "country", "iso", "adm1", "adm2", "source", "tech",
                   "installed", "reported", "served", "org", "city"],
        "tables": tables, "rows": out}, separators=(",", ":")))
    print(f"wrote {len(out)} points, {OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
