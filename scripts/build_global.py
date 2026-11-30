"""Build data/osm_global.json: public water points around population centres worldwide, from OpenStreetMap.

City list and populations: GeoNames cities15000 + countryInfo (CC BY 4.0, https://www.geonames.org).
Every city with 500k+ people is included, plus the largest city of every other country so that no country
is left out. Each city gets a quota that grows with the square root of its population, and points are
spread over a grid inside a radius that also grows with city size. Water points (drinking fountains,
public taps, water points, wells) come from OpenStreetMap via the Overpass API (ODbL).

Usage: python3 -u scripts/build_global.py /path/to/geonames_dir [min_population, default 500000]
Re-running with a lower minimum adds the next tier of cities; cities already fetched are skipped.
"""
import csv
import json
import math
import random
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MIRRORS = [
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
OUT = Path(__file__).resolve().parent.parent / "data" / "osm_global.json"
CONT = {"AF": "Africa", "AS": "Asia", "EU": "Europe", "NA": "North America", "SA": "South America", "OC": "Oceania"}
# World Bank high-income economies (ISO2), used only to tilt the simulated demo votes
HIGH_INCOME = set("AD AE AG AT AU AW BE BH BM BN BS CA CH CL CW CY CZ DE DK EE ES FI FO FR GB GI GL GR GU HK HR HU IE IL IM IS IT "
                  "JP KN KR KW KY LI LT LU LV MC MO MT NC NL NO NZ OM PA PF PL PR PT QA RO SA SC SE SG SI SK SM SX TC TT TW US UY VG VI".split())
KIND = {"drinking_water": "Drinking fountain", "water_point": "Water point", "water_well": "Well", "water_tap": "Public tap"}
lock = threading.Lock()


def load_cities(gdir, min_pop=500_000):
    info = {}
    for line in open(Path(gdir) / "countryInfo.txt", encoding="utf-8"):
        if line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) > 8:
            info[f[0]] = {"iso3": f[1], "cname": f[4], "cont": CONT.get(f[8])}
    rows = []
    for r in csv.reader(open(Path(gdir) / "cities15000.txt", encoding="utf-8"), delimiter="\t"):
        cc, pop = r[8], int(r[14] or 0)
        if cc in info and info[cc]["cont"] and r[7] in ("PPLC", "PPLA", "PPLA2", "PPL", "PPLA3", "PPLA4", "PPLX", "PPLG"):
            rows.append({"name": r[2] or r[1], "lat": float(r[4]), "lon": float(r[5]), "pop": pop, "cc": cc, **info[cc]})
    rows.sort(key=lambda c: -c["pop"])
    chosen, have_cc = [], set()
    for c in rows:
        if c["pop"] >= min_pop:
            chosen.append(c)
            have_cc.add(c["cc"])
    for c in rows:  # largest city of each remaining country
        if c["cc"] not in have_cc:
            chosen.append(c)
            have_cc.add(c["cc"])
    # drop near-duplicates (districts listed as separate cities within 8 km of a bigger one)
    final = []
    for c in chosen:
        if all(abs(c["lat"] - d["lat"]) > 0.07 or abs(c["lon"] - d["lon"]) > 0.07 for d in final):
            final.append(c)
    return final


def quota(pop):
    return max(8, min(70, round(7.5 * math.sqrt(pop / 100_000))))


def radius_m(pop):
    return int(min(25_000, 6_000 + 5_000 * math.sqrt(pop / 1_000_000)))


def overpass(lat, lon, r):
    q = (f'[out:json][timeout:40];('
         f'node(around:{r},{lat},{lon})[amenity~"^(drinking_water|water_point)$"];'
         f'node(around:{r},{lat},{lon})[man_made~"^(water_well|water_tap)$"];);out 800;')
    body = urllib.parse.urlencode({"data": q}).encode()
    wait = 5
    for attempt in range(6):
        url = MIRRORS[0] if attempt < 3 else MIRRORS[attempt % len(MIRRORS)]
        try:
            req = urllib.request.Request(url, data=body, headers={"User-Agent": "Watersource-data-build/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.load(resp)["elements"]
        except Exception as e:
            print(f"  {url.split('/')[2]} failed ({str(e)[:60]}); waiting {wait}s", flush=True)
            time.sleep(wait)
            wait = min(wait * 2, 60)
    return None


def classify(tags):
    t = {k: str(v).lower() for k, v in tags.items()}
    if t.get("drinking_water") == "no" or t.get("potable") == "no" or t.get("drinking_water:legal") == "no":
        return "unsafe", "Mapped as not drinkable"
    if t.get("operational_status") in ("broken", "non-operational", "needs_maintenance") or any("disused" in k for k in t) or t.get("pump") == "broken":
        return "broken", "Mapped as broken or disused"
    return "unknown", "Mapped in OpenStreetMap, not surveyed"


def spread(nodes, k, rnd, cell):
    rnd.shuffle(nodes)
    seen, first, rest = set(), [], []
    for n in nodes:
        key = (round(n["lat"] / cell), round(n["lon"] / cell))
        (rest if key in seen else first).append(n)
        seen.add(key)
    return (first + rest)[:k]


def main():
    cities = load_cities(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 500_000)
    print(f"{len(cities)} cities, target quota {sum(quota(c['pop']) for c in cities)}", flush=True)
    state = {"raw": [], "done": []}
    if OUT.exists():
        state = json.loads(OUT.read_text())
    done = set(state["done"])

    def work(c):
        key = f"{c['cc']}:{c['name']}"
        if key in done:
            return
        r = radius_m(c["pop"])
        els = overpass(c["lat"], c["lon"], r)
        if els is None:
            print(f"{c['name']} ({c['cc']}): SKIPPED", flush=True)
            return
        nodes = [e for e in els if e.get("type") == "node"]
        pick = spread(nodes, quota(c["pop"]), random.Random(key), cell=r / 111_000 / 4)
        recs = []
        for n in pick:
            tags = n.get("tags", {})
            cat, note = classify(tags)
            recs.append({"id": n["id"], "lat": round(n["lat"], 5), "lng": round(n["lon"], 5), "city": c["name"], "country": c["cname"],
                         "iso": c["iso3"], "continent": c["cont"], "tier": "developed" if c["cc"] in HIGH_INCOME else "affected",
                         "kind": KIND.get(tags.get("amenity")) or KIND.get(tags.get("man_made")) or "Water point", "cat": cat, "note": note,
                         "name": (tags.get("name") or tags.get("name:en") or "")[:60],
                         "district": tags.get("addr:suburb") or tags.get("addr:district") or tags.get("addr:city_district") or "",
                         "checked": tags.get("check_date") or tags.get("survey:date") or "", "pop": c["pop"]})
        with lock:
            state["raw"].extend(recs)
            state["done"].append(key)
            if len(state["done"]) % 10 == 0:
                OUT.write_text(json.dumps(state, separators=(",", ":")))
        print(f"{c['name']} ({c['cc']}): {len(pick)} of {len(nodes)}", flush=True)

    with ThreadPoolExecutor(max_workers=4) as ex:  # network-bound; 4 parallel requests to the public mirror
        list(ex.map(work, cities))
    state["source"] = "OpenStreetMap contributors (ODbL) via Overpass; cities and populations from GeoNames (CC BY 4.0)"
    OUT.write_text(json.dumps(state, separators=(",", ":")))
    by = {}
    for r in state["raw"]:
        by[r["continent"]] = by.get(r["continent"], 0) + 1
    print("per continent:", by, "total", len(state["raw"]))


if __name__ == "__main__":
    main()
