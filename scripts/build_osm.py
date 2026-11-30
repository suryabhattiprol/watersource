"""Build data/osm_points.json: public water points in cities worldwide, from OpenStreetMap.

Queries the Overpass API for drinking fountains, public taps, water points and wells around
each city centre, then keeps a spatially spread subset (one point per grid cell first).
Cities in countries with low access to safely managed drinking water get a larger quota;
major cities in high-income countries get a few points each.

Data © OpenStreetMap contributors, ODbL 1.0.
Usage: python3 -u scripts/build_osm.py
"""
import json
import random
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
OUT = Path(__file__).resolve().parent.parent / "data" / "osm_points.json"
RADIUS_M = 12000
QUOTA = {"affected": 30, "developed": 12}

# (city, country, ISO3, continent, tier[, quota override])
CITIES = [
    # Africa: highly affected
    ("Lagos", "Nigeria", "NGA", "Africa", "affected"), ("Kano", "Nigeria", "NGA", "Africa", "affected"),
    ("Abuja", "Nigeria", "NGA", "Africa", "affected"), ("Kinshasa", "DR Congo", "COD", "Africa", "affected"),
    ("Lubumbashi", "DR Congo", "COD", "Africa", "affected"), ("Addis Ababa", "Ethiopia", "ETH", "Africa", "affected"),
    ("Nairobi", "Kenya", "KEN", "Africa", "affected"), ("Mombasa", "Kenya", "KEN", "Africa", "affected"),
    ("Kampala", "Uganda", "UGA", "Africa", "affected"), ("Dar es Salaam", "Tanzania", "TZA", "Africa", "affected"),
    ("Dakar", "Senegal", "SEN", "Africa", "affected"), ("Accra", "Ghana", "GHA", "Africa", "affected"),
    ("Luanda", "Angola", "AGO", "Africa", "affected"), ("Maputo", "Mozambique", "MOZ", "Africa", "affected"),
    ("Khartoum", "Sudan", "SDN", "Africa", "affected"), ("Niamey", "Niger", "NER", "Africa", "affected"),
    ("Bamako", "Mali", "MLI", "Africa", "affected"), ("Ouagadougou", "Burkina Faso", "BFA", "Africa", "affected"),
    ("N'Djamena", "Chad", "TCD", "Africa", "affected"), ("Antananarivo", "Madagascar", "MDG", "Africa", "affected"),
    ("Lusaka", "Zambia", "ZMB", "Africa", "affected"), ("Harare", "Zimbabwe", "ZWE", "Africa", "affected"),
    ("Freetown", "Sierra Leone", "SLE", "Africa", "affected"), ("Monrovia", "Liberia", "LBR", "Africa", "affected"),
    ("Conakry", "Guinea", "GIN", "Africa", "affected"), ("Mogadishu", "Somalia", "SOM", "Africa", "affected"),
    ("Juba", "South Sudan", "SSD", "Africa", "affected"), ("Lilongwe", "Malawi", "MWI", "Africa", "affected"),
    ("Kigali", "Rwanda", "RWA", "Africa", "affected"), ("Abidjan", "Côte d'Ivoire", "CIV", "Africa", "affected"),
    ("Douala", "Cameroon", "CMR", "Africa", "affected"), ("Bangui", "Central African Republic", "CAF", "Africa", "affected"),
    ("Cairo", "Egypt", "EGY", "Africa", "affected"),
    ("Cape Town", "South Africa", "ZAF", "Africa", "developed"), ("Johannesburg", "South Africa", "ZAF", "Africa", "developed"),
    # Asia: highly affected
    ("Dhaka", "Bangladesh", "BGD", "Asia", "affected"), ("Chattogram", "Bangladesh", "BGD", "Asia", "affected"),
    ("Karachi", "Pakistan", "PAK", "Asia", "affected"), ("Lahore", "Pakistan", "PAK", "Asia", "affected"),
    ("Delhi", "India", "IND", "Asia", "affected"), ("Mumbai", "India", "IND", "Asia", "affected"),
    ("Kolkata", "India", "IND", "Asia", "affected"), ("Patna", "India", "IND", "Asia", "affected"),
    ("Kabul", "Afghanistan", "AFG", "Asia", "affected"), ("Kathmandu", "Nepal", "NPL", "Asia", "affected"),
    ("Yangon", "Myanmar", "MMR", "Asia", "affected"), ("Jakarta", "Indonesia", "IDN", "Asia", "affected"),
    ("Manila", "Philippines", "PHL", "Asia", "affected"), ("Phnom Penh", "Cambodia", "KHM", "Asia", "affected"),
    ("Vientiane", "Laos", "LAO", "Asia", "affected"), ("Dili", "Timor-Leste", "TLS", "Asia", "affected"),
    ("Sana'a", "Yemen", "YEM", "Asia", "affected"),
    ("Tokyo", "Japan", "JPN", "Asia", "developed"), ("Osaka", "Japan", "JPN", "Asia", "developed"),
    ("Seoul", "South Korea", "KOR", "Asia", "developed"), ("Singapore", "Singapore", "SGP", "Asia", "developed"),
    ("Tel Aviv", "Israel", "ISR", "Asia", "developed"), ("Hong Kong", "China", "CHN", "Asia", "developed"),
    # Europe: developed
    ("London", "United Kingdom", "GBR", "Europe", "developed"), ("Paris", "France", "FRA", "Europe", "developed"),
    ("Berlin", "Germany", "DEU", "Europe", "developed"), ("Madrid", "Spain", "ESP", "Europe", "developed"),
    ("Rome", "Italy", "ITA", "Europe", "developed"), ("Amsterdam", "Netherlands", "NLD", "Europe", "developed"),
    ("Vienna", "Austria", "AUT", "Europe", "developed"), ("Stockholm", "Sweden", "SWE", "Europe", "developed"),
    ("Warsaw", "Poland", "POL", "Europe", "developed"), ("Lisbon", "Portugal", "PRT", "Europe", "developed"),
    ("Athens", "Greece", "GRC", "Europe", "developed"), ("Dublin", "Ireland", "IRL", "Europe", "developed"),
    ("Prague", "Czechia", "CZE", "Europe", "developed"), ("Zurich", "Switzerland", "CHE", "Europe", "developed"),
    # North America
    ("Port-au-Prince", "Haiti", "HTI", "North America", "affected"), ("Guatemala City", "Guatemala", "GTM", "North America", "affected"),
    ("Tegucigalpa", "Honduras", "HND", "North America", "affected"), ("Managua", "Nicaragua", "NIC", "North America", "affected"),
    ("San Salvador", "El Salvador", "SLV", "North America", "affected"), ("Mexico City", "Mexico", "MEX", "North America", "affected"),
    ("New York", "United States", "USA", "North America", "developed"), ("Los Angeles", "United States", "USA", "North America", "developed"),
    ("Chicago", "United States", "USA", "North America", "developed"), ("Houston", "United States", "USA", "North America", "developed"),
    ("Toronto", "Canada", "CAN", "North America", "developed"), ("Montreal", "Canada", "CAN", "North America", "developed"),
    ("Vancouver", "Canada", "CAN", "North America", "developed"),
    # South America
    ("La Paz", "Bolivia", "BOL", "South America", "affected"), ("El Alto", "Bolivia", "BOL", "South America", "affected"),
    ("Lima", "Peru", "PER", "South America", "affected"), ("Quito", "Ecuador", "ECU", "South America", "affected"),
    ("Bogotá", "Colombia", "COL", "South America", "affected"), ("Caracas", "Venezuela", "VEN", "South America", "affected"),
    ("Asunción", "Paraguay", "PRY", "South America", "affected"), ("Recife", "Brazil", "BRA", "South America", "affected"),
    ("São Paulo", "Brazil", "BRA", "South America", "developed"), ("Rio de Janeiro", "Brazil", "BRA", "South America", "developed"),
    ("Buenos Aires", "Argentina", "ARG", "South America", "developed"), ("Santiago", "Chile", "CHL", "South America", "developed"),
    ("Montevideo", "Uruguay", "URY", "South America", "developed"),
    # Oceania
    ("Port Moresby", "Papua New Guinea", "PNG", "Oceania", "affected"), ("Lae", "Papua New Guinea", "PNG", "Oceania", "affected"),
    ("Honiara", "Solomon Islands", "SLB", "Oceania", "affected"), ("Suva", "Fiji", "FJI", "Oceania", "affected"),
    ("Port Vila", "Vanuatu", "VUT", "Oceania", "affected"), ("Apia", "Samoa", "WSM", "Oceania", "affected"),
    ("Sydney", "Australia", "AUS", "Oceania", "developed", 20), ("Melbourne", "Australia", "AUS", "Oceania", "developed", 20),
    ("Brisbane", "Australia", "AUS", "Oceania", "developed", 20), ("Perth", "Australia", "AUS", "Oceania", "developed", 20),
    ("Auckland", "New Zealand", "NZL", "Oceania", "developed", 20), ("Wellington", "New Zealand", "NZL", "Oceania", "developed", 20),
]

# city centres (lat, lon)
CENTRES = {
    "Lagos": (6.5244, 3.3792), "Kano": (12.0022, 8.5920), "Abuja": (9.0765, 7.3986), "Kinshasa": (-4.4419, 15.2663),
    "Lubumbashi": (-11.6876, 27.5026), "Addis Ababa": (9.0300, 38.7400), "Nairobi": (-1.2921, 36.8219), "Mombasa": (-4.0435, 39.6682),
    "Kampala": (0.3476, 32.5825), "Dar es Salaam": (-6.7924, 39.2083), "Dakar": (14.7167, -17.4677), "Accra": (5.6037, -0.1870),
    "Luanda": (-8.8390, 13.2894), "Maputo": (-25.9692, 32.5732), "Khartoum": (15.5007, 32.5599), "Niamey": (13.5116, 2.1254),
    "Bamako": (12.6392, -8.0029), "Ouagadougou": (12.3714, -1.5197), "N'Djamena": (12.1348, 15.0557), "Antananarivo": (-18.8792, 47.5079),
    "Lusaka": (-15.3875, 28.3228), "Harare": (-17.8252, 31.0335), "Freetown": (8.4657, -13.2317), "Monrovia": (6.3156, -10.8074),
    "Conakry": (9.6412, -13.5784), "Mogadishu": (2.0469, 45.3182), "Juba": (4.8594, 31.5713), "Lilongwe": (-13.9626, 33.7741),
    "Kigali": (-1.9441, 30.0619), "Abidjan": (5.3600, -4.0083), "Douala": (4.0511, 9.7679), "Bangui": (4.3947, 18.5582),
    "Cairo": (30.0444, 31.2357), "Cape Town": (-33.9249, 18.4241), "Johannesburg": (-26.2041, 28.0473),
    "Dhaka": (23.8103, 90.4125), "Chattogram": (22.3569, 91.7832), "Karachi": (24.8607, 67.0011), "Lahore": (31.5204, 74.3587),
    "Delhi": (28.6139, 77.2090), "Mumbai": (19.0760, 72.8777), "Kolkata": (22.5726, 88.3639), "Patna": (25.5941, 85.1376),
    "Kabul": (34.5553, 69.2075), "Kathmandu": (27.7172, 85.3240), "Yangon": (16.8409, 96.1735), "Jakarta": (-6.2088, 106.8456),
    "Manila": (14.5995, 120.9842), "Phnom Penh": (11.5564, 104.9282), "Vientiane": (17.9757, 102.6331), "Dili": (-8.5569, 125.5603),
    "Sana'a": (15.3694, 44.1910), "Tokyo": (35.6762, 139.6503), "Osaka": (34.6937, 135.5023), "Seoul": (37.5665, 126.9780),
    "Singapore": (1.3521, 103.8198), "Tel Aviv": (32.0853, 34.7818), "Hong Kong": (22.3193, 114.1694),
    "London": (51.5074, -0.1278), "Paris": (48.8566, 2.3522), "Berlin": (52.5200, 13.4050), "Madrid": (40.4168, -3.7038),
    "Rome": (41.9028, 12.4964), "Amsterdam": (52.3676, 4.9041), "Vienna": (48.2082, 16.3738), "Stockholm": (59.3293, 18.0686),
    "Warsaw": (52.2297, 21.0122), "Lisbon": (38.7223, -9.1393), "Athens": (37.9838, 23.7275), "Dublin": (53.3498, -6.2603),
    "Prague": (50.0755, 14.4378), "Zurich": (47.3769, 8.5417),
    "Port-au-Prince": (18.5944, -72.3074), "Guatemala City": (14.6349, -90.5069), "Tegucigalpa": (14.0723, -87.1921),
    "Managua": (12.1150, -86.2362), "San Salvador": (13.6929, -89.2182), "Mexico City": (19.4326, -99.1332),
    "New York": (40.7128, -74.0060), "Los Angeles": (34.0522, -118.2437), "Chicago": (41.8781, -87.6298), "Houston": (29.7604, -95.3698),
    "Toronto": (43.6532, -79.3832), "Montreal": (45.5017, -73.5673), "Vancouver": (49.2827, -123.1207),
    "La Paz": (-16.4897, -68.1193), "El Alto": (-16.5000, -68.1500), "Lima": (-12.0464, -77.0428), "Quito": (-0.1807, -78.4678),
    "Bogotá": (4.7110, -74.0721), "Caracas": (10.4806, -66.9036), "Asunción": (-25.2637, -57.5759), "Recife": (-8.0476, -34.8770),
    "São Paulo": (-23.5505, -46.6333), "Rio de Janeiro": (-22.9068, -43.1729), "Buenos Aires": (-34.6037, -58.3816),
    "Santiago": (-33.4489, -70.6693), "Montevideo": (-34.9011, -56.1645),
    "Port Moresby": (-9.4438, 147.1803), "Lae": (-6.7230, 146.9960), "Honiara": (-9.4456, 159.9729), "Suva": (-18.1416, 178.4419),
    "Port Vila": (-17.7333, 168.3273), "Apia": (-13.8333, -171.7667), "Sydney": (-33.8688, 151.2093), "Melbourne": (-37.8136, 144.9631),
    "Brisbane": (-27.4698, 153.0251), "Perth": (-31.9505, 115.8605), "Auckland": (-36.8485, 174.7633), "Wellington": (-41.2865, 174.7762),
}

KIND = {"drinking_water": "Drinking fountain", "water_point": "Water point", "water_well": "Well", "water_tap": "Public tap"}


def overpass(lat, lon):
    q = (f'[out:json][timeout:90];('
         f'node(around:{RADIUS_M},{lat},{lon})[amenity~"^(drinking_water|water_point)$"];'
         f'node(around:{RADIUS_M},{lat},{lon})[man_made~"^(water_well|water_tap)$"];);out 1500;')
    body = urllib.parse.urlencode({"data": q}).encode()
    wait = 10
    for attempt in range(8):
        url = MIRRORS[attempt % len(MIRRORS)]
        try:
            req = urllib.request.Request(url, data=body, headers={"User-Agent": "Watersource-data-build/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)["elements"]
        except Exception as e:
            print(f"  {url.split('/')[2]} failed ({e}); waiting {wait}s", flush=True)
            time.sleep(wait)
            wait = min(wait * 2, 160)
    return None


PHRASES = {"drinking water": "Drinking fountain", "water point": "Water point", "water well": "Well", "water tap": "Public tap"}
NOMINATIM = "https://nominatim.openstreetmap.org/search"


ALIASES = {"New York": "New York City", "São Paulo": "Sao Paulo", "Johannesburg": "City of Johannesburg", "Cairo": "Cairo Governorate",
           "Kinshasa": "Kinshasa Province", "Port Moresby": "National Capital District", "Suva": "Suva City"}


def nominatim(city, country, lat, lon):
    """OSM water features in a city via Nominatim special-phrase search (max 1 request per second)."""
    out, ids = [], set()
    for phrase, kind in PHRASES.items():
        q = urllib.parse.urlencode({"q": f"{phrase} in {ALIASES.get(city, city)}, {country}", "format": "jsonv2", "limit": 50,
                                    "extratags": 1, "addressdetails": 1})
        for attempt in range(3):
            try:
                req = urllib.request.Request(f"{NOMINATIM}?{q}", headers={"User-Agent": "Watersource-data-build/1.0"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    res = json.load(r)
                break
            except Exception as e:
                print(f"  nominatim retry ({e})", flush=True)
                time.sleep(5 * (attempt + 1))
        else:
            res = []
        time.sleep(1.1)
        for x in res:
            if x.get("type") not in ("drinking_water", "water_point", "water_well", "water_tap") or x["osm_id"] in ids:
                continue
            plat, plon = float(x["lat"]), float(x["lon"])
            if abs(plat - lat) > 0.35 or abs(plon - lon) > 0.35:  # drop matches outside the metro area
                continue
            ids.add(x["osm_id"])
            a = x.get("address") or {}
            out.append({"id": x["osm_id"], "lat": plat, "lon": plon, "tags": {**(x.get("extratags") or {}), "name": x.get("name") or ""},
                        "kind": KIND.get(x["type"], kind),
                        "district": a.get("suburb") or a.get("city_district") or a.get("neighbourhood") or a.get("quarter") or ""})
    return out


def classify(tags):
    t = {k: str(v).lower() for k, v in tags.items()}
    if t.get("drinking_water") == "no" or t.get("potable") == "no" or t.get("drinking_water:legal") == "no":
        return "unsafe", "Mapped as not drinkable"
    if t.get("operational_status") in ("broken", "non-operational", "needs_maintenance") or "disused" in "".join(t) or t.get("pump") == "broken":
        return "broken", "Mapped as broken or disused"
    return "unknown", "Mapped in OpenStreetMap, not surveyed"


def spread(nodes, k, rnd, cell=0.012):
    rnd.shuffle(nodes)
    seen, first, rest = set(), [], []
    for n in nodes:
        key = (round(n["lat"] / cell), round(n["lon"] / cell))
        (rest if key in seen else first).append(n)
        seen.add(key)
    return (first + rest)[:k]


def main():
    done = {}
    if OUT.exists() and "--fresh" not in sys.argv:  # resume: keep cities already fetched
        for r in json.loads(OUT.read_text()).get("raw", []):
            done.setdefault(r["city"], []).append(r)
    rnd = random.Random(2026)
    raw = [r for rs in done.values() for r in rs]
    for c in CITIES:
        city, country, iso, cont, tier = c[:5]
        if city in done:
            continue
        quota = c[5] if len(c) > 5 else QUOTA[tier]
        lat, lon = CENTRES[city]
        nodes = nominatim(city, country, lat, lon)
        pick = spread(nodes, quota, random.Random(f"{city}-2026"))
        for n in pick:
            tags = n.get("tags", {})
            cat, note = classify(tags)
            raw.append({"id": n["id"], "lat": round(n["lat"], 5), "lng": round(n["lon"], 5), "city": city, "country": country,
                        "iso": iso, "continent": cont, "tier": tier, "kind": n["kind"], "cat": cat, "note": note,
                        "name": (tags.get("name") or tags.get("name:en") or "")[:60],
                        "district": n.get("district") or tags.get("addr:suburb") or "",
                        "checked": tags.get("check_date") or tags.get("survey:date") or ""})
        print(f"{city}: {len(pick)} of {len(nodes)}", flush=True)
        OUT.write_text(json.dumps({"raw": raw}, separators=(",", ":")))  # checkpoint after each city
        time.sleep(1)
    OUT.write_text(json.dumps({
        "source": "OpenStreetMap contributors, ODbL 1.0, via Nominatim and Overpass",
        "raw": raw}, separators=(",", ":")))
    by = {}
    for r in raw:
        by[r["continent"]] = by.get(r["continent"], 0) + 1
    print("per continent:", by, "total", len(raw))


if __name__ == "__main__":
    main()
