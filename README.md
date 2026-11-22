# WellWise

WellWise is an open, browser-based map of drinking water points. It shows surveyed rural water points and mapped city water points on every inhabited continent, lets you filter by location and status, estimates how many people are affected by broken or unsafe points, and ranks which points to repair first. It supports UN Sustainable Development Goal 6, target 6.1: universal and equitable access to safe and affordable drinking water.

It is a static site (one `index.html`, no build step). Open it with any static file server, for example:

```
python3 -m http.server 5173
```

then visit `http://localhost:5173`.

## What is in the app

- **Status map**: satellite and street basemaps (MapLibre GL), points colored by status (working, broken, unsafe, unknown), search, "near me" and "nearest working water point", and printable QR stickers that link back to a single point.
- **Population impact**: circle area proportional to the people served by each point.
- **Analytics**: functionality by country or region, by source type, by installation decade (with 95% Wilson intervals) and by continent.
- **Repair priority**: broken or unsafe points in the current selection, sortable, with CSV export.
- **Methods**: data sources, status classification, statistics and limitations.

## Demo data (simulated)

Community vote counts that appear in popups, the repair priority table and the consensus status are **simulated** baseline counts, generated from a seeded random number generator so that they loosely agree with each point's survey status. They exist only to show how the voting layer behaves with many users. They are always labeled "Demo data (simulated)" in the interface, and they are never used as an input to any risk model. Votes and points you add yourself are saved only in your own browser (local storage, keys `wellwise.votes.v1` and `wellwise.added.v1`); the app has no server and sends nothing anywhere.

## Data sources and licenses

| Data | Source | License |
| --- | --- | --- |
| Rural water points and survey status | [Water Point Data Exchange (WPdx+)](https://www.waterpointdata.org) | CC BY 4.0 |
| City water points (drinking fountains, taps, water points, wells) | [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, via the Overpass API and Nominatim | ODbL 1.0 |
| Population centres | [GeoNames](https://www.geonames.org) | CC BY 4.0 |
| Vector basemap (land, water, roads, labels) | [OpenFreeMap](https://openfreemap.org) using OpenMapTiles, from OpenStreetMap data | ODbL 1.0 for data, OpenMapTiles schema attribution |
| Satellite imagery | Esri World Imagery (Maxar, Earthstar Geographics and other data partners) | Esri terms of use, attribution shown on the map |
| Fonts | IBM Plex Sans and IBM Plex Mono (Google Fonts) | SIL Open Font License 1.1 |
| Map library, QR library | MapLibre GL JS (BSD-3-Clause), qrcode-generator (MIT) | as listed |

The files in `data/` are compact samples derived from these sources by the scripts in `scripts/` (`build_data.py`, `build_global.py`, `build_osm.py`, `build_wpdx_cities.py`). They are derived from an earlier water-point map prototype and are not a complete copy of any source. The samples are not representative of national totals; use the full WPdx dataset for official statistics.

## ML risk model

> **Placeholder, to be completed.** This section will describe the water point failure risk model: the training data, the features used, how leakage was audited, the spatially blocked cross-validation protocol and the resulting metrics, the explanation method, and the limitations. Nothing in this section is a result yet, and no metric is claimed until it is generated from the project's saved metrics file.

## Repository layout

```
index.html   the whole app (HTML, CSS, JavaScript)
logo.svg     logo and favicon
data/        compact JSON samples used by the app
scripts/     Python scripts that rebuild the data samples from the public sources
```

## Limitations

- Survey dates range over many years, so a survey status can be out of date.
- OpenStreetMap coverage is uneven between cities.
- City points have no population estimate and are not counted in "people affected".
- Simulated vote counts are demo data and say nothing about real conditions.
