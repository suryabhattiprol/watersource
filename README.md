# Watersource

Live app: https://watersource-ecru.vercel.app

Watersource is an open, browser-based map of drinking water points. It shows surveyed rural water points and mapped city water points on every inhabited continent, lets you filter by location and status, estimates how many people are affected by broken or unsafe points, and ranks which points to repair first. It supports UN Sustainable Development Goal 6, target 6.1: universal and equitable access to safe and affordable drinking water.

It is a static site (one `index.html`, no build step). Open it with any static file server, for example:

```
python3 -m http.server 5173
```

then visit `http://localhost:5173`.

## What is in the app

- **Status map**: satellite and street basemaps (MapLibre GL), points colored by status (working, broken, unsafe, unknown), search, "near me" and "nearest working water point", and printable QR stickers that link back to a single point.
- **Population impact**: circle area proportional to the people served by each point.
- **Analytics**: functionality by country or region, by source type, by installation decade (with 95% Wilson intervals) and by continent.
- **Failure risk layer**: toggle on the map to color surveyed points by a model estimate of the chance they are non-functional (unscored city points are grey hollow dots). Each point panel shows the risk, its top three factors, a confidence note and a what-if form.
- **Repair priority**: top 50 scored points in the current map view or a selected country, ranked by expected people affected (risk times people served) or by risk alone. Screening aid, not a verdict.
- **Methodology**: data sources and licenses, label definition, features, evaluation, model table, calibration plot, per-country results, ablation and limitations, all rendered from `data/metrics.json`.

## Demo data (simulated)

Community vote counts that appear in popups, the repair priority table and the consensus status are **simulated** baseline counts, generated from a seeded random number generator so that they loosely agree with each point's survey status. They exist only to show how the voting layer behaves with many users. They are always labeled "Demo data (simulated)" in the interface, and they are never used as an input to any risk model. Votes and points you add yourself are saved only in your own browser (local storage, keys `watersource.votes.v1` and `watersource.added.v1`); the app has no server and sends nothing anywhere.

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

## AI tools and attribution

- **Machine learning in the project.** A LightGBM model (compared with scikit-learn logistic regression and simple baselines) is trained on WPdx+ survey data to estimate the chance that a surveyed water point is reported non-functional. The trained model is exported to `data/model.json` and runs in the browser through `js/scorer.js`. All reported metrics are produced by code (`scripts/ml_train.py`) and written to `data/metrics.json`; none are edited by hand.
- **AI coding assistant.** Claude Code (Anthropic's coding agent, using Claude models) assisted in building this project. It helped write and debug code, scripts and documentation for the WPdx data enrichment, the leakage audit, model training and evaluation, the browser scorer, the map risk layer, the repair priority list, the What-if form and the Methodology page, and helped with deployment. The goals, constraints and decisions came from the author, who reviewed the results.
- **Not AI-generated.** The water point data comes from WPdx+ and OpenStreetMap (see the data table above).

## Previously built work and what is new

Watersource builds on the author's earlier SDG 6 water map prototype (the status map, population impact view, analytics, per-point QR stickers, and the 23,014-point data samples with simulated demo votes), which existed before this work and was built for a different hackathon. New in Watersource: the leakage audit and WPdx feature enrichment, the spatially validated LightGBM failure-risk model with calibration and honest metrics, the browser scorer with parity tests, the Failure risk map layer, the Repair priority ranking, the point-level explanations and What-if form, the Methodology and Limitations page, and the rebrand.

## Reproducing the model

```
python3 -m venv .venv
.venv/bin/pip install scikit-learn lightgbm pandas numpy matplotlib
.venv/bin/python scripts/ml_enrich.py    # fetch extra WPdx features by row id (public API, cached under .cache/)
.venv/bin/python scripts/ml_audit.py     # leakage audit, writes ml/audit.json
.venv/bin/python scripts/ml_train.py     # spatial cross-validation, writes ml/metrics.json
.venv/bin/python scripts/ml_export.py    # writes risk scores, data/model.json and data/metrics.json
node tests/parity.mjs                    # checks the browser scorer matches the Python model
```

## ML risk model

<!-- ML-SECTION:BEGIN (generated by scripts/fill_readme.py from data/metrics.json) -->

> **Modest screening aid, not a verdict.** The shipped model (lightgbm) reaches a pooled spatial cross-validated ROC-AUC of 0.673 (95% CI 0.559 to 0.765) on water points in grid cells it never saw, versus 0.500 for always predicting the majority class. Under leave-one-country-out the mean per-country AUC is 0.518 over 14 countries with both outcomes (pooled AUC 0.376 is distorted by large differences in failure rate between countries). Adding country and publisher as features would raise spatial AUC to 0.913, and a random split of the same main features gives 0.926; those higher numbers reflect shortcuts and spatial leakage, not usable skill. This is modest: useful as a screening aid for prioritising inspection, not as a verdict on any single water point.

**Task.** Predict whether a surveyed rural water point is reported non-functional. Label: 1 = Non-Functional / dry season / Abandoned, 0 = any Functional status; Others dropped. 9,575 labelled points (5,647 non-functional, 3,928 functional; 59.0% non-functional) in 19 countries and 293 grid cells.

**Features (16).** Water source type, Pump technology, Who manages it, Payment arrangement, Facility type, Install year not recorded, Age of the water point (years), People served (log), Urban location, Distance to primary road (log m), Distance to secondary road (log m), Distance to tertiary road (log m), Distance to city (log m), Distance to town (log m), Local population (log), Design usage capacity (people). Country, region names, survey publisher, survey date and any status-derived column are excluded; community votes are simulated demo data and are never used.

**Evaluation.** GroupKFold(5) over 1 degree grid cells, 3 repeats with different group shuffles; metric = mean over repeats of pooled out-of-fold metric. Stress test: leave-one-country-out; training rows sharing a grid cell with the held-out country are removed. Intervals: grouped bootstrap, 1000 resamples of grid cells, percentile 95% interval. Calibration: Platt scaling fit on inner GroupKFold(4) out-of-fold predictions of each training fold; metrics are on calibrated predictions. Tuning: none; hyperparameters were fixed in advance, outer folds never used for tuning.

| Model | Spatial CV ROC-AUC (95% CI) | PR-AUC | Brier | Leave-one-country-out pooled AUC | Leave-one-country-out mean per-country AUC |
| --- | --- | --- | --- | --- | --- |
| Majority class | 0.500 (0.500 to 0.500) | 0.590 | 0.249 | 0.500 | 0.500 |
| Age-only logistic | 0.441 (0.394 to 0.487) | 0.564 | 0.249 | 0.486 | 0.551 |
| Logistic regression | 0.587 (0.487 to 0.689) | 0.682 | 0.246 | 0.324 | 0.526 |
| LightGBM (shipped) | 0.673 (0.559 to 0.765) | 0.759 | 0.229 | 0.376 | 0.518 |

Shipping rule: ship LightGBM only if it beats logistic regression by at least 0.01 pooled spatial-CV AUC. LightGBM minus logistic pooled spatial AUC = 0.086 (95% CI 0.052 to 0.119).

**Shortcuts and leakage, shown only for contrast.** Adding country and publisher gives spatial AUC 0.913; a random split of the same honest features gives 0.926. These are not usable skill and are never used on the map.

**Calibration.** Expected calibration error 0.071 over 10 bins. Lowest-score bands are noticeably miscalibrated, so a low score is no reassurance.

**What drives the score** (permutation importance, held-out AUC drop): Payment arrangement 0.092, Who manages it 0.054, Water source type 0.027, Pump technology 0.026, Local population (log) 0.025.

**Limitations.**
- The model does not transfer well to new countries: leave-one-country-out mean per-country AUC is 0.518 over 14 countries.
- Labels are single-visit survey statuses (noisy, possibly stale); the sample is not representative of national totals.
- Some country batches are almost entirely non-functional (Bangladesh 99.8%, Ethiopia 100.0%, Ghana 99.4%, Guatemala 100.0%, Haiti 100.0%), a sampling artefact that blocks within-country ranking there.
- Pooled leave-one-country-out AUC mixes countries with very different failure rates, so it can fall below 0.5; the mean per-country AUC is the fairer LOCO summary.
- The payment (pay) field holds free-text conventions that differ by survey publisher, so part of its signal may be an indirect publisher proxy even though publisher itself is excluded.
- Labels are single-visit status reports, not verified long-run failure; coverage is uneven across countries and the sample is not representative of all water points.
- Scores are for screening and prioritising inspection, not a diagnosis of any individual water point.
- City map (OpenStreetMap) points have none of the needed attributes and are shown as "Not scored: not enough recorded attributes".
- Simulated community votes are demo data.

**Ethics.** Decision support only. Do not deprioritise communities because of missing data or a low score. No personal data is used or collected.

Scores on the map for labelled points are out-of-fold estimates; the in-browser what-if re-scorer (`js/scorer.js` with `data/model.json`) is a model estimate and is parity-tested against the Python model. Full tables and the calibration plot are on the Methodology tab, rendered from `data/metrics.json`. Trained 2026-12-02.

<!-- ML-SECTION:END -->

## Repository layout

```
index.html   the whole app (HTML, CSS, JavaScript)
logo.svg     logo and favicon
data/        compact JSON samples used by the app
scripts/     Python scripts that rebuild the data samples from the public sources, plus fill_readme.py
js/          browser scorer (scorer.js) for the what-if form
```

## Limitations

- Survey dates range over many years, so a survey status can be out of date.
- OpenStreetMap coverage is uneven between cities.
- City points have no population estimate and are not counted in "people affected".
- Simulated vote counts are demo data and say nothing about real conditions.
