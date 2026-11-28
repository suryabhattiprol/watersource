# WellWise

**Tagline:** An open water-point map that flags which wells and pumps are most likely to be broken, and says plainly how much to trust that.

Live app: https://wellwise-eosin.vercel.app
Code: https://github.com/suryabhattiprol/wellwise

## Problem Statement

Around 2 billion people still lack safely managed drinking water. Many communities have a well or tap, but water points break down and can stay broken for months because the people who could fix them do not know which ones are down. Repair crews and district offices have limited time and no cheap way to decide where to look first. This project targets UN SDG 6, target 6.1: universal and equitable access to safe and affordable drinking water.

## Solution Overview

WellWise puts 23,014 water points on one map: 9,638 surveyed rural points from the Water Point Data Exchange (WPdx+) and 13,376 city water points from OpenStreetMap. On top of that it adds a machine-learning layer that estimates, for each surveyed point, the chance it is reported non-functional. A repair priority list ranks points by expected people affected (estimated risk times people served), and a What-if form shows how the estimate would change if the point's technology, management, install year or population served were different.

The model was trained on 9,575 labelled WPdx+ points in 19 countries and 293 one-degree grid cells (59.0% non-functional, 16 features). The risk model, repair ranking, What-if scorer and methodology page are new for this challenge. The map itself is built on the author's earlier SDG 6 water map.

## Key Features

- Failure risk layer: points colored by estimated chance of being non-functional; points without enough recorded attributes are shown as grey hollow dots, not guessed at.
- Per-point panel: risk percent, a confidence badge, the top 3 factors pushing the estimate up or down (exact TreeSHAP contributions), and an out-of-fold explanation of how that score band performed.
- What-if form: re-scores a point in the browser, using a port of the model, and shows the estimated change in risk. It is labeled a model estimate.
- Repair priority list: top 50 scored points in the current map view or a selected country, ranked by expected people affected or by risk alone.
- Methodology page: every metric is rendered from `data/metrics.json`, including the model comparison table, calibration plot, per-country results, importance, shortcut ablation and limitations.
- Leakage-aware evaluation: spatial cross-validation over 1 degree grid cells with grouped bootstrap confidence intervals, plus leave-one-country-out.
- Shortcut ablation: shows what happens when country and publisher are added, or when a random split is used, so the inflated numbers are visible and never shipped.
- Calibration: Platt scaling fit inside each training fold, with a calibration plot and expected calibration error of 0.071.
- Static site, no server, no personal data. Status map, population impact, analytics and QR stickers for individual points are kept from the earlier map.

## How well it works (honest numbers)

| Model | Spatial CV ROC-AUC (95% CI) | Leave-one-country-out mean per-country AUC |
| --- | --- | --- |
| Majority class | 0.500 | 0.500 |
| Age-only logistic | 0.441 | 0.551 |
| Logistic regression | 0.587 | 0.526 |
| LightGBM (shipped) | 0.673 (0.559 to 0.765) | 0.518 |

The shipped model separates failed from working water points only modestly: a pooled spatial AUC of 0.673 with a wide confidence interval (0.559 to 0.765). On countries it has never seen, the mean per-country AUC is 0.518 over 14 countries, which is near chance. LightGBM was shipped because it beat logistic regression by 0.086 pooled spatial AUC (95% CI 0.052 to 0.119), under a rule fixed in advance. Adding country and publisher would lift spatial AUC to 0.913 and a random split gives 0.926, but those numbers reflect shortcuts and spatial leakage, so they are shown only for contrast.

## Technologies Used

MapLibre GL JS, OpenFreeMap (vector basemap), Esri World Imagery, scikit-learn, LightGBM, pandas, Water Point Data Exchange (WPdx+), OpenStreetMap (via Overpass and Nominatim), GeoNames, and Vercel for hosting. The browser scorer is plain JavaScript with an exact TreeSHAP port, parity-tested against the Python model.

## Target Users

District water offices, NGO maintenance teams, community water committees, and researchers who need a transparent starting point for deciding where to inspect first.

## Social Impact

WellWise supports SDG 6.1 by helping people decide where to look first when water points fail. It is decision support for inspection, not a replacement for it. We make no claims about measured impact: the app has not been deployed with any water authority, and no outcomes have been measured.

## Team

Solo project by Surya.

## Links

- Live app: https://wellwise-eosin.vercel.app
- Repository: https://github.com/suryabhattiprol/wellwise

## Screenshots

1. `docs/screenshots/01-map-failure-risk.jpg`: map with the Failure risk layer on (Nigeria).
2. `docs/screenshots/02-point-panel-whatif.jpg`: a point panel with risk percent, three factors and the What-if form.
3. `docs/screenshots/03-repair-priority.jpg`: the Repair priority list.
4. `docs/screenshots/04-methodology-metrics-calibration.jpg`: Methodology page with the model comparison table and calibration plot.
5. `docs/screenshots/05-mobile.jpg`: mobile view (390 by 844).

## Suggested Video Shot List

1. Title card with the live URL (3 s).
2. World map, then toggle Failure risk on (10 s).
3. Zoom to Nigeria, click a point, scroll the panel to show risk, factors and confidence note (20 s).
4. Open What-if, change management and technology, show the estimated change (15 s).
5. Repair priority tab, switch scope to a country, click row 1 to fly to the point (20 s).
6. Methodology page: summary callout, model comparison table, calibration plot (25 s).
7. Shortcut ablation table, then the limitations list (15 s).
8. Mobile view, closing card (12 s).

## 2-Minute Demo Script

0:00 "Around 2 billion people lack safely managed drinking water, and broken water points are hard to find. WellWise is a map of water points with a risk layer that helps decide where to inspect first."

0:15 "This is the live map with 23,014 points. I turn on Failure risk. Colored points are scored by a model; grey hollow dots are city points that lack the attributes the model needs, so they are left unscored."

0:35 "I zoom to Nigeria and open a point. It shows an estimated 55% chance of being reported non-functional, a Weak confidence badge, and the top three factors. The note explains that this is an out-of-fold estimate: the model never saw this point or any point within its grid cell."

1:00 "The What-if form re-scores the point in the browser. Changing the management and technology moves the estimate, and the panel says this is a model estimate, not a measurement."

1:15 "Repair priority ranks scored points by risk times people served. The banner says it is a screening aid, not a verdict. Clicking a row flies to the point."

1:35 "The Methodology page is where the honesty is. Pooled spatial AUC is 0.673 with a wide interval, and on unseen countries it is near chance at 0.518. We show that adding country and publisher would give 0.913 and a random split 0.926, and we explain why those are shortcuts. The calibration plot shows where the model is off."

1:55 "WellWise: an open, transparent starting point for water point triage, supporting SDG 6.1."

## What this is not

This is not a validated predictor of water point failure and not a tool for deciding who gets or loses service. The model is modest, it does not transfer well to new countries, and labels are single-visit survey statuses. The community vote counts in the app are simulated demo data and are never used by the model. Scores are for screening and prioritising inspection, and a low score is no reason to withhold repairs from a community.
