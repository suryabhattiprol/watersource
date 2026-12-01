# Watersource

**Tagline:** An open water-point map that flags which wells and pumps are most likely to be broken, and says plainly how much to trust that.

Live app: https://watersource-ecru.vercel.app
Code: https://github.com/suryabhattiprol/watersource

## What it does

Around 2 billion people still lack safely managed drinking water. Many communities have a well or tap, but water points break down and can stay broken for months because the people who could fix them do not know which ones are down. Repair crews and district offices have limited time and no cheap way to decide where to look first. Watersource targets UN SDG 6, target 6.1: universal and equitable access to safe and affordable drinking water.

Watersource puts 23,014 water points on one map: 9,638 surveyed rural points from the Water Point Data Exchange (WPdx+) and 13,376 city water points from OpenStreetMap. On top of that it adds a machine-learning layer that estimates, for each surveyed point, the chance it is reported non-functional.

- Failure risk layer: points colored by estimated chance of being non-functional. Points without enough recorded attributes are shown as grey hollow dots, not guessed at.
- Per-point panel: risk percent, a confidence badge, the top 3 factors pushing the estimate up or down (exact TreeSHAP contributions), and an out-of-fold note on how that score band performed.
- What-if form: re-scores a point in the browser and shows the estimated change in risk if its technology, management, install year or population served were different. It is labeled a model estimate.
- Repair priority list: the top 50 scored points in the current map view or a selected country, ranked by expected people affected (risk times people served) or by risk alone.
- Methodology page: every metric is rendered from `data/metrics.json`, including the model comparison table, calibration plot, per-country results, importance, shortcut ablation and limitations.
- Static site, no server, no personal data.

## How I built it

- Data: surveyed points from WPdx+ (a seeded sample of about 460 points per country), city points from OpenStreetMap via Overpass and Nominatim, place names from GeoNames. The model was trained on 9,575 labelled WPdx+ points in 19 countries and 293 one-degree grid cells (59.0% non-functional, 16 features).
- Leakage audit: a shortcut ablation shows what happens when country and publisher are added, or when a random split is used. Adding country and publisher lifts spatial AUC to 0.913 and a random split gives 0.926, but those numbers reflect shortcuts and spatial leakage, so they are shown only for contrast and never shipped.
- Spatial cross-validation: folds are whole 1 degree grid cells, with grouped bootstrap confidence intervals, plus leave-one-country-out.
- Model: LightGBM, chosen under a rule fixed in advance. It beat logistic regression by 0.086 pooled spatial AUC (95% CI 0.052 to 0.119).
- Calibration: Platt scaling fit inside each training fold, with a calibration plot and expected calibration error of 0.071.
- Browser scoring: the model is exported to `data/model.json` and scored in plain JavaScript (`js/scorer.js`) with an exact TreeSHAP port, parity-tested against the Python model (`tests/parity.mjs`).
- Stack: MapLibre GL JS, OpenFreeMap (vector basemap), Esri World Imagery, scikit-learn, LightGBM, pandas, and Vercel for hosting. The status map, population impact, analytics and QR stickers for individual points come from my earlier SDG 6 water map.

### Honest metrics

| Model | Spatial CV ROC-AUC (95% CI) | Leave-one-country-out mean per-country AUC |
| --- | --- | --- |
| Majority class | 0.500 | 0.500 |
| Age-only logistic | 0.441 | 0.551 |
| Logistic regression | 0.587 | 0.526 |
| LightGBM (shipped) | 0.673 (0.559 to 0.765) | 0.518 |

The shipped model separates failed from working water points only modestly: a pooled spatial AUC of 0.673 with a wide confidence interval (0.559 to 0.765). On countries it has never seen, the mean per-country AUC is 0.518 over 14 countries, which is near chance.

## What I would do next

- Add more features, such as rainfall, distance to roads, and time since last repair.
- Validate on newly surveyed points that the model has never seen, rather than only on held-out grid cells.
- Work with field verification partners (district water offices, NGOs) to check flagged points on the ground.
- Test transfer to new countries, and retrain per region where pooled training does not carry over.
- Replace the simulated community votes with a real backend, moderation and accounts.

## Honest limitations

This is not a validated predictor of water point failure and not a tool for deciding who gets or loses service. The model is modest, it does not transfer well to new countries, and labels are single-visit survey statuses. The community vote counts in the app are simulated demo data and are never used by the model. Scores are for screening and prioritising inspection, and a low score is no reason to withhold repairs from a community. We make no claims about measured impact: the app has not been deployed with any water authority, and no outcomes have been measured.

## Links

- Live app: https://watersource-ecru.vercel.app
- Repository: https://github.com/suryabhattiprol/watersource

## Screenshots

1. `docs/screenshots/01-map-failure-risk.jpg`: map with the Failure risk layer on (Nigeria).
2. `docs/screenshots/02-point-panel-whatif.jpg`: a point panel with risk percent, three factors and the What-if form.
3. `docs/screenshots/03-repair-priority.jpg`: the Repair priority list.
4. `docs/screenshots/04-methodology-metrics-calibration.jpg`: Methodology page with the model comparison table and calibration plot.
5. `docs/screenshots/05-mobile.jpg`: mobile view (390 by 844).

## 2 minute 30 second demo script

Each line gives the timestamp, the narration, and the on-screen caption.

0:00 Narration: "Around 2 billion people lack safely managed drinking water, and broken water points are hard to find. Watersource is a map of water points with a risk layer that helps decide where to inspect first." Caption: "Watersource: where to inspect first (SDG 6.1)".

0:20 Narration: "This is the live map with 23,014 points. I turn on Failure risk. Colored points are scored by a model; grey hollow dots are city points that lack the attributes the model needs, so they are left unscored." Caption: "Failure risk layer; grey = not scored".

0:45 Narration: "I zoom to Nigeria and open a point. It shows an estimated 55% chance of being reported non-functional, a Weak confidence badge, and the top three factors. This is an out-of-fold estimate: the model never saw this point or any point within its grid cell." Caption: "Risk, confidence, top 3 factors".

1:10 Narration: "The What-if form re-scores the point in the browser. Changing the management and technology moves the estimate, and the panel says this is a model estimate, not a measurement." Caption: "What-if runs in the browser".

1:30 Narration: "Repair priority ranks scored points by risk times people served. The banner says it is a screening aid, not a verdict. Clicking a row flies to the point." Caption: "Repair priority: top 50".

1:50 Narration: "The Methodology page is where the honesty is. Pooled spatial AUC is 0.673 with a wide interval, and on unseen countries it is near chance at 0.518. Adding country and publisher would give 0.913 and a random split 0.926, and I explain why those are shortcuts. The calibration plot shows where the model is off." Caption: "Spatial CV, leakage ablation, calibration".

2:20 Narration: "Watersource: an open, transparent starting point for water point triage. Next: more features, validation on new surveys, and field partners." Caption: "Live URL and GitHub repo".
