# Leakage audit

Rows: 9575 (failed 5647, working 3928). Enrichment match rate: 100.0%.

Single-feature AUC is the mean per-fold AUC under 5-fold GroupKFold over 1 degree grid cells (pooled AUC is biased below 0.5 for weak features because class prevalence differs by fold). A feature is dropped if its AUC exceeds 0.85, if its missingness differs by class by more than 30%, or if coverage is too low (pay needs 20 percent).

| feature | coverage | missing (failed) | missing (working) | single-feature AUC | decision |
|---|---|---|---|---|---|
| source_type | 100.0% | 0.0% | 0.0% | 0.485 | kept |
| tech | 100.0% | 0.0% | 0.0% | 0.551 | kept |
| management | 45.2% | 51.2% | 60.1% | 0.455 | kept |
| pay | 28.3% | 71.6% | 71.9% | 0.652 | kept |
| facility_type | 100.0% | 0.0% | 0.0% | 0.500 | kept |
| install_year_missing | 100.0% | 0.0% | 0.0% | 0.450 | kept |
| age_at_survey | 60.0% | 39.9% | 40.1% | 0.474 | kept |
| log_served | 90.7% | 9.8% | 8.5% | 0.550 | kept |
| is_urban | 100.0% | 0.0% | 0.0% | 0.527 | kept |
| log_dist_primary | 100.0% | 0.0% | 0.0% | 0.495 | kept |
| log_dist_secondary | 100.0% | 0.0% | 0.0% | 0.514 | kept |
| log_dist_tertiary | 100.0% | 0.0% | 0.0% | 0.524 | kept |
| log_dist_city | 99.5% | 0.9% | 0.0% | 0.489 | kept |
| log_dist_town | 100.0% | 0.0% | 0.0% | 0.454 | kept |
| log_local_pop | 90.7% | 9.8% | 8.5% | 0.567 | kept |
| usage_cap | 96.0% | 2.0% | 6.8% | 0.554 | kept |

Final features: source_type, tech, management, pay, facility_type, install_year_missing, age_at_survey, log_served, is_urban, log_dist_primary, log_dist_secondary, log_dist_tertiary, log_dist_city, log_dist_town, log_local_pop, usage_cap.

Country and publisher (org) are stored as ablation-only columns and are excluded from the main model. Their single-feature spatial AUC: {"country_ablation_only": 0.8044, "org_ablation_only": 0.9054}.

## Label counts per country (shortcut check)

| country | failed | working |
|---|---|---|
| Nigeria | 248 | 489 |
| Uganda | 123 | 472 |
| Tanzania | 400 | 192 |
| Liberia | 209 | 369 |
| Sierra Leone | 352 | 191 |
| Eswatini | 514 | 23 |
| Kenya | 341 | 183 |
| Haiti | 524 | 0 |
| Zimbabwe | 441 | 78 |
| Rwanda | 203 | 294 |
| Ethiopia | 488 | 0 |
| Ghana | 480 | 3 |
| Malawi | 39 | 437 |
| Zambia | 324 | 149 |
| Bangladesh | 469 | 1 |
| India | 109 | 351 |
| South Sudan | 174 | 275 |
| Central African Republic | 12 | 421 |
| Guatemala | 197 | 0 |

Many countries are almost single-class, so country and publisher would act as label proxies. They are kept out of the main feature set.
