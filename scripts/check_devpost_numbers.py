#!/usr/bin/env python3
"""Cross-check every decimal number and percentage in docs/arbiter-submission.md against data/metrics.json
and the dataset counts. Exits nonzero on any number that cannot be traced."""
import json, re, sys, pathlib
R = pathlib.Path(__file__).resolve().parent.parent
m = json.load(open(R / 'data/metrics.json'))
text = (R / 'docs/arbiter-submission.md').read_text()
vo = (R / 'docs/voiceover-script.md').read_text()

leaves = []
def walk(x):
    if isinstance(x, bool): return
    if isinstance(x, (int, float)): leaves.append(float(x))
    elif isinstance(x, dict): [walk(v) for v in x.values()]
    elif isinstance(x, list): [walk(v) for v in x]
walk(m)
allowed = set()
for v in leaves:
    for d in (0, 1, 2, 3):
        allowed.add(round(v, d)); allowed.add(round(v * 100, d))
allowed.add(round(m['shippingDecision']['lightgbm_minus_logistic_pooled_spatial_auc'], 3))

# dataset counts
p = json.load(open(R / 'data/points.json'))['rows']; w = json.load(open(R / 'data/wpdx_cities.json'))['rows']
survey = len({r[0] for r in p} | {r[0] for r in w})
city = len({r['id'] for r in json.load(open(R / 'data/osm_points.json'))['raw']} | {r['id'] for r in json.load(open(R / 'data/osm_global.json'))['raw']})
counts = {survey, city, survey + city, m['dataset']['n_rows'], m['dataset']['n_countries'], m['dataset']['n_grid_cells'], len(m['dataset']['features'])}

body = re.sub(r'(?:SDG|target) 6\.1', '', re.sub(r'https?://\S+', '', text + '\n' + vo))
bad = []
for tok in re.findall(r'\d[\d,]*\.\d+%?|\d[\d,]*%', body):
    num = float(tok.replace(',', '').rstrip('%'))
    if num not in allowed: bad.append(tok)
for tok in re.findall(r'\b\d{1,3}(?:,\d{3})+\b', body):
    if int(tok.replace(',', '')) not in counts: bad.append(tok)
need = {'0.673', '0.559', '0.765', '0.518', '0.913', '0.926', '0.071', '0.086', '59.0%', '9,575', '9,638', '13,376', '23,014'}
missing = [n for n in need if n not in text]
if bad or missing:
    print('FAIL untraceable:', sorted(set(bad)), 'missing expected:', missing); sys.exit(1)
print('OK: all numbers in arbiter-submission.md trace to metrics.json or dataset counts (survey %d, city %d)' % (survey, city))
