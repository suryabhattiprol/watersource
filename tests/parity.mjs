// Parity test: JS scorer (js/scorer.js reading data/model.json) vs Python full-model predictions.
// Run: node tests/parity.mjs
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
const here = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const { create } = require(path.join(here, '..', 'js', 'scorer.js'));
const model = JSON.parse(readFileSync(path.join(here, '..', 'data', 'model.json'), 'utf8'));
const fx = JSON.parse(readFileSync(path.join(here, 'parity_fixture.json'), 'utf8')).rows;
const scorer = create(model);
let dRaw = 0, dRisk = 0, dContrib = 0, dWhy = 0;
for (const r of fx) {
  const o = scorer.score(r.features, true);
  dRaw = Math.max(dRaw, Math.abs(o.raw - r.raw));
  dRisk = Math.max(dRisk, Math.abs(o.risk - r.risk));
  for (let i = 0; i < r.contrib.length; i++) dContrib = Math.max(dContrib, Math.abs(o.contrib[i] - r.contrib[i]));
}
const maxDiff = Math.max(dRaw, dRisk);
console.log(`rows: ${fx.length}`);
console.log(`max abs diff raw probability: ${dRaw.toExponential(3)}`);
console.log(`max abs diff calibrated risk: ${dRisk.toExponential(3)}`);
console.log(`max abs diff feature contributions: ${dContrib.toExponential(3)}`);
console.log(`max abs diff (risk and raw): ${maxDiff.toExponential(3)}`);
if (!(maxDiff < 1e-6) || !(dContrib < 1e-6)) { console.log('PARITY FAIL'); process.exit(1); }
console.log('PARITY OK');
