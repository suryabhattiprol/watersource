/* Watersource in-browser scorer. Reads data/model.json (see scripts/ml_export.py).
   Browser: <script src="js/scorer.js"></script>, then WatersourceScorer.create(modelJson).score(featureObject)
   Node: const { create } = require('./js/scorer.js')
   Input: object keyed by model.features names; categorical values are strings (null = not recorded),
   numeric values are numbers (null = missing), after applying the transform listed in model.inputs.
   Output: { raw, logit, risk, contrib: number[] per feature, why: [[featureIndex, contribution] x3] } */
(function (root) {
  'use strict';
  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }
  function logit(p, c) { p = Math.min(Math.max(p, c), 1 - c); return Math.log(p / (1 - p)); }

  function create(model) {
    var P = model.prep, feats = model.features, ncol = P.columns.length;
    var fi = {}; feats.forEach(function (f, i) { fi[f] = i; });

    function buildRow(x) {
      var row = new Float64Array(ncol), j = 0;
      for (var k = 0; k < feats.length; k++) {
        var f = feats[k], v = x[f];
        if (P.cat[f]) {
          var c = P.cat[f], s = (v === null || v === undefined) ? P.missingToken : String(v);
          var hit = c.vocab.indexOf(s);
          for (var q = 0; q < c.vocab.length; q++) row[j++] = (q === hit) ? 1 : 0;
          if (c.other) row[j++] = hit < 0 ? 1 : 0;
        } else {
          var e = P.num[f], miss = (v === null || v === undefined || Number.isNaN(v));
          if (P.linear) {
            row[j++] = miss ? e.median : v;
            if (e.flag) row[j++] = miss ? 1 : 0;
          } else {
            row[j++] = miss ? NaN : v;
          }
        }
      }
      if (j !== ncol) throw new Error('column count mismatch ' + j + ' vs ' + ncol);
      if (P.linear) for (var m = 0; m < ncol; m++) row[m] = (row[m] - P.mu[m]) / P.sd[m];
      return row;
    }

    function aggregate(colContrib) {
      var out = new Array(feats.length).fill(0);
      for (var j = 0; j < ncol; j++) out[P.colFeat[j]] += colContrib[j];
      return out;
    }

    var raw, contribFn;
    if (model.type === 'logistic') {
      var L = model.logistic;
      raw = function (row) { var z = L.intercept; for (var j = 0; j < ncol; j++) z += L.coef[j] * row[j]; return sigmoid(z); };
      contribFn = function (row) {
        var c = new Float64Array(ncol);
        for (var j = 0; j < ncol; j++) c[j] = L.coef[j] * (row[j] - L.colMean[j]);
        return aggregate(c);
      };
    } else {
      var G = model.lightgbm, T = G.trees, mt = G.colMissingType;
      var goLeft = function (t, n, row) {
        var col = t.sf[n], x = row[col];
        if (Number.isNaN(x)) {
          if (mt[col] === 'NaN') return t.dl[n] === 1;
          x = 0;
        }
        return x <= t.th[n];
      };
      raw = function (row) {
        var z = 0;
        for (var i = 0; i < T.length; i++) {
          var t = T[i];
          if (t.sf.length === 0) { z += t.lv[0]; continue; }
          var n = 0;
          for (;;) {
            var c = goLeft(t, n, row) ? t.lc[n] : t.rc[n];
            if (c < 0) { z += t.lv[~c]; break; }
            n = c;
          }
        }
        return sigmoid(z);
      };
      // exact path-dependent TreeSHAP (same algorithm as LightGBM pred_contrib)
      var cnt = function (t, c) { return c < 0 ? t.lcnt[~c] : t.ic[c]; };
      var extend = function (path, ud, zf, of, fidx) {
        path[ud] = { f: fidx, zf: zf, of: of, w: ud === 0 ? 1 : 0 };
        for (var i = ud - 1; i >= 0; i--) {
          path[i + 1].w += of * path[i].w * (i + 1) / (ud + 1);
          path[i].w = zf * path[i].w * (ud - i) / (ud + 1);
        }
      };
      var unwind = function (path, ud, pi) {
        var of = path[pi].of, zf = path[pi].zf, next = path[ud].w;
        for (var i = ud - 1; i >= 0; i--) {
          if (of !== 0) {
            var tmp = path[i].w;
            path[i].w = next * (ud + 1) / ((i + 1) * of);
            next = tmp - path[i].w * zf * (ud - i) / (ud + 1);
          } else {
            path[i].w = path[i].w * (ud + 1) / (zf * (ud - i));
          }
        }
        for (var k = pi; k < ud; k++) { path[k].f = path[k + 1].f; path[k].zf = path[k + 1].zf; path[k].of = path[k + 1].of; }
      };
      var unwoundSum = function (path, ud, pi) {
        var of = path[pi].of, zf = path[pi].zf, next = path[ud].w, total = 0;
        for (var i = ud - 1; i >= 0; i--) {
          if (of !== 0) {
            var tmp = next * (ud + 1) / ((i + 1) * of);
            total += tmp;
            next = path[i].w - tmp * zf * ((ud - i) / (ud + 1));
          } else if (zf !== 0) {
            total += path[i].w / zf / ((ud - i) / (ud + 1));
          }
        }
        return total;
      };
      var shap = function (t, row, phi, node, ud, parent, pzf, pof, pf) {
        var path = new Array(ud + 1);
        for (var i = 0; i < ud; i++) path[i] = { f: parent[i].f, zf: parent[i].zf, of: parent[i].of, w: parent[i].w };
        extend(path, ud, pzf, pof, pf);
        if (node < 0) {
          for (var q = 1; q <= ud; q++) {
            var w = unwoundSum(path, ud, q), el = path[q];
            phi[el.f] += w * (el.of - el.zf) * t.lv[~node];
          }
          return;
        }
        var left = goLeft(t, node, row), hot = left ? t.lc[node] : t.rc[node], cold = left ? t.rc[node] : t.lc[node];
        var tot = t.ic[node], hz = cnt(t, hot) / tot, cz = cnt(t, cold) / tot, izf = 1, iof = 1, sf = t.sf[node];
        for (var k = 1; k <= ud; k++) if (path[k].f === sf) {
          izf = path[k].zf; iof = path[k].of; unwind(path, ud, k); ud -= 1; break;
        }
        shap(t, row, phi, hot, ud + 1, path, hz * izf, iof, sf);
        shap(t, row, phi, cold, ud + 1, path, cz * izf, 0, sf);
      };
      contribFn = function (row) {
        var phi = new Float64Array(ncol);
        for (var i = 0; i < T.length; i++) if (T[i].sf.length) shap(T[i], row, phi, 0, 0, [], 1, 1, -1);
        return aggregate(phi);
      };
    }

    var cal = model.calibration;
    function score(x, withContrib) {
      var row = buildRow(x), r = raw(row);
      var out = { raw: r, logit: Math.log(Math.min(Math.max(r, cal.clip), 1 - cal.clip) / (1 - Math.min(Math.max(r, cal.clip), 1 - cal.clip))) };
      out.risk = sigmoid(cal.a * logit(r, cal.clip) + cal.b);
      if (withContrib !== false) {
        out.contrib = contribFn(row);
        var order = out.contrib.map(function (c, i) { return i; }).sort(function (a, b) { return Math.abs(out.contrib[b]) - Math.abs(out.contrib[a]); });
        out.why = order.slice(0, 3).map(function (i) { return [i, Math.round(out.contrib[i] * 100) / 100]; });
      }
      return out;
    }
    return { score: score, features: feats, featureLabels: model.featureLabels };
  }

  var api = { create: create };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.WatersourceScorer = api;
})(typeof window !== 'undefined' ? window : globalThis);
