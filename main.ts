// Undervisited Radar — breakout forecaster.
//
// Reads one snapshot from /input/<id>.in and writes a ranked shortlist of at
// most 10 eligible game ids (visits < 25,000) to /output/<id>.out: the games
// most likely to reach 100,000 total visits within 30 days.
//
// Method: two ridge regressions fitted offline on the 12 public practice
// snapshots (2,325 eligible games) — one predicts log final visits, the other
// a breakout indicator — over 34 trajectory features per game (recent run
// rates, active-window growth, slopes, a mechanistic 30-day geometric
// projection, staying-power ratios, and within-snapshot percentiles). The
// fitted coefficients are inlined below as literal constants. Picks are the
// games whose logistic breakout probability from the visits model clears a
// threshold, ranked by the average of the two models' z-scores. A platform
// drift detector (median last-3-days / first-3-days daily ratio across all
// games) returns an empty list for weeks where nothing breaks out.

import { readFileSync, writeFileSync, readdirSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

// ---- fitted constants (dual ridge, lambda = 3, fit on the practice set) ----
const MEANS = [8.06029, 4.96895, 0.0524236, 13.8987, 3.65168, 4.72752, 4.71223, 4.62482, 4.44536, 0.153895, 1.0811, 0.0159856, 0.179148, 2.80075, 1.93077, 0.350917, 0.852258, 0.721317, 1.40349, 0.602399, 0.5, 0.5, 0.5, 8.09899, 9.26464, 7.99561, -3.33388, 0.331232, 0.165161, 0.926274, 0.24792, 0.0152873, 0.5, 0.5];
const STDS = [1.31499, 1.41451, 0.0298207, 7.74814, 1.48091, 1.57101, 1.54611, 1.50224, 1.42948, 0.847837, 1.93133, 0.100175, 0.414739, 2.47043, 2.38767, 0.265911, 0.287697, 0.765757, 2.59804, 1.54776, 0.288659, 0.288671, 0.288642, 1.61317, 1.53249, 1.54461, 1.57895, 0.730788, 0.371326, 2.1309, 0.16852, 0.304978, 0.288668, 0.288671];
const YBAR_V = 9.04955;
const W_V = [0.348634, 0.136501, -0.0727355, 0.0449289, -0.137753, -0.505858, -0.514708, 0.532178, 0.497819, 0.687808, -0.610024, -0.0607915, -0.118366, 0.237013, 0.680734, 0.332604, -0.973091, -1.07607, -0.461492, -0.16419, 0.531773, 0.039652, -0.126824, -0.344649, 0.924575, 0.611398, -0.326678, -0.148262, -0.010631, 0.874912, 0.0837611, 0.0035713, -0.405436, -0.17118];
const YBAR_B = 0.0292473;
const W_B = [-0.0107465, 0.0144669, -0.0349653, 0.00359759, -0.0182386, -0.0651437, -0.0691029, 0.056041, 0.107973, 0.115199, -0.0596222, 0.00479253, -0.00821541, -0.000295209, 0.0789845, 0.0153066, -0.113355, -0.0919106, -0.0873113, -0.0187981, 0.0618194, 0.00177579, -0.0252811, -0.0923575, 0.0962743, 0.0490204, -0.138462, 0.0119384, -0.0345854, 0.157891, 0.0520201, 0.0147534, 0.0536596, -0.0762849];

// ---- pick policy ----
const DET_THR = 0.91;  // platform median drift below this -> empty list
const SOFT = 0.4;      // logistic temperature on log final visits
const THR = 0.20;      // breakout-probability threshold for a pick
const WV = 0.5;        // blend weight of the visits model in the ranking
const CAP = 10;        // maximum picks
const GUARD = 1;       // never return an empty list on a breakout week

// ---- small numeric helpers ----
function mean(a) { let s = 0; for (const v of a) s += v; return s / a.length; }
function lastK(d, k) { return mean(d.slice(Math.max(0, d.length - k))); }
function firstK(d, k) { return mean(d.slice(0, Math.min(k, d.length))); }
function slopeLogArr(y0) {
  const n = y0.length, y = y0.map(v => Math.log1p(v));
  const xm = (n - 1) / 2, ym = mean(y);
  let num = 0, den = 0;
  for (let i = 0; i < n; i++) { num += (i - xm) * (y[i] - ym); den += (i - xm) * (i - xm); }
  return den === 0 ? 0 : num / den;
}
function pct(v, arr) {
  let less = 0, eq = 0;
  for (const x of arr) { if (x < v) less++; else if (x === v) eq++; }
  return (less + 0.5 * eq) / arr.length;
}

// ---- per-game features (34) ----
function baseFeatures(g) {
  const d = g.daily_visits, n = d.length;
  let a = 0; while (a < n && d[a] === 0) a++;
  if (a === n) a = n - 1;
  const act = d.slice(a);
  const mAll = mean(d);
  const sumAll = d.reduce((x, y) => x + y, 0);
  const sumLast3 = d.slice(Math.max(0, n - 3)).reduce((x, y) => x + y, 0);
  const half = Math.floor(n / 2);
  const sumFirst = d.slice(0, half).reduce((x, y) => x + y, 0);
  const sumSecond = d.slice(half).reduce((x, y) => x + y, 0);
  const prev3 = n >= 6 ? mean(d.slice(n - 6, n - 3)) : firstK(d, 3);
  const sd = Math.sqrt(mean(d.map(v => (v - mAll) * (v - mAll))));
  const growthAct = Math.log((lastK(d, 3) + 1) / (firstK(act, 3) + 1));
  const slopeAct = slopeLogArr(act);
  const r = Math.exp(Math.max(Math.log(0.90), Math.min(Math.log(1.10), slopeAct)));
  let geo = 0, rp = 1;
  for (let t = 0; t < 30; t++) { rp *= r; geo += rp; }
  const proj = g.visits + lastK(d, 3) * geo;
  const need = Math.max(1, (100000 - g.visits) / 30);
  const newLaunch = g.days_since_release <= 7 ? 1 : 0;
  const favRatio = g.favorites / (g.visits + 1);
  return {
    growthAct, lastDay: d[n - 1], visits: g.visits, last3: lastK(d, 3), proj,
    f: [
      Math.log1p(g.visits),
      Math.log1p(g.favorites),
      favRatio,
      g.avg_session_min ?? 0,
      Math.log1p(g.days_since_release),
      Math.log1p(d[n - 1]),
      Math.log1p(lastK(d, 3)),
      Math.log1p(lastK(d, 7)),
      Math.log1p(mAll),
      growthAct,
      Math.log((lastK(d, 7) + 1) / (firstK(d, 7) + 1)),
      slopeAct,
      slopeLogArr(d.slice(Math.max(0, n - 7))),
      Math.max(...d) / (mAll + 1),
      d[n - 1] / (mAll + 1),
      sumLast3 / (sumAll + 1),
      d.filter(v => v > 0).length / n,
      sd / (mAll + 1),
      Math.log((sumSecond + 1) / (sumFirst + 1)),
      (lastK(d, 3) - prev3) / (mAll + 1),
      0, 0, 0,
      Math.log1p(d[n - 1] * 30),
      Math.log1p(proj),
      Math.log1p(lastK(d, 7) * 30),
      Math.log((lastK(d, 3) + 1) / (need + 1)),
      proj / 100000,
      newLaunch,
      newLaunch * Math.log1p(lastK(d, 3)),
      Math.log1p(lastK(d, 3)) * favRatio,
      Math.log((d[n - 1] + 1) / (lastK(d, 3) + 1)),
      0, 0,
    ],
  };
}

function snapshotFeatures(games) {
  const elig = games.filter(g => g.visits < 25000);
  const bases = elig.map(baseFeatures);
  const lastArr = bases.map(b => b.lastDay), visArr = bases.map(b => b.visits), groArr = bases.map(b => b.growthAct);
  const l3Arr = bases.map(b => b.last3), projArr = bases.map(b => b.proj);
  bases.forEach(b => {
    b.f[20] = pct(b.lastDay, lastArr);
    b.f[21] = pct(b.visits, visArr);
    b.f[22] = pct(b.growthAct, groArr);
    b.f[32] = pct(b.last3, l3Arr);
    b.f[33] = pct(b.proj, projArr);
  });
  return elig.map((g, i) => ({ id: g.id, x: bases[i].f }));
}

function platformRatio(games) {
  const ratios = games.map(g => {
    const d = g.daily_visits;
    return (lastK(d, 3) + 1) / (firstK(d, 3) + 1);
  }).sort((x, y) => x - y);
  const m = ratios.length;
  return m % 2 ? ratios[(m - 1) / 2] : (ratios[m / 2 - 1] + ratios[m / 2]) / 2;
}

function predict(ybar, w, x) {
  let s = ybar;
  for (let j = 0; j < x.length; j++) s += w[j] * (x[j] - MEANS[j]) / STDS[j];
  return s;
}
function zscores(vals) {
  const m = mean(vals), sd = Math.sqrt(mean(vals.map(v => (v - m) * (v - m))));
  if (sd === 0) return vals.map(() => 0);
  return vals.map(v => (v - m) / sd);
}

// ---- forecast one snapshot ----
function forecast(games) {
  if (platformRatio(games) < DET_THR) return [];
  const feats = snapshotFeatures(games);
  if (feats.length === 0) return [];
  const predV = feats.map(f => predict(YBAR_V, W_V, f.x));
  const predB = feats.map(f => predict(YBAR_B, W_B, f.x));
  const zV = zscores(predV), zB = zscores(predB);
  const items = feats.map((f, i) => ({
    id: f.id,
    blend: WV * zV[i] + (1 - WV) * zB[i],
    pV: 1 / (1 + Math.exp(-(predV[i] - Math.log(100000)) / SOFT)),
  }));
  items.sort((x, y) => y.blend - x.blend);
  let picks = items.filter(it => it.pV >= THR).slice(0, CAP).map(it => it.id);
  if (picks.length === 0) picks = items.slice(0, GUARD).map(it => it.id);
  return picks;
}

// ---- entrypoint: one case mounted under /input, answer to /output ----
const inDir = process.env.MAKEFUN_INPUT_DIR || '/input';
const outDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
const inFile = readdirSync(inDir).filter(f => f.endsWith('.in')).sort()[0];
const id = inFile.replace(/\.in$/, '');
const snapshot = JSON.parse(readFileSync(join(inDir, inFile), 'utf8'));
const picks = forecast(snapshot.games);
mkdirSync(outDir, { recursive: true });
writeFileSync(join(outDir, id + '.out'), JSON.stringify({ ranked: picks }) + '\n');
