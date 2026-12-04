// Undervisited Radar — rank the games most likely to break out.
//
// Reads one JSON snapshot per case from the input directory and writes a
// ranked shortlist of game ids (games under 25,000 visits that we predict
// will reach 100,000 visits within 30 days) to the output directory.
//
// Model: two ridge regressions fitted offline on the 2,325 labelled
// practice games (weights.json) — one on log(day-30 visits), one on the
// breakout indicator — whose probabilities are averaged. A platform-wide
// growth detector spots no-breakout weeks and answers with an empty list
// there; in a breakout week it never answers empty.
import { readFileSync, writeFileSync, readdirSync, mkdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const W = JSON.parse(readFileSync(join(HERE, 'weights.json'), 'utf8'));

const mean = (a: number[]): number => a.reduce((s, x) => s + x, 0) / a.length;
const std = (a: number[]): number => {
  const m = mean(a);
  return Math.sqrt(mean(a.map((x) => (x - m) ** 2))) || 1;
};
function linSlope(y: number[]): number {
  const n = y.length, mx = (n - 1) / 2, my = mean(y);
  let num = 0, den = 0;
  for (let i = 0; i < n; i++) { num += (i - mx) * (y[i] - my); den += (i - mx) ** 2; }
  return num / den;
}
function pctRanks(values: number[]): number[] {
  const order = values.map((v, i) => [v, i] as const).sort((a, b) => a[0] - b[0]);
  const out = new Array(values.length).fill(0.5);
  for (let r = 0; r < order.length; r++) out[order[r][1]] = values.length <= 1 ? 0.5 : r / (values.length - 1);
  return out;
}
function erf(x: number): number {
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return x < 0 ? -y : y;
}
const normCdf = (z: number): number => 0.5 * (1 + erf(z / Math.SQRT2));

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

// The 24 trajectory features, in the exact order the weights were fitted.
function gameFeatures(games: Game[]): number[][] {
  const lastDay = games.map((g) => g.daily_visits[g.daily_visits.length - 1]);
  const favRate = games.map((g) => g.favorites / Math.max(1, g.visits));
  const growth = games.map((g) => {
    const d = g.daily_visits;
    return Math.log((mean(d.slice(-3)) + 1) / (mean(d.slice(0, 3)) + 1));
  });
  const pr = {
    lastDay: pctRanks(lastDay),
    favRate: pctRanks(favRate),
    growth: pctRanks(growth),
    visits: pctRanks(games.map((g) => g.visits)),
  };
  return games.map((g, i) => {
    const d = g.daily_visits;
    const first3 = mean(d.slice(0, 3)), last3 = mean(d.slice(-3));
    const last7 = mean(d.slice(-7)), first7 = mean(d.slice(0, 7));
    const mid = mean(d.slice(4, 10));
    const slopeLog = linSlope(d.map((x) => Math.log(x + 1)));
    const r = Math.max(0.3, Math.min(2.5, last7 / Math.max(1, first7)));
    const projFlat = g.visits + 30 * last7;
    const projGrowth = g.visits + last7 * 7 * (r + r ** 2 + r ** 3 + r ** 4) * (30 / 28);
    const upDays = d.slice(1).filter((v, j) => v >= d[j]).length;
    return [
      Math.log(g.visits), pr.visits[i], pr.lastDay[i], Math.log1p(lastDay[i]),
      growth[i], pr.growth[i], slopeLog,
      Math.log(g.favorites / Math.max(1, g.visits) + 1e-6), pr.favRate[i],
      Math.log1p(g.favorites * Math.max(1, lastDay[i])),
      g.avg_session_min, g.avg_session_min * (g.favorites / Math.max(1, g.visits)),
      Math.log1p(g.days_since_release),
      Math.log1p(projFlat), Math.log1p(projGrowth),
      lastDay[i] / Math.max(1, g.visits),
      std(d) / (mean(d) + 1), Math.max(...d) / (mean(d) + 1),
      Math.log((last3 + 1) / (mid + 1)),
      Math.log((mid + 1) / (first3 + 1)),
      lastDay[i] / (Math.max(...d) + 1),
      upDays / (d.length - 1),
      Math.log1p(g.favorites),
      Math.log1p(last7),
    ];
  });
}

// Platform-wide growth: median over games of (last-3-days mean)/(first-3-days mean).
function platformStat(games: Game[]): number {
  const ratios = games.map((g) => {
    const d = g.daily_visits;
    return mean(d.slice(-3)) / Math.max(1, mean(d.slice(0, 3)));
  }).sort((a, b) => a - b);
  return ratios[Math.floor(ratios.length / 2)];
}

function rankGames(games: Game[]): string[] {
  if (platformStat(games) < W.detThresh) return []; // no-breakout week: empty wins
  const feats = gameFeatures(games);
  const scored: { id: string; p: number }[] = [];
  games.forEach((g, i) => {
    if (!(g.visits < 25000)) return;
    let zY = 0, zB = 0;
    for (let j = 0; j < W.beta.length; j++) {
      const z = (feats[i][j] - W.mu[j]) / W.sd[j];
      zY += z * W.beta[j];
      if (W.betaB) zB += z * W.betaB[j];
    }
    const pY = 1 - normCdf((W.logBreakout - (W.ymu + zY)) / W.sigma);
    const pB = W.betaB ? Math.max(0, Math.min(1, W.ymuB + zB)) : pY;
    scored.push({ id: String(g.id), p: 0.5 * pY + 0.5 * pB });
  });
  scored.sort((a, b) => b.p - a.p);
  const picks = scored.filter((s) => s.p >= W.thresh).slice(0, W.cap).map((s) => s.id);
  // A breakout week always gets at least our single best guess.
  if (picks.length === 0 && scored.length > 0) return [scored[0].id];
  return picks;
}

const inDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
mkdirSync(outDir, { recursive: true });
for (const file of readdirSync(inDir)) {
  if (!file.endsWith('.in')) continue;
  const snapshot = JSON.parse(readFileSync(join(inDir, file), 'utf8'));
  const ranked = rankGames(snapshot.games as Game[]);
  writeFileSync(join(outDir, file.replace(/\.in$/, '.out')), JSON.stringify({ ranked }) + '\n');
}
