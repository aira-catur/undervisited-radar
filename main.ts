// Undervisited Radar: rank under-25k games by chance of passing 100k visits in 30 days.
// Ridge model on log day-30 visits (fit on the 12 practice snapshots, weights.json),
// plus a platform-drift detector that answers an empty list on no-breakout weeks.
const fs = require("node:fs");
const path = require("node:path");

const W = JSON.parse(fs.readFileSync(path.join(path.dirname(process.argv[1]), "weights.json"), "utf8"));
const CFG = W.cfg;

function feats(g) {
  const d = g.daily_visits;
  const n = d.length;
  const last = d[n - 1];
  const mean = (a) => a.reduce((s, x) => s + x, 0) / Math.max(1, a.length);
  const m3 = mean(d.slice(-3)), m7 = mean(d.slice(-7)), mAll = mean(d);
  const firstNz = d.findIndex((x) => x > 0);
  const act = firstNz < 0 ? d : d.slice(firstNz);
  const mFirst3 = mean(act.slice(0, 3));
  const growth = m3 / Math.max(1, mFirst3);
  let sx = 0, sy = 0, sxx = 0, sxy = 0, cnt = 0;
  act.forEach((v, i) => { const y = Math.log1p(v); sx += i; sy += y; sxx += i * i; sxy += i * y; cnt++; });
  const slope = cnt > 1 ? (cnt * sxy - sx * sy) / Math.max(1e-9, cnt * sxx - sx * sx) : 0;
  const need = Math.max(1, 100000 - g.visits);
  const reqDaily = need / 30;
  const peak = Math.max(...d);
  return [
    Math.log1p(g.visits),
    Math.log1p(last),
    Math.log1p(m3),
    Math.log1p(m7),
    Math.log(growth + 0.05),
    slope * 10,
    Math.log(m3 / reqDaily + 0.02),
    Math.log(need),
    (g.favorites / Math.max(1, g.visits)) * 20,
    g.avg_session_min / 10,
    Math.log1p(g.days_since_release),
    mAll > 0 ? m3 / mAll : 1,
    Math.log1p(peak),
    last / Math.max(1, peak),
    Math.log1p(g.visits + 30 * m3),
    (() => {
      const r = Math.min(1.12, Math.max(0.92, 1 + (growth - 1) * 0.5));
      const s = r === 1 ? 30 : (Math.pow(r, 30) - 1) / (r - 1);
      return Math.log1p(g.visits + m3 * s);
    })(),
    Math.log1p(g.visits + 30 * m3 * (0.5 + (g.favorites / Math.max(1, g.visits)) * 4 + g.avg_session_min / 30)),
  ];
}

function weekStat(games) {
  const gs = [];
  for (const g of games) {
    const d = g.daily_visits;
    const mean = (a) => a.reduce((s, x) => s + x, 0) / Math.max(1, a.length);
    const m3 = mean(d.slice(-3)), mF = mean(d.slice(0, 3));
    if (mF >= 20) gs.push(m3 / Math.max(1, mF));
  }
  gs.sort((a, b) => a - b);
  return gs.length ? gs[Math.floor(gs.length / 2)] : 1;
}

function main() {
  const inDir = process.env.INPUT_DIR || "/input";
  const outDir = process.env.OUTPUT_DIR || "/output";
  const file = fs.readdirSync(inDir).find((f) => f.endsWith(".in"));
  const id = file.replace(/\.in$/, "");
  const snap = JSON.parse(fs.readFileSync(path.join(inDir, file), "utf8"));
  const games = snap.games;
  let picks = [];
  if (weekStat(games) >= CFG.emptyBelow) {
    const logBar = Math.log(100000);
    const sigma = W.sigma * CFG.sigMul;
    const cand = [];
    for (const g of games) {
      if (g.visits >= 25000) continue;
      const x = feats(g);
      let pred = W.wgt[0];
      for (let j = 0; j < x.length; j++) pred += W.wgt[j + 1] * ((x[j] - W.mu[j]) / W.sd[j]);
      const z = (pred - logBar) / sigma;
      const p = 1 / (1 + Math.exp(-z * 1.7));
      cand.push({ id: g.id, pred, p });
    }
    cand.sort((a, b) => b.pred - a.pred);
    picks = cand.filter((c) => c.p >= CFG.tau).slice(0, CFG.cap).map((c) => c.id);
  }
  fs.mkdirSync(outDir, { recursive: true });
  fs.writeFileSync(path.join(outDir, id + ".out"), JSON.stringify({ ranked: picks }) + "\n");
}

main();
