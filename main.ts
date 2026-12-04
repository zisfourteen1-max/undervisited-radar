// Undervisited Radar — rank the Roblox games most likely to pass 100,000 visits
// within 30 days of the snapshot.
//
// Reads the single snapshot file (*.in) from MAKEFUN_INPUT_DIR (default /input),
// writes {"ranked": [...]} to MAKEFUN_OUTPUT_DIR/<id>.out (default /output).
// Node 22, built-ins only, no network, deterministic.
//
// Approach (fitted on the 12 public practice snapshots):
//  1. For each eligible game (visits < 25,000) estimate its latent daily growth
//     with a trimmed log-linear fit over its 14 daily counts (outlier days, e.g.
//     one-day spikes, are dropped), shrunk toward the snapshot's median growth
//     by the fit's own standard error — young games with 1-3 days of history get
//     shrunk hard, old steady growers barely at all.
//  2. Headroom math: the growth rate a game would need to reach 100k in 30 days
//     (given its recent level) vs its estimated growth — the "margin" — plus a
//     constant-growth projection of its 30-day total. Favorites share and session
//     length enter as staying-power evidence (they govern how long growth lasts).
//  3. A small logistic model turns those features into a breakout probability;
//     the final ranking blends its rank percentile (30%) with the margin's rank
//     percentile (70%).
//  4. Week type comes from the platform drift of established (>= 25k) games:
//     in a no-breakout-looking week (drift < 0.88) the answer is the empty list
//     (worth full points there, and any pick scores 0). Otherwise the list length
//     follows the drift band: 3 picks quiet, 5 normal, 10 viral.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";

// Logistic weights fitted on the 12 public practice snapshots (see README).
// Feature order: margin, projInf, logR0, fav, sess, logAge, nz, spike, rstd,
// sig, lastOverMax, young, marginFav, marginSess, projFav, qual.
const W = [
  0.375099, 0.395783, 0.060202, 0.252049, 0.15078, 0.018389, 0.064095,
  -0.21283, 0.051239, 0.188144, 0.165479, 0.002446, 0.222686, 0.270456,
  0.251833, 0.217437,
];
const MU = [
  -0.182258, -3.163624, 4.668517, 0.052467, 13.89871, 3.572775, 11.931613,
  0.085161, 0.174851, 0.232458, 0.677333, 0.095484, -0.009483, -0.125463,
  -0.164705, 1.219608,
];
const SD = [
  0.108297, 1.966166, 1.575144, 0.029847, 7.748136, 1.581743, 4.02776,
  0.279122, 0.071192, 1.32786, 0.269529, 0.293882, 0.008575, 0.108502,
  0.153861, 0.614624,
];
const BIAS = -4.153489;

const ALPHA = 0.3; // blend: 30% logistic rank, 70% margin rank
const EMPTY_DRIFT = 0.88; // below this, output an empty list

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface Feats {
  margin: number;
  projInf: number;
  logR0: number;
  fav: number;
  sess: number;
  logAge: number;
  nz: number;
  spike: number;
  rstd: number;
  sig: number;
  lastOverMax: number;
  young: number;
  marginFav: number;
  marginSess: number;
  projFav: number;
  qual: number;
}

function median(a: number[]): number {
  const s = [...a].sort((x, y) => x - y);
  const m = s.length;
  if (m === 0) return 0;
  return m % 2 ? s[(m - 1) / 2] : (s[m / 2 - 1] + s[m / 2]) / 2;
}

// Sum of daily visits over 30 days if daily visits grow at rate g from level r0.
function growthSum(g: number): number {
  return g === 0 ? 30 : (Math.pow(1 + g, 30) - 1) / g;
}

// Growth rate g* such that r0 * growthSum(g*) == need (binary search).
function requiredGrowth(need: number, r0: number): number {
  if (need <= 0) return -1;
  const target = need / r0;
  if (target <= 30) return 0;
  let lo = 0;
  let hi = 1;
  for (let i = 0; i < 50; i++) {
    const mid = (lo + hi) / 2;
    if (growthSum(mid) < target) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

// Log-linear slope of log(daily visits) vs day index, with up to 3 worst-residual
// points dropped (kills one-day spikes), plus the slope's standard error.
function trimmedSlope(dv: number[]): { g: number; n: number; sig: number; rstd: number } {
  const pts: [number, number][] = [];
  for (let i = 0; i < dv.length; i++) {
    if (dv[i] > 0) pts.push([i, Math.log(dv[i])]);
  }
  if (pts.length < 2) return { g: 0, n: pts.length, sig: 9, rstd: 0.25 };
  const fit = (p: [number, number][]): { g: number; b: number } | null => {
    let n = p.length;
    let sx = 0;
    let sy = 0;
    let sxx = 0;
    let sxy = 0;
    for (const [x, y] of p) {
      sx += x;
      sy += y;
      sxx += x * x;
      sxy += x * y;
    }
    const den = n * sxx - sx * sx;
    if (Math.abs(den) < 1e-9) return null;
    const g = (n * sxy - sx * sy) / den;
    return { g, b: (sy - g * sx) / n };
  };
  let cur = pts;
  for (let drop = 0; drop < 3 && cur.length > 3; drop++) {
    const f = fit(cur);
    if (!f) break;
    let worst = -1;
    let wr = -1;
    cur.forEach((p, i) => {
      const r = Math.abs(p[1] - (f.b + f.g * p[0]));
      if (r > wr) {
        wr = r;
        worst = i;
      }
    });
    if (wr < 0.35) break;
    cur = cur.filter((_, i) => i !== worst);
  }
  const f = fit(cur);
  if (!f) return { g: 0, n: cur.length, sig: 9, rstd: 0.25 };
  let sxm = 0;
  for (const [x] of cur) sxm += x;
  sxm /= cur.length;
  let sxx = 0;
  for (const [x] of cur) sxx += (x - sxm) ** 2;
  let ss = 0;
  for (const [x, y] of cur) ss += (y - (f.b + f.g * x)) ** 2;
  const rstd = cur.length > 2 ? Math.sqrt(ss / (cur.length - 2)) : 0.25;
  const sig = sxx > 0 ? rstd / Math.sqrt(sxx) : 9;
  return { g: f.g, n: cur.length, sig, rstd };
}

function features(g: Game, mu0: number): Feats {
  const dv = g.daily_visits;
  const n = dv.length;
  const nz = dv.filter((v) => v > 0).length;
  const last3 = dv.slice(-3).filter((v) => v > 0);
  const r0 = last3.length
    ? median(last3)
    : nz
      ? dv.filter((v) => v > 0).slice(-1)[0]
      : 0;
  const ts = trimmedSlope(dv);
  // Shrink the slope toward the snapshot's median growth; the prior is weak
  // (tau 0.09) against a well-measured slope and dominant for 1-2 day fits.
  const tau = 0.09;
  const prec = 1 / (ts.sig * ts.sig);
  const prec0 = 1 / (tau * tau);
  const gShr = (ts.g * prec + mu0 * prec0) / (prec + prec0);
  const need = 100000 - g.visits;
  const ng = r0 > 0 ? requiredGrowth(need, r0) : 9;
  const mx = dv.length > 0 ? Math.max(...dv) : 0;
  const lastOverMax = mx > 0 && n > 0 ? dv[n - 1] / mx : 0;
  const fav = g.visits > 0 ? g.favorites / g.visits : 0;
  const spike =
    mx > 0 && lastOverMax < 0.65 && mx > 3 * median(dv.filter((v) => v > 0)) ? 1 : 0;
  const gUse = spike ? Math.min(gShr, 0.02) : gShr;
  const margin = gUse - ng;
  const projInf = Math.log(
    Math.max(r0 * growthSum(Math.max(-0.05, Math.min(gUse, 0.3))), 1) / need,
  );
  return {
    margin,
    projInf,
    logR0: Math.log(Math.max(r0, 1)),
    fav,
    sess: g.avg_session_min,
    logAge: Math.log(g.days_since_release),
    nz,
    spike,
    rstd: ts.rstd,
    sig: ts.sig,
    lastOverMax,
    young: nz <= 3 ? 1 : 0,
    marginFav: margin * fav,
    marginSess: (margin * g.avg_session_min) / 20,
    projFav: projInf * fav,
    qual: fav * 10 + g.avg_session_min / 20,
  };
}

function logitProb(f: Feats): number {
  const v: number[] = [
    f.margin, f.projInf, f.logR0, f.fav, f.sess, f.logAge, f.nz, f.spike,
    f.rstd, f.sig, f.lastOverMax, f.young, f.marginFav, f.marginSess,
    f.projFav, f.qual,
  ];
  let z = BIAS;
  for (let j = 0; j < W.length; j++) z += W[j] * ((v[j] - MU[j]) / SD[j]);
  const zc = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-zc));
}

function writeAnswer(caseId: string, ranked: string[]): void {
  mkdirSync(OUTPUT_DIR, { recursive: true });
  writeFileSync(join(OUTPUT_DIR, `${caseId}.out`), JSON.stringify({ ranked }) + "\n");
}

function main(): void {
  const files = readdirSync(INPUT_DIR)
    .filter((f) => f.endsWith(".in"))
    .sort();
  const inName = files[0] ?? readdirSync(INPUT_DIR).sort()[0];
  if (!inName) return; // nothing to read; nothing to answer
  const inPath = join(INPUT_DIR, inName);
  const caseId = inName.replace(/\.in$/, "");
  let ranked: string[] = [];
  try {
    ranked = rankSnapshot(inPath);
  } catch {
    // A malformed snapshot must still yield a valid (empty) answer, never a crash.
    ranked = [];
  }
  writeAnswer(caseId, ranked);
}

function rankSnapshot(inPath: string): string[] {
  const snapshot = JSON.parse(readFileSync(inPath, "utf8")) as {
    games: Game[];
  };
  const games = snapshot.games ?? [];

  // Platform drift: total daily visits of established games, last day vs first.
  const established = games.filter((g) => g.visits >= 25000);
  const driftPool = established.length > 0 ? established : games;
  let d0 = 0;
  let dLast = 0;
  for (const g of driftPool) {
    const dv = g.daily_visits;
    if (dv.length > 0) {
      d0 += dv[0];
      dLast += dv[dv.length - 1];
    }
  }
  const drift = d0 > 0 ? dLast / d0 : 1;

  // Median growth across eligible games: the shrinkage prior for young games.
  const elig = games.filter((g) => g.visits < 25000);
  const mu0 = median(elig.map((g) => trimmedSlope(g.daily_visits).g));

  // Rank: blend of logistic-probability rank percentile and margin rank percentile.
  const scored = elig.map((g) => {
    const f = features(g, mu0);
    return { id: g.id, p: logitProb(f), margin: f.margin };
  });
  const pct = (key: (r: (typeof scored)[number]) => number): Map<string, number> => {
    const sorted = [...scored].sort((a, b) => key(b) - key(a) || (a.id < b.id ? -1 : 1));
    const m = new Map<string, number>();
    sorted.forEach((r, i) => m.set(r.id, scored.length > 1 ? 1 - i / (scored.length - 1) : 1));
    return m;
  };
  const pPct = pct((r) => r.p);
  const mPct = pct((r) => r.margin);
  scored.sort(
    (a, b) =>
      (ALPHA * (pPct.get(b.id) ?? 0) + (1 - ALPHA) * (mPct.get(b.id) ?? 0)) -
        (ALPHA * (pPct.get(a.id) ?? 0) + (1 - ALPHA) * (mPct.get(a.id) ?? 0)) ||
      (a.id < b.id ? -1 : 1),
  );

  let k = 0;
  if (drift >= EMPTY_DRIFT) k = drift > 1.3 ? 10 : drift > 1.05 ? 5 : 3;
  return scored.slice(0, k).map((r) => r.id);
}

main();
