// Undervisited Radar — which under-visited Roblox games will pass 100,000
// visits within 30 days of the snapshot?
//
// Reads the one snapshot file (*.in) found in MAKEFUN_INPUT_DIR (default
// /input) and writes {"ranked": [...]} to MAKEFUN_OUTPUT_DIR/<id>.out
// (default /output). Node 22, built-ins only, no network, deterministic:
// the same snapshot always yields byte-identical output.
//
// How it decides (weights fitted on the 12 public practice snapshots):
//   1. Growth: each eligible game's latent daily growth is a trimmed
//      log-linear fit over its 14 daily counts — up to 3 worst-residual days
//      are dropped, which kills one-day spikes — then shrunk toward the
//      snapshot's median growth with a strength set by the fit's standard
//      error. A 1-3 day launch is shrunk hard; a steady 14-day grower is
//      barely touched.
//   2. Headroom: the growth a game needs to reach 100k in 30 days from its
//      recent level, compared with its estimated growth ("margin"), plus a
//      constant-growth projection of its 30-day total. Favorites share and
//      session length are the staying-power evidence: they say how long the
//      growth is likely to last.
//   3. Ranking: a small logistic model (16 features, weights below) gives a
//      breakout probability; the final order blends its rank percentile
//      (30%) with the margin's rank percentile (70%).
//   4. Week type: platform drift of established (>= 25k visits) games —
//      last-day total over first-day total. Drift below 0.88 looks like a
//      no-breakout week, so the answer is the empty list (worth full points
//      there; any pick scores 0). Otherwise the list length follows the
//      drift band: 3 picks quiet, 5 normal, 10 viral.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";

// Logistic model fitted on the 12 public practice snapshots (see README).
// Feature order: margin, projLog, logLevel, favShare, sessionMin, logAge,
// daysSeen, spike, residStd, slopeErr, lastOverMax, veryYoung, marginFav,
// marginSess, projFav, quality.
const WEIGHTS = [
  0.437311, 0.484908, 0.09555, 0.26055, 0.160991, 0.015683, 0.051309,
  -0.270746, 0.080873, 0.201338, 0.152399, 0.029161, 0.227558, 0.309191,
  0.282026, 0.228002,
];
const MEANS = [
  -0.182258, -3.163624, 4.668517, 0.052467, 13.89871, 3.572775, 11.931613,
  0.085161, 0.174851, 0.232458, 0.677333, 0.095484, -0.009483, -0.125463,
  -0.164705, 1.219608,
];
const SCALES = [
  0.108297, 1.966166, 1.575144, 0.029847, 7.748136, 1.581743, 4.02776,
  0.279122, 0.071192, 1.32786, 0.269529, 0.293882, 0.008575, 0.108502,
  0.153861, 0.614624,
];
const INTERCEPT = -4.683581;

const BLEND = 0.3; // weight of the logistic rank vs the margin rank
const EMPTY_BELOW = 0.88; // drift under this -> answer the empty list
const VIRAL_ABOVE = 1.3; // drift over this -> 10 picks
const NORMAL_ABOVE = 1.01; // drift over this -> 5 picks, else 3. Set between
// p03's drift (1.005, 3 breakouts, 3 picks best) and p06's (1.020, 7
// breakouts, 5 picks best); leave-one-case-out validation passes 12/12
// practice cases at the 0.4 bar with this band, worst case 0.47.

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface Features {
  margin: number;
  projLog: number;
  logLevel: number;
  favShare: number;
  sessionMin: number;
  logAge: number;
  daysSeen: number;
  spike: number;
  residStd: number;
  slopeErr: number;
  lastOverMax: number;
  veryYoung: number;
  marginFav: number;
  marginSess: number;
  projFav: number;
  quality: number;
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const n = sorted.length;
  if (n === 0) return 0;
  return n % 2 === 1
    ? sorted[(n - 1) / 2]
    : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
}

// Total visits over 30 days if daily visits grow at daily rate g from level 1.
function thirtyDaySum(g: number): number {
  if (g === 0) return 30;
  return (Math.pow(1 + g, 30) - 1) / g;
}

// The daily growth rate that would exactly reach `need` visits in 30 days
// starting from daily level `level`.
function growthNeeded(need: number, level: number): number {
  if (need <= 0) return -1;
  const target = need / level;
  if (target <= 30) return 0;
  let lo = 0;
  let hi = 1;
  for (let i = 0; i < 50; i++) {
    const mid = (lo + hi) / 2;
    if (thirtyDaySum(mid) < target) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

interface SlopeFit {
  slope: number; // log-linear slope of daily visits vs day
  kept: number; // points left after trimming
  slopeErr: number; // standard error of the slope
  residStd: number; // residual standard deviation of the fit
}

// Ordinary least squares on (x, y) points; null when x has no spread.
function ols(points: Array<[number, number]>): { slope: number; intercept: number } | null {
  const n = points.length;
  let sx = 0;
  let sy = 0;
  let sxx = 0;
  let sxy = 0;
  for (const [x, y] of points) {
    sx += x;
    sy += y;
    sxx += x * x;
    sxy += x * y;
  }
  const denom = n * sxx - sx * sx;
  if (Math.abs(denom) < 1e-9) return null;
  const slope = (n * sxy - sx * sy) / denom;
  return { slope, intercept: (sy - slope * sx) / n };
}

// Trimmed log-linear slope: fit log(daily visits) vs day, dropping the
// worst-residual point (up to 3 times, while the residual is large), then
// report the slope and its standard error.
function trimmedLogSlope(daily: number[]): SlopeFit {
  const points: Array<[number, number]> = [];
  for (let i = 0; i < daily.length; i++) {
    if (daily[i] > 0) points.push([i, Math.log(daily[i])]);
  }
  if (points.length < 2) return { slope: 0, kept: points.length, slopeErr: 9, residStd: 0.25 };
  let kept = points;
  for (let drop = 0; drop < 3 && kept.length > 3; drop++) {
    const fit = ols(kept);
    if (!fit) break;
    let worstIndex = -1;
    let worstResid = -1;
    kept.forEach((p, i) => {
      const resid = Math.abs(p[1] - (fit.intercept + fit.slope * p[0]));
      if (resid > worstResid) {
        worstResid = resid;
        worstIndex = i;
      }
    });
    if (worstResid < 0.35) break;
    kept = kept.filter((_, i) => i !== worstIndex);
  }
  const fit = ols(kept);
  if (!fit) return { slope: 0, kept: kept.length, slopeErr: 9, residStd: 0.25 };
  const meanX = kept.reduce((s, p) => s + p[0], 0) / kept.length;
  let sxx = 0;
  let ssr = 0;
  for (const [x, y] of kept) {
    sxx += (x - meanX) ** 2;
    ssr += (y - (fit.intercept + fit.slope * x)) ** 2;
  }
  const residStd = kept.length > 2 ? Math.sqrt(ssr / (kept.length - 2)) : 0.25;
  const slopeErr = sxx > 0 ? residStd / Math.sqrt(sxx) : 9;
  return { slope: fit.slope, kept: kept.length, slopeErr, residStd };
}

function extractFeatures(game: Game, medianGrowth: number): Features {
  const daily = game.daily_visits;
  const seen = daily.filter((v) => v > 0);
  const recent = daily.slice(-3).filter((v) => v > 0);
  const level = recent.length > 0
    ? median(recent)
    : seen.length > 0
      ? seen[seen.length - 1]
      : 0;
  const fit = trimmedLogSlope(daily);
  // Shrink the slope toward the snapshot median growth. The prior is weak
  // (tau 0.09) against a well-measured slope and dominant for 1-2 day fits.
  const tau = 0.09;
  const precision = 1 / (fit.slopeErr * fit.slopeErr);
  const priorPrecision = 1 / (tau * tau);
  const growth = (fit.slope * precision + medianGrowth * priorPrecision) /
    (precision + priorPrecision);

  const need = 100000 - game.visits;
  const needed = level > 0 ? growthNeeded(need, level) : 9;
  const peak = daily.length > 0 ? Math.max(...daily) : 0;
  const lastOverPeak = peak > 0 && daily.length > 0
    ? daily[daily.length - 1] / peak
    : 0;
  const favShare = game.visits > 0 ? game.favorites / game.visits : 0;
  // A one-day spike that already faded: peak far above the typical day and
  // the last day well below the peak. Cap its growth — spikes do not last.
  const spike = peak > 0 && lastOverPeak < 0.65 &&
    peak > 3 * median(seen)
    ? 1
    : 0;
  const growthUsed = spike ? Math.min(growth, 0.02) : growth;
  const margin = growthUsed - needed;
  const projected = Math.log(
    Math.max(
      level * thirtyDaySum(Math.max(-0.05, Math.min(growthUsed, 0.3))),
      1,
    ) / need,
  );
  return {
    margin,
    projLog: projected,
    logLevel: Math.log(Math.max(level, 1)),
    favShare,
    sessionMin: game.avg_session_min,
    logAge: Math.log(game.days_since_release),
    daysSeen: seen.length,
    spike,
    residStd: fit.residStd,
    slopeErr: fit.slopeErr,
    lastOverMax: lastOverPeak,
    veryYoung: seen.length <= 3 ? 1 : 0,
    marginFav: margin * favShare,
    marginSess: (margin * game.avg_session_min) / 20,
    projFav: projected * favShare,
    quality: favShare * 10 + game.avg_session_min / 20,
  };
}

function breakoutProbability(f: Features): number {
  const values: number[] = [
    f.margin, f.projLog, f.logLevel, f.favShare, f.sessionMin, f.logAge,
    f.daysSeen, f.spike, f.residStd, f.slopeErr, f.lastOverMax, f.veryYoung,
    f.marginFav, f.marginSess, f.projFav, f.quality,
  ];
  let z = INTERCEPT;
  for (let j = 0; j < WEIGHTS.length; j++) {
    z += WEIGHTS[j] * ((values[j] - MEANS[j]) / SCALES[j]);
  }
  const clipped = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-clipped));
}

function writeAnswer(caseId: string, ranked: string[]): void {
  mkdirSync(OUTPUT_DIR, { recursive: true });
  writeFileSync(
    join(OUTPUT_DIR, `${caseId}.out`),
    JSON.stringify({ ranked }) + "\n",
  );
}

function rankSnapshot(inputPath: string): string[] {
  const snapshot = JSON.parse(readFileSync(inputPath, "utf8")) as {
    games: Game[];
  };
  const games = snapshot.games ?? [];

  // Platform drift: total daily visits of established games, last day
  // against first day. Falls back to all games when none are established.
  const established = games.filter((g) => g.visits >= 25000);
  const driftPool = established.length > 0 ? established : games;
  let firstDay = 0;
  let lastDay = 0;
  for (const g of driftPool) {
    const daily = g.daily_visits;
    if (daily.length > 0) {
      firstDay += daily[0];
      lastDay += daily[daily.length - 1];
    }
  }
  const drift = firstDay > 0 ? lastDay / firstDay : 1;

  // Median growth across eligible games: the shrinkage prior.
  const eligible = games.filter((g) => g.visits < 25000);
  const medianGrowth = median(
    eligible.map((g) => trimmedLogSlope(g.daily_visits).slope),
  );

  // Rank by blending logistic-probability rank percentile with margin rank
  // percentile; ties break by id so the output is deterministic.
  const scored = eligible.map((g) => {
    const f = extractFeatures(g, medianGrowth);
    return { id: g.id, prob: breakoutProbability(f), margin: f.margin };
  });
  const rankPercentile = (key: (r: (typeof scored)[number]) => number): Map<string, number> => {
    const ordered = [...scored].sort(
      (a, b) => key(b) - key(a) || (a.id < b.id ? -1 : 1),
    );
    const out = new Map<string, number>();
    ordered.forEach((r, i) => {
      out.set(r.id, scored.length > 1 ? 1 - i / (scored.length - 1) : 1);
    });
    return out;
  };
  const probPct = rankPercentile((r) => r.prob);
  const marginPct = rankPercentile((r) => r.margin);
  scored.sort(
    (a, b) =>
      (BLEND * (probPct.get(b.id) ?? 0) + (1 - BLEND) * (marginPct.get(b.id) ?? 0)) -
        (BLEND * (probPct.get(a.id) ?? 0) + (1 - BLEND) * (marginPct.get(a.id) ?? 0)) ||
      (a.id < b.id ? -1 : 1),
  );

  let count = 0;
  if (drift >= EMPTY_BELOW) {
    count = drift > VIRAL_ABOVE ? 10 : drift > NORMAL_ABOVE ? 5 : 3;
  }
  return scored.slice(0, count).map((r) => r.id);
}

function main(): void {
  const inputs = readdirSync(INPUT_DIR)
    .filter((f) => f.endsWith(".in"))
    .sort();
  const inputName = inputs[0] ?? readdirSync(INPUT_DIR).sort()[0];
  if (!inputName) return; // nothing to read; nothing to answer
  const caseId = inputName.replace(/\.in$/, "");
  let ranked: string[] = [];
  try {
    ranked = rankSnapshot(join(INPUT_DIR, inputName));
  } catch {
    // A malformed snapshot must still yield a valid (empty) answer.
    ranked = [];
  }
  writeAnswer(caseId, ranked);
}

main();
