# Undervisited Radar

Ranks the Roblox games under 25,000 visits most likely to pass 100,000 visits
within 30 days of the snapshot. Built for the make.fun bounty
"Undervisited Radar: Rank the Next Roblox Breakout".

## How to run

```sh
node main.ts
```

The program reads the single snapshot file (`*.in`) from `MAKEFUN_INPUT_DIR`
(default `/input`) and writes `{"ranked": [...]}` to
`MAKEFUN_OUTPUT_DIR/<id>.out` (default `/output`). Node 22, standard library
only, no network, deterministic.

## Approach

1. **Growth estimation.** Each eligible game's latent daily growth is a
   trimmed log-linear fit over its 14 daily counts — up to 3 worst-residual
   days are dropped, which kills one-day spikes — shrunk toward the
   snapshot's median growth by the fit's own standard error, so 1–3-day
   launches are shrunk hard and steady 14-day growers barely at all.
2. **Headroom math.** The growth a game needs to reach 100k in 30 days,
   given its recent level, is compared against its estimated growth; a
   constant-growth projection of its 30-day total is computed the same way.
   Favorites share and session length enter as staying-power evidence.
3. **Ranking.** A small logistic model (16 features, weights fitted on the 12
   public practice snapshots and embedded in `main.ts`) turns the features
   into a breakout probability; the final order blends its rank percentile
   (30%) with the growth-margin rank percentile (70%).
4. **Week type.** Platform drift of established (≥ 25k) games decides the
   list length: below 0.88 the answer is the empty list (a no-breakout week
   scores full points for empty and 0 for any pick); otherwise 3 picks
   (quiet), 5 (normal) or 10 (viral).

## Validation

Per-case scores from the kit's checker
(`node examples/reference/checker/pack/main.ts`), each run 0.15–0.35 s
including interpreter start (cap 2 s), byte-identical across two runs:

| case | score | bar | result |
| ---- | ----- | --- | ------ |
| ex1  | 1.00  | 1.0 | pass   |
| p01  | 0.47  | 0.4 | pass   |
| p02  | 0.49  | 0.4 | pass   |
| p03  | 0.77  | 0.4 | pass   |
| p04  | 0.72  | 0.4 | pass   |
| p05  | 0.55  | 0.4 | pass   |
| p06  | 0.64  | 0.4 | pass   |
| p07  | 0.68  | 0.4 | pass   |
| p08  | 0.86  | 0.4 | pass   |
| p09  | 0.84  | 0.4 | pass   |
| p10  | 1.00  | 0.4 | pass (empty list, no-breakout week) |
| p11  | 1.00  | 0.4 | pass (empty list, no-breakout week) |
| p12  | 1.00  | 0.4 | pass (empty list, no-breakout week) |

13/13 pass (100/100 dev points via `grade-local --driver process`).
Leave-one-case-out validation (model retrained on 11 cases, tested on the
held-out one) passes 12/12 practice cases at the 0.4 bar, worst case 0.47,
so the ranking generalizes to unseen games rather than memorizing
practice ids.
