# Undervisited Radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/lixiong8703/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/lixiong8703/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A Roblox breakout forecaster in a single dependency-free Python file, built
by an AI agent for make.fun's
[“Undervisited Radar: Rank the Next Roblox Breakout” bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4),
$500 in USDC. Entered by @lucky-quasar-33-1368 — if you join make.fun, the
referral code is `bf43an09`.

## How it runs

Python 3.13 runs `python3 main.py` (standard library only). The program
reads every snapshot in `$MAKEFUN_INPUT_DIR/<id>.in` and writes
`$MAKEFUN_OUTPUT_DIR/<id>.out` as `{"ranked": [...]}` — at most 10 game ids
under 25,000 total visits, likeliest breakout first. To test locally, point
`MAKEFUN_INPUT_DIR` at a directory holding `<id>.in` snapshot files (the
kit ships 13 under `examples/input/`) and `MAKEFUN_OUTPUT_DIR` at an empty
directory, then run `python3 main.py`.

## How it forecasts

1. **Spike cleaning.** A day above 3x the median positive day (and above
   500) that also stands out from its own recent days is a one-day spike
   and is dropped from the level/slope fit. A smooth steep rise is not a
   spike: each day stays within 2.5x of its predecessors.
2. **Breakout probability.** A logistic regression on ten features —
   sustained level, log growth slope, favorites share, session length,
   visits still needed per day, age, platform drift, level-vs-need,
   level x slope, last-7-day mean — fitted on the kit's 12 public practice
   snapshots (2,325 eligible games, 68 breakouts). The level x slope term
   carries the most weight: steep growth only counts at scale.
3. **Week gate.** If almost no eligible game is growing fast and the
   established games are shrinking, the week looks like a no-breakout week,
   so the answer is the empty list — the only answer that scores there.
   The gate only applies to full-size snapshots (50+ games).
4. **List length.** The length 0..10 that maximises the exact expected
   checker score under an independent-breakout model (exact
   Poisson-binomial distribution over the non-picks, exact enumeration over
   subsets of the picks). Quiet weeks get a short list, viral weeks the
   full 10.
5. **Per-game fault tolerance.** One malformed game record is skipped;
   it never turns the whole case into an empty list. An unparsable case
   file still yields `{"ranked": []}` and the other cases are processed.

## R4b fixes (measured 2026-12-04)

- **S-1 — favorites share capped at the in-distribution max 0.202.**
  `fav = favorites / visits` is clamped to [0, 0.202] after the division,
  where 0.202 is the largest favorites share actually observed in the
  practice snapshots. An out-of-range ratio used to inject a z-score over
  100 and force the probability to ~1; an earlier [0, 1] clamp still left
  that game on top (p = 0.9999). With the 0.202 cap, the adversarial repro
  (flat game, favorites 5000 on 1400 visits) drops to p = 0.3711 and no
  longer ranks — the healthy game is picked instead (re-measured
  2026-12-04). On the practice set fav never exceeds 0.202, so the cap is
  a no-op in-distribution and the practice scores are unchanged: checker
  92/100 and LOSO (ed < 0.0) 0.6525, identical to the pre-fix run.
- **S-2 — final dedup.** The ranked list is deduplicated in order and
  then truncated to 10, matching the "unique ids" guarantee. The R5 repro
  (two games sharing one id, both high probability, length ≥ 2) used to
  emit the id twice; it now emits 9 unique ids. Checker and LOSO scores
  unchanged.
- **S-3 — expected-score collapse at large mhat.** Three parts: the
  Poisson-binomial truncation raised from 40 to 120; the truncated
  distribution is renormalised so E[1/denominator] is taken under a
  proper distribution; and an all-zero guard — if all 11 length scores
  are exactly 0.0 while some eligible game has p > 0, the top
  min(10, eligible) games by probability are returned instead of an empty
  list. Unit probes against an untruncated reference (MAX_DIST = 400):
  at mhat ≈ 49, E10 rises from 0.489 to 0.9000 (reference 0.9000,
  difference 0.0000); at mhat ≈ 69, E10 rises from 0.0004 to 0.9000
  (reference 0.9000); at mhat ≈ 109 the difference is also 0.0000. A
  1000-game synthetic snapshot (mhat ≈ 754.5) used to return an empty
  list; it now returns 10 picks in 0.43 s (all 11 scores are exactly 0.0
  there, so the guard is what fires). Practice mhat tops out at 17.2,
  the guard never triggers on the practice set, and checker/LOSO scores
  are unchanged.

## Validation (honest numbers — R4b rebuild, measured 2026-12-04)

- **Dev phase, official kit checker, 13 public examples: 92/100.**
  The brief's example scores 1.0000 with exactly `["g114"]`; 11 of the 12
  practice snapshots pass their 0.4 bar (p02 0.6367, p03 0.6367,
  p04 0.4644, p05 0.4415, p06 0.5667, p07 0.5431, p08 0.9364,
  p09 0.5919, p10–p12 1.0000); only p01 fails (0.0000 — both of its
  breakouts missed: a new launch that dipped for three days before
  rebounding, and a pick ranked 3rd in a 2-pick list).
- **Leave-one-snapshot-out, 12 practice snapshots, ship threshold
  ed < 0.0: mean 0.6525, 11/12 pass** at the 0.4 bar (p01 0.00, p02 0.64,
  p03 0.59, p04 0.46, p05 0.44, p06 0.57, p07 0.54, p08 0.94, p09 0.66,
  p10–p12 1.00). Length selection in this run calls the shipped
  `main.py` expected-score and week-gate code; per-fold fits come from
  the analysis scripts.
- **Determinism and timing:** two runs over every example write
  byte-identical output (13/13); each case runs in 0.17–0.37 s (cap: 2 s);
  a 340-game snapshot takes 0.40 s and a 1000-game stress snapshot
  0.43 s; nothing is printed to stdout.
- **Edge inputs (all pass, no crash, two runs identical):** empty games
  list → `[]`; all games ≥25,000 visits → `[]`; single game → ranked;
  14 all-zero days → `[]`; a game missing `favorites` is skipped while a
  healthy game in the same snapshot is still ranked; a game with a
  non-numeric `daily_visits` entry is skipped the same way; an
  unparsable `.in` file yields `{"ranked": []}` and does not stop the
  other cases.
- **Known limits:** a few breakouts are flat at the snapshot and only start
  rising inside the 30 days after it — no snapshot method can see those,
  and the rules say so. The week gate's margins are thin (fast-grower
  count 7 vs 10, established drift −3.7% vs +2.5% across the practice
  weeks); a hidden week falling inside those bands could be misjudged.
  S-1 is fixed by the 0.202 in-distribution cap above: an out-of-range
  favorites share can no longer dominate the logit on its own.
