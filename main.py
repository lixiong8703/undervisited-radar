#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Entry for make.fun bounty
u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4 ($500, 15 paid places).

Reads every snapshot in $MAKEFUN_INPUT_DIR (default /input) as <id>.in and
writes {"ranked": [...]} to $MAKEFUN_OUTPUT_DIR (default /output) as <id>.out.
Pure standard library, no network, no randomness, no clock: two runs over the
same input write byte-identical output.

Method (fitted on the kit's 12 public practice snapshots; see README.md):
  1. Spike cleaning: a day above 3x the median positive day (and above 500)
     that also stands out from its own recent days is a one-day spike and is
     dropped from the level/slope fit. A smooth steep rise is NOT a spike:
     each day stays within 2.5x of its predecessors.
  2. Per-game breakout probability from a logistic regression on ten
     features: sustained level (last-3-day mean), log growth slope, favorites
     share, session length, visits still needed per day, age, platform drift,
     level-vs-need, level x slope, last-7-day mean. The level x slope term
     carries the most weight: steep growth only counts at scale.
  3. Week gate: if almost no eligible game is growing fast (n_fast <= 8)
     and the established games are shrinking (drift < 0.0), the
     week looks like a no-breakout week, so the answer is the empty list
     (the only answer that scores on such a week). Only applied to
     full-size snapshots (>= 50 games); the brief's 2-game example carries
     no platform signal.
  4. List length: the length 0..10 that maximises the EXACT expected
     checker score under an independent-breakout model (exact
     Poisson-binomial distribution of the non-pick breakouts, exact
     enumeration over subsets of the picks). The expected breakout count
     is lifted to max(sum of probabilities, 0.35 * n_fast) so viral weeks
     are not under-listed. Quiet weeks get a short list, viral weeks the
     full 10.
"""

import json
import math
import os
import sys

# --- fitted logistic regression (kind B), trained on the kit's 12 practice
# snapshots (2,325 eligible games, 68 breakouts), standardised features.
# Features, in order:
#   log10(last3), slope, fav, log(sess), log10(need), log10(age+1),
#   plat_drift, log10(last3/need), log10(last3)*slope, log10(last7)
WEIGHTS = [0.785478, -0.431817, 0.379622, 0.582909, 0.304112,
           0.186053, 0.596999, 0.757394, 1.050153, 0.514141]
BIAS = -5.734816
MEANS = [2.004717, 0.016152, 0.052467, 2.459892, 3.49424,
         1.585907, 0.236141, -1.489523, 0.039722, 2.00406]
SDS = [0.659449, 0.065786, 0.029847, 0.620091, 0.031042,
       0.64315, 0.212167, 0.671436, 0.157108, 0.656478]

ELIGIBLE_MAX = 25000       # only games below 25,000 total visits may be picked
BREAKOUT_TARGET = 100000   # a breakout reaches 100,000 visits within 30 days
MAX_PICKS = 10
GATE_MIN_GAMES = 50        # week gate needs a full-size snapshot to read
# Week-gate thresholds (see README.md for the practice-snapshot evidence).
GATE_N_FAST_MAX = 8
GATE_ESTAB_DRIFT_MAX = 0.0
N_FAST_SLOPE = 0.10        # a "fast grower" grows faster than 10% a day
N_FAST_LEVEL = 100         # ... from a sustained level above 100 visits a day
N_FAST_TO_BREAKOUTS = 0.35  # practice fit: breakouts ~= 0.35 * n_fast
MAX_M = 40                 # breakout-count distribution is cut off here

RANK_W = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]
CUM_W = [0.0]
for _w in RANK_W:
    CUM_W.append(CUM_W[-1] + _w)


def clean_spikes(daily):
    """Drop one-day spikes, keep smooth rises.

    A day is a spike when it is above 3x the median positive day (and above
    500) AND above 2.5x the median of the up-to-3 previous kept days, so a
    steadily rising game (each day ~1.3x the last) never loses its top days.
    """
    positive = sorted(v for v in daily if v > 0)
    if not positive:
        return list(daily)
    median = positive[len(positive) // 2]
    out = list(daily)
    kept = []
    for i, v in enumerate(daily):
        if v > 0 and median > 0 and v > 3 * median and v > 500:
            ref_days = [out[j] for j in kept[-3:]]
            ref = sorted(ref_days)[len(ref_days) // 2] if ref_days else 0
            if ref == 0 or v > 2.5 * ref:
                out[i] = 0
                continue
        kept.append(i)
    return out


def game_features(game, plat_drift):
    daily = clean_spikes([max(0, int(v)) for v in game.get("daily_visits") or []])
    nonzero = [(i, v) for i, v in enumerate(daily) if v > 0]
    tail = [v for _, v in nonzero[-3:]]
    last3 = sum(tail) / len(tail) if tail else 0.0
    tail7 = [v for _, v in nonzero[-7:]]
    last7 = sum(tail7) / len(tail7) if tail7 else 0.0
    slope = 0.0
    if len(nonzero) >= 3:
        xs = [float(i) for i, _ in nonzero]
        ys = [math.log(v) for _, v in nonzero]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        if den:
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    slope = max(-0.05, min(slope, 0.40))
    visits = max(0, int(game.get("visits") or 0))
    fav = float(game.get("favorites") or 0) / max(1, visits)
    sess = max(0.1, float(game.get("avg_session_min") or 0.0))
    need = max(1.0, (BREAKOUT_TARGET - visits) / 30.0)
    age = max(1, int(game.get("days_since_release") or 1))
    log_last3 = math.log10(max(last3, 1.0))
    return {
        "last3": last3,
        "slope": slope,
        "features": [
            log_last3,
            slope,
            fav,
            math.log(sess),
            math.log10(need),
            math.log10(age + 1),
            plat_drift,
            math.log10(max(last3, 1.0) / need),
            log_last3 * slope,
            math.log10(max(last7, 1.0)),
        ],
    }


def breakout_prob(feat):
    z = BIAS
    for w, x, mu, sd in zip(WEIGHTS, feat, MEANS, SDS):
        z += w * (x - mu) / sd
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def drift(games):
    """(sum of daily visits, last 7 days) / (first 7 days) - 1 over a set."""
    first = 0
    last = 0
    for g in games:
        d = g.get("daily_visits") or []
        first += sum(d[:7])
        last += sum(d[-7:])
    if first <= 0:
        return 0.0
    return last / first - 1.0


def expected_scores(probs, mhat):
    """Exact expected checker score for list lengths 0..len(probs).

    probs: breakout probabilities of ALL eligible games, in rank order.
    The expected breakout count is lifted to mhat (viral correction); the
    lift is applied to the non-pick probabilities only, picks keep their
    own probabilities. The distribution of breakouts among the non-picks
    is exact (Poisson-binomial DP); the picks are enumerated exactly over
    all subsets. Index 0 is the empty list: P(no breakout at all).
    """
    top = probs[:MAX_PICKS]
    rest = probs[MAX_PICKS:]
    s_top = sum(top)
    s_rest = sum(rest)
    target_rest = max(mhat - s_top, 0.0)
    scale = (target_rest / s_rest) if s_rest > 0 else 0.0
    if scale > 20.0:
        scale = 20.0
    rest_s = [min(p * scale, 0.95) for p in rest]
    # Exact distribution of the number of breakouts among the non-picks.
    dist = [1.0] + [0.0] * MAX_M
    for p in rest_s:
        nxt = [0.0] * (MAX_M + 1)
        for m in range(MAX_M + 1):
            if dist[m] == 0.0:
                continue
            nxt[m] += dist[m] * (1.0 - p)
            if m < MAX_M:
                nxt[m + 1] += dist[m] * p
        dist = nxt
    # h[s][L]: expected 1/denominator given s breakouts among the picks
    # and list length L.
    h = {}
    for s in range(MAX_PICKS + 1):
        for length in range(MAX_PICKS + 1):
            total = 0.0
            for mr, pm in enumerate(dist):
                if pm == 0.0:
                    continue
                n = max(length, min(s + mr, MAX_PICKS))
                total += pm / CUM_W[n] if n else 0.0
            h[(s, length)] = total
    p_empty = 1.0
    for p in top:
        p_empty *= (1.0 - p)
    for p in rest_s:
        p_empty *= (1.0 - p)
    out = [p_empty]
    for length in range(1, min(MAX_PICKS, len(probs)) + 1):
        ps = probs[:length]
        exp_score = 0.0
        for mask in range(1 << length):
            pr = 1.0
            gain = 0.0
            s = 0
            for i in range(length):
                if (mask >> i) & 1:
                    pr *= ps[i]
                    gain += RANK_W[i]
                    s += 1
                else:
                    pr *= (1.0 - ps[i])
            if pr == 0.0 or gain == 0.0:
                continue
            exp_score += pr * gain * h[(s, length)]
        out.append(exp_score)
    return out


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    if not isinstance(games, list):
        return []
    plat = drift(games)
    eligible = [g for g in games
                if isinstance(g, dict)
                and isinstance(g.get("id"), str)
                and int(g.get("visits") or 0) < ELIGIBLE_MAX]
    if not eligible:
        return []
    scored = []
    n_fast = 0
    for g in eligible:
        f = game_features(g, plat)
        if f["slope"] > N_FAST_SLOPE and f["last3"] > N_FAST_LEVEL:
            n_fast += 1
        scored.append((breakout_prob(f["features"]), str(g["id"])))
    scored.sort(key=lambda t: (-t[0], t[1]))
    # Week gate: a week with almost no fast growers and flat-or-shrinking
    # established games looks like a no-breakout week; only the empty list
    # scores there, and any pick scores 0. Only read on full-size snapshots.
    if len(games) >= GATE_MIN_GAMES:
        estab = [g for g in games
                 if isinstance(g, dict)
                 and int(g.get("visits") or 0) >= ELIGIBLE_MAX]
        if n_fast <= GATE_N_FAST_MAX and drift(estab) < GATE_ESTAB_DRIFT_MAX:
            return []
    probs = [p for p, _ in scored]
    mhat = max(sum(probs), N_FAST_TO_BREAKOUTS * n_fast)
    exp = expected_scores(probs, mhat)
    best_len = 0
    best_score = exp[0]
    for length in range(1, len(exp)):
        if exp[length] > best_score:
            best_score, best_len = exp[length], length
    return [gid for _, gid in scored[:best_len]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        case_id = name[:-3]
        ranked = []
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            ranked = rank_snapshot(snapshot)
        except Exception:
            # Never crash a case: an empty list is a valid answer and still
            # scores on a no-breakout week; a crash scores nothing anywhere.
            ranked = []
        # Hard-gate the answer: at most 10 unique string ids.
        seen = set()
        clean_ranked = []
        for gid in ranked:
            if isinstance(gid, str) and gid not in seen:
                seen.add(gid)
                clean_ranked.append(gid)
        with open(os.path.join(out_dir, case_id + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": clean_ranked[:MAX_PICKS]},
                                ensure_ascii=False))
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
