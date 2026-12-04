"""Undervisited Radar — rank the next Roblox breakout.

Reads every snapshot in $MAKEFUN_INPUT_DIR (<id>.in) and writes
$MAKEFUN_OUTPUT_DIR/<id>.out as {"ranked": [...]}: at most ten game ids
with under 25,000 total visits, likeliest to pass 100,000 visits within
30 days of the snapshot, best first.

How it forecasts (fitted on the kit's 12 practice snapshots):
  1. Spike-clean each game's daily visits, so a one-day spike cannot
     masquerade as sustained growth, while a smooth steep rise survives.
  2. Score every eligible game with a ten-feature logistic model.
  3. Answer with the empty list when the week looks breakout-free:
     almost no eligible game is growing fast and the established games
     are shrinking.
  4. Choose the list length 0..10 that maximises the exact expected
     checker score under an independent-breakout model (exact
     Poisson-binomial distribution over the non-picks, exact enumeration
     over subsets of the picks).

Standard library only. No randomness, no clock, nothing printed.
"""

import json
import math
import os
import sys

# --- fitted logistic model: kind B, trained on all 12 practice snapshots ---
# Feature order:
#   log10(last3), slope, fav, log(sess), log10(need), log10(age+1),
#   platform drift, log10(last3/need), log10(last3)*slope, log10(last7)
_MODEL_W = [0.785, -0.432, 0.380, 0.583, 0.304,
            0.186, 0.597, 0.757, 1.050, 0.514]
_MODEL_B = -5.735
_MODEL_MU = [2.005, 0.016, 0.052, 2.460, 3.494,
             1.586, 0.236, -1.490, 0.040, 2.004]
_MODEL_SD = [0.659, 0.066, 0.030, 0.620, 0.031,
             0.643, 0.212, 0.671, 0.157, 0.656]

MAX_PICKS = 10
VISIT_CAP = 25000          # only games below this many visits may be picked
BREAKOUT_TARGET = 100000   # visits a breakout reaches within 30 days
GATE_MIN_GAMES = 50        # week gate only applies to full-size snapshots
GATE_MAX_FAST = 8          # at most this many fast growers before the gate opens
MAX_DIST = 40              # Poisson-binomial distribution truncation
SCALE_CAP = 20.0           # cap on the non-pick probability rescale
PROB_CAP = 0.95            # cap on any rescaled non-pick probability


def _middle(values):
    """Upper median of a non-empty list of numbers."""
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _clean_spikes(days):
    """Drop one-day spikes from a daily-visits series.

    A day counts as a spike when it is above 3x the median positive day
    and above 500, and also above 2.5x the median of up to the three most
    recent kept days (or when there is no kept day yet). Spiked days are
    zeroed and do not enter the reference window; a smooth climb never
    trips the second test, so its late days survive.
    """
    positives = [v for v in days if v > 0]
    if not positives:
        return list(days)
    med = _middle(positives)
    cleaned = list(days)
    kept_idx = []
    for i, v in enumerate(days):
        if v > 0 and med > 0 and v > 3 * med and v > 500:
            refs = [cleaned[j] for j in kept_idx[-3:]]
            ref = _middle(refs) if refs else 0
            if ref == 0 or v > 2.5 * ref:
                cleaned[i] = 0
                continue
        kept_idx.append(i)
    return cleaned


def _slope_of(nonzero):
    """Least-squares slope of log(visits) against day index, clamped."""
    if len(nonzero) < 3:
        return 0.0
    n = len(nonzero)
    mean_x = sum(i for i, _ in nonzero) / n
    mean_y = sum(math.log(v) for _, v in nonzero) / n
    denom = sum((i - mean_x) ** 2 for i, _ in nonzero)
    if denom == 0:
        return 0.0
    raw = sum((i - mean_x) * (math.log(v) - mean_y) for i, v in nonzero) / denom
    return max(-0.05, min(raw, 0.40))


def _game_numbers(game):
    """Per-game level/slope features from its cleaned daily series."""
    cleaned = _clean_spikes(game["daily_visits"])
    nonzero = [(i, v) for i, v in enumerate(cleaned) if v > 0]
    tail3 = [v for _, v in nonzero[-3:]]
    last3 = sum(tail3) / len(tail3) if tail3 else 0.0
    tail7 = [v for _, v in nonzero[-7:]]
    last7 = sum(tail7) / max(1, min(7, len(nonzero)))
    slope = _slope_of(nonzero)
    visits = game["visits"]
    fav = game["favorites"] / max(1, visits)
    need = (BREAKOUT_TARGET - visits) / 30.0
    return {
        "last3": last3,
        "last7": last7,
        "slope": slope,
        "fav": fav,
        "sess": game["avg_session_min"],
        "need": need,
        "age": game["days_since_release"],
    }


def _breakout_prob(feat, drift):
    """Logistic breakout probability for one game's feature dict."""
    last3 = max(feat["last3"], 1.0)
    last7 = max(feat["last7"], 1.0)
    need = max(feat["need"], 1.0)
    x = [
        math.log10(last3),
        feat["slope"],
        feat["fav"],
        math.log(max(feat["sess"], 0.1)),
        math.log10(need),
        math.log10(feat["age"] + 1),
        drift,
        math.log10(last3 / need),
        math.log10(last3) * feat["slope"],
        math.log10(last7),
    ]
    z = _MODEL_B
    for xi, mu, sd, w in zip(x, _MODEL_MU, _MODEL_SD, _MODEL_W):
        z += ((xi - mu) / sd) * w
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _drifts(games):
    """Platform drift and established-games drift over the 14 days.

    Both are (last-7-days sum - first-7-days sum) / first-7-days sum.
    When any game's series is shorter than 14 days there is no clean
    7-vs-7 split, so both drifts are 0.0.
    """
    if not games or any(len(g["daily_visits"]) != 14 for g in games):
        return 0.0, 0.0

    def _drift(pool):
        first = sum(sum(g["daily_visits"][:7]) for g in pool)
        last = sum(sum(g["daily_visits"][7:]) for g in pool)
        return (last - first) / max(1, first)

    big = [g for g in games if g["visits"] >= VISIT_CAP]
    return _drift(games), _drift(big)


def _readable_game(raw):
    """Minimal parse of one raw game record; None when unusable.

    A game whose daily series holds a non-number (or is missing) is
    dropped here, so it can neither be picked nor skew the drifts.
    """
    try:
        gid = raw["id"]
        visits = raw["visits"]
        daily = raw["daily_visits"]
        if not isinstance(gid, str) or not isinstance(daily, list):
            return None
        if isinstance(visits, bool) or not isinstance(visits, (int, float)):
            return None
        for v in daily:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None
        return {"id": gid, "visits": visits, "daily_visits": list(daily),
                "raw": raw}
    except (TypeError, KeyError, AttributeError):
        return None


def _expected_scores(probs, mhat):
    """Exact expected checker score for list lengths 0..len(probs).

    probs: breakout probabilities in pick order (descending).
    Non-pick probabilities are rescaled so the expected breakout count
    equals mhat; the breakout count among the non-picks then follows an
    exact Poisson-binomial distribution (truncated at MAX_DIST).
    Returns a list where index L is the expected score of the first L
    picks; index 0 is the empty-list value P(no breakout at all).
    """
    top = probs[:MAX_PICKS]
    rest = probs[MAX_PICKS:]
    top_sum = sum(top)
    rest_sum = sum(rest)
    target_rest = max(mhat - top_sum, 0.0)
    scale = (target_rest / rest_sum) if rest_sum > 0 else 0.0
    scale = min(scale, SCALE_CAP)
    rest_scaled = [min(p * scale, PROB_CAP) for p in rest]

    dist = [1.0] + [0.0] * MAX_DIST
    for p in rest_scaled:
        nxt = [0.0] * (MAX_DIST + 1)
        for m in range(MAX_DIST + 1):
            if dist[m] == 0.0:
                continue
            nxt[m] += dist[m] * (1.0 - p)
            if m < MAX_DIST:
                nxt[m + 1] += dist[m] * p
        dist = nxt

    rank_w = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]
    cum_w = [0.0]
    for w in rank_w:
        cum_w.append(cum_w[-1] + w)

    def _inv_denom(breakouts_among_picks, length):
        total = breakouts_among_picks
        acc = 0.0
        for extra, pm in enumerate(dist):
            if pm == 0.0:
                continue
            n = max(length, min(total + extra, MAX_PICKS))
            acc += pm / cum_w[n] if n > 0 else 0.0
        return acc

    # Empty list: probability that nothing breaks out (scaled model).
    p_empty = 1.0
    for p in top:
        p_empty *= (1.0 - p)
    for p in rest_scaled:
        p_empty *= (1.0 - p)

    scores = [p_empty]
    limit = min(MAX_PICKS, len(probs))
    for length in range(1, limit + 1):
        picks = probs[:length]
        total = 0.0
        for mask in range(1 << length):
            pr = 1.0
            gain = 0.0
            hits = 0
            for i in range(length):
                if mask & (1 << i):
                    pr *= picks[i]
                    gain += rank_w[i]
                    hits += 1
                else:
                    pr *= (1.0 - picks[i])
            if pr == 0.0 or gain == 0.0:
                continue
            total += pr * gain * _inv_denom(hits, length)
        scores.append(total)
    return scores


def rank_snapshot(snapshot):
    """Rank one snapshot dict; returns the {"ranked": [...]} list."""
    raw_games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(raw_games, list):
        return []
    games = []
    for raw in raw_games:
        parsed = _readable_game(raw) if isinstance(raw, dict) else None
        if parsed is not None:
            games.append(parsed)
    if not games:
        return []

    platform_drift, established_drift = _drifts(games)

    scored = []  # (probability, id) for eligible games
    fast_count = 0
    for g in games:
        if g["visits"] >= VISIT_CAP:
            continue
        try:
            feat = _game_numbers({"daily_visits": g["daily_visits"],
                                  "visits": g["visits"],
                                  "favorites": g["raw"]["favorites"],
                                  "avg_session_min": g["raw"]["avg_session_min"],
                                  "days_since_release": g["raw"]["days_since_release"]})
        except (TypeError, KeyError, ValueError, AttributeError):
            continue  # one bad game must not sink the whole case
        if feat["slope"] > 0.10 and feat["last3"] > 100:
            fast_count += 1
        scored.append((_breakout_prob(feat, platform_drift), g["id"]))

    # Week gate: a week with almost no fast growers and shrinking
    # established games is scored as a no-breakout week — but only for
    # full-size snapshots, where the platform signal is meaningful.
    if (len(games) >= GATE_MIN_GAMES and fast_count <= GATE_MAX_FAST
            and established_drift < 0.0):
        return []

    scored.sort(key=lambda item: (-item[0], item[1]))
    probs = [p for p, _ in scored]
    if not probs:
        return []
    mhat = max(sum(probs), 0.35 * fast_count)
    expected = _expected_scores(probs, mhat)
    best_len = 0
    best_val = expected[0]
    for length in range(1, len(expected)):
        if expected[length] > best_val:
            best_val = expected[length]
            best_len = length
    return [gid for _, gid in scored[:best_len]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
        except (OSError, ValueError):
            ranked = []
        else:
            try:
                ranked = rank_snapshot(snapshot)
            except Exception:
                ranked = []
        # Final guard: only eligible, unique string ids, at most ten.
        if not isinstance(ranked, list):
            ranked = []
        ranked = ranked[:MAX_PICKS]
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
