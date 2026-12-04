# Undervisited Radar: rank the next Roblox breakout.
#
# Reads one JSON snapshot per *.in file from $MAKEFUN_INPUT_DIR
# (default /input) and writes {"ranked": [...]} per *.out file to
# $MAKEFUN_OUTPUT_DIR (default /output). File IO only; nothing is
# read from stdin and nothing is written to stdout.
#
# Method (fitted on the 12 practice snapshots, see README):
#   1. Clean single-day spikes out of each game's daily series.
#   2. Score every eligible game (visits < 25000) with a 10-feature
#      logistic model for "reaches 100k visits within 30 days".
#   3. A week-level gate outputs an empty list when the week looks
#      breakout-free (few fast growers and established games
#      shrinking), which is the only way to score on a no-breakout
#      week.
#   4. The list length is chosen by exact expected score: the
#      non-pick breakout count follows a Poisson-binomial law and
#      every pick subset is enumerated, so short lists win on quiet
#      weeks and full 10-pick lists win on viral weeks.
#
# Deterministic: pure standard library, no clock, no network, no
# hash-order dependence (ties break by game id).
"""Undervisited Radar -- rank the next Roblox breakout.

Usage: set MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR and run
`python3 main.py`. One *.in file in, one *.out file out.
"""

import json
import math
import os

# --- fitted logistic model (full fit on the 12 practice snapshots) ---
# Feature order:
#   log10(last3), slope, fav (capped at 0.202 (in-distribution max)),
#   log(sess), log10(need), log10(age+1),
#   platform drift, log10(last3/need), log10(last3)*slope, log10(last7)
_WEIGHTS = [0.785, -0.432, 0.380, 0.583, 0.304,
            0.186, 0.597, 0.757, 1.050, 0.514]
_INTERCEPT = -5.735
_MEANS = [2.005, 0.016, 0.052, 2.460, 3.494,
          1.586, 0.236, -1.490, 0.040, 2.004]
_SCALES = [0.659, 0.066, 0.030, 0.620, 0.031,
           0.643, 0.212, 0.671, 0.157, 0.656]

_ELIGIBLE_VISITS = 25000
_BREAKOUT_TARGET = 100000
_MAX_PICKS = 10
# S-3(a): Poisson-binomial truncation raised from 40 to 120.
_MAX_DIST = 120
_SCALE_CAP = 20.0
_PROB_CAP = 0.95


def _is_number(value):
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value))


def parse_game(raw):
    """Validate one raw game dict; return a cleaned record or None.

    A game is dropped (not scored, not counted for drifts) when any
    field the model needs is missing or malformed: non-string id,
    non-numeric visits/favorites/session/age, or a daily series that
    is not a list of 7..14 finite numbers. A bool is not a number
    here. Negative daily values are allowed through and treated as
    zero-or-less by the feature code, as the kit never produces them.
    """
    try:
        if not isinstance(raw, dict):
            return None
        gid = raw.get("id")
        if not isinstance(gid, str) or gid == "":
            return None
        visits = raw.get("visits")
        if not _is_number(visits) or visits < 0:
            return None
        favorites = raw.get("favorites")
        if not _is_number(favorites):
            return None
        sess = raw.get("avg_session_min")
        if not _is_number(sess):
            return None
        age = raw.get("days_since_release")
        if not _is_number(age):
            return None
        daily = raw.get("daily_visits")
        if not isinstance(daily, list):
            return None
        if len(daily) < 7 or len(daily) > 14:
            return None
        for value in daily:
            if not _is_number(value):
                return None
        return {"id": gid, "visits": visits, "favorites": favorites,
                "sess": sess, "age": age, "daily": list(daily)}
    except Exception:
        return None


def remove_spikes(daily):
    """clean2: drop single-day spikes, keep smooth steep climbs.

    A day is a spike when it is over 3x the median positive day and
    over 500, and also over 2.5x the median of at most the 3 most
    recent kept days (or when there is no earlier kept day at all).
    A day climbing ~1.3x per day never trips the local rule, so the
    last days of a steep climb are never deleted.
    """
    positive = sorted(v for v in daily if v > 0)
    if not positive:
        return list(daily)
    median = positive[len(positive) // 2]
    cleaned = list(daily)
    kept = []
    for idx, value in enumerate(daily):
        if value > 0 and median > 0 and value > 3 * median and value > 500:
            refs = [cleaned[j] for j in kept[-3:]]
            ref = sorted(refs)[len(refs) // 2] if refs else 0
            if ref == 0 or value > 2.5 * ref:
                cleaned[idx] = 0
                continue
        kept.append(idx)
    return cleaned


def game_features(game, drift):
    """Level, slope and quality features for one parsed game."""
    daily = remove_spikes(game["daily"])
    nonzero = [(i, v) for i, v in enumerate(daily) if v > 0]
    tail3 = [v for _, v in nonzero[-3:]]
    last3 = sum(tail3) / len(tail3) if tail3 else 0.0
    tail7 = [v for _, v in nonzero[-7:]]
    last7 = sum(tail7) / max(1, min(7, len(nonzero)))
    slope = 0.0
    if len(nonzero) >= 3:
        xs = [float(i) for i, _ in nonzero]
        ys = [math.log(v) for _, v in nonzero]
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        denom = sum((x - mean_x) ** 2 for x in xs)
        if denom > 0.0:
            slope = (sum((x - mean_x) * (y - mean_y)
                         for x, y in zip(xs, ys)) / denom)
    if slope < -0.05:
        slope = -0.05
    elif slope > 0.40:
        slope = 0.40
    visits = game["visits"]
    # S-1: favorites share is capped at 0.202, the largest fav ratio
    # actually observed in the practice snapshot, so this cap is a
    # no-op in-distribution and changes no practice score. The kit
    # guarantees favorites <= visits, so a ratio above the observed
    # max cannot occur in a legal input; capping here stops an
    # out-of-distribution ratio from dominating the logit at the
    # z ~= 31 scale it would otherwise reach. The cap also bounds
    # the fav term's own z-score: (0.202 - 0.052) / 0.030 ~= 5.0,
    # so an out-of-distribution fav ratio enters at z ~= 5 at most
    # instead of the z ~= 31 an uncapped ratio of 1.0 would give.
    fav = game["favorites"] / max(1.0, float(visits))
    if fav < 0.0:
        fav = 0.0
    elif fav > 0.202:
        fav = 0.202
    need = (_BREAKOUT_TARGET - visits) / 30.0
    return {"last3": last3, "last7": last7, "slope": slope,
            "fav": fav, "sess": game["sess"], "need": need,
            "age": game["age"], "drift": drift}


def breakout_probability(feat):
    """Logistic breakout probability from the feature dict."""
    last3 = feat["last3"]
    last7 = feat["last7"]
    slope = feat["slope"]
    need = feat["need"]
    log_last3 = math.log10(last3) if last3 > 1.0 else 0.0
    log_last7 = math.log10(last7) if last7 > 1.0 else 0.0
    log_need = math.log10(need) if need > 1.0 else 0.0
    log_sess = math.log(feat["sess"]) if feat["sess"] > 0.1 else math.log(0.1)
    log_age = math.log10(feat["age"] + 1.0) if feat["age"] + 1.0 > 1.0 else 0.0
    raw = [log_last3, slope, feat["fav"], log_sess, log_need,
           log_age, feat["drift"],
           math.log10(last3 / need) if last3 > 1.0 and need > 1.0
           else (log_last3 - log_need),
           log_last3 * slope, log_last7]
    total = _INTERCEPT
    for weight, value, mean, scale in zip(_WEIGHTS, raw, _MEANS, _SCALES):
        total += weight * (value - mean) / scale
    if total > 30.0:
        total = 30.0
    elif total < -30.0:
        total = -30.0
    return 1.0 / (1.0 + math.exp(-total))


def snapshot_drifts(games):
    """Platform drift pd and established-games drift ed.

    pd: total daily visits of all games, last 7 days vs first 7.
    ed: the same over games with visits >= 25000 only.
    Both are 0.0 when the snapshot has no 14-day series (the
    sponsor's 2-game example uses 7-day series) or no established
    games.
    """
    if any(len(g["daily"]) < 14 for g in games):
        return 0.0, 0.0
    totals = [sum(g["daily"][d] for g in games) for d in range(14)]
    first = sum(totals[:7])
    plat = (sum(totals[7:]) - first) / max(1, first)
    big = [g for g in games if g["visits"] >= _ELIGIBLE_VISITS]
    if not big:
        return plat, 0.0
    big_totals = [sum(g["daily"][d] for g in big) for d in range(14)]
    big_first = sum(big_totals[:7])
    estab = (sum(big_totals[7:]) - big_first) / max(1, big_first)
    return plat, estab


def week_gate_closed(n_fast, ed, n_games):
    """True when the week looks breakout-free: at most 8 fast
    growers and established games shrinking, on a snapshot of at
    least 50 games. Small snapshots carry no week signal, so the
    gate stays open for them."""
    return n_games >= 50 and n_fast <= 8 and ed < 0.0


def expected_length_scores(probs, mhat):
    """Expected checker score for list lengths 0..10.

    probs: breakout probabilities, highest first. The non-pick
    breakout count is modelled exactly: the rest probabilities are
    scaled so the expected total breakout count equals mhat, then
    their Poisson-binomial distribution is built by DP, truncated
    at _MAX_DIST and normalised (S-3b) so E[1/denominator] is taken
    under a proper distribution. Every pick subset (at most 2^10)
    is enumerated. Index 0 is the empty list, whose value is the
    exact probability of zero breakouts.
    Returns a list of 11 floats, index = list length.
    """
    top = probs[:_MAX_PICKS]
    rest = probs[_MAX_PICKS:]
    top_total = sum(top)
    rest_total = sum(rest)
    target_rest = mhat - top_total
    if target_rest < 0.0:
        target_rest = 0.0
    if rest_total > 0.0:
        scale = target_rest / rest_total
        if scale > _SCALE_CAP:
            scale = _SCALE_CAP
    else:
        scale = 0.0
    scaled_rest = [p * scale if p * scale < _PROB_CAP else _PROB_CAP
                   for p in rest]
    dist = [0.0] * (_MAX_DIST + 1)
    dist[0] = 1.0
    for p in scaled_rest:
        nxt = [0.0] * (_MAX_DIST + 1)
        keep = 1.0 - p
        for count in range(_MAX_DIST + 1):
            mass = dist[count]
            if mass == 0.0:
                continue
            nxt[count] += mass * keep
            if count < _MAX_DIST:
                nxt[count + 1] += mass * p
        dist = nxt
    # S-3(b): renormalise the truncated distribution.
    mass = sum(dist)
    if mass > 0.0:
        dist = [d / mass for d in dist]
    rank_w = [1.0 / math.log2(i + 2) for i in range(_MAX_PICKS)]
    cum_w = [0.0]
    for w in rank_w:
        cum_w.append(cum_w[-1] + w)
    # E[1/denominator] for every (pick hits, list length) pair.
    inv = [[0.0] * (_MAX_PICKS + 1) for _ in range(_MAX_PICKS + 1)]
    for hits in range(_MAX_PICKS + 1):
        for length in range(1, _MAX_PICKS + 1):
            acc = 0.0
            for extra in range(_MAX_DIST + 1):
                pm = dist[extra]
                if pm == 0.0:
                    continue
                n = hits + extra
                if n < length:
                    n = length
                if n > _MAX_PICKS:
                    n = _MAX_PICKS
                if n > 0:
                    acc += pm / cum_w[n]
            inv[hits][length] = acc
    p_empty = 1.0
    for p in top:
        p_empty *= (1.0 - p)
    for p in scaled_rest:
        p_empty *= (1.0 - p)
    scores = [p_empty] + [0.0] * _MAX_PICKS
    top_len = len(probs) if len(probs) < _MAX_PICKS else _MAX_PICKS
    for length in range(1, top_len + 1):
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
            total += pr * gain * inv[hits][length]
        scores[length] = total
    return scores


def _dedup_truncate(ids):
    """Keep first occurrence of each id, at most 10 (S-2)."""
    seen = set()
    out = []
    for gid in ids:
        if gid in seen:
            continue
        seen.add(gid)
        out.append(gid)
        if len(out) >= _MAX_PICKS:
            break
    return out


def rank_snapshot(snapshot):
    """Ranked game ids for one snapshot dict, or [] when empty."""
    if not isinstance(snapshot, dict):
        return []
    raw_games = snapshot.get("games")
    if not isinstance(raw_games, list):
        return []
    games = []
    for raw in raw_games:
        parsed = parse_game(raw)
        if parsed is not None:
            games.append(parsed)
    if not games:
        return []
    drift, ed = snapshot_drifts(games)
    scored = []
    n_fast = 0
    for game in games:
        if game["visits"] >= _ELIGIBLE_VISITS:
            continue
        try:
            feat = game_features(game, drift)
            prob = breakout_probability(feat)
        except Exception:
            continue
        scored.append((prob, game["id"]))
        if feat["slope"] > 0.10 and feat["last3"] > 100:
            n_fast += 1
    if week_gate_closed(n_fast, ed, len(games)):
        return []
    if not scored:
        return []
    scored.sort(key=lambda item: (-item[0], item[1]))
    probs = [p for p, _ in scored]
    mhat = sum(probs)
    floor = 0.35 * n_fast
    if floor > mhat:
        mhat = floor
    scores = expected_length_scores(probs, mhat)
    best_len = 0
    for length in range(1, _MAX_PICKS + 1):
        if scores[length] > scores[best_len]:
            best_len = length
    if best_len == 0:
        # S-3(c): every length scored exactly 0.0, yet some eligible
        # game has a positive probability -- the distribution has
        # collapsed entirely, so fall back to the top probabilities
        # instead of silently returning an empty list.
        if all(s == 0.0 for s in scores) and any(p > 0.0 for p in probs):
            take = len(scored) if len(scored) < _MAX_PICKS else _MAX_PICKS
            return _dedup_truncate([gid for _, gid in scored[:take]])
        return []
    return _dedup_truncate([gid for _, gid in scored[:best_len]])


def _final_check(ranked):
    """Last guard before writing: strings, unique, at most 10."""
    out = []
    seen = set()
    for gid in ranked:
        if not isinstance(gid, str):
            continue
        if gid in seen:
            continue
        seen.add(gid)
        out.append(gid)
        if len(out) >= _MAX_PICKS:
            break
    return out


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except Exception:
        return
    try:
        os.makedirs(out_dir, exist_ok=True)
    except Exception:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r",
                      encoding="utf-8") as handle:
                snapshot = json.load(handle)
        except Exception:
            snapshot = None
        try:
            ranked = rank_snapshot(snapshot)
        except Exception:
            ranked = []
        ranked = _final_check(ranked)
        try:
            with open(os.path.join(out_dir, stem + ".out"), "w",
                      encoding="utf-8") as handle:
                handle.write(json.dumps({"ranked": ranked}) + "\n")
        except Exception:
            continue


if __name__ == "__main__":
    main()
