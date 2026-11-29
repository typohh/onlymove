"""The time credit: an attempt's outcome scored against the clock.

Practice here is untimed, and a rank is earned under one. An attempt therefore counts
for less than a plain win when it was won slowly, and for more than a plain loss when
it was lost quickly, both measured against the CLOCK — the population's typical time on
a problem of that rating:

    z      = log10(minutes taken, capped) − clock(problem rating)
    win    : 10^(−β·z) when z > 0, else 1      (a win slower than the clock is partial)
    loss   : 1 − 10^(β·z) when z < 0, else 0   (a loss faster than the clock had time left)

One strength β serves both halves. An attempt with no recorded time keeps its plain
outcome. The credits are what the rating→rank mapping rates a player on
(pipeline.map_rating_to_rank fits β there, by the declared ranks); the rating model
itself never sees them — its outcomes stay win/loss.

THE CENTRE. Far more wins are slow than losses are fast, so credits pull nearly
every rating down, by an amount that says nothing about the player. That typical
shift is the block's `center` (rating units, negative), and a time-adjusted rating
has it taken back out — in proportion to the share of the rated attempts that carry
a time, since an untimed attempt was never shifted (rate_credited). A player of
typical pace therefore reads the same adjusted as plain, a fully untimed history is
left exactly alone, and the mapping's curve stays on the axis the plain ratings
live on, which is what lets the untimed rank be read off the same curve.

`pwa/shared/time-credit.js` is this module's twin, and tests/test_js_twins_time_credit
holds the two to the same numbers. Deliberately stdlib + numpy.
"""

import numpy as np

CLOCK_BINS = 40   # equal-count rating bins the clock is averaged over


def fit_clock(ratings, time_ms, cap_ms, bins=CLOCK_BINS):
    """The clock from a population of timed attempts: mean log10 minutes (capped at
    `cap_ms`) within `bins` equal-count bins of the problem rating, as knots at each
    bin's median rating. Returns {"ratings": [...], "log10_min": [...]}, ratings
    strictly ascending. `ratings` and `time_ms` are aligned arrays over attempts with a
    positive recorded time."""
    r = np.asarray(ratings, dtype=float)
    t = np.asarray(time_ms, dtype=float)
    if r.shape != t.shape or not (np.all(np.isfinite(r)) and np.all(t > 0)):
        raise ValueError("fit_clock: ratings and positive times, aligned, are required")
    lt = np.log10(np.minimum(t, cap_ms) / 60000.0)
    edges = np.quantile(r, np.linspace(0.0, 1.0, bins + 1))
    b = np.clip(np.searchsorted(edges, r, side="right") - 1, 0, bins - 1)
    knots_r, knots_lt = [], []
    for i in range(bins):
        sel = b == i
        if sel.any():
            knots_r.append(float(np.median(r[sel])))
            knots_lt.append(float(lt[sel].mean()))
    if len(knots_r) < 2 or not np.all(np.diff(knots_r) > 0):
        raise ValueError("fit_clock: the rating bins did not give ascending knots")
    return {"ratings": knots_r, "log10_min": knots_lt}


def clock_log10_min(rating, clock):
    """The clock at `rating` (scalar or array): linear between knots, FLAT beyond the
    end knots — the typical time is not extrapolated past where it was measured."""
    return np.interp(rating, clock["ratings"], clock["log10_min"])


def time_credits(success, time_ms, rating, time_adjust):
    """Vectorized credit per attempt. `success` 0/1, `time_ms` the recorded time (NaN,
    None or ≤ 0 = untimed), `rating` the problem's rating; `time_adjust` is the shipped
    block {"beta", "cap_ms", "center", "clock": {"ratings", "log10_min"}}, of which
    this reads the strength, the cap and the clock. Returns float credits in [0, 1]."""
    s = np.asarray(success, dtype=float)
    t = np.array([np.nan if v is None else v for v in np.atleast_1d(time_ms)], dtype=float)
    r = np.asarray(rating, dtype=float)
    beta = float(time_adjust["beta"])
    timed = np.isfinite(t) & (t > 0) & np.isfinite(r)
    z = np.zeros(s.shape)
    z[timed] = (np.log10(np.minimum(t[timed], float(time_adjust["cap_ms"])) / 60000.0)
                - clock_log10_min(r[timed], time_adjust["clock"]))
    out = s.copy()
    slow_win = timed & (s > 0.5) & (z > 0)
    fast_loss = timed & (s <= 0.5) & (z < 0)
    out[slow_win] = 10.0 ** (-beta * z[slow_win])
    out[fast_loss] = 1.0 - 10.0 ** (beta * z[fast_loss])
    return out


def time_credit(success, time_ms, rating, time_adjust):
    """One attempt's credit (see time_credits)."""
    return float(time_credits([success], [time_ms], [rating], time_adjust)[0])


def credit_attempts(attempts, ratings, time_adjust):
    """{user: (times, [(problem, success)], time_ms)} → {user: (times, [(problem,
    credit, timed)])}: each outcome scored under `time_adjust`, and whether the
    attempt carried a recorded time. rate_credited rates these rows. An attempt on a
    problem absent from `ratings` keeps its plain outcome; the rating fit drops it
    anyway."""
    out = {}
    for uid, (times, rows, ms) in attempts.items():
        if not rows:
            out[uid] = (times, [])
            continue
        tids = [t for t, _ in rows]
        s = np.array([x for _, x in rows], dtype=float)
        r = np.array([ratings.get(t, np.nan) for t in tids], dtype=float)
        t_ms = np.asarray(ms, dtype=float)
        y = time_credits(s, t_ms, r, time_adjust)
        timed = np.isfinite(t_ms) & (t_ms > 0)
        out[uid] = (times, list(zip(tids, y.tolist(), timed.tolist())))
    return out


def rate_credited(rows, ratings, time_adjust, *, slopes, floors, lapse, min_n=1):
    """The TIME-ADJUSTED 80%-clear rating over credited rows [(problem, credit,
    timed)]: fit_user_rating on the credits, less the centre times the timed share of
    the rated attempts (see THE CENTRE above). Returns (rating, n_joined) or
    (None, 0), as fit_user_rating does."""
    from utils.rating.fit_rank_curves import fit_user_rating
    R, n = fit_user_rating([(t, y) for t, y, _ in rows], ratings, min_n=min_n,
                           slopes=slopes, floors=floors, lapse=lapse)
    if R is None:
        return None, 0
    timed = [tm for t, _, tm in rows if t in ratings]
    return R - float(time_adjust["center"]) * (sum(timed) / len(timed)), n


def credit_center(attempts, ratings, time_adjust, *, slopes, floors, lapse, min_n=1,
                  credited=None):
    """The centre for a credit of this strength, cap and clock (`time_adjust`'s own
    `center`, if any, is not read): over the users in `attempts` (as
    load_timed_attempts returns them) with at least `min_n` rated attempts, the
    value that makes their time adjustments sum to zero —

        Σ (credited rating − plain rating)  /  Σ timed share

    so the cohort's mean adjustment is exactly nothing. 0 when nobody was timed.
    `credited` is the attempts already credited (credit_attempts' shape), for a caller
    that holds them or that scores a credit other than the shipped one."""
    from utils.rating.fit_rank_curves import fit_user_rating
    kw = dict(min_n=min_n, slopes=slopes, floors=floors, lapse=lapse)
    if credited is None:
        credited = credit_attempts(attempts, ratings, time_adjust)
    shift = share = 0.0
    for uid, (_, rows, _) in attempts.items():
        plain, n = fit_user_rating(rows, ratings, **kw)
        if plain is None or n < min_n:
            continue
        cr = credited[uid][1]
        timed = [tm for t, _, tm in cr if t in ratings]
        shift += fit_user_rating([(t, y) for t, y, _ in cr], ratings, **kw)[0] - plain
        share += sum(timed) / len(timed)
    return shift / share if share > 0 else 0.0


def user_time_deltas(attempts, ratings, slopes, floors, lapse, time_adjust, min_n=1):
    """{user: time-adjusted rating − plain rating} over each user's whole history, as
    load_timed_attempts returns it: rate_credited's rating less the one fitted on
    plain outcomes. It is what a reader adds to a rating it already holds (a fitted
    ability, say) to read it where the rank mapping reads ratings. A user with fewer
    than `min_n` rated attempts is absent; one with no recorded times gets exactly
    0."""
    from utils.rating.fit_rank_curves import fit_user_rating
    credited = credit_attempts(attempts, ratings, time_adjust)
    kw = dict(min_n=min_n, slopes=slopes, floors=floors, lapse=lapse)
    out = {}
    for uid, (_, rows, _) in attempts.items():
        plain, n = fit_user_rating(rows, ratings, **kw)
        if plain is None or n < min_n:
            continue
        out[uid] = rate_credited(credited[uid][1], ratings, time_adjust, **kw)[0] - plain
    return out
