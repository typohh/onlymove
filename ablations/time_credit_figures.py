#!/usr/bin/env python3
"""What the time credit is worth to the rank mapping, and what the forms it was
chosen over cost — measured held out, by re-running the mapping's OWN fit.

`pipeline.map_rating_to_rank` rates every anchor on TIME-CREDITED outcomes: each
attempt scored against the clock before the 80%-clear rating is fitted
(`utils.rating.time_credit`). `docs/methodology.md` §1.12 states that choice and
names the alternatives a reader would reach for; this is the measurement behind
each sentence. Every arm is the production `fit_consensus` on anchor rows built by
the production `build_anchor_rows` — the arms differ ONLY in how an attempt is
scored before its span is rated (or, for the per-player arm, in a shift added to
the plain rating afterwards), so a difference between two arms is a difference in
that scoring and in nothing else.

Protocol. Five-fold cross-validation by USER, repeated over several seeded
foldings; every arm is fitted and scored on the SAME foldings and the SAME anchor
rows (the declarations the shipped mapping screened out are dropped for every arm
alike, so no arm is scored on a row the shipped curve was fitted without). A
held-out anchor is scored by the mapping's own likelihood (`anchor_nll`, the
contamination mixture, through the published curve and couplings of the fit that
did not see it). An arm with a strength to choose picks it PER FOLD from a small
grid by the training anchors' likelihood, so no arm is scored at a strength that
saw its test rows. Each figure is a PAIRED difference between two arms: the sum
over the anchors of the held-out negative log-likelihood, in nats, averaged over
the foldings — negative means the first arm predicts held-out declared ranks
better — with a 95% interval from resampling USERS (an anchor is not an
independent draw; a user's are).

THE ARMS

  credit         the shipped form: a win slower than the clock scores 10^(−β·z), a
                 loss faster than it 1 − 10^(β·z), z the log10 ratio of the time
                 taken (capped) to the clock; one strength for both halves.
  plain          no time adjustment at all.
  median         the per-player summary: the plain rating plus a slope times the
                 log10 of the player's median solve time, de-meaned.
  win only       the credit on slow wins alone; a loss stays a loss.
  minutes        a credit linear in the MINUTES beyond the clock (a slow win
                 loses, a fast loss gains, the strength per minute).
  exponential    a credit exponential in the RATIO of time to clock, less one.
  cap 2/10 min, no cap
                 the shipped form with a recorded time counted up to two minutes,
                 ten minutes, or without limit (the clock refitted under the same
                 cap), against the shipped cap.

Every credited arm takes its own centre back out (`time_credit.credit_center`), as
the shipped mapping does, so no arm is handicapped by a uniform shift.

  timecredit.vs_plain_nats, _lo, _hi        credit − plain
  timecredit.vs_median_nats, _lo, _hi       credit − median
  timecredit.median_vs_plain_nats           median − plain
  timecredit.win_only_nats, _lo, _hi        win only − credit
  timecredit.minutes_nats, _lo, _hi         minutes − credit
  timecredit.exponential_nats, _lo, _hi     exponential − credit
  timecredit.cap2_nats, cap10_nats          the two-minute / ten-minute cap − shipped cap
  timecredit.nocap_nats, _lo, _hi           no cap − shipped cap
  timecredit.strength                       the shipped strength β
  timecredit.center_ranks                   the shipped centre, in ranks at the
                                            curve's mean steepness

Usage: ./.venv/bin/python3 -m ablations.time_credit_figures [--reps 4] [--workers 4]
"""

import argparse
import contextlib
import io
import os
import sys
from collections import defaultdict
from multiprocessing import get_context

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from ablations._figures import Figure, require  # noqa: E402
from pipeline import map_rating_to_rank as mapping  # noqa: E402
from utils.paths import DB_SQLITE  # noqa: E402
from utils.rating.rank_surveys import (  # noqa: E402
    SQL_PATH_DEFAULT, load_rank_surveys, load_user_median_solve_minutes,
)
from utils.rating.ratings_io import (  # noqa: E402
    load_declaration_exclusions, load_lapse, load_M, load_time_adjust,
)
from utils.rating.time_credit import (  # noqa: E402
    clock_log10_min, credit_attempts, credit_center,
)

TIER = "methodology"

RATINGS_DIR = os.path.join(PROJECT_ROOT, "ratings")
REPS, FOLDS = 4, 5
FOLD_SEED = 1000          # folding r is drawn from seed FOLD_SEED + r
BOOT_SEED, BOOT_N = 7, 2000
MINUTE_MS = 60000.0

# Each arm's strength grid, spanning its own likelihood trough: a fold picks from it
# by its training anchors. `None` is an arm with nothing to choose.
ARMS = {
    "credit":      ("shipped", [0.05, 0.075, 0.1, 0.125]),
    "plain":       ("plain", [None]),
    "median":      ("median", [-0.1, -0.2, -0.3, -0.4, -0.5]),
    "win only":    ("win_only", [0.05, 0.075, 0.1, 0.125, 0.15]),
    "minutes":     ("minutes", [0.05, 0.075, 0.1, 0.15]),
    "exponential": ("exponential", [0.01, 0.02, 0.03, 0.04]),
    "cap 2 min":   ("shipped@120000", [0.05, 0.075, 0.1, 0.125]),
    "cap 10 min":  ("shipped@600000", [0.05, 0.075, 0.1, 0.125]),
    "no cap":      ("shipped@inf", [0.025, 0.05, 0.075, 0.1]),
}

G = {}   # the inputs, built once and inherited by the worker processes (fork)


# --- inputs ------------------------------------------------------------------
def _setup():
    surveys = load_rank_surveys(SQL_PATH_DEFAULT)
    require(surveys is not None and not surveys.empty,
            f"no rank_surveys rows in {SQL_PATH_DEFAULT} — run pipeline.fetch_database")
    surveys = mapping.observation_frame(surveys)
    ratings, slopes, floors = {}, {}, {}
    for size in mapping.SIZES:
        ratings.update(mapping.load_ratings(RATINGS_DIR, size))
        slopes.update(mapping.load_slopes(RATINGS_DIR, size))
        floors.update(mapping.load_floors(RATINGS_DIR, size))
    require(ratings, f"no per-problem ratings under {RATINGS_DIR} — run pipeline.train_mirt")
    shipped = load_time_adjust(RATINGS_DIR)
    require(shipped is not None,
            f"no time_adjust in {RATINGS_DIR}/population_constants.json — run "
            f"pipeline.fit_population_constants")
    require(shipped["cap_ms"] == mapping.AFK_CAP_MS,
            "the shipped cap is not the mapping's AFK_CAP_MS — the cap arms would not "
            "be compared against what ships")
    attempts = mapping.load_timed_attempts(DB_SQLITE, set(surveys["user_id"].unique()))
    G.update(surveys=surveys, ratings=ratings, slopes=slopes, floors=floors,
             lapse=load_lapse(RATINGS_DIR), attempts=attempts, shipped=shipped,
             excluded=load_declaration_exclusions(RATINGS_DIR),
             median=load_user_median_solve_minutes(DB_SQLITE), clocks={})
    G["clocks"][float(shipped["cap_ms"])] = shipped["clock"]
    for cap in (120000.0, 600000.0, float("inf")):
        G["clocks"][cap] = mapping.fit_population_clock(DB_SQLITE, ratings, cap_ms=cap)
    rows, keys = _anchor_rows("plain", None)
    require(rows, "no anchor rows formed")
    G["keys"] = keys


def _other_credit(form, strength, ta):
    """credit_attempts' output under a comparison FORM of the credit — everything but
    the shipped one, which is the production helper's. z is the log10 ratio of the
    capped time to the clock, exactly as the shipped credit defines it."""
    out = {}
    for uid, (times, rows, ms) in G["attempts"].items():
        tids = [t for t, _ in rows]
        s = np.array([x for _, x in rows], float)
        r = np.array([G["ratings"].get(t, np.nan) for t in tids], float)
        t_ms = np.asarray(ms, float)
        timed = np.isfinite(t_ms) & (t_ms > 0)
        ok = timed & np.isfinite(r)
        y = s.copy()
        if ok.any():
            clock = clock_log10_min(r[ok], ta["clock"])
            z = np.log10(np.minimum(t_ms[ok], ta["cap_ms"]) / MINUTE_MS) - clock
            win, yo = s[ok] > 0.5, s[ok].copy()
            slow_win, fast_loss = win & (z > 0), ~win & (z < 0)
            if form == "win_only":
                yo[slow_win] = 10.0 ** (-strength * z[slow_win])
            elif form == "minutes":         # minutes beyond (or short of) the clock
                over = (10.0 ** clock) * (10.0 ** z - 1.0)
                yo[slow_win] = np.maximum(0.0, 1.0 - strength * over[slow_win])
                yo[fast_loss] = np.minimum(1.0, strength * -over[fast_loss])
            elif form == "exponential":     # the time ratio less one, mirrored for a loss
                yo[slow_win] = np.exp(-strength * (10.0 ** z[slow_win] - 1.0))
                yo[fast_loss] = 1.0 - np.exp(-strength * (10.0 ** -z[fast_loss] - 1.0))
            else:
                raise ValueError(form)
            y[ok] = yo
        out[uid] = (times, list(zip(tids, y.tolist(), timed.tolist())))
    return out


def _anchor_rows(form, strength):
    """(rows, keys) for one arm at one strength — production's anchors, less the
    declarations the shipped mapping screened out."""
    kw = dict(slopes=G["slopes"], floors=G["floors"], lapse=G["lapse"])
    cap = G["shipped"]["cap_ms"]
    if "@" in form:
        form, cap = form.split("@")
        cap = float(cap)
    if form in ("plain", "median"):
        ta = dict(G["shipped"], beta=0.0, center=0.0)       # strength 0 = plain outcomes
        credited = credit_attempts(G["attempts"], G["ratings"], ta)
    else:
        ta = {"beta": strength, "cap_ms": cap, "center": 0.0, "clock": G["clocks"][cap]}
        credited = (credit_attempts(G["attempts"], G["ratings"], ta) if form == "shipped"
                    else _other_credit(form, strength, ta))
        ta["center"] = credit_center(G["attempts"], G["ratings"], ta, credited=credited,
                                     min_n=mapping.MIN_ATTEMPTS, **kw)
    decls, keys, users, _ = mapping.build_anchor_rows(
        G["surveys"], credited, ta, G["ratings"], G["slopes"], G["floors"], G["lapse"])
    if form == "median":
        med = G["median"]
        logt = {u: float(np.log10(med[u[:8]])) for u in users
                if u[:8] in med and med[u[:8]] > 0}
        require(logt, "no surveyed user has a median solve time")
        centre = float(np.mean(list(logt.values())))
        decls = [(srv, R + strength * (logt[k[0]] - centre if k[0] in logt else 0.0), g, w, v)
                 for (srv, R, g, w, v), k in zip(decls, keys)]
    kept = [(d, k) for d, k in zip(decls, keys)
            if (k[0][:8], k[1], k[2]) not in G["excluded"]]
    return [d for d, _ in kept], [k for _, k in kept]


def _foldings(keys, reps):
    users = sorted({k[0] for k in keys})
    row_user = np.array([k[0] for k in keys])
    out = []
    for rep in range(reps):
        perm = np.random.default_rng(FOLD_SEED + rep).permutation(len(users))
        fold_of = {users[perm[i]]: i % FOLDS for i in range(len(users))}
        rf = np.array([fold_of[u] for u in row_user])
        out += [(rep, f, np.where(rf != f)[0], np.where(rf == f)[0]) for f in range(FOLDS)]
    return out


def _run_point(arg):
    """One (form, strength): per folding, the training anchors' NLL and each held-out
    anchor's NLL under a fit that did not see it."""
    import torch
    torch.set_num_threads(G["threads"])
    form, strength, reps = arg
    rows, keys = _anchor_rows(form, strength)
    require(keys == G["keys"], f"{form} at {strength}: the anchor rows differ from the plain arm's")
    held = np.zeros((reps, len(rows)))
    train = np.zeros((reps, FOLDS))
    for rep, f, tr, te in _foldings(keys, reps):
        with contextlib.redirect_stdout(io.StringIO()):
            a, ys, _, server_fits = mapping.fit_consensus([rows[i] for i in tr])
        train[rep, f] = mapping.anchor_nll([rows[i] for i in tr], a, ys, server_fits)
        held[rep, te] = [mapping.anchor_nll([rows[i]], a, ys, server_fits) for i in te]
    return (form, strength), held, train


# --- the measurement -----------------------------------------------------------
def measure(reps=REPS, workers=None):
    _setup()
    workers = workers or max(1, min(4, (os.cpu_count() or 4) // 4))
    G["threads"] = max(1, (os.cpu_count() or 4) // workers)
    points = [(form, s, reps) for form, grid in ARMS.values() for s in grid]
    print(f"{len(G['keys'])} anchor rows from {len({k[0] for k in G['keys']})} users; "
          f"{len(points)} (arm, strength) points x {reps * FOLDS} fits on {workers} workers",
          flush=True)
    res = {}
    with get_context("fork").Pool(workers) as pool:
        for key, held, train in pool.imap_unordered(_run_point, points):
            res[key] = (held, train)
            print(f"  {key[0]} at {key[1]}: held-out NLL per anchor "
                  f"{held.mean():.4f}", flush=True)

    keys = G["keys"]
    folds = _foldings(keys, reps)
    nested, picks = {}, {}
    for name, (form, grid) in ARMS.items():
        held = np.zeros((reps, len(keys)))
        chosen = []
        for rep, f, _, te in folds:
            best = min(grid, key=lambda s: res[(form, s)][1][rep, f])
            chosen.append(best)
            held[rep, te] = res[(form, best)][0][rep, te]
        nested[name], picks[name] = held, chosen

    by_user = defaultdict(list)
    for i, k in enumerate(keys):
        by_user[k[0]].append(i)
    ul = list(by_user)
    rng = np.random.default_rng(BOOT_SEED)
    boots = [np.concatenate([by_user[ul[j]] for j in rng.choice(len(ul), len(ul))])
             for _ in range(BOOT_N)]

    def paired(a, b):
        d = (nested[a] - nested[b]).mean(0)
        b_sums = np.array([d[ix].sum() for ix in boots])
        lo, hi = np.percentile(b_sums, [2.5, 97.5])
        return float(d.sum()), float(lo), float(hi)

    mr, mi = load_M(RATINGS_DIR)
    return {
        "n_rows": len(keys), "n_users": len(ul), "reps": reps,
        "picks": {n: sorted(set(p), key=lambda v: (v is None, v)) for n, p in picks.items()},
        "edge": {n: [p for p in set(picks[n]) if p is not None
                     and p in (ARMS[n][1][0], ARMS[n][1][-1])] for n in ARMS},
        "per_anchor": {n: float(h.mean()) for n, h in nested.items()},
        "vs_plain": paired("credit", "plain"),
        "vs_median": paired("credit", "median"),
        "median_vs_plain": paired("median", "plain"),
        "win_only": paired("win only", "credit"),
        "minutes": paired("minutes", "credit"),
        "exponential": paired("exponential", "credit"),
        "cap2": paired("cap 2 min", "credit"),
        "cap10": paired("cap 10 min", "credit"),
        "nocap": paired("no cap", "credit"),
        "strength": float(G["shipped"]["beta"]),
        "center_ranks": float(G["shipped"]["center"] * (mi[-1] - mi[0]) / (mr[-1] - mr[0])),
    }


def figures(m=None):
    m = m or measure()
    out = []

    def trio(key, name, note):
        v, lo, hi = m[name]
        out.append(Figure(f"timecredit.{key}_nats", v, "+.1f", note))
        out.append(Figure(f"timecredit.{key}_lo", lo, "+.1f", "…its 95% interval's lower end (users resampled)"))
        out.append(Figure(f"timecredit.{key}_hi", hi, "+.1f", "…and upper end"))

    unit = ("held-out negative log-likelihood summed over the rank mapping's anchors, "
            "in nats, user-wise 5-fold cross-validation (negative = the first predicts "
            "held-out declared ranks better)")
    trio("vs_plain", "vs_plain", f"the time credit less no time adjustment: {unit}")
    trio("vs_median", "vs_median",
         "the time credit less the per-player form (a fitted slope on the log of the "
         "player's median solve time), same unit")
    out.append(Figure("timecredit.median_vs_plain_nats", m["median_vs_plain"][0], "+.1f",
                      "the per-player median-time form less no time adjustment, same unit"))
    trio("win_only", "win_only", "a credit on slow wins alone less the shipped two-sided credit, same unit")
    trio("minutes", "minutes",
         "a credit linear in the minutes beyond the clock less the shipped logarithmic one, same unit")
    trio("exponential", "exponential",
         "a credit exponential in the ratio of time to clock less the shipped logarithmic one, same unit")
    out.append(Figure("timecredit.cap2_nats", m["cap2"][0], "+.1f",
                      "a two-minute cap on the recorded time less the shipped cap, same unit"))
    out.append(Figure("timecredit.cap10_nats", m["cap10"][0], "+.1f",
                      "a ten-minute cap less the shipped cap, same unit"))
    trio("nocap", "nocap", "no cap on the recorded time less the shipped cap, same unit")
    out.append(Figure("timecredit.strength", m["strength"], ".3f",
                      "the shipped time credit's strength: a win ten times slower than "
                      "the clock scores ten to the minus this"))
    out.append(Figure("timecredit.center_ranks", m["center_ranks"], "+.2f",
                      "the shipped centre — the typical shift time credits cause, taken "
                      "back out — in ranks at the curve's mean steepness"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=REPS,
                    help="foldings per arm (the figures are produced at the default)")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    m = measure(args.reps, args.workers)
    print("\n" + "=" * 78)
    print(f"{m['n_rows']} anchors, {m['n_users']} users, {m['reps']} foldings x {FOLDS} folds; "
          f"shipped strength {m['strength']:.4f}, centre {m['center_ranks']:+.2f} ranks")
    print("\nheld-out NLL per anchor, and the strengths the folds picked "
          "(* = a pick at the grid's edge — widen that arm's grid)")
    for name in ARMS:
        mark = " *" if m["edge"][name] else ""
        print(f"  {name:<12}{m['per_anchor'][name]:>8.4f}   {m['picks'][name]}{mark}")
    print("\npaired differences, nats summed over the anchors (negative = first better) "
          "[95%, users resampled]")
    for label, k in (("credit − plain", "vs_plain"), ("credit − median", "vs_median"),
                     ("median − plain", "median_vs_plain"), ("win only − credit", "win_only"),
                     ("minutes − credit", "minutes"), ("exponential − credit", "exponential"),
                     ("cap 2 min − shipped cap", "cap2"), ("cap 10 min − shipped cap", "cap10"),
                     ("no cap − shipped cap", "nocap")):
        v, lo, hi = m[k]
        print(f"  {label:<26}{v:>+8.1f}  [{lo:+.1f}, {hi:+.1f}]")
    if args.reps == REPS:
        print()
        for f in figures(m):
            print(f"  {f.key:<34}{f.text:>8}")


if __name__ == "__main__":
    main()
