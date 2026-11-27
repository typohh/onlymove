#!/usr/bin/env python3
"""What stops the shipped fit: the learning-rate schedule and the epoch budget.
Read from the `schedule` refit panel.

Production decays the rate to zero over a fixed budget and ships the final epoch.
This producer measures the two things that decision rests on — whether the decay
costs held-out accuracy, and where the budget can sit — against the constant-rate
schedule and budget it replaced. Nothing here is assumed from the trainer's
constants except which budget SHIPS, which is read from `pipeline.train_mirt` so
the panel is required to contain the shipping configuration rather than something
near it.

A RUN'S LEVEL IS THE MEAN OF ITS LAST 2% OF CHECKPOINTS, not its closing third.
What ships is the final epoch, so the level has to describe where a run ENDS: the
decayed tail is flat and the constant tail is one draw from a band the fit is
still wandering inside, and a short terminal window is the fair reading of both.
The closing third is not, and reading it that way is what this producer got wrong
before: on held-out PROBLEMS the constant fit is still descending through its own
closing third, so a third-of-the-budget mean scores it above where its runs
actually end and hands the schedule a win it did not earn. The window is a
fraction of each arm's OWN budget, since the panel runs arms at many budgets.

THE UNIT IS HELD-OUT PROBLEMS. A held-out ROW is one more attempt by a user whose
ability was fitted, on a problem whose parameters were, so it keeps improving
while the fit sharpens on material it has already seen — which is exactly what a
decay to zero stops. Judged there, any decay looks costly whether or not it gave
up anything that generalizes. The row arms are read for one thing only: the band
a run wanders inside at its end, which is the trainer's own convergence signal
and the reason a patience rule cannot be trusted to pick an epoch.

THE BUDGET IS A SWEEP, READ FOR WHETHER IT IS FLAT. The cosine budgets above the
matched-epochs one (the constant baseline's budget, where a decay has done half
the optimization and is compared only to show that) are the budget sweep. Each
is paired against the shipping budget seed by seed — one seed is one
initialization at the one pinned draw, so the arms inside it differ in the
budget alone — and the question is whether the held-out level depends on the
budget at all across that range. It is answered by a two-way analysis of the
sweep's levels (budget x seed, additive), which sets the spread between the
budgets' means against the run-to-run residual left once each seed's own offset
is removed: a sweep whose budgets differ by no more than that residual predicts
is flat, and the shipping budget is then kept rather than selected by it. The
largest paired gain any swept budget has over the shipping one is reported
beside it, signed, so a budget that does beat the shipping one shows up as a
positive figure whether or not the sweep as a whole resolves.

The learning-rate INTEGRAL, in constant-rate epochs, is what makes the two
schedules' budgets comparable at all: a cosine to zero delivers about half its
epoch count, so equal epochs are not equal optimization in either direction.

WHY THE ARMS ARE COMPARABLE. A seed normally drives the held-aside draw too, so
two runs at different seeds differ in the fit AND in the rows they are scored on.
Every arm here pins the draw (`split_seed`), so a difference between runs is the
fit moving — which spans everything one seed re-rolls: the randomized joint-PCA
feature basis, the initial weights and the minibatch order.

    ./.venv/bin/python3 -m ablations.refit_schedule_figures
"""

import json
import math
import os
import sqlite3
import statistics
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from ablations._figures import (Figure, require,  # noqa: E402
                                require_production_baseline)
from utils.paths import DB_SQLITE  # noqa: E402

TIER = "refit"

PANEL = "schedule"
PANEL_DIR = os.path.join(PROJECT_ROOT, "ablations", "dev_runs", PANEL)
MANIFEST = os.path.join(PROJECT_ROOT, "ablations", "panels", f"{PANEL}.json")
SCHEDULES = ("constant", "cosine")

# The terminal window a run's LEVEL is read over, as a fraction of its own
# checkpoint trace: what ships is the last epoch, so the level describes the end
# of the run rather than its closing stretch.
LEVEL_TAIL_FRAC = 0.02
# The sweep is read as flat when the two-way analysis's budget effect does not
# clear this level.
FLAT_P = 0.05
# Where the "which epoch was it cut at" probe reads, as a fraction of the budget.
EPOCH_DRAW_FRAC = 0.8
# The within-run band the row arms report is peak-to-peak over the closing third
# of the budget: wander, not descent, needs a window wide enough to contain the
# oscillation and short enough to sit past convergence.
BAND_FRAC = 2.0 / 3.0


def load_panel():
    """Every arm's record, grouped `unit -> (schedule, budget) -> [(arm, rec)]`,
    with the panel's identity checks. A record that is not this arm, a pin that
    differs across arms, a moved attempt log or an unpinned draw all fail here:
    the whole panel is a set of paired comparisons and none of them survives any
    of those."""
    require(os.path.exists(MANIFEST), f"no {MANIFEST}")
    manifest = json.load(open(MANIFEST))
    arms = {}
    for arm in manifest["arms"]:
        path = os.path.join(PANEL_DIR, f"{arm}.json")
        require(os.path.exists(path),
                f"no {path} — the schedule panel has not finished. Run it with "
                f"`python -m ablations.run_panel schedule` (or "
                f"`auxiliary/vast_orchestration.py ablate schedule`).")
        rec = json.load(open(path))
        require(rec["config"] == manifest["arms"][arm],
                f"{arm} ran {rec['config']!r}, the manifest declares "
                f"{manifest['arms'][arm]!r} — the record is not this arm")
        arms[arm] = rec
    # Every arm declares its schedule and budget, so the production check
    # exempts both and holds every other knob to what ships now.
    require_production_baseline(arms)
    # THIS PANEL CARRIES MANY BUDGETS ON PURPOSE, which is why it does not use
    # the one-budget rule every other panel does: the budget is one of the two
    # things being measured. What is required instead is that every arm can
    # state the WORK it delivered, so budgets under two schedules can be put on
    # one axis.
    for rec in arms.values():
        rec["metrics"]["lr_integral_epochs"] = lr_integral(rec["metrics"])

    base = next(iter(arms.values()))["pins"]
    for arm, rec in arms.items():
        for pin in ("db_max_id", "gpu", "labels_sha", "proxies_sha", "blocks",
                    "pca_dim", "k_axes"):
            require(rec["pins"][pin] == base[pin],
                    f"{arm}'s pin {pin} differs from the panel's — the arms are "
                    f"not one panel")

    # THE DRAW MUST BE PINNED. It is the whole basis for reading a between-run
    # difference as the fit moving, so it is checked rather than trusted to the
    # manifest. Checked WITHIN a unit: holding out whole problems sets aside a
    # different number of rows than holding out rows does, by construction, so
    # the two units are never compared to each other and never pooled.
    draws = {rec["metrics"].get("split_seed") for rec in arms.values()}
    require(len(draws) == 1 and None not in draws,
            f"the arms hold aside {len(draws)} different draws ({draws}) — this "
            f"panel's whole design is one pinned draw, and without it no "
            f"between-run figure here means what it says")

    con = sqlite3.connect(f"file:{DB_SQLITE}?mode=ro", uri=True)
    try:
        now = int(con.execute(
            "SELECT MAX(id) FROM tsumego_reports").fetchone()[0])
    finally:
        con.close()
    require(base["db_max_id"] == now,
            f"measured at attempt-log frontier {base['db_max_id']}, the log now "
            f"ends at {now} — re-run the panel")

    by_unit = {}
    for arm, rec in arms.items():
        sched = rec["metrics"].get("lr_schedule")
        require(sched in SCHEDULES,
                f"{arm} records schedule {sched!r}, which this producer does "
                f"not read")
        unit = rec["config"].get("stop_unit", "row")
        key = (sched, int(rec["metrics"]["epochs"]))
        by_unit.setdefault(unit, {}).setdefault(key, []).append((arm, rec))
    for unit, groups in by_unit.items():
        for (sched, budget), group in groups.items():
            require(len(group) >= 2,
                    f"{sched}@{budget} has {len(group)} arm(s) on the {unit} "
                    f"unit — a spread between runs needs at least two, and "
                    f"every figure here is read against one")
        rows = {rec["metrics"]["stop_rows"]
                for group in groups.values() for _, rec in group}
        require(len(rows) == 1,
                f"the {unit}-unit arms hold aside different row counts ({rows}) "
                f"at one pinned draw — they are not scored on the same rows")
    require("problem" in by_unit,
            "no arm holds out whole PROBLEMS. The level cannot be judged "
            "without them: a held-out row shares its users and its problems "
            "with training, so a decay that stops the fit sharpening on seen "
            "material looks costly there whether or not it gave up anything "
            "that generalizes")
    # The panel's `pinpca` and `pcaonly` arms decompose what a seed re-rolls
    # (feature basis against initialization and batch order). They are constant
    # row-unit runs like the other row arms, so they enter the within-run band
    # as further samples of it and nothing else — the level comparison is
    # problem-unit only, and the decomposition is not a schedule question.
    return by_unit


def lr_integral(metrics):
    """The learning-rate integral an arm delivered, in constant-rate epochs.

    Recorded by the trainer, and DERIVED for arms that predate the metric —
    exactly, not approximately: the schedule is a closed form of the budget with
    nothing fitted in it, so recomputing from the recorded schedule and epoch
    count reproduces what the run did. Re-training arms to write down a number
    already implied by two fields they carry would be waste, not rigour.
    """
    recorded = metrics.get("lr_integral_epochs")
    if recorded is not None:
        return float(recorded)
    epochs = int(metrics["epochs"])
    sched = metrics.get("lr_schedule", "constant")
    if sched == "constant":
        return float(epochs)
    require(sched == "cosine", f"cannot derive the integral for schedule "
                              f"{sched!r} — only the closed-form ones")
    return float(sum(0.5 * (1.0 + math.cos(math.pi * ep / max(epochs - 1, 1)))
                     for ep in range(epochs)))


def level(metrics):
    """Where a run ENDED: the mean held-out score over its last checkpoints. See
    the module docstring for why this window and not the closing third."""
    trace = [r["stop_bce"] for r in metrics["trace"]]
    n = max(1, round(LEVEL_TAIL_FRAC * len(trace)))
    require(len(trace) > n,
            f"an arm's trace holds {len(trace)} checkpoints — too few to read a "
            f"terminal level off")
    return statistics.fmean(trace[-n:])


def at_fraction(metrics, frac):
    """The single checkpoint nearest a given fraction of the arm's budget — one
    epoch's score, deliberately not averaged, because the question it answers is
    what a run would have shipped had it been cut there."""
    target = frac * int(metrics["epochs"])
    return min(metrics["trace"], key=lambda r: abs(r["epoch"] - target))


def summarize(group):
    """One configuration: the arms, their levels, and the spread between them."""
    levels = {arm: level(rec["metrics"]) for arm, rec in group}
    work = {round(rec["metrics"]["lr_integral_epochs"]) for _, rec in group}
    require(len(work) == 1,
            f"the arms {sorted(levels)} delivered different learning-rate "
            f"integrals {sorted(work)} — they are not one configuration")
    by_seed = {}
    for arm, rec in group:
        seed = rec["config"].get("seed", 0)
        require(seed not in by_seed,
                f"two arms of one configuration run seed {seed} — a paired "
                f"contrast needs one arm per seed")
        by_seed[seed] = levels[arm]
    return {
        "arms": sorted(levels),
        "n": len(levels),
        "by_seed": by_seed,
        "epochs": {rec["metrics"]["epochs"] for _, rec in group}.pop(),
        "work": work.pop(),
        "levels": list(levels.values()),
        "level": statistics.fmean(levels.values()),
        "sd_mnat": 1e3 * statistics.stdev(levels.values()),
        "elapsed_s": statistics.median(rec["metrics"]["elapsed_s"]
                                       for _, rec in group),
        "max_climb_mnat": max(
            1e3 * (level(rec["metrics"])
                   - min(r["stop_bce"] for r in rec["metrics"]["trace"]))
            for _, rec in group),
        "epoch_draw_mnat": statistics.fmean(
            1e3 * (at_fraction(rec["metrics"], EPOCH_DRAW_FRAC)["stop_bce"]
                   - level(rec["metrics"]))
            for _, rec in group),
    }


def band(group):
    """The within-run wander band the row arms report: peak-to-peak of the
    held-out score over the closing third of the budget, averaged over runs."""
    out = []
    for _, rec in group:
        metrics = rec["metrics"]
        floor_epoch = BAND_FRAC * int(metrics["epochs"])
        tail = [r["stop_bce"] for r in metrics["trace"]
                if r["epoch"] >= floor_epoch]
        require(len(tail) > 1,
                f"an arm carries no closing-third window past epoch "
                f"{floor_epoch:.0f}")
        out.append(1e3 * (max(tail) - min(tail)))
    return statistics.fmean(out)


def shipped_budget():
    """The budget production ships, from the trainer itself — never restated
    here. The schedule is checked with it: this producer reads a cosine panel,
    so a production move off the decay makes every figure below the wrong
    comparison and has to fail rather than quietly measure the retired one."""
    from pipeline.train_mirt import EPOCHS, LR_SCHEDULE
    require(LR_SCHEDULE == "cosine",
            f"production now ships the {LR_SCHEDULE!r} schedule; this panel "
            f"measures the cosine decay against the constant rate and cannot "
            f"speak for a third one")
    return int(EPOCHS)


def pooled_sd(groups):
    """Run-to-run sd pooled over several configurations: residuals about each
    configuration's OWN mean, so a level difference between budgets never enters
    the spread. df = sum(n - 1)."""
    ss = sum((x - g["level"]) ** 2 for g in groups for x in g["levels"])
    df = sum(g["n"] - 1 for g in groups)
    require(df > 0, "no residual degrees of freedom to pool a spread over")
    return 1e3 * math.sqrt(ss / df), df


def measure():
    by_unit = load_panel()
    prob = {k: summarize(g) for k, g in by_unit["problem"].items()}
    ships = shipped_budget()

    const_budgets = sorted(b for s, b in prob if s == "constant")
    require(const_budgets, "the panel has no constant-schedule arm on the "
                           "problem unit — nothing to compare the decay to")
    baseline_budget = min(const_budgets)
    baseline = prob[("constant", baseline_budget)]

    # The constant schedule run to the SHIPPING budget separates the two things
    # the change moved: without it, a decayed arm that beats the baseline has
    # both a different schedule and a longer budget and the win cannot be
    # attributed to either.
    require(("constant", ships) in prob,
            f"the panel has no constant-schedule arm at {ships} epochs — with "
            f"the schedule and the budget both moving at once, neither can be "
            f"credited for what the shipping arm does")
    baseline_long = prob[("constant", ships)]

    cosine_budgets = sorted(b for s, b in prob if s == "cosine")
    require(ships in cosine_budgets,
            f"the panel does not contain the shipping configuration: production "
            f"trains {ships} cosine epochs and the problem-unit cosine arms run "
            f"{cosine_budgets}")
    shipped = prob[("cosine", ships)]

    # THE BUDGET SWEEP: every cosine budget above the matched-epochs one. The
    # shipping budget has to sit inside it with budgets on BOTH sides, or the
    # sweep says nothing about lengthening or shortening it.
    sweep_budgets = [b for b in cosine_budgets if b > baseline_budget]
    require(any(b > ships for b in sweep_budgets),
            f"no cosine budget above the shipping {ships} — the sweep cannot "
            f"say what lengthening the budget does")
    require(any(b < ships for b in sweep_budgets),
            f"no cosine budget between the matched-epochs {baseline_budget} and "
            f"the shipping {ships} — the sweep cannot say what shortening it "
            f"does")
    sweep = [prob[("cosine", b)] for b in sweep_budgets]
    seeds = sorted(shipped["by_seed"])
    for g in sweep:
        require(sorted(g["by_seed"]) == seeds,
                f"cosine@{g['epochs']} runs seeds {sorted(g['by_seed'])}, the "
                f"shipping budget {seeds} — the budgets are not paired")
    require(len(seeds) >= 2, "a paired contrast needs at least two seeds")

    from scipy import stats as scipy_stats
    contrasts = {}
    for g in sweep:
        if g is shipped:
            continue
        # positive = this budget predicts better than the shipping one
        gains = [1e3 * (shipped["by_seed"][s] - g["by_seed"][s]) for s in seeds]
        t = scipy_stats.ttest_1samp(gains, 0.0)
        contrasts[g["epochs"]] = {
            "gains": gains,
            "gain": statistics.fmean(gains),
            "p": float(t.pvalue),
            "better": sum(x > 0 for x in gains),
        }
    best_budget = max(contrasts, key=lambda b: contrasts[b]["gain"])

    # Two-way additive analysis, budget x seed: the budget effect against the
    # residual once each seed's offset is removed — the run-to-run spread the
    # paired contrasts are read against.
    nb, ns = len(sweep), len(seeds)
    grid = [[1e3 * g["by_seed"][s] for s in seeds] for g in sweep]
    grand = statistics.fmean(x for row in grid for x in row)
    b_mean = [statistics.fmean(row) for row in grid]
    s_mean = [statistics.fmean(grid[i][j] for i in range(nb))
              for j in range(ns)]
    ss_b = ns * sum((m - grand) ** 2 for m in b_mean)
    ss_r = sum((grid[i][j] - b_mean[i] - s_mean[j] + grand) ** 2
               for i in range(nb) for j in range(ns))
    df_b, df_r = nb - 1, (nb - 1) * (ns - 1)
    resid_sd = math.sqrt(ss_r / df_r)
    budget_f = (ss_b / df_b) / (ss_r / df_r)
    budget_p = float(scipy_stats.f.sf(budget_f, df_b, df_r))

    window_sd, window_df = pooled_sd(sweep)
    window_level = statistics.fmean(x for g in sweep for x in g["levels"])
    f_stat = (baseline["sd_mnat"] / window_sd) ** 2
    f_p = float(scipy_stats.f.sf(f_stat, baseline["n"] - 1, window_df))

    rowu = by_unit.get("row", {})
    row_const = [k for k in rowu if k[0] == "constant"]
    require(len(row_const) == 1,
            f"the row unit carries constant arms at {sorted(b for _, b in row_const)} "
            f"epochs — the within-run band is reported for one configuration")
    row_cos = [b for s, b in rowu if s == "cosine"]
    require(row_cos, "the row unit carries no cosine arm — the within-run band "
                     "the decay is supposed to shrink has nothing to shrink from")
    row_cos_budget = ships if ships in row_cos else min(row_cos)

    return {
        "problem": prob,
        "baseline": baseline,
        "baseline_long": baseline_long,
        "baseline_budget": baseline_budget,
        "const_budgets": const_budgets,
        "cosine_budgets": cosine_budgets,
        "ships": ships,
        "shipped": shipped,
        "sweep": sweep,
        "seeds": seeds,
        "contrasts": contrasts,
        "best_budget": best_budget,
        "budget_range_mnat": max(b_mean) - min(b_mean),
        "resid_sd": resid_sd,
        "budget_f": budget_f,
        "budget_p": budget_p,
        "budget_df": (df_b, df_r),
        "window_level": window_level,
        "window_sd": window_sd,
        "window_df": window_df,
        "window_n": sum(g["n"] for g in sweep),
        "sd_ratio": baseline["sd_mnat"] / window_sd,
        "f_stat": f_stat,
        "f_p": f_p,
        "row_band_constant": band(rowu[row_const[0]]),
        "row_band_cosine": band(rowu[("cosine", row_cos_budget)]),
        "row_const_budget": row_const[0][1],
        "row_cos_budget": row_cos_budget,
    }


def figures():
    m = measure()
    base, ship, sweep = m["baseline"], m["shipped"], m["sweep"]
    best = m["contrasts"][m["best_budget"]]
    cos_note = ("at the shipping budget's own row-unit arms"
                if m["row_cos_budget"] == m["ships"] else
                f"at the {m['row_cos_budget']}-epoch row-unit arms, the only "
                f"cosine budget the row unit carries")
    return [
        Figure("schedule.constant_initializations", base["n"], "d",
               f"runs of the constant schedule at {m['baseline_budget']} "
               f"epochs behind the reference level, all on held-out problems at "
               f"one pinned draw, differing only in the seed"),
        Figure("schedule.constant_level_sd_mnat", base["sd_mnat"], ".1f",
               "run-to-run sd of that constant configuration's final level "
               "(mean of the last 2% of checkpoints) on held-out problems, "
               "millinats"),
        Figure("schedule.constant_epoch_draw_mnat", base["epoch_draw_mnat"],
               ".1f",
               "mean over those runs of (the single held-out score at 80% of "
               "the budget - the run's final level), millinats: how much what "
               "ships depends on where the budget happens to fall"),
        Figure("schedule.constant_long_level_cost_mnat",
               1e3 * (m["baseline_long"]["level"] - base["level"]), "+.1f",
               f"final level of the constant schedule run to {m['ships']} epochs "
               f"minus its own {m['baseline_budget']}-epoch level, held-out "
               f"problems, millinats — positive means the undecayed fit gets "
               f"worse when given the longer budget"),
        Figure("schedule.shipped_budget", m["ships"], "d",
               "the cosine epoch budget production trains, read from "
               "pipeline.train_mirt and required to be an arm of this panel"),
        Figure("schedule.shipped_level_cost_mnat",
               1e3 * (ship["level"] - base["level"]), "+.1f",
               "final level of the shipping cosine budget minus the constant "
               "baseline's, held-out problems, millinats — negative means the "
               "shipped fit generalizes better"),
        Figure("schedule.window_level_cost_mnat",
               1e3 * (m["window_level"] - base["level"]), "+.1f",
               "the same comparison pooled over every cosine budget in the "
               "budget sweep, millinats"),
        Figure("schedule.window_level_sd_mnat", m["window_sd"], ".1f",
               "run-to-run sd inside the budget sweep, pooled about each "
               "budget's own mean, millinats — the spread one run of the "
               "shipped schedule is read against"),
        Figure("schedule.sd_ratio", m["sd_ratio"], ".2f",
               "constant-schedule run-to-run sd over the sweep's, both on "
               "held-out problems: how much of the fit's wander the decay takes "
               "out of the RESULT rather than out of one run's tail"),
        Figure("schedule.sd_ratio_p", m["f_p"], ".2f",
               f"one-sided F-test p that the constant spread exceeds the "
               f"sweep's, at {base['n'] - 1} and {m['window_df']} degrees of "
               f"freedom — the honest reading of a variance ratio from this few "
               f"runs"),
        Figure("schedule.sweep_lo_budget", sweep[0]["epochs"], "d",
               "shortest cosine budget in the budget sweep — the sweep is every "
               "cosine budget above the matched-epochs one"),
        Figure("schedule.sweep_hi_budget", sweep[-1]["epochs"], "d",
               "longest cosine budget in the budget sweep"),
        Figure("schedule.sweep_hi_work_epochs", sweep[-1]["work"], ".0f",
               "that longest budget's learning-rate integral in constant-rate "
               "epochs — the optimization it delivered, not its epoch count"),
        Figure("schedule.sweep_seeds", len(m["seeds"]), "d",
               "seeds every budget of the sweep runs at, one pinned draw, so "
               "each budget is paired against the shipping one seed by seed"),
        Figure("schedule.budget_best_gain_mnat", best["gain"], "+.1f",
               "the LARGEST paired gain any swept budget has over the shipping "
               "one — shipping level minus that budget's, per seed, meaned — "
               "millinats; positive means some budget predicts held-out "
               "problems better than the one that ships"),
        Figure("schedule.budget_best_gain_budget", m["best_budget"], "d",
               "the budget that gain belongs to"),
        Figure("schedule.budget_best_gain_p", best["p"], ".2f",
               "two-sided paired t-test p for that gain"),
        Figure("schedule.budget_level_range_mnat", m["budget_range_mnat"],
               ".1f",
               "highest minus lowest budget mean across the sweep, held-out "
               "problems, millinats — how far apart the budgets land"),
        Figure("schedule.budget_resid_sd_mnat", m["resid_sd"], ".1f",
               "run-to-run residual sd of the sweep once each budget's and each "
               "seed's own offset is removed (two-way additive analysis), "
               "millinats — the noise the budget differences are set against"),
        Figure("schedule.budget_effect_p", m["budget_p"], ".2f",
               f"F-test p of the budget effect in that two-way analysis, at "
               f"{m['budget_df'][0]} and {m['budget_df'][1]} degrees of freedom "
               f"— above the flatness level means the budgets do not separate"),
        Figure("schedule.budget_flat", 1 if m["budget_p"] > FLAT_P else 0, "d",
               f"1 when the budget effect's p exceeds {FLAT_P} — the held-out "
               f"level is flat across the sweep within the run-to-run spread "
               f"and the shipping budget is kept rather than selected by it; 0 "
               f"when the budgets separate. An indicator for a fig-guard, not "
               f"a span"),
        Figure("schedule.shipped_work_epochs", ship["work"], ".0f",
               "the shipping budget's learning-rate integral in constant-rate "
               "epochs"),
        Figure("schedule.wall_clock_ratio",
               ship["elapsed_s"] / base["elapsed_s"], ".2f",
               "median wall clock of the shipping cosine arms over the constant "
               "baseline's — arms shared a GPU pool, so this tracks the budget "
               "ratio rather than timing a run"),
        Figure("schedule.within_run_range_constant_mnat",
               m["row_band_constant"], ".1f",
               "the band a run wanders inside at its end under a CONSTANT "
               "rate: peak-to-peak of its held-out-ROW score over the last "
               "third of the budget, millinats, averaged over runs"),
        Figure("schedule.within_run_range_cosine_mnat", m["row_band_cosine"],
               ".1f",
               f"the same band under the cosine decay to zero, {cos_note} — far "
               f"narrower almost by construction, since a rate going to zero "
               f"stops moving the parameters, which is why it settles nothing "
               f"on its own"),
        Figure("schedule.budgets_swept", len(m["cosine_budgets"]), "d",
               "distinct cosine epoch budgets the panel runs on the held-out "
               "problem unit, each with its own replicated arms — a shorter "
               "cosine run is not a prefix of a longer one, so every point is "
               "its own fit"),
    ]


def main():
    m = measure()
    base, ship = m["baseline"], m["shipped"]
    sweep_budgets = [g["epochs"] for g in m["sweep"]]

    print("\n=== held-out PROBLEMS — the unit the level is judged on ===")
    print(f"level = mean held-out score over the last {LEVEL_TAIL_FRAC:.0%} of "
          f"each run's own checkpoints (what ships is the final epoch)")
    print(f"{'schedule':<10}{'budget':>8}{'n':>4}{'work':>7}{'level':>10}"
          f"{'sd':>7}{'vs base':>9}   role")
    for sched in SCHEDULES:
        for budget in sorted(b for s, b in m["problem"] if s == sched):
            g = m["problem"][(sched, budget)]
            role = []
            if g is base:
                role.append("baseline")
            if g is ship:
                role.append("SHIPS")
            if budget in sweep_budgets and sched == "cosine":
                role.append("sweep")
            print(f"{sched:<10}{budget:>8}{g['n']:>4}{g['work']:>7}"
                  f"{g['level']:>10.5f}{g['sd_mnat']:>7.2f}"
                  f"{1e3 * (g['level'] - base['level']):>+9.2f}   "
                  f"{'/'.join(role)}")
    print("  work = learning-rate integral in constant-rate epochs; a cosine to "
          "zero delivers about\n  half its epoch count, so equal epochs is NOT "
          "equal optimization. sd and 'vs base' are millinats.")

    print(f"\n=== the budget sweep, paired against the shipping {m['ships']} "
          f"(seeds {m['seeds']}) ===")
    print(f"{'budget':>8}{'work':>7}  {'per-seed gain (mnat)':<26}{'mean':>7}"
          f"{'p':>7}{'better':>8}")
    for g in m["sweep"]:
        if g is ship:
            print(f"{g['epochs']:>8}{g['work']:>7}  {'(ships)':<26}")
            continue
        c = m["contrasts"][g["epochs"]]
        per = " ".join(f"{x:+.2f}" for x in c["gains"])
        print(f"{g['epochs']:>8}{g['work']:>7}  {per:<26}{c['gain']:>+7.2f}"
              f"{c['p']:>7.3f}{c['better']:>5}/{len(m['seeds'])}")
    print("  gain = shipping level minus this budget's on the same seed; "
          "positive = this budget is better")
    print(f"{'quantity':<38}{'value':>16}")
    for label, value in (
            ("largest gain over the shipping budget",
             f"{m['contrasts'][m['best_budget']]['gain']:+.2f} mnat "
             f"@{m['best_budget']}"),
            ("range of budget means", f"{m['budget_range_mnat']:.2f} mnat"),
            ("two-way residual sd", f"{m['resid_sd']:.2f} mnat"),
            ("budget effect",
             f"F={m['budget_f']:.2f}, p={m['budget_p']:.3f} "
             f"(df {m['budget_df'][0]},{m['budget_df'][1]})"),
            ("flat within the run-to-run spread",
             "YES" if m["budget_p"] > FLAT_P else "NO"),
            (f"sweep {sweep_budgets[0]}..{sweep_budgets[-1]}, runs",
             f"{m['window_n']:d}"),
            (f"pooled level vs constant@{m['baseline_budget']}",
             f"{1e3 * (m['window_level'] - base['level']):+.2f} mnat"),
            ("pooled run-to-run sd",
             f"{m['window_sd']:.2f} mnat (df {m['window_df']})"),
            (f"constant@{m['baseline_budget']} run-to-run sd",
             f"{base['sd_mnat']:.2f} mnat (df {base['n'] - 1})"),
            ("sd ratio constant/sweep", f"{m['sd_ratio']:.2f}"),
            ("one-sided F-test", f"F={m['f_stat']:.2f}, p={m['f_p']:.3f}"),
            ("shipping budget wall clock",
             f"{ship['elapsed_s'] / base['elapsed_s']:.2f}x the baseline"),
            (f"constant@{m['ships']} vs constant@{m['baseline_budget']}",
             f"{1e3 * (m['baseline_long']['level'] - base['level']):+.2f} mnat"),
    ):
        print(f"{label:<38}{value:>16}")

    print(f"\n=== held-out ROWS — the trainer's own convergence signal ===")
    print(f"{'schedule':<10}{'budget':>8}{'closing-third p2p':>20}")
    print(f"{'constant':<10}{m['row_const_budget']:>8}"
          f"{m['row_band_constant']:>20.2f}")
    print(f"{'cosine':<10}{m['row_cos_budget']:>8}"
          f"{m['row_band_cosine']:>20.2f}")
    print("  peak-to-peak of one run's held-out-row score over the closing "
          "third, millinats, averaged\n  over runs. This is the band a patience "
          "rule would be selecting an epoch out of.")
    print(f"\n  a constant run's own end wanders "
          f"{m['row_band_constant'] / m['row_band_cosine']:.1f}x wider than a "
          f"decayed one's, but what licenses the\n  budget decision is the "
          f"PROBLEM-unit sweep above, read for whether the level depends on the "
          f"budget at all.")


if __name__ == "__main__":
    main()
