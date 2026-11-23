#!/usr/bin/env python3
"""Move a panel measured under a retired baseline aside, so it can be re-measured.

    ./.venv/bin/python3 -m ablations.archive_panel barrier             # dry run
    ./.venv/bin/python3 -m ablations.archive_panel barrier lr --apply

A record run under a production baseline other than the current one is STALE
(`_figures.require_production_baseline`): its producer refuses it, and the pool
skips any arm that already has a record, so a stale panel left in place re-runs
nothing. Re-measuring therefore starts by moving `dev_runs/<panel>/` whole —
records, logs and artifact directories — to `dev_runs/<panel>.<regime>/`, where
<regime> names the baseline the records ran under: the budget and schedule, the
axis count and width, and every `train_mirt.run` default the records' revision
held at a value production no longer does (`7000cosine-k9w512-shallow_w0.3`).
Nothing is deleted, and an existing archive is never written into.

It refuses a panel holding any CURRENT record — archiving one throws away a
measurement of what ships — and a panel with an arm training now. It does not
look for an idle pool: a pool whose queue names the panel relaunches its arms
the moment the directory empties, with whatever code that pool loaded, so stop
or re-point any such pool before `--apply`.
"""

import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from ablations._figures import baseline_drift, require  # noqa: E402

DEV_RUNS = os.path.join(PROJECT_ROOT, "ablations", "dev_runs")


def _fmt(v):
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, float):
        return f"{v:g}"
    return str(v).replace("/", "_").replace(" ", "")


def archive_name(panel, records):
    """`<panel>.<regime>` for a set of stale records of one panel."""
    def one(key):
        vals = {_fmt(r["metrics"].get(key, r["pins"].get(key)))
                for r in records.values()}
        require(len(vals) == 1,
                f"{panel}'s records ran {key} = {sorted(vals)} — a panel that "
                f"straddles baselines cannot be named by one; split it by hand")
        return vals.pop()
    name = (f"{one('epochs')}{one('lr_schedule')}"
            f"-k{one('k_axes')}w{one('pca_dim')}")
    # The run() defaults the records' revision held differently, where every
    # record agrees on the value — that is the baseline they ran under.
    common = None
    for r in records.values():
        d = {k[len("run."):]: a for k, a, _ in baseline_drift(r)
             if k.startswith("run.") and a != "<absent>"}
        common = d if common is None else {
            k: v for k, v in common.items() if k in d and d[k] == v}
    for k, v in sorted((common or {}).items()):
        if k in ("epochs", "lr_schedule", "k_axes", "pca_dim"):
            continue
        name += f"-{k}{_fmt(v)}"
    return f"{panel}.{name}"


def load_records(panel_dir):
    out = {}
    for entry in sorted(os.listdir(panel_dir)):
        if not entry.endswith(".json"):
            continue
        with open(os.path.join(panel_dir, entry)) as f:
            rec = json.load(f)
        if isinstance(rec, dict) and {"config", "pins", "metrics"} <= set(rec):
            out[entry[:-len(".json")]] = rec
    return out


def stale_arms(panel):
    """Arms of `dev_runs/<panel>/` whose records ran under a baseline other
    than the production one. A pool must not add arms beside them: the panel
    would straddle two baselines, which its producer refuses."""
    src = os.path.join(DEV_RUNS, panel)
    if not os.path.isdir(src):
        return []
    return sorted(arm for arm, r in load_records(src).items()
                  if baseline_drift(r))


def plan(panel):
    """(source dir, archive dir, {arm: drift}) for one panel, or a hard failure
    naming why it cannot be archived."""
    from ablations.run_queue import live_arms
    src = os.path.join(DEV_RUNS, panel)
    require("." not in panel, f"{panel!r} is already an archive")
    require(os.path.isdir(src), f"no {src}")
    records = load_records(src)
    require(records, f"{src} holds no arm record — nothing to archive")
    drift = {arm: baseline_drift(r) for arm, r in records.items()}
    current = sorted(arm for arm, d in drift.items() if not d)
    require(not current,
            f"{panel} holds records that match the production baseline "
            f"({', '.join(current)}) — archiving them would discard a "
            f"measurement of what ships. Move the stale ones by hand.")
    running = sorted(arm for p, arm in live_arms() if p == panel)
    require(not running,
            f"{panel} has arms training now ({', '.join(running)}) — their "
            f"records would land in an emptied panel. Wait for them.")
    dst = os.path.join(DEV_RUNS, archive_name(panel, records))
    require(not os.path.exists(dst),
            f"{dst} exists — an archive is never written into; name this one "
            f"by hand")
    return src, dst, drift


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("panels", nargs="+")
    ap.add_argument("--apply", action="store_true",
                    help="move the directories (default: print the plan)")
    args = ap.parse_args(argv)
    plans = [plan(p) for p in args.panels]          # every check before any move
    for src, dst, drift in plans:
        knobs = sorted({k for d in drift.values() for k, _, _ in d})
        print(f"{os.path.relpath(src, PROJECT_ROOT)} -> "
              f"{os.path.relpath(dst, PROJECT_ROOT)}  ({len(drift)} records; "
              f"differs on {', '.join(knobs)})")
        if args.apply:
            os.rename(src, dst)
    if not args.apply:
        print("dry run — pass --apply to move")


if __name__ == "__main__":
    main()
