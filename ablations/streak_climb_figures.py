"""How fast a new account's shown rank climbs on a winning streak, up to 5 kyu.

A brand-new account starts at the population prior, and every correct answer
both moves the estimate and lets the serve draw reach further up (the serve gap
grows with an unbroken record). This producer puts a number on how fast that
goes: a simulated player with an empty history answers EVERY served problem
correctly, ranked by the shipped estimator and served by the shipped slot draw
(`ablations/streak_climb.mjs` runs the client modules under node), and the win
at which the SHOWN rank first reaches the 5-kyu band's lower edge is read off,
with the ranks gained per win on the way and how far above the shown rank the
problem served at that win sits. The target stops at 5 kyu on purpose: past it
an unbroken streak is served problems far above every player, where a real
player's streak ends, so a longer climb describes the serve cap rather than a
plausible account. The only randomness is the serve draw, so each seed is one
account; the figures are medians over seeds on both board sizes pooled.

    ./.venv/bin/python3 -m ablations.streak_climb_figures
"""

import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from ablations._figures import AblationError, Figure, require  # noqa: E402
from ablations.client_estimator_figures import load_corpus, PWA_ROOT  # noqa: E402
from ablations.serve_loop_figures import _info_top_fraction  # noqa: E402

TIER = "about"   # seconds of CPU under node
HELPER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "streak_climb.mjs")

SEED = 20261127
POOL_SIZE = 50          # the same pool the serve-loop producer mirrors
BOARD_SIZES = (9, 13)
SEEDS = 16              # accounts per board size
HORIZON = 400           # wins simulated at most; every target must be reached inside it
# Target bands by their lower edge on the internal scale (0 = the 1k/1d boundary,
# integers are band edges): 5k = [-5, -4).
TARGETS = {"5k": -5.0}


def _js_key(x):
    # String(x) in JS: an integral float prints without its ".0".
    return str(int(x)) if float(x).is_integer() else repr(x)


def run_helper(seeds=SEEDS):
    node = shutil.which("node")
    require(node is not None, "no `node` on PATH — the client modules run under node")
    require(os.path.exists(HELPER), f"no {HELPER}")
    corpus = load_corpus()
    K = corpus["K"]
    n = corpus["rating"].size
    packed = np.zeros(n, dtype=[("rating", "<f4"), ("slope", "<f4"), ("floor", "<f4"),
                                ("size", "u1"), ("emb", "<f4", (K,))])
    require(packed.dtype.itemsize == 13 + 4 * K, "the corpus record is not 13+4K bytes")
    for col in ("rating", "slope", "floor", "size", "emb"):
        packed[col] = corpus[col]
    with tempfile.TemporaryDirectory(prefix="streak-climb-") as tmp:
        problems_path = os.path.join(tmp, "problems.bin")
        packed.tofile(problems_path)
        payload_path = os.path.join(tmp, "payload.json")
        with open(payload_path, "w") as f:
            json.dump({
                "pwa_root": PWA_ROOT + os.sep, "problems_path": problems_path,
                "seed": SEED, "K": K, "board_sizes": list(BOARD_SIZES),
                "pool_size": POOL_SIZE, "info_top_fraction": _info_top_fraction(),
                "sim": {"sizes": list(BOARD_SIZES), "seeds": seeds,
                        "horizon": HORIZON, "targets": list(TARGETS.values())},
            }, f)
        proc = subprocess.run([node, HELPER, payload_path], cwd=PROJECT_ROOT,
                              capture_output=True, text=True)
    require(proc.returncode == 0, f"streak_climb.mjs failed ({proc.returncode}):\n"
                                  f"{proc.stderr.strip()}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise AblationError(f"streak_climb.mjs wrote no JSON: {e}") from None


def measure(out=None):
    out = out or run_helper()
    runs = out["runs"]
    require(len(runs) == SEEDS * len(BOARD_SIZES), "the helper dropped accounts")
    cold = {r["cold_display"] for r in runs}
    require(len(cold) == 1, "accounts started from different cold-start ranks")
    res = {"cold_display": cold.pop(), "per": {}}
    for name, edge in TARGETS.items():
        wins = [r["reached"][_js_key(edge)] for r in runs]
        require(all(w is not None for w in wins),
                f"{sum(w is None for w in wins)} accounts never reached {name} in "
                f"{HORIZON} straight wins")
        require(res["cold_display"] < edge, f"a new account already shows {name}")
        by_size = {s: statistics.median(r["reached"][_js_key(edge)]
                                        for r in runs if r["size"] == s)
                   for s in BOARD_SIZES}
        shown = [r["trace"][w - 1][1] for r, w in zip(runs, wins)]
        served = [r["trace"][w - 1][2] for r, w in zip(runs, wins)]
        res["per"][name] = {"median": statistics.median(wins), "lo": min(wins),
                            "hi": max(wins), "by_size": by_size,
                            "ranks_per_win": statistics.median(
                                (sh - res["cold_display"]) / w for sh, w in zip(shown, wins)),
                            "served_gap": statistics.median(
                                sv - sh for sv, sh in zip(served, shown))}
    return res


def figures(out=None):
    m = measure(out)
    figs = [
        Figure("streak.accounts", SEEDS * len(BOARD_SIZES), "d",
               "simulated new accounts, every answer correct, split evenly over "
               "the two board sizes"),
        Figure("streak.start_kyu", math.floor(-m["cold_display"]) + 1
               if m["cold_display"] < 0 else 0, "d",
               "the kyu band a brand-new account is shown in (its cold-start "
               "shown rank, as a kyu number)"),
    ]
    for name, c in m["per"].items():
        figs += [
            Figure(f"streak.wins_{name}", c["median"], ".0f",
                   f"consecutive correct answers from an empty history until the "
                   f"shown rank first reaches {name}, median over the simulated "
                   f"accounts"),
            Figure(f"streak.wins_{name}_lo", c["lo"], "d",
                   f"the fewest of those accounts took to reach {name}"),
            Figure(f"streak.wins_{name}_hi", c["hi"], "d",
                   f"the most of those accounts took to reach {name}"),
            Figure(f"streak.ranks_per_win_{name}", c["ranks_per_win"], ".2f",
                   f"ranks the shown rank gains per win from the cold start to "
                   f"{name}, median over the accounts"),
            Figure(f"streak.served_gap_{name}", c["served_gap"], ".1f",
                   f"ranks the problem served at the win that reaches {name} sits "
                   f"above the shown rank, median over the accounts"),
        ]
    return figs


def main():
    m = measure()
    print(f"streak climb: {SEEDS} accounts per board size, every answer correct; "
          f"a new account shows {m['cold_display']:+.2f} on the internal scale\n")
    print(f"{'target':<7}{'median':>8}{'range':>10}" + "".join(f"{f'{s}x{s}':>8}" for s in BOARD_SIZES)
          + f"{'ranks/win':>11}{'served +':>10}")
    for name, c in m["per"].items():
        print(f"{name:<7}{c['median']:>8.0f}{c['lo']:>5}–{c['hi']:<4}"
              + "".join(f"{c['by_size'][s]:>8.0f}" for s in BOARD_SIZES)
              + f"{c['ranks_per_win']:>11.2f}{c['served_gap']:>10.1f}")


if __name__ == "__main__":
    main()
