"""Time-credit twins: the clock and one attempt's credit.

  clock_log10_min, time_credit   utils/rating/time_credit.py
  clockLog10Min, timeCredit      pwa/shared/time-credit.js

The mapping rates its anchors on the Python half and the client and the leaderboard
Worker rate a player on the JS half, so a disagreement would put a player's server
ranks on a different rule than the curve they are read off. Both evaluate the same
formula through different pow/log10 implementations and interpolation orders, so the
values compare to 1e-12; an untimed attempt and a win or loss on the far side of the
clock yield the plain outcome exactly.
"""

import math
import random

from utils.rating.time_credit import clock_log10_min, fit_clock, time_credit

TIME_CREDIT = "pwa/shared/time-credit.js"


def _blocks():
    """Time-adjust blocks shaped like the shipped one: a few to a few dozen clock
    knots, strengths from none to several times the fitted one."""
    rng = random.Random(23)
    blocks = []
    for _ in range(12):
        n = rng.randint(2, 40)
        ratings = sorted(rng.sample(range(-3000, 5000), n))
        blocks.append({
            "beta": rng.choice([0.0, 0.05, 0.0775, 0.2, 0.6]),
            "cap_ms": rng.choice([60000, 180000, 600000]),
            "center": -rng.uniform(0.0, 0.3),
            "clock": {"ratings": [r / 1000 for r in ratings],
                      "log10_min": [rng.uniform(-1.3, 0.0) for _ in range(n)]},
        })
    return blocks


def _attempts(block, rng):
    xs = block["clock"]["ratings"]
    ratings = list(xs) + [rng.uniform(xs[0] - 2, xs[-1] + 2) for _ in range(12)]
    times = [None, math.nan, 0.0, -5.0, 1.0, 900.0, 6000.0, 20000.0, 60000.0,
             179999.0, 180000.0, 180001.0, 3.6e6, 1.5e9]
    times += [10 ** rng.uniform(2.5, 6.5) for _ in range(8)]
    return [(s, t, r) for r in ratings for t in times for s in (0, 1)]


def test_clock_agrees(js):
    rng = random.Random(3)
    calls, expected = [], []
    for block in _blocks():
        xs = block["clock"]["ratings"]
        for r in list(xs) + [rng.uniform(xs[0] - 2, xs[-1] + 2) for _ in range(30)]:
            calls.append((TIME_CREDIT, "clockLog10Min", [r, block["clock"]]))
            expected.append(float(clock_log10_min(r, block["clock"])))
    got = js.run(calls)
    assert all(math.isclose(g, e, rel_tol=1e-12, abs_tol=1e-12)
               for g, e in zip(got, expected))


def test_time_credit_agrees(js):
    rng = random.Random(5)
    calls, expected = [], []
    for block in _blocks():
        for s, t, r in _attempts(block, rng):
            calls.append((TIME_CREDIT, "timeCredit", [s, t, r, block]))
            expected.append(time_credit(s, t, r, block))
    got = js.run(calls)
    assert len(got) == len(expected)
    for g, e, (_, _, args) in zip(got, expected, calls):
        assert 0.0 <= g <= 1.0, args
        if e in (0.0, 1.0):
            assert g == e, args            # a plain outcome is exact, never nearly so
        else:
            assert math.isclose(g, e, rel_tol=1e-12, abs_tol=1e-12), args


def test_credit_is_the_rule():
    """The rule itself, on the Python half the twin is held to: a win at the clock
    is whole, a win ten times slower is 10^-beta, a loss ten times faster is
    1 - 10^-beta, and the cap bounds how slow a win can count."""
    block = {"beta": 0.1, "cap_ms": 180000, "center": 0.0,
             "clock": {"ratings": [0.0, 1.0], "log10_min": [-1.0, -1.0]}}   # a 6 s clock
    assert time_credit(1, 6000.0, 0.5, block) == 1.0
    assert time_credit(0, 6000.0, 0.5, block) == 0.0
    assert math.isclose(time_credit(1, 60000.0, 0.5, block), 10 ** -0.1)
    assert math.isclose(time_credit(0, 600.0, 0.5, block), 1 - 10 ** -0.1)
    assert time_credit(1, 600.0, 0.5, block) == 1.0        # a fast win is just a win
    assert time_credit(0, 60000.0, 0.5, block) == 0.0      # a slow loss is just a loss
    assert time_credit(1, 1.8e9, 0.5, block) == time_credit(1, 180000.0, 0.5, block)
    assert time_credit(1, None, 0.5, block) == 1.0


def test_fit_clock_is_binned_mean_log_time():
    rng = random.Random(11)
    ratings = [rng.uniform(-1, 4) for _ in range(4000)]
    times = [10 ** rng.uniform(3, 6) for _ in ratings]
    clock = fit_clock(ratings, times, cap_ms=180000, bins=10)
    assert len(clock["ratings"]) == 10
    assert all(b > a for a, b in zip(clock["ratings"], clock["ratings"][1:]))
    lt = [math.log10(min(t, 180000) / 60000) for t in times]
    assert min(lt) <= min(clock["log10_min"]) and max(clock["log10_min"]) <= max(lt)
