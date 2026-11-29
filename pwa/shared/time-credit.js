// pwa/shared/time-credit.js
//
// The time credit: an attempt's outcome scored against the clock. Practice here is
// untimed, and a rank is earned under one, so an attempt counts for less than a plain
// win when it was won slowly, and for more than a plain loss when it was lost
// quickly — both measured against the CLOCK, the population's typical time on a
// problem of that rating:
//
//   z    = log10(minutes taken, capped) − clock(problem rating)
//   win  : 10^(−beta·z) when z > 0, else 1     (a win slower than the clock is partial)
//   loss : 1 − 10^(beta·z) when z < 0, else 0  (a loss faster than the clock had time left)
//
// One strength serves both halves; an attempt with no recorded time keeps its plain
// outcome. `timeAdjust` is population_constants.json's `time_adjust` block
// { beta, cap_ms, center, clock: { ratings, log10_min } }, fitted by
// pipeline.map_rating_to_rank against the declared ranks. `center` is not read here:
// it is the typical rating shift these credits cause, which whoever turns credits
// into a rating takes back out (rank-window.js windowTimeDeltaRating).
//
// TWIN of utils/rating/time_credit.py (tests/test_js_twins_time_credit.py holds the
// two to the same numbers). Pure and import-free, so the Worker, the client and a
// bare node all load it.

// Whether a `time_adjust` block is in the shipped shape. A block in any other shape
// (the retired slope-and-centre form included) is unusable, and a reader then shows
// the rank unadjusted rather than adjusting it by something else.
export function timeAdjustUsable(ta) {
    const c = ta && ta.clock;
    return !!(ta && Number.isFinite(ta.beta) && ta.beta >= 0
        && Number.isFinite(ta.cap_ms) && ta.cap_ms > 0 && Number.isFinite(ta.center)
        && c && Array.isArray(c.ratings) && Array.isArray(c.log10_min)
        && c.ratings.length >= 2 && c.ratings.length === c.log10_min.length);
}

// The clock at `rating`: linear between knots, FLAT beyond the end knots — the
// typical time is not extrapolated past where it was measured (numpy.interp's rule,
// and deliberately not rank-math's interpExtrap, which extends the end slopes).
export function clockLog10Min(rating, clock) {
    const xs = clock.ratings, ys = clock.log10_min;
    const n = xs.length;
    if (rating <= xs[0]) return ys[0];
    if (rating >= xs[n - 1]) return ys[n - 1];
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        const mid = (lo + hi) >> 1;
        if (xs[mid] <= rating) lo = mid; else hi = mid;
    }
    return ys[lo] + (ys[hi] - ys[lo]) * (rating - xs[lo]) / (xs[hi] - xs[lo]);
}

// One attempt's credit in [0, 1]. `correct` is the plain outcome (truthy = solved),
// `timeMs` the recorded time (missing, non-finite or <= 0 = untimed), `rating` the
// problem's raw rating.
export function timeCredit(correct, timeMs, rating, timeAdjust) {
    const s = correct ? 1 : 0;
    if (!(Number.isFinite(timeMs) && timeMs > 0) || !Number.isFinite(rating)) return s;
    const z = Math.log10(Math.min(timeMs, timeAdjust.cap_ms) / 60000)
        - clockLog10Min(rating, timeAdjust.clock);
    if (s === 1) return z > 0 ? Math.pow(10, -timeAdjust.beta * z) : 1;
    return z < 0 ? 1 - Math.pow(10, timeAdjust.beta * z) : 0;
}
