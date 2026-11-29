// js/population-constants.js
//
// Loads the fitted population model constants (pwa/tsumegos/population_constants.json,
// produced by pipeline.fit_population_constants and shipped by package_for_pwa) and
// applies them: the retention constants in recall-model.js (KAPPA/Z0/GROWTH/LN_C_PRIOR) and
// the time/review benefit biases the pace readings recenter by. Board-independent — one
// blob for both sizes.
//
// MANDATORY, NO fallback: these constants back the recall scheduler and the pace
// readings, and the modules carry no baked defaults. They are inlined into the bundle
// at build time (the import below) rather than fetched, so they are present the
// instant the app boots — no runtime fetch, no precache, no eviction/offline path
// that could fail. main.js still null-guards against a malformed packaged file.

import { applyRetentionConstants, setTimeBias } from './recall-model.js';
import { creditAttempts, windowTimeDeltaRating } from '../shared/rank-window.js';
import { flattenAttempts, curveForSize } from './rank-decomposition.js';
// Baked at build time from the pipeline's output (pwa/tsumegos/population_constants.json).
import POPULATION_CONSTANTS from '../tsumegos/population_constants.json';

let _loaded = null;

export function getPopulationConstants() {
    return _loaded;
}

// Apply the inlined constants (idempotent: memoized after the first call). The
// applyRetentionConstants / setTimeBias side effects must still run, so this is a
// function rather than module-top-level work — main.js calls it during boot.
export function loadPopulationConstants() {
    if (_loaded) return _loaded;
    const c = POPULATION_CONSTANTS;
    applyRetentionConstants(c.retention);   // throws on a bad/missing field
    // No weakness-centre assertion: the motif readings (motif-stats.js) are
    // computed from the user's own attempts against their own neutral point — 0
    // ranks for the strength reading, a 50/50 split of their own errors for the
    // tendency one — so there is no population centre to ship, validate, or get
    // wrong. weakness_axis_lambda / weakness_contrast_mean / weakness_axis_mean
    // may still be present in an older packaged blob; nothing reads them.
    setTimeBias({ timePerMin: c.time_bias_per_min, reviewPerMin: c.review_bias_per_min });
    _loaded = c;
    return c;
}

// --- Time-adjusted rank --------------------------------------------------
// Practice here is untimed, but server ranks reflect timed play, so a slow
// solver's untimed rank overstates their timed strength. The correction is the
// TIME CREDIT (pwa/shared/time-credit.js): each attempt in the rank window is
// scored against the clock — a win slower than the population's typical time on a
// problem of that rating counts for less than a win, a loss faster than it for more
// than a loss — and the rank is read off those credits instead of the plain
// outcomes. Its constants (`time_adjust`: the strength, the cap on a recorded time,
// the clock) are PRODUCED by pipeline.map_rating_to_rank, fitted against the
// declared ranks with the rating→rank curve, and read through into the population
// constants. Shared by the rank-translation modal (rank-translation.js) and, as a
// series, the Rank-tab chart (windowTimeDeltaRatingSeries) so the adjustment is
// defined in exactly ONE place: creditAttempts + windowTimeDeltaRating in
// pwa/shared/rank-window.js, which the EGD-leaderboard Worker runs too.

// The time adjustment in RATING units for the live rank window: the window
// posterior over time-credited outcomes less the one over plain outcomes, read
// back through the curve, with the credit's typical shift (its centre) taken back
// out — so a player of typical pace is adjusted by nothing. Over the SAME flattened
// sample the rank fit uses —
// flattenAttempts (first-time only, curve-mapped, date-ascending), each attempt's
// solve time taken from its own `.src` — so the adjustment and the rank it adjusts
// are over the exact same weighted window, never a mismatch. 0 for a history with
// no recorded times; null only when no usable constants shipped — callers then
// show the raw, unadjusted rank. Apply the returned delta to an internal rank index
// via rankAfterRatingDelta.
export function timeAdjustDeltaRating(history) {
    const flat = flattenAttempts(history);
    const credit = creditAttempts(flat, flat.map(f => f.src?.timeTaken));
    const curve = curveForSize(9);   // one shared curve, written to both size keys
    if (!credit || !curve) return null;
    return windowTimeDeltaRating(credit, curve);
}
