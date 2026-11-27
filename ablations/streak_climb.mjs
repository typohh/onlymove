// ablations/streak_climb.mjs
//
// The measurement half of `ablations/streak_climb_figures.py`: how many
// consecutive correct first-time answers carry a brand-new account's SHOWN rank
// to a given band, computed by RUNNING the shipped rank estimator and the shipped
// serve draw rather than restating them.
//
// Imported unmodified from the shipping tree:
//   pwa/shared/rank-window.js  windowMLE, seFloorAt, displayRankFor, serveGapCap,
//                              flattenAttempt, applyM, coldStartEstimate,
//                              SERVE_UCB_K, WIN_CAP
//   pwa/js/irt.js              anchorInfo (the per-problem information weight)
//   pwa/js/motif-readings.js   motifReadings, isFlagged (the serve flags)
//   pwa/js/math-utils.js       quantizeEmbedding (the stored-vector resolution)
//   pwa/js/constants.js        MODEL_INPUT_HISTORY_LENGTH
//
// MIRRORED, minimally, because their own modules reach app state — each the same
// mirror `ablations/serve_loop.mjs` carries and named there:
//   estimateFromWindow, rankConverged, problemInfoWeight, curveForSize,
//   flaggedMotifCategories (strength half), selectChallengeCandidate's pool and
//   slot draw.
//
// The player answers EVERY served problem correctly, starting from an empty
// history, so the only randomness is the serve draw (which slot, and which of the
// information slot's top fraction). Each seed is one such account; the producer
// reads, per target band, the win at which the shown rank first reaches the band's
// lower edge.
//
// Usage:  node ablations/streak_climb.mjs <payload.json>
// Every draw comes from a seeded PRNG, so two runs on one payload agree bit for bit.

import { register } from 'node:module';
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

register('./json_module_loader.mjs', import.meta.url);

const payload = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const PWA = payload.pwa_root;
const imp = (rel) => import(pathToFileURL(PWA + rel).href);

const { motifReadings, isFlagged } = await imp('js/motif-readings.js');
const {
    windowMLE, seFloorAt, displayRankFor, serveGapCap, flattenAttempt, applyM,
    coldStartEstimate, SERVE_UCB_K, WIN_CAP,
} = await imp('shared/rank-window.js');
const { anchorInfo } = await imp('js/irt.js');
const { quantizeEmbedding } = await imp('js/math-utils.js');
const { MODEL_INPUT_HISTORY_LENGTH } = await imp('js/constants.js');

const K = payload.K;
if (!Number.isInteger(K) || K <= 0) throw new Error('payload carries no axis count');

const CURVES = JSON.parse(readFileSync(PWA + 'tsumegos/rating_to_rank.json', 'utf8'));
function curveFor(size) {
    const m = CURVES[String(size)];
    return (m && Array.isArray(m.ratings) && Array.isArray(m.ranks) && m.ratings.length >= 2)
        ? m : null;
}

// One record per problem: <f4 rating <f4 slope <f4 floor u1 size, then K <f4 loadings.
const REC = 13 + 4 * K;
const raw = readFileSync(payload.problems_path);
const N = raw.length / REC;
if (!Number.isInteger(N)) throw new Error(`problems file is not a multiple of ${REC} bytes`);
const rating = new Float64Array(N), slope = new Float64Array(N), floor = new Float64Array(N);
const rank = new Float64Array(N), quality = new Float64Array(N);
const bsize = new Uint8Array(N);
const emb = [];
for (let i = 0; i < N; i++) {
    const o = i * REC;
    rating[i] = raw.readFloatLE(o);
    slope[i] = raw.readFloatLE(o + 4);
    floor[i] = raw.readFloatLE(o + 8);
    bsize[i] = raw[o + 12];
    const v = new Array(K);
    for (let k = 0; k < K; k++) v[k] = raw.readFloatLE(o + 13 + 4 * k);
    emb.push(quantizeEmbedding(v));
    rank[i] = applyM(rating[i], curveFor(bsize[i]));
    quality[i] = slope[i] * slope[i] * anchorInfo(floor[i]);
}

const BY_SIZE = new Map();
for (const s of payload.board_sizes) {
    const ix = [];
    for (let i = 0; i < N; i++) if (bsize[i] === s && Number.isFinite(rank[i])) ix.push(i);
    ix.sort((a, b) => rank[a] - rank[b]);
    BY_SIZE.set(s, { ix, rk: Float64Array.from(ix, (i) => rank[i]) });
}

function lowerBound(rk, x) {
    let lo = 0, hi = rk.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (rk[m] < x) lo = m + 1; else hi = m; }
    return lo;
}
function poolAt(size, x, excluded, k) {
    const { ix, rk } = BY_SIZE.get(size);
    let a = lowerBound(rk, x), b = a;
    const out = [];
    while (out.length < k && (a > 0 || b < rk.length)) {
        let t;
        if (a === 0) t = b++;
        else if (b === rk.length) t = --a;
        else t = (x - rk[a - 1] <= rk[b] - x) ? --a : b++;
        const gi = ix[t];
        if (!excluded.has(gi)) out.push(gi);
    }
    return out;
}

function rng32(seed) {
    let a = seed | 0;
    return function () {
        a = (a + 0x6D2B79F5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

// estimateFromWindow (rank-window.js), mirrored whole.
function estimate(flats) {
    const { R, se } = windowMLE(flats);
    const excess = Math.max(0, se - seFloorAt(R));
    const displayRank = displayRankFor(R, se);
    return {
        rank: R, se, displayRank,
        serveRank: Math.min(R + SERVE_UCB_K * excess, displayRank + serveGapCap(flats)),
    };
}
function converged(est) {
    const f = seFloorAt(est.rank);
    return Number.isFinite(est.se) && f > 0 && est.se < 2 * f;
}
function categories(readings) {
    const out = [];
    if (!readings) return out;
    for (const { k, strength } of readings) {
        if (strength && isFlagged(strength)) {
            out.push(strength.z < 0 ? { k, sign: 1 } : { k, sign: -1 });
        }
    }
    return out;
}
function serve(pool, cats, withInfo, rnd) {
    const slots = cats.length + (withInfo ? 1 : 0) + 1;
    const pick = Math.min(Math.floor(rnd() * slots), slots - 1);
    if (pick < cats.length) {
        const { k, sign } = cats[pick];
        let best = pool[0], bestScore = -Infinity;
        for (const g of pool) {
            const s = Math.max(sign * emb[g][k], 0);
            if (s > bestScore) { bestScore = s; best = g; }
        }
        return best;
    }
    if (withInfo && pick === cats.length) {
        const scored = pool.map((g) => [quality[g], g]).sort((a, b) => b[0] - a[0]);
        const n = Math.max(1, Math.ceil(scored.length * payload.info_top_fraction));
        return scored[Math.min(Math.floor(rnd() * n), n - 1)][1];
    }
    return pool[0];
}

function climb(size, seed, horizon, targets) {
    const rnd = rng32(seed);
    const history = [], flats = [], excluded = new Set();
    const reached = Object.fromEntries(targets.map((x) => [String(x), null]));
    const trace = [];
    const cold = coldStartEstimate();
    let est = cold;
    for (let t = 0; t < horizon; t++) {
        const readings = t > 0
            ? motifReadings(history, est.rank, K, curveFor, MODEL_INPUT_HISTORY_LENGTH) : null;
        const pool = poolAt(size, est.serveRank, excluded, payload.pool_size);
        const g = serve(pool, categories(readings), !converged(est), rnd);
        excluded.add(g);
        history.push({
            size, correct: true, isRepeat: false, linked: false,
            problemRating: rating[g], problemSlope: slope[g], problemFloor: floor[g],
            embedding: emb[g],
        });
        const f = flattenAttempt(rating[g], slope[g], floor[g], 1, curveFor(size));
        if (!f) throw new Error('flattenAttempt refused a shipped problem');
        flats.push(f);
        est = estimate(flats.slice(-WIN_CAP));
        const wins = t + 1;
        trace.push([wins, est.displayRank, rank[g]]);
        for (const x of targets) {
            if (reached[String(x)] === null && est.displayRank >= x) reached[String(x)] = wins;
        }
        if (targets.every((x) => reached[String(x)] !== null)) break;
    }
    return { reached, trace, cold_display: cold.displayRank };
}

const cfg = payload.sim;
const out = { rank_window: WIN_CAP, runs: [] };
for (const size of cfg.sizes) {
    for (let s = 0; s < cfg.seeds; s++) {
        out.runs.push({ size, seed: s,
                        ...climb(size, payload.seed + 7919 * s + 104729 * size,
                                 cfg.horizon, cfg.targets) });
    }
}
process.stdout.write(JSON.stringify(out) + '\n');
