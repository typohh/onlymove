// js/stats-rank-pane.js
//
// The Rank pane of the detailed-stats modal (stats-ui.js is the orchestrator):
// the rating-history chart with its server-translation dropdown and reactive
// current-rank readout, plus the rank-decomposition summary text. Both take the
// rank decomposition precomputed ONCE by showDetailedStats (no fallback here).

import { state } from './state.js';
import { getTerm } from './i18n.js';
import { evaluateAt, rankAfterRatingDelta, windowRankSeries, estimateWindowRank, windowTimeDeltaRatingSeries, skillTimeDeltaRatingSeries } from './rank-decomposition.js';
import { RANK_TRANSLATION_SERVERS, internalRankToServerRank } from './rank-translation.js';
import { rankToLabel, rankProgress } from '../shared/rank-math.js';
import {
    svgEl, makeChartSvg, hGridLine, buildLegend,
    hideOverlappingYTicks, observeResize,
    makeChartFrame, buildYAxis, buildPlotRow, chartViewBoxHeight,
} from './chart-svg.js';

// The scalar timeAdjustDeltaRating lives in population-constants.js (shared with the
// rank-translation modal). The Rank-tab chart's per-time adjustment is
// windowTimeDeltaRatingSeries (rank-decomposition.js) — the exact time counterpart of
// windowRankSeries, over the same positional window — so it matches the rank.

// The rank decomposition text (long-term skill + drift + session swing) and
// the relative 13x13 readout, built as part of the Rank tab pane
// (computeRankDecomposition is heavy, but the whole
// modal is constructed up front under the "constructing charts" overlay). Reads
// state.statsResults (already computed by the time this runs).
export function buildRankSummaryText(history, decomp) {
    let rankText = '';

    // 95% CI on the rank, from the window posterior's standard deviation. `se` is
    // already in internal-rank-index units (= stones = ranks; see
    // shared/rank-window.js), so 1.96·se is directly "in ranks". The refit needs no
    // seed and reproduces the estimate exactly. Sits first, right under the reactive
    // current-rank readout (this line used to live in the front-page rank-translation
    // modal). Omitted until there's usable history / a valid current rank.
    const rankValue = (typeof state.userRank === 'number' && Number.isFinite(state.userRank))
        ? state.userRank : null;
    const rankEst = rankValue !== null ? estimateWindowRank(history) : null;
    if (rankEst && Number.isFinite(rankEst.se)) {
        rankText += getTerm('rankConfidenceFormat', { ci: (1.96 * rankEst.se).toFixed(2) }) + '\n';
    }

    // Two-component rank decomposition (R = skill S + form M). Gives a
    // long-term-trend number and a session-to-session swing number that can't
    // be read off the single-line smoother in the chart. See
    // rank-decomposition.js for the model and the backfitting approach. `decomp`
    // is computed once for the whole Rank pane and passed in.
    if (decomp) {
        const { summary } = decomp;
        // The current rank line (raw onlymove rank or the selected server's
        // time-adjusted rank) lives below the CHART, where it reacts to the
        // server dropdown — see the readout in buildRatingHistoryChart. Here we
        // keep only the variance/size readouts the chart can't show.
        if (typeof summary.sigmaM === 'number') {
            rankText += summary.sigmaM >= 0.1
                ? getTerm('statsSessionSwing', {
                    up: summary.sigmaUp.toFixed(2),
                    down: summary.sigmaDown.toFixed(2),
                }) + '\n'
                : getTerm('statsSessionNoSwing', {
                    upper: summary.sigmaMUpper.toFixed(2),
                }) + '\n';
        }
    }

    return rankText;
}

export function buildRatingHistoryChart(history = state.answerHistory, decomp) {
    const entries = history
        .filter(a => typeof a.problemRank === 'number' && typeof a.date === 'number'
                     && !a.isRepeat && !a.linked)
        .map(a => ({ date: a.date, rankValue: a.problemRank, correct: !!a.correct }));
    if (entries.length < 2) return null;

    // Rank decomposition: see rank-decomposition.js. We evaluate the skill
    // smoother Ŝ(t), its posterior SD seS(t), and the time-varying performance
    // swing σ_M(t) on a regular t-grid, so line and bands shape correctly across
    // gaps. Every value is exact at its grid time (evaluateAt).
    const t0 = entries[0].date;
    const t1 = entries[entries.length - 1].date;
    // `decomp` is passed in by the Rank pane (computed once for both chart +
    // summary).
    const GRID_POINTS = 300;
    const Z = 1.96;
    // Half-widths in rank space: inner band = measurement uncertainty (how well
    // we know your skill), symmetric. Outer band = a prediction interval (where a
    // given session's performance lands); the form swing is directional, so the
    // outer band is ASYMMETRIC — good-day reach above, bad-day dip below — each
    // added to the measurement SE in quadrature.
    const innerHalf = e => Z * e.seS;
    const outerUp = e => Z * Math.hypot(e.seS, e.sigmaUp);
    const outerDown = e => Z * Math.hypot(e.seS, e.sigmaDown);
    // The grid is built for a time RANGE: the full history, or the span the user
    // drag-zoomed to (rebuilt there, so a zoomed view keeps GRID_POINTS of
    // resolution instead of stretching the full grid's few points across it).
    const buildGrid = (a, b) => {
        const span = Math.max(1, b - a);
        const evals = [];
        if (decomp) {
            for (let i = 0; i < GRID_POINTS; i++) {
                const t = Math.round(a + span * (i / (GRID_POINTS - 1)));
                const e = evaluateAt(decomp, t);
                if (e) evals.push({ t, S: e.S, seS: e.seS, sigmaUp: e.sigmaUp, sigmaDown: e.sigmaDown });
            }
        }

    // Per-grid time-adjustment shifts (RATING units), used only for the timed
    // (non-onlymove) server views: each line is corrected for the user's solving
    // times AT THAT POINT IN TIME (the correction is temporal) — practice here is
    // untimed while server ranks reflect timed play. Each line takes the adjustment
    // of ITS OWN estimator, read once on time-credited outcomes and once on plain
    // ones: `delta` for the skill line and its bands is the skill smoother's
    // (skillTimeDeltaRatingSeries), `winDelta` for the front-page line is the
    // window's (windowTimeDeltaRatingSeries — the same trailing WIN_CAP window and
    // weights as windowRankSeries, so it reproduces the live badge). Giving the
    // smooth line the window's delta mirrors the window's noise onto it. delta = 0
    // (constants or timed data unavailable) ⇒ the timed view is pure rank
    // translation with no time correction.
        const ts = evals.map(e => e.t);
        const skillDeltas = skillTimeDeltaRatingSeries(decomp, ts);
        const winDeltas = windowTimeDeltaRatingSeries(decomp, ts);
        for (let i = 0; i < evals.length; i++) {
            evals[i].delta = Number.isFinite(skillDeltas[i]) ? skillDeltas[i] : 0;
            evals[i].winDelta = Number.isFinite(winDeltas[i]) ? winDeltas[i] : 0;
        }

    // Front-page rank over time: the badge's own trajectory (windowRankSeries
    // returns the SHOWN rank, conservatism offset included), evaluated at the SAME
    // grid times as the skill line so each point reuses that time's display
    // transform and its OWN (window) time-adjust delta. Its right endpoint equals the current
    // front-page rank, on OnlyMove and on every server option. This is a DIFFERENT,
    // more reactive estimator than the slow skill line S(t) — plotted so the user
    // can see what they were actually shown, not just the smoothed skill trend.
        const winSeries = windowRankSeries(decomp, evals.map(e => e.t));
        for (let i = 0; i < evals.length; i++) evals[i].win = winSeries[i];
        return evals;
    };
    const fullGrid = buildGrid(t0, t1);
    // The visible time range and its grid. Drag across the plot to zoom to the
    // dragged span; a click (or the title's reset button) restores the full range.
    let viewT0 = t0, viewT1 = t1;
    let gridEvals = fullGrid;
    const isZoomed = () => viewT0 !== t0 || viewT1 !== t1;

    // Server selector — sits INSIDE the chart title ("[server ▾] rank since
    // <date>"). "OnlyMove" shows the raw, untimed internal rank (no time
    // adjustment). Every other option shows the rank as it
    // would read ON THAT SERVER: the internal skill TIME-ADJUSTED for the user's
    // solving speed, then translated through that server's rank curve. Only
    // servers with a usable translation curve are offered. Our rank is the hub and
    // every server INCLUDING EGF is an ordinary coupling off it.
    const ONLYMOVE = 'OnlyMove';
    const serverOptions = [ONLYMOVE, ...RANK_TRANSLATION_SERVERS.filter(
        s => Number.isFinite(internalRankToServerRank(-0.5, s)))];   // probe at 1k
    let selectedServer = ONLYMOVE;
    const select = document.createElement('select');
    select.className = 'stats-rank-server-select';
    for (const s of serverOptions) {
        const opt = document.createElement('option');
        opt.value = s;
        opt.textContent = s;   // option value IS the display text ("OnlyMove", "OGS", …)
        select.appendChild(opt);
    }
    select.value = selectedServer;

    // Title text: "rank since <first date>" on the full range, "rank <from> – <to>"
    // when zoomed (or while a drag previews a span), followed by a reset button
    // shown only when zoomed. Spans under two days carry the time of day too.
    const titleText = document.createTextNode('');
    const resetBtn = document.createElement('button');
    resetBtn.type = 'button';
    resetBtn.className = 'stats-chart-zoom-reset';
    resetBtn.textContent = '⤢ ' + getTerm('statsChartZoomReset');
    const fmtDate = (t, withTime) => {
        const iso = new Date(t).toISOString();
        return withTime ? iso.slice(0, 16).replace('T', ' ') : iso.slice(0, 10);
    };
    const setTitle = (a, b) => {
        if (a === t0 && b === t1) {
            titleText.nodeValue = ' ' + getTerm('statsChartRankSince', { date: fmtDate(t0, false) });
        } else {
            const withTime = (b - a) < 2 * 86400000;
            titleText.nodeValue = ' ' + getTerm('statsChartRankRange',
                { from: fmtDate(a, withTime), to: fmtDate(b, withTime) });
        }
    };
    const syncTitle = () => {
        setTitle(viewT0, viewT1);
        resetBtn.hidden = !isZoomed();
    };
    syncTitle();

    const container = makeChartFrame([select, titleText, resetBtn]);

    // Display transforms for the selected server. The skill line + its band edges
    // are SKILL values, so they take the (temporal) time adjustment then translate;
    // the scatter dots are PROBLEM difficulties (independent of how fast the user
    // solves), so they translate only. onlymove = identity (the raw internal rank).
    // internalRankToServerRank returns the HONEST (unclamped) server rank:
    // the dots are problem difficulties that extrapolate past 9d, and the
    // band-focused y-window below drops the out-of-range ones. (A rank-ladder cap
    // would instead pile every above-9d dot onto the 8d-9d border — only the
    // translation-table LABELS clamp; see rank-translation.js.)
    const skillToDisplay = (internalRank, delta) => {
        if (selectedServer === ONLYMOVE) return internalRank;
        const adj = (Number.isFinite(delta) && delta !== 0)
            ? rankAfterRatingDelta(internalRank, delta) : internalRank;
        return internalRankToServerRank(Number.isFinite(adj) ? adj : internalRank, selectedServer);
    };
    const rankToDisplay = (internalRank) =>
        selectedServer === ONLYMOVE ? internalRank
            : internalRankToServerRank(internalRank, selectedServer);
    // Band → label. One scale now, so onlymove and the servers share one labeller.
    const displayLabel = rankToLabel;

    // The plot (y-axis + svg + x-date) is rebuilt into this holder on every
    // server change; the title, readout and legend persist around it.
    const plotHolder = document.createElement('div');

    // Current-rank readout below the graph: the selected server's current rank
    // (raw for onlymove, time-adjusted + translated otherwise). Reacts to the
    // dropdown. Same element/class as the decomposition text (stats-modal-pre)
    // so it reads
    // as just another line of that text, not a distinct callout.
    const readout = document.createElement('pre');
    readout.className = 'stats-modal-pre stats-rank-readout';

    // Legend (server-independent text); skill curve + bands listed only when the
    // decomposition produced them.
    const SKILL_FILL_OUTER = 'rgba(59,130,246,0.10)';
    const SKILL_FILL_INNER = 'rgba(59,130,246,0.22)';
    const SKILL_STROKE = '#2563eb';
    // Front-page (window) rank line: amber, distinct from the blue skill line.
    const FRONTPAGE_STROKE = '#f59e0b';
    const DOT_CORRECT = '#50b450', DOT_WRONG = '#dc5050';
    const legendItems = [
        { kind: 'dot', color: DOT_CORRECT, text: getTerm('statsLegendCorrect') },
        { kind: 'dot', color: DOT_WRONG, text: getTerm('statsLegendWrong') },
    ];
    if (fullGrid.length >= 2) {
        legendItems.push(
            { kind: 'line', color: SKILL_STROKE, text: getTerm('statsLegendRank') },
            { kind: 'line', color: FRONTPAGE_STROKE, text: getTerm('statsLegendFrontPageRank') },
            { kind: 'band', color: SKILL_FILL_INNER, text: getTerm('statsLegend95Confidence') },
            { kind: 'band', color: SKILL_FILL_OUTER, text: getTerm('statsLegendDailyVariance') },
        );
    }
    const legend = buildLegend(legendItems);

    // Rebuild the plot for the current selectedServer. Everything below is in
    // DISPLAY space (the internal rank for onlymove, that server's own rank
    // otherwise); the band edges are transformed individually so the monotone
    // adjust+translate keeps them ordered across server-curve knots.
    let labelObserver = null;
    const renderPlot = () => {
        const gd = [];
        for (const e of gridEvals) {
            const S = skillToDisplay(e.S, e.delta);
            const up = skillToDisplay(e.S + outerUp(e), e.delta);
            const dn = skillToDisplay(e.S - outerDown(e), e.delta);
            const iu = skillToDisplay(e.S + innerHalf(e), e.delta);
            const id = skillToDisplay(e.S - innerHalf(e), e.delta);
            if ([S, up, dn, iu, id].every(Number.isFinite)) gd.push({ t: e.t, S, up, dn, iu, id });
        }

        // Front-page rank line in display space (the skill line's transform with the
        // window's own per-time delta, so it reacts to the server dropdown
        // identically and ends on the live badge).
        const winPts = [];
        for (const e of gridEvals) {
            if (typeof e.win !== 'number' || !Number.isFinite(e.win)) continue;
            const y = skillToDisplay(e.win, e.winDelta);
            if (Number.isFinite(y)) winPts.push({ t: e.t, y });
        }

        // Readout = the STABLE rank (the blue skill line's right endpoint over the
        // FULL history — a zoom does not change it) in the selected server's scale
        // (time-adjusted + translated for other servers). Hidden when there's too
        // little data for the line.
        let cur = NaN;
        for (let i = fullGrid.length - 1; i >= 0 && !Number.isFinite(cur); i--) {
            const e = fullGrid[i];
            const vals = [e.S, e.S + outerUp(e), e.S - outerDown(e), e.S + innerHalf(e), e.S - innerHalf(e)]
                .map(v => skillToDisplay(v, e.delta));
            if (vals.every(Number.isFinite)) cur = vals[0];
        }
        if (Number.isFinite(cur)) {
            // Shared decimal-rank → {label, percent, nextLabel} (band floor,
            // progress from the band's lower edge; GoR/EGF-consistent).
            const { label, percent, nextLabel } = rankProgress(cur, displayLabel);
            readout.textContent = getTerm('statsSelectedServerRank', {
                server: selectedServer,
                cur: label,
                pct: percent,
                next: nextLabel,
            });
            readout.hidden = false;
        } else {
            readout.hidden = true;
        }

        const dots = [];
        for (const e of entries) {
            if (e.date < viewT0 || e.date > viewT1) continue;
            const y = rankToDisplay(e.rankValue);
            if (Number.isFinite(y)) dots.push({ t: e.date, y, correct: e.correct });
        }

        // Focus the y-range on the skill band — not the (far wider) spread of
        // problem difficulties. Dots outside this window are dropped below.
        const Y_RANGE_SKIP_FRACTION = 0.1;
        // The first tenth of the attempts is the initial climb from the prior:
        // it stays on the x-axis but is left out of the y-range, or the climb
        // alone would set the scale. The cut is by attempt COUNT, applied as a
        // time threshold since the decomposition sits on a time grid.
        // ZOOMED, the y-range instead fits exactly what the view holds: the stable
        // rank's 95% CI (inner band) and the front-page line, with no climb cut
        // and a small margin — the zoom is for reading detail, so the outer band
        // and the dots clip at the edges.
        const zoomed = isZoomed();
        const tCut = zoomed ? viewT0
            : entries[Math.floor(entries.length * Y_RANGE_SKIP_FRACTION)].date;
        let bandMin = Infinity, bandMax = -Infinity;
        for (const g of gd) {
            if (g.t < tCut) continue;
            if (zoomed) { bandMin = Math.min(bandMin, g.id); bandMax = Math.max(bandMax, g.iu); }
            else { bandMin = Math.min(bandMin, g.dn); bandMax = Math.max(bandMax, g.up); }
        }
        // The front-page line widens the y-range in both views (unzoomed, past the
        // same climb cut). It is the SHOWN rank, conservatism offset included, so on
        // a short history — where that offset is large — it runs well below the
        // skill band and would otherwise sit off the bottom of the chart.
        for (const w of winPts) {
            if (w.t < tCut) continue;
            bandMin = Math.min(bandMin, w.y); bandMax = Math.max(bandMax, w.y);
        }
        if (!Number.isFinite(bandMin)) {
            // No decomposition — fall back to the scatter range.
            const ys = dots.filter(d => d.t >= tCut).map(d => d.y).sort((a, b) => a - b);
            bandMin = ys.length ? ys[0] : 0;
            bandMax = ys.length ? ys[ys.length - 1] : 1;
        }
        // Unzoomed: a quarter rank beyond the outer CI band. Zoomed: 5% of the
        // fitted span each side (at least 0.05 rank).
        const Y_PAD = zoomed ? Math.max(0.05, 0.05 * (bandMax - bandMin)) : 0.25;
        let yHigh = bandMax + Y_PAD;
        let yLow = bandMin - Y_PAD;
        if (yHigh <= yLow) yHigh = yLow + 1;

        // Grid lines mark the rank CUTOFFS and each label sits at the CENTRE of the
        // stripe between two of them, so a stripe reads as "this whole band is rank
        // X". Under the one rank scale (shared/rank-math.js) integers are the band
        // EDGES — band n spans [n, n+1) — so the cutoffs are the integers and the
        // centres are the half-integers. Labelling at the integer instead would draw
        // each label on its band's lower edge and shift every stripe half a rank down,
        // putting a value one band above where rankBand/rankProgress place it.
        // Overlapping labels get hidden after layout (see below).
        const gridLines = [];
        for (let n = Math.ceil(yLow); n <= Math.floor(yHigh); n++) gridLines.push(n);
        const labelTicks = [];
        for (let n = Math.floor(yLow); n <= Math.ceil(yHigh); n++) {
            const centre = n + 0.5;
            if (centre >= yLow && centre <= yHigh) {
                labelTicks.push({ pos: centre, text: displayLabel(centre) });
            }
        }

        const topPct = v => (1 - (v - yLow) / (yHigh - yLow)) * 100;
        const { yaxis } = buildYAxis('20k',
            labelTicks.map(t => ({ top: topPct(t.pos), text: t.text })));

        const W = 400, H = chartViewBoxHeight(W);
        const viewSpan = Math.max(1, viewT1 - viewT0);
        const xOf = t => ((t - viewT0) / viewSpan) * W;
        const yOf = v => (1 - (v - yLow) / (yHigh - yLow)) * H;
        const svg = makeChartSvg(W, H);

        for (const r of gridLines) svg.appendChild(hGridLine(yOf(r), W));

        // Per-attempt scatter: green=correct, red=wrong, drawn UNDER the bands so
        // the curve always reads on top. Cap the rendered count (stride) and fade
        // opacity by the count actually INSIDE the window (most dots clip out, as
        // problem ranks scatter far wider than the band).
        const visibleDots = dots.filter(d => d.y >= yLow && d.y <= yHigh);
        const SCATTER_CAP = 1500;
        const stride = Math.max(1, Math.ceil(visibleDots.length / SCATTER_CAP));
        const shownDots = stride > 1 ? visibleDots.filter((_, i) => i % stride === 0) : visibleDots;
        const dotR = shownDots.length > 600 ? '1.4' : '1.6';
        const dotAlpha = Math.max(0.15, Math.min(0.6, 50 / Math.max(1, shownDots.length))).toFixed(3);
        for (const d of shownDots) {
            svg.appendChild(svgEl('circle', {
                cx: xOf(d.t).toFixed(1), cy: yOf(d.y).toFixed(1), r: dotR,
                fill: d.correct ? DOT_CORRECT : DOT_WRONG, 'fill-opacity': dotAlpha,
            }));
        }

        // Two nested bands: outer (lighter) = prediction interval (where a
        // session's form lands), inner (darker) = measurement uncertainty. Each
        // edge is already in display space; top runs left→right, bottom closes it
        // right→left.
        const bandPath = (top, bot) => {
            let d = '';
            for (let i = 0; i < gd.length; i++) d += (i === 0 ? 'M' : 'L') + `${xOf(gd[i].t).toFixed(1)} ${yOf(gd[i][top]).toFixed(1)} `;
            for (let i = gd.length - 1; i >= 0; i--) d += `L${xOf(gd[i].t).toFixed(1)} ${yOf(gd[i][bot]).toFixed(1)} `;
            return d + 'Z';
        };
        if (gd.length >= 2) {
            svg.appendChild(svgEl('path', { d: bandPath('up', 'dn'), fill: SKILL_FILL_OUTER, stroke: 'none' }));
            svg.appendChild(svgEl('path', { d: bandPath('iu', 'id'), fill: SKILL_FILL_INNER, stroke: 'none' }));
            const skillPts = gd.map(g => `${xOf(g.t).toFixed(1)},${yOf(g.S).toFixed(1)}`).join(' ');
            svg.appendChild(svgEl('polyline', {
                points: skillPts, fill: 'none', stroke: SKILL_STROKE,
                'stroke-width': '1.5', 'stroke-linejoin': 'round', 'vector-effect': 'non-scaling-stroke',
            }));
        }

        // Front-page rank line drawn last (on top), solid. No band — it's the
        // point estimate the headline shows.
        if (winPts.length >= 2) {
            const winLine = winPts.map(w => `${xOf(w.t).toFixed(1)},${yOf(w.y).toFixed(1)}`).join(' ');
            svg.appendChild(svgEl('polyline', {
                points: winLine, fill: 'none', stroke: FRONTPAGE_STROKE,
                'stroke-width': '1.5', 'stroke-linejoin': 'round',
                'vector-effect': 'non-scaling-stroke',
            }));
        }

        attachDragZoom(svg, W, H, viewSpan);

        const plotRow = buildPlotRow(yaxis, svg);   // no x-axis end-date label

        // Greedy-hide y-axis labels that would physically overlap; re-runs on
        // resize. Re-created per render, so disconnect the prior observer first.
        if (labelObserver) { labelObserver.disconnect(); labelObserver = null; }
        labelObserver = observeResize(svg, () => hideOverlappingYTicks(svg, yaxis));

        plotHolder.replaceChildren(plotRow);
    };

    // Drag-to-zoom on the plot. Pointer-down drops a dashed marker at the start
    // point; dragging shades the selected span and previews its dates in the
    // title; release zooms to it. A press that never moved past DRAG_MIN_PX is a
    // click, which restores the full range. touch-action: pan-y keeps a vertical
    // swipe scrolling the modal (the browser cancels the pointer) while a
    // horizontal one drags.
    const DRAG_MIN_PX = 6;
    const setView = (a, b) => {
        viewT0 = a; viewT1 = b;
        gridEvals = isZoomed() ? buildGrid(a, b) : fullGrid;
        syncTitle();
        renderPlot();
    };
    resetBtn.addEventListener('click', () => setView(t0, t1));
    const attachDragZoom = (svg, W, H, viewSpan) => {
        svg.style.touchAction = 'pan-y';
        svg.style.cursor = 'crosshair';
        let drag = null;
        const fracAt = ev => {
            const r = svg.getBoundingClientRect();
            return r.width > 0 ? Math.min(1, Math.max(0, (ev.clientX - r.left) / r.width)) : 0;
        };
        const timeAt = f => Math.round(viewT0 + f * viewSpan);
        const endDrag = () => {
            if (!drag) return;
            drag.line.remove(); drag.rect.remove();
            drag = null;
        };
        svg.addEventListener('pointerdown', ev => {
            if (ev.pointerType === 'mouse' && ev.button !== 0) return;
            const f0 = fracAt(ev);
            const rect = svgEl('rect', {
                x: (f0 * W).toFixed(1), y: 0, width: 0, height: H,
                fill: 'rgba(37,99,235,0.15)', stroke: 'none',
            });
            const line = svgEl('line', {
                x1: (f0 * W).toFixed(1), x2: (f0 * W).toFixed(1), y1: 0, y2: H,
                stroke: 'rgba(37,99,235,0.9)', 'stroke-width': '1.5',
                'stroke-dasharray': '4 3', 'vector-effect': 'non-scaling-stroke',
            });
            svg.append(rect, line);
            drag = { f0, f: f0, x0: ev.clientX, moved: false, id: ev.pointerId };
            Object.assign(drag, { rect, line });
            try { svg.setPointerCapture(ev.pointerId); } catch { /* capture is best-effort */ }
        });
        svg.addEventListener('pointermove', ev => {
            if (!drag || ev.pointerId !== drag.id) return;
            drag.f = fracAt(ev);
            if (Math.abs(ev.clientX - drag.x0) >= DRAG_MIN_PX) drag.moved = true;
            const lo = Math.min(drag.f0, drag.f), hi = Math.max(drag.f0, drag.f);
            drag.rect.setAttribute('x', (lo * W).toFixed(1));
            drag.rect.setAttribute('width', ((hi - lo) * W).toFixed(1));
            if (drag.moved) setTitle(timeAt(lo), timeAt(hi));
        });
        svg.addEventListener('pointerup', ev => {
            if (!drag || ev.pointerId !== drag.id) return;
            const { f0, f, moved } = drag;
            endDrag();
            if (!moved) {
                if (isZoomed()) setView(t0, t1);
                return;
            }
            const a = timeAt(Math.min(f0, f)), b = timeAt(Math.max(f0, f));
            if (b > a) setView(a, b); else syncTitle();
        });
        svg.addEventListener('pointercancel', () => { endDrag(); syncTitle(); });
    };

    select.addEventListener('change', () => {
        selectedServer = select.value;
        renderPlot();
    });
    renderPlot();

    container.append(plotHolder, legend);
    // The readout is NOT appended here — it's returned so the Rank pane can place
    // it in the text section (below the chart). renderPlot still drives it via the
    // shared reference, so it stays reactive to the dropdown wherever it's placed.
    return { chart: container, readout };
}
