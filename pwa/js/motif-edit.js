// js/motif-edit.js
//
// The "what this tests" editor: a tick list of every shipped motif, opened from
// the pencil on the review-mode list (motif-bubble.js). A save is recorded in D1
// with the account that made it (POST /motif-edit) and changes nothing the app
// shows or serves — it is collected for training the motifs.
//
// Motifs travel as their canonical English names, like the description keys in
// motif-explain.js: an axis index means something else after a refit.

import { state } from './state.js';
import { getTerm, localizedMotif } from './i18n.js';
import { MOTIF_Z } from './constants.js';
import { tsumegoIdOf } from './sgf.js';
import { readJSONObject, writeJSON } from './persist.js';
import { postJson } from './worker-post.js';
import { showModal, modalTitle, modalButton, modalButtonRow, showToast } from './overlays.js';
import { hintButton, closeHint } from './hint-bubble.js';
import { explainMotif } from './motif-explain.js';

// { problemId: [names] } — this device's own saved answers, so reopening the
// editor starts from what the player said rather than from the prediction they
// corrected. A convenience copy; the record is the server's. Account-derived,
// so it is wiped on an account switch (account-sync.js).
const EDITS_KEY = 'motifEdits_v1';
const MAX_REMEMBERED = 300;

/** Every named tail of the shipped axes, with whether `embedding` loads on it. */
function namedMotifs(embedding) {
    const labels = state.embeddingLabels;
    const out = [];
    for (let k = 0; k < embedding.length; k++) {
        const component = labels[String(k)];
        for (const side of ['positive', 'negative']) {
            const canonical = component && component[side];
            if (!canonical) continue;
            const loading = side === 'positive' ? embedding[k] : -embedding[k];
            out.push({ canonical, component, side, predicted: loading >= MOTIF_Z });
        }
    }
    return out;
}

/**
 * Whether `problem` can be given feedback. A linked problem is a try-out that
 * records nothing (attempt-recorder.js), and one whose vector has not loaded has
 * no prediction to record the answer against.
 */
export function canEditMotifs(problem) {
    return !!problem && !problem.linked && Array.isArray(problem.embedding)
        && !!state.embeddingLabels && namedMotifs(problem.embedding).length > 0;
}

function rememberEdit(problemId, motifs) {
    const edits = readJSONObject(EDITS_KEY);
    delete edits[problemId];   // re-inserted last, so the cap drops the oldest
    edits[problemId] = motifs;
    writeJSON(EDITS_KEY, Object.fromEntries(Object.entries(edits).slice(-MAX_REMEMBERED)));
}

export function showMotifEditor(problem) {
    if (!canEditMotifs(problem)) return;
    const problemId = tsumegoIdOf(problem.filename);
    const motifs = namedMotifs(problem.embedding);
    const saved = readJSONObject(EDITS_KEY)[problemId];

    showModal({
        onDismiss: closeHint,
        build: (modal, close) => {
            modal.appendChild(modalTitle(getTerm('motifTitle')));
            const note = document.createElement('div');
            note.className = 'modal-note';
            note.textContent = getTerm('motifEditIntro');
            modal.appendChild(note);

            const list = document.createElement('div');
            list.className = 'motif-edit-list';
            const boxes = motifs.map(({ canonical, component, side, predicted }) => {
                const name = localizedMotif(component, side);
                const row = document.createElement('div');
                row.className = 'motif-edit-row';
                const label = document.createElement('label');
                const box = document.createElement('input');
                box.type = 'checkbox';
                box.checked = Array.isArray(saved) ? saved.includes(canonical) : predicted;
                label.append(box, name);
                row.appendChild(label);
                const desc = explainMotif({ component, side, name, kind: 'problem' });
                if (desc) row.appendChild(hintButton(desc));
                list.appendChild(row);
                return box;
            });
            modal.appendChild(list);

            const exit = () => { closeHint(); close(); };
            const save = modalButton(getTerm('motifEditSave'), async () => {
                save.disabled = true;
                save.classList.add('disabled');
                const chosen = motifs.filter((_, i) => boxes[i].checked).map((m) => m.canonical);
                let ok = false;
                try {
                    const res = await postJson('/motif-edit', {
                        userId: state.userId,
                        problem: problemId,
                        motifs: chosen,
                        predicted: motifs.filter((m) => m.predicted).map((m) => m.canonical),
                        offered: motifs.map((m) => m.canonical),
                    });
                    ok = res.ok;
                } catch { /* offline: reported below, the dialog stays open to retry */ }
                save.disabled = false;
                save.classList.remove('disabled');
                if (!ok) { showToast(getTerm('motifEditFailed'), { isError: true }); return; }
                rememberEdit(problemId, chosen);
                exit();
                showToast(getTerm('motifEditSaved'));
            });
            modal.appendChild(modalButtonRow([modalButton(getTerm('confirmNo'), exit), save]));
        },
    });
}
