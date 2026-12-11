// pwa/src/handlers/motif-edit.js
//
// POST /motif-edit — a player's own answer to which motifs a problem tests.
//
//   { userId, problem, motifs, predicted, offered } -> { ok: true }
//
// The three lists hold canonical English motif names; what each one means is
// beside the table in schema.sql. One row is appended per save and nothing is
// read back: the log is training data, it changes nothing in the app.
//
// Format-only validation like every other write handler: the names are checked
// for shape and for consistency with `offered`, not against the shipped set, so
// a client one packaging run behind is still recorded under the names it showed.

import { jsonResponse } from '../http.js';
import { isValidProblemId, isValidUserId } from '../guards.js';

const MAX_MOTIFS = 32;
const MOTIF_NAME_RE = /^[a-z][a-z -]{0,31}$/;

const isMotifList = (v) => Array.isArray(v) && v.length <= MAX_MOTIFS
  && v.every((m) => typeof m === 'string' && MOTIF_NAME_RE.test(m))
  && new Set(v).size === v.length;

export async function handleMotifEdit(request, env) {
  let data;
  try { data = await request.json(); } catch { return jsonResponse({ error: 'Invalid body' }, 400); }
  const { userId, problem, motifs, predicted, offered } = data || {};
  if (!isValidUserId(userId) || !isValidProblemId(problem)
      || ![motifs, predicted, offered].every(isMotifList) || offered.length === 0
      || ![...motifs, ...predicted].every((m) => offered.includes(m))) {
    return jsonResponse({ error: 'Invalid body' }, 400);
  }
  if (!env.DB) return jsonResponse({ error: 'Database not configured' }, 500);

  await env.DB.prepare(
    'INSERT INTO motif_edits (user_id, problem, motifs, predicted, offered, created_at) VALUES (?, ?, ?, ?, ?, ?)'
  ).bind(userId, problem, JSON.stringify(motifs), JSON.stringify(predicted),
         JSON.stringify(offered), new Date().toISOString()).run();
  return jsonResponse({ ok: true });
}
