/**
 * PROJECT ATLAS — Engineering Black Box (Level 2)
 *
 * Persistent shift-handover store backed by `handover.json` in this folder.
 * The JSON file is the source of truth (survives process restarts and is Git-tracked);
 * `HANDOVER.md` is a generated, human/LLM-readable view of it.
 *
 * Entry kinds:
 *   verified      — confirmed against simulator source or a reproduced run
 *   outdated      — was true once / partially true, superseded (see `correction`)
 *   false         — contradicted by source code
 *   misdiagnosis  — wrong root cause (see `correction`)
 *   change        — workcell change
 *   action        — next step for the incoming engineer
 *   note          — free-form observation
 *
 * CLI:
 *   node candidate/black-box/store.js export            # print + write HANDOVER.md
 *   node candidate/black-box/store.js list [kind]
 *   node candidate/black-box/store.js query <text>      # search title/statement/tags/citations
 *   node candidate/black-box/store.js add '<json entry>'
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const DIR = path.dirname(fileURLToPath(import.meta.url));
const DATA_FILE = path.join(DIR, 'handover.json');
const MD_FILE = path.join(DIR, 'HANDOVER.md');

const KINDS = ['verified', 'outdated', 'false', 'misdiagnosis', 'change', 'action', 'note'];

export const BLACK_BOX_STATUS = {
  implemented: true,
  message: 'Persistent Black Box backed by candidate/black-box/handover.json.',
};

function load() {
  return JSON.parse(fs.readFileSync(DATA_FILE, 'utf8'));
}

function persist(db) {
  db.lastUpdated = new Date().toISOString().slice(0, 10);
  const tmp = `${DATA_FILE}.tmp`;
  fs.writeFileSync(tmp, `${JSON.stringify(db, null, 2)}\n`, 'utf8');
  fs.renameSync(tmp, DATA_FILE); // atomic replace: never leaves a half-written file
}

function nextId(db, kind) {
  const prefix = { verified: 'F', outdated: 'O', false: 'X', misdiagnosis: 'X', change: 'C', action: 'A', note: 'N' }[kind];
  let max = 0;
  for (const e of db.entries) {
    const m = new RegExp(`^${prefix}-(\\d+)$`).exec(e.id);
    if (m) max = Math.max(max, Number(m[1]));
  }
  return `${prefix}-${String(max + 1).padStart(2, '0')}`;
}

/**
 * Save a contextual engineering record.
 * @param {{ kind: string, title: string, statement: string, correction?: string,
 *           citations: string[], verifiedBy?: string, tags?: string[] }} entry
 */
export async function saveEntry(entry) {
  if (!entry || !KINDS.includes(entry.kind)) {
    return { ok: false, message: `entry.kind must be one of ${KINDS.join(', ')}` };
  }
  if (!entry.title || !entry.statement) return { ok: false, message: 'entry.title and entry.statement are required' };
  if (!Array.isArray(entry.citations) || entry.citations.length === 0) {
    return { ok: false, message: 'entry.citations must cite at least one shift record or source file' };
  }
  if (['outdated', 'false', 'misdiagnosis'].includes(entry.kind) && !entry.correction) {
    return { ok: false, message: 'outdated/false/misdiagnosis entries need a `correction` stating the real truth' };
  }
  const db = load();
  const saved = { id: entry.id || nextId(db, entry.kind), tags: [], ...entry };
  const idx = db.entries.findIndex((e) => e.id === saved.id);
  if (idx >= 0) db.entries[idx] = saved;
  else db.entries.push(saved);
  db.log.push({ at: new Date().toISOString(), op: idx >= 0 ? 'update' : 'add', id: saved.id });
  persist(db);
  return { ok: true, entry: saved };
}

/** List stored engineering context entries (optionally filtered by kind). */
export async function listEntries(kind) {
  const db = load();
  const entries = kind ? db.entries.filter((e) => e.kind === kind) : db.entries;
  return { ok: true, implemented: true, entries };
}

/**
 * Query entries by free text, tag, kind, or cited file.
 * @param {{ text?: string, tag?: string, kind?: string, file?: string }} query
 */
export async function queryEntries(query = {}) {
  const db = load();
  const text = (query.text || '').toLowerCase();
  const entries = db.entries.filter((e) => {
    if (query.kind && e.kind !== query.kind) return false;
    if (query.tag && !(e.tags || []).includes(query.tag)) return false;
    if (query.file && !e.citations.some((c) => c.includes(query.file))) return false;
    if (text) {
      const hay = [e.id, e.title, e.statement, e.correction, ...(e.tags || []), ...e.citations]
        .join(' ')
        .toLowerCase();
      return text.split(/\s+/).every((w) => hay.includes(w));
    }
    return true;
  });
  return { ok: true, implemented: true, entries };
}

function renderMarkdown(db) {
  const L = [];
  const by = (k) => db.entries.filter((e) => e.kind === k);
  const cite = (e) => e.citations.map((c) => `\`${c}\``).join(', ');

  L.push(`# ATLAS-6R Shift Handover — Black Box`);
  L.push('');
  L.push(`_Workcell: ${db.workcell} · Last updated: ${db.lastUpdated} · Generated from \`candidate/black-box/handover.json\` (source of truth)._`);
  L.push('');
  L.push(`> ${db.howToUse}`);
  L.push('');
  L.push('## Current state');
  L.push('');
  L.push(`- **Level 1:** ${db.currentState.level1}`);
  L.push(`- **Level 2 baseline:** ${db.currentState.level2Baseline}`);
  if (db.currentState.optimization) L.push(`- **Optimization:** ${db.currentState.optimization}`);
  L.push('- **Controller capabilities:**');
  for (const c of db.currentState.controllerCapabilities) L.push(`  - ${c}`);
  L.push('');

  L.push('## 1. Verified facts & physical limits');
  L.push('');
  for (const e of by('verified')) {
    L.push(`- **${e.id} — ${e.title}.** ${e.statement}`);
    L.push(`  - Sources: ${cite(e)}. Verified by: ${e.verifiedBy}`);
  }
  L.push('');

  L.push('## 2. Outdated, false or misdiagnosed claims — do NOT repeat');
  L.push('');
  L.push('| ID | Status | Old claim | Truth (correction) | Sources |');
  L.push('|---|---|---|---|---|');
  for (const e of [...by('false'), ...by('misdiagnosis'), ...by('outdated')]) {
    const status = e.kind === 'false' ? 'FALSE' : e.kind === 'misdiagnosis' ? 'MISDIAGNOSED' : 'OUTDATED';
    L.push(`| ${e.id} | ${status} | ${e.title} | ${e.correction} | ${cite(e)} |`);
  }
  L.push('');

  const changes = by('change');
  L.push('## 3. What changed in the workcell');
  L.push('');
  L.push('- Central barrier raised 0.28 m → 0.42 m (MC-412 item 1) — see F-06, O-01.');
  L.push('- Processing Station B shifted +40 mm in Y (MC-412 item 2) — see F-07.');
  L.push('- Bounded sensor noise enabled on unheld object scans (MC-412 item 2) — see F-08, O-03.');
  L.push('- Intermittent first-attempt GRIPPER_SLIP_FAULT; software recovery now implemented (MC-412 item 3, REC-06) — see F-10, O-02.');
  for (const e of changes) L.push(`- ${e.title}: ${e.statement} (${cite(e)})`);
  L.push('');

  L.push('## 4. Files that matter');
  L.push('');
  for (const f of db.keyFiles) L.push(`- \`${f.path}\` — ${f.why}`);
  L.push('');

  L.push('## 5. Next actions');
  L.push('');
  for (const e of by('action')) L.push(`- **${e.id} — ${e.title}.** ${e.statement}`);
  L.push('');

  const notes = by('note');
  if (notes.length) {
    L.push('## Notes');
    L.push('');
    for (const e of notes) L.push(`- **${e.id} — ${e.title}.** ${e.statement} (${cite(e)})`);
    L.push('');
  }
  return L.join('\n');
}

/** Generate a concise shift-handover summary for a fresh engineering / AI agent session. */
export async function exportHandover({ write = true } = {}) {
  const db = load();
  const markdown = renderMarkdown(db);
  if (write) fs.writeFileSync(MD_FILE, `${markdown}\n`, 'utf8');
  const count = (k) => db.entries.filter((e) => e.kind === k).length;
  return {
    ok: true,
    implemented: true,
    summary: {
      verified: count('verified'),
      outdated: count('outdated'),
      false: count('false'),
      misdiagnosis: count('misdiagnosis'),
      actions: count('action'),
    },
    markdown,
  };
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------
const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const [cmd = 'export', ...rest] = process.argv.slice(2);
  const show = (e) =>
    console.log(`[${e.id}] (${e.kind}) ${e.title}\n    ${e.statement}${e.correction ? `\n    TRUTH: ${e.correction}` : ''}\n    cites: ${e.citations.join('; ')}\n`);
  if (cmd === 'export') {
    const res = await exportHandover();
    console.log(res.markdown);
    console.error(`\nWrote ${path.relative(process.cwd(), MD_FILE)} (${JSON.stringify(res.summary)})`);
  } else if (cmd === 'list') {
    (await listEntries(rest[0])).entries.forEach(show);
  } else if (cmd === 'query') {
    const res = await queryEntries({ text: rest.join(' ') });
    if (!res.entries.length) console.log('No matching entries.');
    res.entries.forEach(show);
  } else if (cmd === 'add') {
    console.log(JSON.stringify(await saveEntry(JSON.parse(rest.join(' '))), null, 2));
  } else {
    console.log('Usage: node candidate/black-box/store.js [export | list [kind] | query <text> | add <json>]');
  }
}
