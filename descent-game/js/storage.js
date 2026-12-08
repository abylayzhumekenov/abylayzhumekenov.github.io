// Local persistence: progress, per-level solver graphs, custom block library.
// Everything lives in localStorage; no accounts, no backend.

const SCHEMA_VERSION = 1;

export const KEYS = {
  schema: 'descent.schemaVersion',
  progress: 'descent.progress.v1',
  solvers: 'descent.solvers.v1',
  blocks: 'descent.customBlocks.v1',
  seen: 'descent.seen.v1',
};

function read(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return fallback;
    return JSON.parse(raw);
  } catch {
    return fallback;
  }
}

function write(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
    return true;
  } catch {
    return false;
  }
}

export function initStorage() {
  try {
    const v = Number(localStorage.getItem(KEYS.schema));
    if (!Number.isFinite(v) || v < SCHEMA_VERSION) {
      localStorage.setItem(KEYS.schema, String(SCHEMA_VERSION));
    }
  } catch {
    /* private mode */
  }
}

/* ---------------- progress ---------------- */

export function loadProgress() {
  const p = read(KEYS.progress, {});
  return p && typeof p === 'object' ? p : {};
}

export function saveProgress(progress) {
  write(KEYS.progress, progress || {});
}

/* ---------------- solvers ---------------- */

function normaliseSolverRecord(record) {
  if (!record || typeof record !== 'object') return null;
  if (record.schemaVersion !== SCHEMA_VERSION) return null;
  const g = record.graph;
  if (!g || !Array.isArray(g.nodes) || !Array.isArray(g.edges)) return null;
  if (!Array.isArray(g.channels)) g.channels = [];
  return g;
}

export function loadSolvers() {
  const all = read(KEYS.solvers, {});
  return all && typeof all === 'object' ? all : {};
}

export function loadSolver(levelId) {
  return normaliseSolverRecord(loadSolvers()[levelId]);
}

export function hasSolver(levelId) {
  return !!loadSolver(levelId);
}

export function saveSolver(levelId, graph) {
  if (!levelId || !graph) return false;
  const all = loadSolvers();
  all[levelId] = {
    schemaVersion: SCHEMA_VERSION,
    savedAt: Date.now(),
    graph: {
      nodes: graph.nodes,
      edges: graph.edges,
      channels: graph.channels || [],
    },
  };
  return write(KEYS.solvers, all);
}

export function deleteSolver(levelId) {
  const all = loadSolvers();
  if (!(levelId in all)) return false;
  delete all[levelId];
  return write(KEYS.solvers, all);
}

/* ---------------- custom blocks ---------------- */

export function loadCustomBlocks() {
  const all = read(KEYS.blocks, {});
  return all && typeof all === 'object' ? all : {};
}

export function saveCustomBlocks(blocks) {
  write(KEYS.blocks, blocks || {});
}

/* ---------------- misc ---------------- */

export function loadSeen() {
  try {
    return localStorage.getItem(KEYS.seen) === '1';
  } catch {
    return false;
  }
}

export function saveSeen() {
  try {
    localStorage.setItem(KEYS.seen, '1');
  } catch {
    /* ignore */
  }
}
