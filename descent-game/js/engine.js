// Oracle (evaluation accounting), graph execution, and the iteration driver.

import { getBlockDef, getCustomDef } from './custom.js';
import { makeRng, norm, norm2, sub } from './math.js';

export class BudgetError extends Error {
  constructor() {
    super('evaluation budget exhausted');
    this.name = 'BudgetError';
  }
}

const pointKey = (p) => `${p[0]}|${p[1]}`;

function cloneInit(init, type) {
  if (type === 'vec') return Array.isArray(init) ? [...init] : [0, 0];
  if (type === 'mat') return Array.isArray(init) ? init.map((r) => [...r]) : [[1, 0], [0, 1]];
  return typeof init === 'number' ? init : 0;
}

export class Oracle {
  constructor(level, budget) {
    this.level = level;
    this.budget = budget;
    this.used = 0;
    this.memo = new Map();
    this.probes = [];
  }

  reset() {
    this.used = 0;
    this.memo = new Map();
    this.probes = [];
  }

  beginIteration() {
    this.memo = new Map();
    this.probes = [];
  }

  _charge(n) {
    if (this.used + n > this.budget) throw new BudgetError();
    this.used += n;
  }

  eval(point, kind = 'f') {
    if (!point || !Number.isFinite(point[0]) || !Number.isFinite(point[1])) {
      this._charge(1);
      return NaN;
    }
    const key = `f:${pointKey(point)}`;
    const hit = this.memo.get(key);
    if (hit) return hit.f;
    this._charge(1);
    const f = this.level.objective.f(point[0], point[1]);
    const rec = { x: point[0], y: point[1], f, kind };
    this.memo.set(key, rec);
    this.probes.push(rec);
    return f;
  }

  grad(point) {
    const key = `g:${pointKey(point)}`;
    const hit = this.memo.get(key);
    if (hit) return hit.g;
    this._charge(2);
    const g = this.level.objective.grad(point[0], point[1]);
    this.memo.set(key, { g });
    return g;
  }

  hess(point) {
    const key = `h:${pointKey(point)}`;
    const hit = this.memo.get(key);
    if (hit) return hit.H;
    this._charge(4);
    const H = this.level.objective.hess(point[0], point[1]);
    this.memo.set(key, { H });
    return H;
  }
}

/* ------------------------------------------------------------------ */
/* Graph helpers                                                       */
/* ------------------------------------------------------------------ */

export function nodeMap(graph) {
  return new Map(graph.nodes.map((n) => [n.id, n]));
}

export function portExists(node, side, portKey) {
  const def = getBlockDef(node?.block);
  if (!def) return false;
  const list = side === 'in' ? def.inputs || [] : def.outputs || [];
  return list.some((p) => p.key === portKey);
}

/** Kahn topological sort. Returns { order, error }. */
export function topoSort(graph) {
  const ids = new Set(graph.nodes.map((n) => n.id));
  for (const ed of graph.edges) {
    if (!ids.has(ed.from) || !ids.has(ed.to)) {
      return { order: [], error: 'Edge references a missing node.' };
    }
  }
  const indeg = new Map(graph.nodes.map((n) => [n.id, 0]));
  const outs = new Map(graph.nodes.map((n) => [n.id, []]));
  for (const ed of graph.edges) {
    indeg.set(ed.to, (indeg.get(ed.to) || 0) + 1);
    outs.get(ed.from).push(ed.to);
  }
  const queue = [...indeg.entries()].filter(([, d]) => d === 0).map(([id]) => id);
  const order = [];
  while (queue.length) {
    const id = queue.shift();
    order.push(id);
    for (const to of outs.get(id) || []) {
      indeg.set(to, indeg.get(to) - 1);
      if (indeg.get(to) === 0) queue.push(to);
    }
  }
  if (order.length !== graph.nodes.length) {
    return { order: [], error: 'The graph contains a cycle.' };
  }
  return { order, error: null };
}

/** Returns a list of human-readable problems; empty means the graph can run. */
export function validateGraph(graph) {
  const problems = [];
  const byId = nodeMap(graph);
  if (!byId.has('src')) problems.push({ type: 'missing', message: 'Missing "Current x" source node.' });
  if (!byId.has('sink')) problems.push({ type: 'missing', message: 'Missing "Next x" sink node.' });

  for (const n of graph.nodes) {
    const def = getBlockDef(n.block);
    if (!def) {
      problems.push({ type: 'block', node: n.id, message: `Unknown block "${n.block}".` });
      continue;
    }
    if (def.custom && !getCustomDef(n.block)) {
      problems.push({ type: 'block', node: n.id, message: `Missing custom block "${n.block}".` });
      continue;
    }
    for (const port of def.inputs || []) {
      if (port.optional) continue;
      const ed = graph.edges.find((e) => e.to === n.id && e.toPort === port.key);
      if (!ed) {
        problems.push({
          type: 'input',
          node: n.id,
          port: port.key,
          message: `${def.name}: input "${port.label}" is unconnected.`,
        });
      } else if (!portExists(byId.get(ed.from), 'out', ed.fromPort)) {
        problems.push({ type: 'edge', node: n.id, message: `${def.name}: invalid source port.` });
      }
    }
    for (const port of def.outputs || []) {
      const ed = graph.edges.find((e) => e.from === n.id && e.fromPort === port.key);
      if (!ed && !def.special) {
        // Unused outputs are fine; nothing to report.
      }
    }
  }

  const sink = byId.get('sink');
  if (sink) {
    const connected = graph.edges.some((e) => e.to === 'sink' && e.toPort === 'x');
    if (!connected) problems.push({ type: 'sink', message: 'Connect something to "Next x".' });
  }

  const { error } = topoSort(graph);
  if (error) problems.push({ type: 'cycle', message: error });
  return problems;
}

const customStack = new Set();

function executeCustomBlock(def, ctx, inputValues, node) {
  if (customStack.has(def.id)) throw new Error(`Recursive custom block "${def.name}".`);
  if (customStack.size > 8) throw new Error('Custom block nesting is too deep.');
  customStack.add(def.id);
  try {
    const scope = `cb:${node.id}:`;
    const subCtx = {
      ...ctx,
      getState: (key, init) => ctx.getState(scope + key, init),
      setState: (key, value) => ctx.setState(scope + key, value),
      channel: (id) => {
        const ch = (def.channels || []).find((c) => c.id === id);
        return ctx.getState(scope + 'ch:' + id, cloneInit(ch?.init, ch?.type));
      },
    };

    const seeds = {};
    for (const p of def.inputs || []) {
      for (const t of p.targets || []) {
        if (!seeds[t.node]) seeds[t.node] = {};
        seeds[t.node][t.port] = inputValues[p.key];
      }
    }

    const values = executeGraph(
      { nodes: def.nodes || [], edges: def.edges || [], channels: def.channels || [] },
      subCtx,
      { seeds },
    );

    for (const ch of def.channels || []) {
      const sink = (def.nodes || []).find(
        (n) => n.block === `state_sink_${ch.type}` && n.params?.channel === ch.id,
      );
      const v = sink ? values[sink.id]?.value : undefined;
      if (v !== undefined) ctx.setState(scope + 'ch:' + ch.id, v);
    }

    const out = {};
    for (const p of def.outputs || []) {
      out[p.key] = values[p.source.node]?.[p.source.port];
    }
    return out;
  } finally {
    customStack.delete(def.id);
  }
}

/** Executes the DAG once. `values[nodeId][port]` is the result. */
export function executeGraph(graph, ctx, options = {}) {
  const { order, error } = topoSort(graph);
  if (error) throw new Error(error);
  const byId = nodeMap(graph);
  const inputsByNode = new Map();
  for (const ed of graph.edges) {
    if (!inputsByNode.has(ed.to)) inputsByNode.set(ed.to, new Map());
    inputsByNode.get(ed.to).set(ed.toPort, ed);
  }
  const seeds = options.seeds || null;
  const values = {};
  for (const id of order) {
    const node = byId.get(id);
    const def = getBlockDef(node.block);
    if (!def) throw new Error(`Unknown block "${node.block}".`);
    const inp = {};
    const edgeMap = inputsByNode.get(id);
    if (edgeMap) {
      for (const [portKey, ed] of edgeMap) {
        const srcVals = values[ed.from];
        inp[portKey] = srcVals ? srcVals[ed.fromPort] : undefined;
      }
    }
    if (seeds && seeds[id]) Object.assign(inp, seeds[id]);
    let out;
    if (def.custom) {
      const customDef = getCustomDef(def.id);
      if (!customDef) throw new Error(`Missing custom block "${def.id}".`);
      out = executeCustomBlock(customDef, ctx, inp, node);
    } else {
      out = def.compute ? def.compute(ctx, inp, node.params || {}, node) || {} : {};
    }
    values[id] = out;
  }
  return values;
}

/* ------------------------------------------------------------------ */
/* Iteration driver                                                    */
/* ------------------------------------------------------------------ */

export class Engine {
  constructor(level, graph) {
    this.level = level;
    this.graph = graph;
    this.channels = graph.channels || [];
    this.oracle = new Oracle(level, level.budget);
    this.reset();
  }

  reset() {
    this.x = [...this.level.start];
    this.iter = 0;
    this.state = {};
    for (const ch of this.channels) {
      this.state[`ch:${ch.id}`] = cloneInit(ch.init, ch.type);
    }
    this.steps = [];
    this.status = 'ready';
    this.stall = 0;
    this.rng = makeRng(this.level.seed ?? 0xc0ffee);
    this.error = null;
    this.oracle.reset();
    this.f = this.level.objective.f(this.x[0], this.x[1]);
  }

  get used() {
    return this.oracle.used;
  }

  get budget() {
    return this.level.budget;
  }

  get done() {
    return !(this.status === 'ready' || this.status === 'running');
  }

  step() {
    if (this.done) return false;
    if (this.iter >= this.level.maxIters) {
      this.status = 'maxiter';
      return false;
    }

    this.oracle.beginIteration();
    const usedBefore = this.oracle.used;
    const prevState = this.state;
    const nextState = { ...prevState };
    const self = this;
    const ctx = {
      x: this.x,
      iter: this.iter,
      f: (p, kind) => self.oracle.eval(p, kind),
      grad: (p) => self.oracle.grad(p),
      hess: (p) => self.oracle.hess(p),
      getState: (key, init) => (key in prevState ? prevState[key] : init),
      setState: (key, value) => {
        nextState[key] = value;
      },
      channel: (id) => prevState[`ch:${id}`],
      random: () => this.rng(),
    };

    let values;
    try {
      values = executeGraph(this.graph, ctx);
    } catch (err) {
      if (err instanceof BudgetError) {
        this.status = 'budget';
        this.steps.push({
          iter: this.iter,
          xBefore: [...this.x],
          xAfter: [...this.x],
          fAfter: this.f,
          evalsBefore: usedBefore,
          evalsAfter: this.oracle.used,
          probes: this.oracle.probes.slice(),
          values: null,
          stepLen: 0,
          error: 'budget',
        });
        this.error = 'budget';
        return false;
      }
      this.status = 'error';
      this.error = err?.message || String(err);
      return false;
    }

    // Collect state-channel sinks after the whole graph has run.
    for (const ch of this.channels) {
      const sink = this.graph.nodes.find(
        (n) => n.block === `state_sink_${ch.type}` && n.params?.channel === ch.id,
      );
      const v = sink ? values[sink.id]?.value : undefined;
      if (v !== undefined) nextState[`ch:${ch.id}`] = v;
    }

    const out = values['sink'];
    const nextX = out?.x;
    if (!nextX || !Number.isFinite(nextX[0]) || !Number.isFinite(nextX[1])) {
      this.status = 'diverged';
      this.error = 'Next x is not a finite point.';
      return false;
    }

    const fAfter = this.level.objective.f(nextX[0], nextX[1]);
    const stepLen = norm(sub(nextX, this.x));
    this.steps.push({
      iter: this.iter,
      xBefore: [...this.x],
      xAfter: [...nextX],
      fAfter,
      evalsBefore: usedBefore,
      evalsAfter: this.oracle.used,
      probes: this.oracle.probes.slice(),
      values,
      stepLen,
      error: null,
    });

    this.x = [...nextX];
    this.state = nextState;
    this.f = fAfter;
    this.iter += 1;

    if (!Number.isFinite(fAfter) || norm2(nextX) > 1e12) {
      this.status = 'diverged';
      this.error = 'The iterate left the map.';
      return true;
    }
    if (fAfter <= this.level.target) {
      this.status = 'target';
      return true;
    }
    if (stepLen < 1e-12) {
      this.stall += 1;
      if (this.stall >= 8) {
        this.status = 'stalled';
        this.error = 'The iterate stopped moving.';
        return true;
      }
    } else {
      this.stall = 0;
    }
    if (this.iter >= this.level.maxIters) {
      this.status = 'maxiter';
      return true;
    }
    this.status = 'running';
    return true;
  }

  runAll() {
    let guard = 0;
    while (!this.done && guard < this.level.maxIters + 5) {
      this.step();
      guard += 1;
    }
    return this;
  }

  result() {
    const steps = this.steps;
    const last = steps.length ? steps[steps.length - 1] : null;
    const finalX = last && !last.error ? last.xAfter : this.x;
    const finalF = this.level.objective.f(finalX[0], finalX[1]);
    const g = this.level.objective.grad(finalX[0], finalX[1]);
    return {
      status: this.status,
      target: this.level.target,
      reached: this.status === 'target' || finalF <= this.level.target,
      evals: this.oracle.used,
      budget: this.level.budget,
      iterations: steps.filter((s) => !s.error).length,
      finalX,
      finalF,
      gradNorm: norm(g),
      error: this.error,
      steps,
    };
  }
}
