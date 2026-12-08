// Hand-rolled dataflow graph editor: pan/zoom, draggable nodes, typed ports,
// bezier wires, inline parameters. No frameworks, no dependencies.

import { getBlockDef, registerCustomBlock, groupSelection as makeGroupedBlock, unpackCustomBlock, getCustomDef } from './custom.js';
import { fmtNum, fmtVec, fmtMat } from './math.js';
import { buildDecomposition } from './decompose.js';

const NS = 'http://www.w3.org/2000/svg';
const NODE_W = 188;
const SPECIAL_W = 150;
const HEAD = 34;
const ROW = 24;
const PARAM_H = 30;

const TYPE_COLOR = {
  num: '#f2b544',
  vec: '#4fd1c5',
  mat: '#b39ddb',
};

const CAT_COLOR = {
  Custom: '#e6d7a8',
  Evaluate: '#4fd1c5',
  Scalar: '#f2b544',
  Vector: '#7dd3c0',
  Matrix: '#b39ddb',
  Step: '#f08a5d',
  State: '#e06c9f',
  Update: '#8ab4f8',
};

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

export class GraphEditor {
  constructor(host, opts = {}) {
    this.host = host;
    this.opts = opts;
    this.graph = { nodes: [], edges: [] };
    this.available = new Set();
    this.pan = { x: 60, y: 40 };
    this.zoom = 1;
    this.selectedId = null;
    this.selectedIds = new Set();
    this.history = [];
    this.redoStack = [];
    this.values = null;
    this.nodeSeq = 1;
    this.edgeSeq = 1;
    this._drag = null;
    this._pan = null;
    this._wire = null;
    this.portValueEls = new Map();

    host.classList.add('graph-editor');
    host.tabIndex = 0;

    this.world = el('div', 'graph-world');
    this.svg = document.createElementNS(NS, 'svg');
    this.svg.setAttribute('class', 'graph-wires');
    this.svg.setAttribute('width', '3000');
    this.svg.setAttribute('height', '2000');
    this.nodesEl = el('div', 'graph-nodes');
    this.world.append(this.svg, this.nodesEl);
    host.append(this.world);

    this._buildToolbar();

    host.addEventListener('pointerdown', (e) => this._onHostDown(e));
    host.addEventListener('wheel', (e) => this._onWheel(e), { passive: false });
    host.addEventListener('keydown', (e) => this._onKey(e));
    this._ro = new ResizeObserver(() => this.applyTransform());
    this._ro.observe(host);
  }

  _buildToolbar() {
    const bar = el('div', 'graph-toolbar');
    const mk = (label, title, fn) => {
      const b = el('button', 'gt-btn', label);
      b.title = title;
      b.type = 'button';
      b.addEventListener('pointerdown', (e) => e.stopPropagation());
      b.addEventListener('click', (e) => {
        e.stopPropagation();
        fn();
      });
      return b;
    };
    bar.append(
      mk('↶', 'Undo (Ctrl/Cmd+Z)', () => this.undo()),
      mk('↷', 'Redo (Ctrl/Cmd+Shift+Z)', () => this.redo()),
      mk('−', 'Zoom out', () => this.zoomBy(0.85)),
      mk('+', 'Zoom in', () => this.zoomBy(1.18)),
      mk('⤢', 'Fit graph', () => this.fitView()),
    );
    this.host.append(bar);
  }

  destroy() {
    this._ro?.disconnect();
  }

  setAvailableBlocks(ids) {
    this.available = new Set(ids);
  }

  nodeTitle(node, def) {
    if (def.special && node.params?.channel) {
      const side = node.block.startsWith('state_src_') ? 'in' : 'out';
      return `State ${side} · ${node.params.channel}`;
    }
    return def.name;
  }

  setGraph(graph) {
    this.graph = graph;
    this.selectedId = null;
    this.selectedIds = new Set();
    this.history = [];
    this.redoStack = [];
    this.render();
    requestAnimationFrame(() => this.fitView());
  }

  getGraph() {
    return this.graph;
  }

  setValues(values) {
    this.values = values || null;
    this._updateValueBadges();
  }

  /* ---------------- geometry ---------------- */

  geometry(node) {
    const def = getBlockDef(node.block);
    const w = def?.special ? SPECIAL_W : NODE_W;
    if (!def) return { w, h: HEAD + ROW + 8, rows: 1 };
    const rows = Math.max((def.inputs || []).length, (def.outputs || []).length, 1);
    const params = (def.params || []).length;
    return { w, h: HEAD + rows * ROW + params * PARAM_H + 8, rows };
  }

  portPos(nodeId, side, key) {
    const node = this.graph.nodes.find((n) => n.id === nodeId);
    if (!node) return null;
    const def = getBlockDef(node.block);
    const list = side === 'in' ? def.inputs || [] : def.outputs || [];
    const i = list.findIndex((p) => p.key === key);
    if (i < 0) return null;
    const g = this.geometry(node);
    return {
      x: node.x + (side === 'in' ? 0 : g.w),
      y: node.y + HEAD + i * ROW + ROW / 2,
    };
  }

  /* ---------------- rendering ---------------- */

  applyTransform() {
    this.world.style.transform = `translate(${this.pan.x}px, ${this.pan.y}px) scale(${this.zoom})`;
    const step = 24 * this.zoom;
    this.host.style.backgroundSize = `${step}px ${step}px`;
    this.host.style.backgroundPosition = `${this.pan.x}px ${this.pan.y}px`;
  }

  render() {
    this.renderNodes();
    this.renderWires();
    this.applyTransform();
  }

  renderNodes() {
    this.nodesEl.textContent = '';
    this.portValueEls.clear();
    for (const node of this.graph.nodes) {
      const def = getBlockDef(node.block);
      if (!def) continue;
      const g = this.geometry(node);
      const card = el('div', 'node');
      card.dataset.id = node.id;
      card.style.left = `${node.x}px`;
      card.style.top = `${node.y}px`;
      card.style.width = `${g.w}px`;
      card.style.height = `${g.h}px`;
      if (this.selectedIds.has(node.id)) card.classList.add('selected');
      if (def.special) card.classList.add('special');
      if (def.desc) card.title = def.desc;

      const head = el('div', 'node-head');
      const dot = el('span', 'node-dot');
      dot.style.background = CAT_COLOR[def.cat] || '#8aa';
      const name = el('span', 'node-name', this.nodeTitle(node, def));
      const cost = el('span', 'node-cost', def.cost);
      head.append(dot, name, cost);
      if (!def.special) {
        const del = el('button', 'node-del', '×');
        del.type = 'button';
        del.title = 'Delete block';
        del.addEventListener('pointerdown', (e) => e.stopPropagation());
        del.addEventListener('click', (e) => {
          e.stopPropagation();
          this.removeNode(node.id);
        });
        head.append(del);
      }

      const body = el('div', 'node-body');
      body.style.top = `${HEAD}px`;
      const rows = Math.max((def.inputs || []).length, (def.outputs || []).length, 1);
      for (let i = 0; i < rows; i++) {
        const row = el('div', 'port-row');
        const inPort = (def.inputs || [])[i];
        const outPort = (def.outputs || [])[i];
        const inLabel = el('span', 'in-label', inPort ? inPort.label : '');
        const outLabel = el('span', 'out-label', outPort ? outPort.label : '');
        if (inPort && inPort.optional) inLabel.classList.add('optional');
        row.append(inLabel, outLabel);
        body.append(row);
      }

      for (const p of def.params || []) {
        body.append(this._paramRow(node, p));
      }

      card.append(head, body);

      // Ports.
      for (const [side, list, x] of [
        ['in', def.inputs || [], 0],
        ['out', def.outputs || [], g.w],
      ]) {
        list.forEach((p, i) => {
          const port = el('div', `port ${side}`);
          port.dataset.node = node.id;
          port.dataset.side = side;
          port.dataset.port = p.key;
          port.dataset.type = p.type;
          port.style.left = `${x}px`;
          port.style.top = `${HEAD + i * ROW + ROW / 2}px`;
          port.style.background = side === 'out' ? TYPE_COLOR[p.type] : 'var(--panel)';
          port.style.borderColor = TYPE_COLOR[p.type];
          port.title = `${p.label} · ${p.type}${p.optional ? ' (optional)' : ''}`;
          port.addEventListener('pointerdown', (e) => {
            e.stopPropagation();
            this.host.focus({ preventScroll: true });
            if (side === 'out') this._startWire(e, node.id, p.key, p.type);
          });
          card.append(port);
        });
      }

      // Value badges (positioned outside the card).
      for (const [i, p] of (def.outputs || []).entries()) {
        const badge = el('div', 'port-value');
        badge.style.top = `${HEAD + i * ROW + ROW / 2}px`;
        badge.dataset.key = `${node.id}:${p.key}`;
        card.append(badge);
        this.portValueEls.set(`${node.id}:${p.key}`, badge);
      }

      card.addEventListener('pointerdown', (e) => {
        if (e.target.closest('.port, .param-row, button, input, select')) return;
        this.select(node.id, e.shiftKey);
        if (e.shiftKey) {
          e.preventDefault();
          return;
        }
        this._startNodeDrag(e, node);
      });
      this.nodesEl.append(card);
    }
    this._updateValueBadges();
  }

  _paramRow(node, p) {
    const row = el('div', 'param-row');
    const label = el('label', '', p.label);
    let control;
    if (p.type === 'select') {
      control = el('select');
      for (const opt of p.options || []) {
        const o = document.createElement('option');
        o.value = String(opt.value);
        o.textContent = opt.label;
        control.append(o);
      }
      const cur = node.params?.[p.key] ?? p.default;
      control.value = String(cur);
      control.addEventListener('change', () => {
        const opt = (p.options || []).find((o) => String(o.value) === control.value);
        this._setParam(node, p.key, opt ? opt.value : control.value);
      });
    } else {
      control = el('input');
      control.type = 'number';
      if (p.step !== undefined) control.step = String(p.step);
      if (p.min !== undefined) control.min = String(p.min);
      if (p.max !== undefined) control.max = String(p.max);
      const cur = node.params?.[p.key] ?? p.default;
      control.value = cur;
      control.addEventListener('input', () => {
        const v = parseFloat(control.value);
        if (Number.isFinite(v)) this._setParam(node, p.key, v);
      });
    }
    let editCheckpointed = false;
    const markEdit = () => {
      if (editCheckpointed) return;
      editCheckpointed = true;
      this.checkpoint();
    };
    control.addEventListener('focus', markEdit);
    control.addEventListener('keydown', markEdit);
    control.addEventListener('blur', () => {
      editCheckpointed = false;
    });
    control.addEventListener('pointerdown', (e) => {
      e.stopPropagation();
      markEdit();
    });
    row.append(label, control);
    return row;
  }

  _setParam(node, key, value) {
    if (!node.params) node.params = {};
    node.params[key] = value;
    this.opts.onChange?.({ type: 'param', node: node.id });
  }

  renderWires() {
    this.svg.textContent = '';
    for (const edge of this.graph.edges) {
      const a = this.portPos(edge.from, 'out', edge.fromPort);
      const b = this.portPos(edge.to, 'in', edge.toPort);
      if (!a || !b) continue;
      const srcNode = this.graph.nodes.find((n) => n.id === edge.from);
      const srcDef = getBlockDef(srcNode?.block);
      const portDef = (srcDef?.outputs || []).find((p) => p.key === edge.fromPort);
      const color = TYPE_COLOR[portDef?.type] || '#8aa';
      const d = wirePath(a, b);

      const hit = document.createElementNS(NS, 'path');
      hit.setAttribute('d', d);
      hit.setAttribute('class', 'wire-hit');
      hit.addEventListener('click', (e) => {
        e.stopPropagation();
        this.removeEdge(edge.id);
      });

      const path = document.createElementNS(NS, 'path');
      path.setAttribute('d', d);
      path.setAttribute('class', 'wire');
      path.setAttribute('stroke', color);
      this.svg.append(hit, path);
    }
  }

  _updateValueBadges() {
    for (const [key, badge] of this.portValueEls) {
      const [nodeId, port] = key.split(':');
      const vals = this.values?.[nodeId];
      const v = vals ? vals[port] : undefined;
      if (v === undefined) {
        badge.textContent = '';
        badge.style.display = 'none';
        continue;
      }
      let text;
      if (typeof v === 'number') text = fmtNum(v);
      else if (Array.isArray(v) && v.length === 2 && typeof v[0] === 'number') text = fmtVec(v);
      else if (Array.isArray(v) && Array.isArray(v[0])) text = fmtMat(v);
      else text = '';
      badge.textContent = text;
      badge.style.display = text ? 'block' : 'none';
    }
  }

  /* ---------------- interaction ---------------- */

  select(id, additive = false) {
    if (!id) {
      this.selectedIds.clear();
      this.selectedId = null;
    } else if (additive) {
      if (this.selectedIds.has(id)) {
        this.selectedIds.delete(id);
        if (this.selectedId === id) {
          this.selectedId = [...this.selectedIds].pop() ?? null;
        }
      } else {
        this.selectedIds.add(id);
        this.selectedId = id;
      }
    } else {
      this.selectedIds = new Set([id]);
      this.selectedId = id;
    }
    for (const card of this.nodesEl.querySelectorAll('.node')) {
      card.classList.toggle('selected', this.selectedIds.has(card.dataset.id));
    }
    this.host.focus({ preventScroll: true });
    this.opts.onSelect?.(this.selectedId);
  }

  getSelection() {
    return [...this.selectedIds];
  }

  snapshot() {
    return JSON.parse(
      JSON.stringify({
        nodes: this.graph.nodes,
        edges: this.graph.edges,
        channels: this.graph.channels || [],
      }),
    );
  }

  checkpoint() {
    const snap = this.snapshot();
    this.history.push(snap);
    if (this.history.length > 80) this.history.shift();
    this.redoStack = [];
  }

  _applySnapshot(snap) {
    this.graph.nodes = snap.nodes;
    this.graph.edges = snap.edges;
    this.graph.channels = snap.channels || [];
    this.selectedId = null;
    this.selectedIds.clear();
    this.render();
    this.opts.onSelect?.(null);
  }

  undo() {
    if (!this.history.length) return;
    this.redoStack.push(this.snapshot());
    const snap = this.history.pop();
    this._applySnapshot(snap);
    this.opts.onChange?.({ type: 'undo' });
  }

  redo() {
    if (!this.redoStack.length) return;
    this.history.push(this.snapshot());
    const snap = this.redoStack.pop();
    this._applySnapshot(snap);
    this.opts.onChange?.({ type: 'redo' });
  }

  duplicateNode(id) {
    const node = this.graph.nodes.find((n) => n.id === id);
    if (!node) return null;
    if (getBlockDef(node.block)?.special) return null;
    this.checkpoint();
    const copy = JSON.parse(JSON.stringify(node));
    copy.id = `n_${this.nodeSeq++}`;
    copy.x += 34;
    copy.y += 34;
    copy.params = { ...(node.params || {}) };
    this.graph.nodes.push(copy);
    this.render();
    this.select(copy.id);
    this.opts.onChange?.({ type: 'duplicate', id: copy.id });
    return copy;
  }

  _screenToWorld(clientX, clientY) {
    const r = this.host.getBoundingClientRect();
    return {
      x: (clientX - r.left - this.pan.x) / this.zoom,
      y: (clientY - r.top - this.pan.y) / this.zoom,
    };
  }

  _startNodeDrag(e, node) {
    e.preventDefault();
    e.stopPropagation();
    this.host.focus({ preventScroll: true });
    this._drag = { node, sx: e.clientX, sy: e.clientY, ox: node.x, oy: node.y, moved: false };
    this._drag.card = this.nodesEl.querySelector(`.node[data-id="${node.id}"]`);
    if (this._drag.card) this._drag.card.style.zIndex = '5';
    const move = (ev) => {
      if (!this._drag) return;
      const dx = (ev.clientX - this._drag.sx) / this.zoom;
      const dy = (ev.clientY - this._drag.sy) / this.zoom;
      if (!this._drag.moved && Math.hypot(dx, dy) * this.zoom > 2) {
        this._drag.moved = true;
        this.checkpoint();
      }
      node.x = this._drag.ox + dx;
      node.y = this._drag.oy + dy;
      if (this._drag.card) {
        this._drag.card.style.left = `${node.x}px`;
        this._drag.card.style.top = `${node.y}px`;
      }
      this.renderWires();
    };
    const up = () => {
      const moved = !!this._drag?.moved;
      if (this._drag?.card) this._drag.card.style.zIndex = '';
      this._drag = null;
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      if (moved) this.opts.onLayout?.({ type: 'layout' });
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  }

  _onHostDown(e) {
    if (e.button !== 0 && e.button !== 1) return;
    if (e.target.closest('.node, .graph-toolbar, .port')) return;
    e.preventDefault();
    this.host.focus({ preventScroll: true });
    this.select(null);
    this._pan = { sx: e.clientX, sy: e.clientY, px: this.pan.x, py: this.pan.y };
    this.host.classList.add('panning');
    const move = (ev) => {
      if (!this._pan) return;
      this.pan.x = this._pan.px + (ev.clientX - this._pan.sx);
      this.pan.y = this._pan.py + (ev.clientY - this._pan.sy);
      this.applyTransform();
    };
    const up = () => {
      this._pan = null;
      this.host.classList.remove('panning');
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  }

  _onWheel(e) {
    e.preventDefault();
    const r = this.host.getBoundingClientRect();
    const cx = e.clientX - r.left;
    const cy = e.clientY - r.top;
    const wx = (cx - this.pan.x) / this.zoom;
    const wy = (cy - this.pan.y) / this.zoom;
    const factor = Math.exp(-e.deltaY * 0.0014);
    const nz = clamp(this.zoom * factor, 0.3, 2.2);
    this.pan.x = cx - wx * nz;
    this.pan.y = cy - wy * nz;
    this.zoom = nz;
    this.applyTransform();
  }

  zoomBy(factor) {
    const r = this.host.getBoundingClientRect();
    const cx = r.width / 2;
    const cy = r.height / 2;
    const wx = (cx - this.pan.x) / this.zoom;
    const wy = (cy - this.pan.y) / this.zoom;
    const nz = clamp(this.zoom * factor, 0.3, 2.2);
    this.pan.x = cx - wx * nz;
    this.pan.y = cy - wy * nz;
    this.zoom = nz;
    this.applyTransform();
  }

  _onKey(e) {
    if (e.target.matches('input, select, textarea')) return;
    const mod = e.ctrlKey || e.metaKey;
    if (mod && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      if (e.shiftKey) this.redo();
      else this.undo();
      return;
    }
    if (mod && e.key.toLowerCase() === 'y') {
      e.preventDefault();
      this.redo();
      return;
    }
    if (mod && e.key.toLowerCase() === 'd' && this.selectedId) {
      e.preventDefault();
      this.duplicateNode(this.selectedId);
      return;
    }
    if ((e.key === 'Delete' || e.key === 'Backspace') && this.selectedId) {
      e.preventDefault();
      this.removeNode(this.selectedId);
    }
  }

  _startWire(e, from, fromPort, type) {
    e.preventDefault();
    this._wire = { from, fromPort, type };
    const temp = document.createElementNS(NS, 'path');
    temp.setAttribute('class', 'wire temp');
    temp.setAttribute('stroke', TYPE_COLOR[type] || '#8aa');
    this.svg.append(temp);

    for (const port of this.nodesEl.querySelectorAll('.port.in')) {
      if (port.dataset.type === type) port.classList.add('compatible');
    }

    const move = (ev) => {
      const p = this._screenToWorld(ev.clientX, ev.clientY);
      const a = this.portPos(from, 'out', fromPort);
      if (a) temp.setAttribute('d', wirePath(a, p));
    };
    const up = (ev) => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      temp.remove();
      for (const port of this.nodesEl.querySelectorAll('.port.compatible')) {
        port.classList.remove('compatible');
      }
      const target = document.elementFromPoint(ev.clientX, ev.clientY);
      const input = target?.closest?.('.port.in');
      if (input && input.dataset.type === type) {
        this.connect(from, fromPort, input.dataset.node, input.dataset.port);
      }
      this._wire = null;
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  }

  /* ---------------- mutation ---------------- */

  connect(from, fromPort, to, toPort) {
    const fromNode = this.graph.nodes.find((n) => n.id === from);
    const toNode = this.graph.nodes.find((n) => n.id === to);
    if (!fromNode || !toNode) return;
    const outDef = (getBlockDef(fromNode.block)?.outputs || []).find((p) => p.key === fromPort);
    const inDef = (getBlockDef(toNode.block)?.inputs || []).find((p) => p.key === toPort);
    if (!outDef || !inDef || outDef.type !== inDef.type) return;
    this.checkpoint();
    this.graph.edges = this.graph.edges.filter((e) => !(e.to === to && e.toPort === toPort));
    this.graph.edges.push({
      id: `e_${this.edgeSeq++}`,
      from,
      fromPort,
      to,
      toPort,
    });
    this.renderWires();
    this.opts.onChange?.({ type: 'connect', from, to });
  }

  removeEdge(id) {
    if (!this.graph.edges.some((e) => e.id === id)) return;
    this.checkpoint();
    this.graph.edges = this.graph.edges.filter((e) => e.id !== id);
    this.renderWires();
    this.opts.onChange?.({ type: 'remove-edge', id });
  }

  removeNode(id) {
    const node = this.graph.nodes.find((n) => n.id === id);
    if (!node || getBlockDef(node.block)?.special) return;
    this.checkpoint();
    this.graph.nodes = this.graph.nodes.filter((n) => n.id !== id);
    this.graph.edges = this.graph.edges.filter((e) => e.from !== id && e.to !== id);
    this.selectedIds.delete(id);
    if (this.selectedId === id) this.selectedId = [...this.selectedIds].pop() ?? null;
    this.render();
    this.opts.onChange?.({ type: 'remove-node', id });
  }

  addNode(blockId, at) {
    if (!this.available.has(blockId)) return null;
    const def = getBlockDef(blockId);
    if (!def) return null;
    let pos = at;
    if (!pos) {
      const r = this.host.getBoundingClientRect();
      pos = this._screenToWorld(r.left + r.width / 2, r.top + r.height / 2);
      pos.x -= NODE_W / 2;
      pos.y -= 40;
    }
    this.checkpoint();
    const proto = { id: 'proto', block: blockId, x: 0, y: 0, params: {} };
    const pg = this.geometry(proto);
    const stepX = NODE_W + 34;
    const stepY = 140;
    let chosen = { x: pos.x, y: pos.y };
    let found = false;
    for (let ring = 0; ring < 7 && !found; ring++) {
      for (let dx = -ring; dx <= ring && !found; dx++) {
        for (let dy = -ring; dy <= ring && !found; dy++) {
          if (Math.max(Math.abs(dx), Math.abs(dy)) !== ring) continue;
          const cand = { x: pos.x + dx * stepX, y: pos.y + dy * stepY };
          const clash = this.graph.nodes.some((n) => {
            const ng = this.geometry(n);
            return !(
              cand.x + pg.w + 24 < n.x ||
              cand.x > n.x + ng.w + 24 ||
              cand.y + pg.h + 24 < n.y ||
              cand.y > n.y + ng.h + 24
            );
          });
          if (!clash) {
            chosen = cand;
            found = true;
          }
        }
      }
    }
    if (!found) {
      const maxX = Math.max(...this.graph.nodes.map((n) => n.x + this.geometry(n).w), 0);
      chosen = { x: maxX + 60, y: pos.y };
    }
    const node = {
      id: `n_${this.nodeSeq++}`,
      block: blockId,
      x: Math.round(chosen.x),
      y: Math.round(chosen.y),
      params: {},
    };
    for (const p of def.params || []) node.params[p.key] = p.default;
    this.graph.nodes.push(node);
    this.render();
    this.select(node.id);
    this.opts.onChange?.({ type: 'add-node', id: node.id, block: blockId });
    return node;
  }

  unpackCustomBlock(id) {
    const node = this.graph.nodes.find((n) => n.id === id);
    if (!node) return false;
    const def = getCustomDef(node.block);
    if (!def) return false;
    const ok = confirm(
      `Unpack "${def.name}" into its internal blocks?\n\nThe custom block remains in your library; its internal state starts fresh.`,
    );
    if (!ok) return false;
    this.checkpoint();
    const res = unpackCustomBlock(this.graph, id);
    if (res.error) {
      alert(res.error);
      return false;
    }
    this.selectedId = null;
    this.selectedIds.clear();
    this.opts.onSelect?.(null);
    this.render();
    this.opts.onChange?.({ type: 'unpack', id });
    requestAnimationFrame(() => this.fitView());
    return true;
  }

  groupSelection(name, description) {
    const ids = [...this.selectedIds];
    if (ids.length < 2) return { error: 'Select at least two blocks to group.' };
    this.checkpoint();
    const result = makeGroupedBlock(this.graph, ids, name, description);
    if (result.error) return result;
    registerCustomBlock(result.def);
    this.available.add(result.def.id);
    this.selectedIds.clear();
    this.selectedId = result.node.id;
    this.render();
    this.select(result.node.id);
    this.opts.onChange?.({ type: 'group', def: result.def });
    requestAnimationFrame(() => this.fitView());
    return { ok: true, def: result.def };
  }

  graphBounds() {
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const node of this.graph.nodes) {
      const g = this.geometry(node);
      minX = Math.min(minX, node.x);
      minY = Math.min(minY, node.y);
      maxX = Math.max(maxX, node.x + g.w);
      maxY = Math.max(maxY, node.y + g.h);
    }
    if (!Number.isFinite(minX)) return { minX: 0, minY: 0, maxX: 600, maxY: 400 };
    return { minX, minY, maxX, maxY };
  }

  /** Create the managed source/sink nodes for a freshly declared channel. */
  addChannelNodes(channel) {
    const b = this.graphBounds();
    const y = b.maxY + 90;
    const src = {
      id: `ch_src_${this.nodeSeq++}`,
      block: `state_src_${channel.type}`,
      x: b.minX,
      y,
      params: { channel: channel.id },
    };
    const sink = {
      id: `ch_snk_${this.nodeSeq++}`,
      block: `state_sink_${channel.type}`,
      x: b.maxX + 250,
      y,
      params: { channel: channel.id },
    };
    this.graph.nodes.push(src, sink);
    this.render();
    this.fitView();
    return { src, sink };
  }

  removeChannelNodes(channelId) {
    const ids = new Set(
      this.graph.nodes
        .filter(
          (n) =>
            (n.block.startsWith('state_src_') || n.block.startsWith('state_sink_')) &&
            n.params?.channel === channelId,
        )
        .map((n) => n.id),
    );
    if (!ids.size) return;
    this.graph.nodes = this.graph.nodes.filter((n) => !ids.has(n.id));
    this.graph.edges = this.graph.edges.filter((e) => !ids.has(e.from) && !ids.has(e.to));
    if (ids.has(this.selectedId)) {
      this.selectedId = null;
      this.opts.onSelect?.(null);
    }
    this.render();
  }

  decomposeNode(id) {
    const node = this.graph.nodes.find((n) => n.id === id);
    if (!node) return false;
    const result = buildDecomposition(node, this.graph);
    if (!result) return false;
    const name = getBlockDef(node.block)?.name || node.block;
    const ok = confirm(
      `Decompose ${name} into ${result.nodes.length} primitive blocks?\n\nThe shortcut's internal state will be replaced by new state channels and will start fresh.`,
    );
    if (!ok) return false;
    this.checkpoint();

    const oldEdges = this.graph.edges.filter((e) => e.from === id || e.to === id);
    this.graph.nodes = this.graph.nodes.filter((n) => n.id !== id);
    this.graph.edges = this.graph.edges.filter((e) => e.from !== id && e.to !== id);

    if (!this.graph.channels) this.graph.channels = [];
    for (const ch of result.channels) {
      if (!this.graph.channels.some((c) => c.id === ch.id)) this.graph.channels.push(ch);
    }
    // Place the expanded graph in a clear band below the existing solver.
    const bounds = this.graphBounds();
    const top = Math.min(...result.nodes.map((n) => n.y));
    const dy = bounds.maxY + 140 - top;
    for (const n of result.nodes) n.y += dy;
    this.graph.nodes.push(...result.nodes);
    this.graph.edges.push(...result.edges);

    const addEdge = (from, fromPort, to, toPort) => {
      this.graph.edges = this.graph.edges.filter((e) => !(e.to === to && e.toPort === toPort));
      this.graph.edges.push({ id: `e_${this.edgeSeq++}`, from, fromPort, to, toPort });
    };
    for (const ed of oldEdges) {
      if (ed.to === id) {
        for (const t of result.boundary.inputs?.[ed.toPort] || []) {
          addEdge(ed.from, ed.fromPort, t.node, t.port);
        }
      }
      if (ed.from === id) {
        const out = result.boundary.outputs?.[ed.fromPort];
        if (out) addEdge(out.node, out.port, ed.to, ed.toPort);
      }
    }

    this.selectedId = null;
    this.selectedIds.clear();
    this.opts.onSelect?.(null);
    this.render();
    this.opts.onChange?.({ type: 'decompose', id });
    requestAnimationFrame(() => this.focusNodes(result.nodes));
    return true;
  }

  focusNodes(nodes, zoom = 0.82) {
    if (!nodes || !nodes.length) return;
    const r = this.host.getBoundingClientRect();
    if (!r.width || !r.height) return;
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const node of nodes) {
      const g = this.geometry(node);
      minX = Math.min(minX, node.x);
      minY = Math.min(minY, node.y);
      maxX = Math.max(maxX, node.x + g.w);
      maxY = Math.max(maxY, node.y + g.h);
    }
    const bw = Math.max(1, maxX - minX);
    const bh = Math.max(1, maxY - minY);
    this.zoom = zoom;
    this.pan.x = bw * zoom < r.width ? (r.width - bw * zoom) / 2 - minX * zoom : 30 - minX * zoom;
    this.pan.y = bh * zoom < r.height ? (r.height - bh * zoom) / 2 - minY * zoom : 30 - minY * zoom;
    this.applyTransform();
  }

  fitView() {
    if (!this.graph.nodes.length) return;
    const r = this.host.getBoundingClientRect();
    if (!r.width || !r.height) return;
    const { minX, minY, maxX, maxY } = this.graphBounds();
    const pad = 26;
    const bw = Math.max(1, maxX - minX);
    const bh = Math.max(1, maxY - minY);
    const z = clamp(Math.min((r.width - pad * 2) / bw, (r.height - pad * 2) / bh), 0.3, 1.15);
    this.zoom = z;
    this.pan.x = (r.width - bw * z) / 2 - minX * z;
    this.pan.y = (r.height - bh * z) / 2 - minY * z;
    this.applyTransform();
  }
}

function wirePath(a, b) {
  const dx = Math.max(36, Math.abs(b.x - a.x) * 0.5);
  return `M ${a.x} ${a.y} C ${a.x + dx} ${a.y}, ${b.x - dx} ${b.y}, ${b.x} ${b.y}`;
}
