// Custom compound blocks: definitions are plain data, executed by the engine
// with per-instance scoped state. The library lives in localStorage.

import { BLOCKS } from './blocks.js';
import { loadCustomBlocks, saveCustomBlocks } from './storage.js';

const SCHEMA_VERSION = 1;

let defs = {};
const descriptors = new Map();
let edgeSeq = 0;

function eid() {
  return `ge_${Date.now().toString(36)}_${edgeSeq++}`;
}

function makeDescriptor(def) {
  return {
    id: def.id,
    name: def.name,
    cat: 'Custom',
    cost: 'varies',
    custom: true,
    definition: def,
    desc: def.description || `Custom block "${def.name}".`,
    details:
      def.description ||
      'A reusable block built from other blocks. It keeps its own state channels, scoped per instance. Select it to inspect its ports; use Duplicate to reuse it again.',
    inputs: def.inputs.map((p) => ({
      key: p.key,
      label: p.label,
      type: p.type,
      desc: p.desc || 'Boundary input supplied by the parent graph.',
    })),
    outputs: def.outputs.map((p) => ({
      key: p.key,
      label: p.label,
      type: p.type,
      desc: p.desc || 'Boundary output produced by the internal graph.',
    })),
    params: [],
  };
}

function refreshDescriptors() {
  descriptors.clear();
  for (const def of Object.values(defs)) {
    if (!def || def.schemaVersion !== SCHEMA_VERSION) continue;
    descriptors.set(def.id, makeDescriptor(def));
  }
}

export function initCustomBlocks() {
  const loaded = loadCustomBlocks();
  defs = {};
  for (const [id, def] of Object.entries(loaded || {})) {
    if (def && def.schemaVersion === SCHEMA_VERSION && def.id === id) defs[id] = def;
  }
  refreshDescriptors();
}

export function getBlockDef(id) {
  return BLOCKS[id] || descriptors.get(id);
}

export function getCustomDef(id) {
  return defs[id];
}

export function isCustomBlock(id) {
  return !!defs[id];
}

export function allCustomBlocks() {
  return Object.values(defs);
}

export function registerCustomBlock(def) {
  defs[def.id] = def;
  saveCustomBlocks(defs);
  refreshDescriptors();
}

export function removeCustomBlock(id) {
  if (!defs[id]) return false;
  delete defs[id];
  saveCustomBlocks(defs);
  refreshDescriptors();
  return true;
}

export function customBlocksUsedInGraph(graph) {
  const used = new Set();
  for (const n of graph?.nodes || []) if (defs[n.block]) used.add(n.block);
  return used;
}

/**
 * Replace a selection of nodes with one custom block.
 * Mutates `graph`. Returns { def, node } or { error }.
 */
export function groupSelection(graph, ids, name, description) {
  const idSet = new Set(ids);
  const nodes = graph.nodes.filter((n) => idSet.has(n.id));
  if (nodes.length < 2) return { error: 'Select at least two blocks to group.' };

  for (const n of nodes) {
    if (n.block === 'x_src' || n.block === 'x_sink') {
      return { error: 'The Current x / Next x boundary cannot be grouped.' };
    }
  }
  const byId = new Map(graph.nodes.map((n) => [n.id, n]));

  const internalEdges = graph.edges.filter((e) => idSet.has(e.from) && idSet.has(e.to));
  const incoming = graph.edges.filter((e) => !idSet.has(e.from) && idSet.has(e.to));
  const outgoing = graph.edges.filter((e) => idSet.has(e.from) && !idSet.has(e.to));

  // Every required input in the selection must be internally connected or an
  // incoming boundary edge; otherwise the custom block would be born invalid.
  for (const n of nodes) {
    const def = getBlockDef(n.block);
    if (!def) return { error: `Unknown block "${n.block}".` };
    for (const p of def.inputs || []) {
      if (p.optional) continue;
      const fedInternally = internalEdges.some((e) => e.to === n.id && e.toPort === p.key);
      const fedOutside = incoming.some((e) => e.to === n.id && e.toPort === p.key);
      if (!fedInternally && !fedOutside) {
        return { error: `${def.name} has an unconnected input "${p.label}".` };
      }
    }
  }

  // Channels must be fully contained, with no reads/writes crossing the boundary.
  const internalChannels = [];
  const takenChannels = new Set();
  for (const ch of graph.channels || []) {
    const src = nodes.find((n) => n.block === `state_src_${ch.type}` && n.params?.channel === ch.id);
    const sink = nodes.find((n) => n.block === `state_sink_${ch.type}` && n.params?.channel === ch.id);
    if (!src && !sink) continue;
    if (!src || !sink) return { error: `State channel "${ch.id}" is partially selected.` };
    if (graph.edges.some((e) => e.from === src.id && !idSet.has(e.to))) {
      return { error: `State channel "${ch.id}" is read outside the selection.` };
    }
    internalChannels.push(JSON.parse(JSON.stringify(ch)));
    takenChannels.add(ch.id);
  }

  // One boundary input per distinct external source port.
  const inputMap = new Map();
  for (const e of incoming) {
    const srcKey = `${e.from}|${e.fromPort}`;
    if (!inputMap.has(srcKey)) {
      const target = byId.get(e.to);
      const targetDef = getBlockDef(target.block);
      const port = (targetDef.inputs || []).find((p) => p.key === e.toPort);
      const source = byId.get(e.from);
      const sourceDef = getBlockDef(source.block);
      const sourcePort = (sourceDef?.outputs || []).find((p) => p.key === e.fromPort);
      inputMap.set(srcKey, {
        key: `in${inputMap.size + 1}`,
        label: sourcePort?.label || port?.label || `in${inputMap.size + 1}`,
        type: port?.type || sourcePort?.type || 'num',
        from: e.from,
        fromPort: e.fromPort,
        targets: [],
      });
    }
    inputMap.get(srcKey).targets.push({ node: e.to, port: e.toPort });
  }

  // One boundary output per distinct internal source port.
  const outputMap = new Map();
  for (const e of outgoing) {
    const srcKey = `${e.from}|${e.fromPort}`;
    if (!outputMap.has(srcKey)) {
      const source = byId.get(e.from);
      const sourceDef = getBlockDef(source.block);
      const port = (sourceDef.outputs || []).find((p) => p.key === e.fromPort);
      const target = byId.get(e.to);
      const targetDef = getBlockDef(target.block);
      const targetPort = (targetDef?.inputs || []).find((p) => p.key === e.toPort);
      outputMap.set(srcKey, {
        key: `out${outputMap.size + 1}`,
        label: targetPort?.label || port?.label || `out${outputMap.size + 1}`,
        type: port?.type || targetPort?.type || 'num',
        source: { node: e.from, port: e.fromPort },
        targets: [],
      });
    }
    outputMap.get(srcKey).targets.push({ node: e.to, port: e.toPort });
  }

  const def = {
    schemaVersion: SCHEMA_VERSION,
    id: `cb_${Date.now().toString(36)}_${Math.floor(Math.random() * 1e6).toString(36)}`,
    name: (name || 'Custom block').trim() || 'Custom block',
    description: (description || '').trim(),
    channels: internalChannels,
    nodes: nodes.map((n) => JSON.parse(JSON.stringify(n))),
    edges: internalEdges.map((e) => JSON.parse(JSON.stringify(e))),
    inputs: [...inputMap.values()],
    outputs: [...outputMap.values()],
  };

  const cx = nodes.reduce((s, n) => s + n.x, 0) / nodes.length;
  const cy = nodes.reduce((s, n) => s + n.y, 0) / nodes.length;
  const node = {
    id: `n_${Date.now().toString(36)}_${Math.floor(Math.random() * 1e6).toString(36)}`,
    block: def.id,
    x: Math.round(cx),
    y: Math.round(cy),
    params: {},
  };

  graph.nodes = graph.nodes.filter((n) => !idSet.has(n.id));
  graph.edges = graph.edges.filter((e) => !idSet.has(e.from) && !idSet.has(e.to));
  graph.channels = (graph.channels || []).filter((c) => !takenChannels.has(c.id));
  graph.nodes.push(node);

  for (const inp of def.inputs) {
    graph.edges.push({ id: eid(), from: inp.from, fromPort: inp.fromPort, to: node.id, toPort: inp.key });
  }
  for (const out of def.outputs) {
    for (const t of out.targets) {
      graph.edges.push({ id: eid(), from: node.id, fromPort: out.key, to: t.node, toPort: t.port });
    }
  }

  return { def, node };
}


/** Replace a custom block node with its internal nodes/edges, reconnecting the boundary. */
export function unpackCustomBlock(graph, nodeId) {
  const node = (graph.nodes || []).find((n) => n.id === nodeId);
  if (!node) return { error: 'Block not found.' };
  const def = defs[node.block];
  if (!def) return { error: 'Not a custom block.' };

  const oldIn = graph.edges.filter((e) => e.to === nodeId);
  const oldOut = graph.edges.filter((e) => e.from === nodeId);

  const channelMap = new Map();
  const usedChannels = new Set((graph.channels || []).map((c) => c.id));
  for (const ch of def.channels || []) {
    let id = `u_${nodeId}_${ch.id}`;
    let k = 2;
    while (usedChannels.has(id)) id = `u_${nodeId}_${ch.id}${k++}`;
    usedChannels.add(id);
    channelMap.set(ch.id, id);
  }

  const nodeMap = new Map();
  const stamp = Date.now().toString(36);
  for (let i = 0; i < (def.nodes || []).length; i++) {
    const src = def.nodes[i];
    nodeMap.set(src.id, `u_${nodeId}_${stamp}_${i}`);
  }

  const newNodes = (def.nodes || []).map((src) => {
    const copy = JSON.parse(JSON.stringify(src));
    copy.id = nodeMap.get(src.id);
    if (copy.params?.channel && channelMap.has(copy.params.channel)) {
      copy.params.channel = channelMap.get(copy.params.channel);
    }
    return copy;
  });

  const newEdges = (def.edges || []).map((src) => ({
    id: `ue_${stamp}_${edgeSeq++}`,
    from: nodeMap.get(src.from),
    fromPort: src.fromPort,
    to: nodeMap.get(src.to),
    toPort: src.toPort,
  }));

  const channels = (def.channels || []).map((ch) => ({
    ...JSON.parse(JSON.stringify(ch)),
    id: channelMap.get(ch.id),
  }));

  graph.nodes = graph.nodes.filter((n) => n.id !== nodeId);
  graph.edges = graph.edges.filter((e) => e.from !== nodeId && e.to !== nodeId);
  graph.channels = [...(graph.channels || []), ...channels];
  graph.nodes.push(...newNodes);
  graph.edges.push(...newEdges);

  for (const e of oldIn) {
    const input = (def.inputs || []).find((p) => p.key === e.toPort);
    if (!input) continue;
    for (const t of input.targets || []) {
      graph.edges.push({
        id: `ue_${stamp}_${edgeSeq++}`,
        from: e.from,
        fromPort: e.fromPort,
        to: nodeMap.get(t.node),
        toPort: t.port,
      });
    }
  }
  for (const e of oldOut) {
    const output = (def.outputs || []).find((p) => p.key === e.fromPort);
    if (!output) continue;
    graph.edges.push({
      id: `ue_${stamp}_${edgeSeq++}`,
      from: nodeMap.get(output.source.node),
      fromPort: output.source.port,
      to: e.to,
      toPort: e.toPort,
    });
  }

  return { ok: true, nodes: newNodes, channels };
}
