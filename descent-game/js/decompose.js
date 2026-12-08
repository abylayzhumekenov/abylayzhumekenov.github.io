// Expand stateful shortcut blocks into primitive state-channel graphs.
// Each builder returns nodes/edges/channels plus a boundary map telling the
// editor how to reconnect the old node's incoming and outgoing wires.

function uniqueChannelId(channels, base) {
  const used = new Set((channels || []).map((c) => c.id));
  if (!used.has(base)) return base;
  let i = 2;
  while (used.has(`${base}${i}`)) i += 1;
  return `${base}${i}`;
}

function idFactory(node) {
  let k = 0;
  return {
    node: (block, x, y, params = {}) => {
      const id = `dc_${node.id}_${k++}`;
      return { id, block, x, y, params };
    },
    edge: (from, fromPort, to, toPort) => ({ id: `de_${node.id}_${k++}`, from, fromPort, to, toPort }),
  };
}

export function decomposeMomentum(node, graph) {
  const vId = uniqueChannelId(graph.channels, 'v');
  const beta = Number.isFinite(node.params?.beta) ? node.params.beta : 0.9;
  const bx = node.x;
  const by = node.y;
  const { edge: E } = idFactory(node);

  let k = 0;
  const nodes = [];
  const push = (block, x, y, params = {}) => {
    const n = { id: `dc_${node.id}_${k++}`, block, x, y, params };
    nodes.push(n);
    return n.id;
  };

  const src = push('state_src_vec', bx - 300, by, { channel: vId });
  const betaN = push('num_const', bx - 300, by + 110, { v: beta });
  const scaleN = push('vec_scale', bx - 90, by);
  const addN = push('vec_add', bx + 120, by);
  const sink = push('state_sink_vec', bx + 330, by, { channel: vId });

  const edges = [
    E(src, 'value', scaleN, 'v'),
    E(betaN, 'v', scaleN, 's'),
    E(scaleN, 'v', addN, 'a'),
    E(addN, 'v', sink, 'next'),
  ];

  return {
    nodes,
    edges,
    channels: [{ id: vId, type: 'vec', init: [0, 0] }],
    boundary: {
      inputs: { g: [{ node: addN, port: 'b' }] },
      outputs: { v: { node: addN, port: 'v' } },
    },
  };
}

export function decomposeBfgs(node, graph) {
  const existing = graph.channels || [];
  const xId = uniqueChannelId(existing, 'bx');
  const gId = uniqueChannelId(existing, 'bg');
  const HId = uniqueChannelId(existing, 'bH');
  const initId = uniqueChannelId(existing, 'binit');
  const bx = node.x;
  const by = node.y;
  const { edge: E } = idFactory(node);

  let k = 0;
  const N = (block, x, y, params = {}) => ({ id: `dc_${node.id}_${k++}`, block, x, y, params });
  const nodes = [];
  const push = (n) => {
    nodes.push(n);
    return n.id;
  };

  const srcX = push(N('state_src_vec', bx - 780, by - 150, { channel: xId }));
  const srcG = push(N('state_src_vec', bx - 780, by - 30, { channel: gId }));
  const srcH = push(N('state_src_mat', bx - 780, by + 90, { channel: HId }));
  const srcInit = push(N('state_src_num', bx - 780, by + 210, { channel: initId }));

  const sN = push(N('vec_sub', bx - 540, by - 150));
  const yN = push(N('vec_sub', bx - 540, by - 30));
  const dotN = push(N('vec_dot', bx - 300, by - 90));
  const epsN = push(N('num_const', bx - 300, by + 30, { v: 1e-12 }));
  const cmpN = push(N('num_cmp', bx - 300, by + 150));
  const useN = push(N('num_mul', bx - 80, by + 150));
  const oneN = push(N('num_const', bx - 80, by + 270, { v: 1 }));
  const rhoN = push(N('num_div', bx - 300, by + 270));
  const negOneN = push(N('num_const', bx - 300, by + 390, { v: -1 }));
  const negRhoN = push(N('num_mul', bx - 80, by + 390));

  const outerSy = push(N('mat_outer', bx - 80, by - 230));
  const rhoSy = push(N('mat_scale', bx + 140, by - 230));
  const eyeN = push(N('mat_eye', bx + 140, by + 10));
  const AN = push(N('mat_add', bx + 360, by - 150));
  const AH = push(N('mat_mul', bx + 580, by - 150));
  const AT = push(N('mat_transpose', bx + 580, by - 30));
  const AHA = push(N('mat_mul', bx + 800, by - 150));
  const outerSs = push(N('mat_outer', bx + 140, by + 150));
  const rhoSs = push(N('mat_scale', bx + 360, by + 150));
  const Hnew = push(N('mat_add', bx + 800, by + 20));
  const Hused = push(N('mat_select', bx + 800, by + 160));
  const mv = push(N('mat_vec', bx + 1020, by + 160));

  const outX = push(N('state_sink_vec', bx + 1020, by - 150, { channel: xId }));
  const outG = push(N('state_sink_vec', bx + 1020, by - 30, { channel: gId }));
  const outH = push(N('state_sink_mat', bx + 1020, by + 280, { channel: HId }));
  const outInit = push(N('state_sink_num', bx + 800, by + 300, { channel: initId }));

  const edges = [
    // s = x - bx, y = g - bg.  s.a / y.a are boundary inputs.
    E(srcX, 'value', sN, 'b'),
    E(srcG, 'value', yN, 'b'),

    // dot and guard.
    E(yN, 'v', dotN, 'a'),
    E(sN, 'v', dotN, 'b'),
    E(epsN, 'v', cmpN, 'a'),
    E(dotN, 'v', cmpN, 'b'),
    E(cmpN, 'v', useN, 'a'),
    E(srcInit, 'value', useN, 'b'),

    // rho and negRho.
    E(oneN, 'v', rhoN, 'a'),
    E(dotN, 'v', rhoN, 'b'),
    E(rhoN, 'v', negRhoN, 'a'),
    E(negOneN, 'v', negRhoN, 'b'),

    // A = I - rho * s y^T
    E(sN, 'v', outerSy, 'a'),
    E(yN, 'v', outerSy, 'b'),
    E(outerSy, 'M', rhoSy, 'M'),
    E(negRhoN, 'v', rhoSy, 's'),
    E(eyeN, 'M', AN, 'A'),
    E(rhoSy, 'M', AN, 'B'),

    // H_new = A H A^T + rho s s^T
    E(AN, 'M', AH, 'A'),
    E(srcH, 'value', AH, 'B'),
    E(AN, 'M', AT, 'M'),
    E(AH, 'M', AHA, 'A'),
    E(AT, 'M', AHA, 'B'),
    E(sN, 'v', outerSs, 'a'),
    E(sN, 'v', outerSs, 'b'),
    E(outerSs, 'M', rhoSs, 'M'),
    E(rhoN, 'v', rhoSs, 's'),
    E(AHA, 'M', Hnew, 'A'),
    E(rhoSs, 'M', Hnew, 'B'),

    // Guard and direction.
    E(useN, 'v', Hused, 'c'),
    E(Hnew, 'M', Hused, 'a'),
    E(srcH, 'value', Hused, 'b'),
    E(Hused, 'M', mv, 'M'),

    // State sinks that are internally known.
    E(Hused, 'M', outH, 'next'),
    E(oneN, 'v', outInit, 'next'),
  ];

  return {
    nodes,
    edges,
    channels: [
      { id: xId, type: 'vec', init: [0, 0] },
      { id: gId, type: 'vec', init: [0, 0] },
      { id: HId, type: 'mat', init: [[1, 0], [0, 1]] },
      { id: initId, type: 'num', init: 0 },
    ],
    boundary: {
      inputs: {
        x: [
          { node: sN, port: 'a' },
          { node: outX, port: 'next' },
        ],
        g: [
          { node: yN, port: 'a' },
          { node: outG, port: 'next' },
          { node: mv, port: 'v' },
        ],
      },
      outputs: { d: { node: mv, port: 'y' } },
    },
  };
}

export function buildDecomposition(node, graph) {
  if (node.block === 'momentum') return decomposeMomentum(node, graph);
  if (node.block === 'bfgs') return decomposeBfgs(node, graph);
  return null;
}
