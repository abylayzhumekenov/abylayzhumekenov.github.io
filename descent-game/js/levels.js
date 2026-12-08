// The eight maps. Each level is a pure 2D objective plus presentation metadata,
// a budget of function evaluations, and a starter solver graph.

import { rotatedQuad } from './math.js';

export const CHAPTERS = [
  {
    id: 1,
    title: 'Order Zero',
    subtitle: 'Sample, compare, move.',
    blurb: 'No derivatives. Just probe the terrain and follow it downhill.',
  },
  {
    id: 2,
    title: 'First Order',
    subtitle: 'Find the slope.',
    blurb: 'Finite differences reveal a direction. It costs evals — spend them well.',
  },
  {
    id: 3,
    title: 'Second Order',
    subtitle: 'Feel the curvature.',
    blurb: 'Hessians and quasi-Newton updates turn long valleys into short walks.',
  },
  {
    id: 4,
    title: 'Field Tests',
    subtitle: 'No instructions.',
    blurb: 'Full toolbox. Diagnose the terrain and choose the method yourself.',
  },
];

const bowl = {
  f: (x, y) => 0.5 * (x * x + y * y),
  grad: (x, y) => [x, y],
  hess: () => [
    [1, 0],
    [0, 1],
  ],
};

const ridge = rotatedQuad(1, 20, 25);
const valley = rotatedQuad(1, 8, 35);
const corridor = rotatedQuad(1, 400, 20);

const curvedValley = {
  f: (x, y) => {
    const d = y - x * x;
    return d * d + 0.05 * x * x;
  },
  grad: (x, y) => {
    const d = y - x * x;
    return [-4 * x * d + 0.1 * x, 2 * d];
  },
  hess: (x, y) => {
    const d = y - x * x;
    return [
      [-4 * d + 8 * x * x + 0.1, -4 * x],
      [-4 * x, 2],
    ];
  },
};

const saddle = {
  f: (x, y) => x * x - y * y + 0.05 * (x ** 4 + y ** 4),
  grad: (x, y) => [2 * x + 0.2 * x ** 3, -2 * y + 0.2 * y ** 3],
  hess: (x, y) => [
    [2 + 0.6 * x * x, 0],
    [0, -2 + 0.6 * y * y],
  ],
};

const rough = {
  f: (x, y) => 0.5 * (x * x + y * y) + 0.02 * (Math.sin(10 * x) ** 2 + Math.sin(10 * y) ** 2),
  grad: (x, y) => [x + 0.5 * Math.sin(20 * x), y + 0.5 * Math.sin(20 * y)],
  hess: (x, y) => [
    [1 + 10 * Math.cos(20 * x), 0],
    [0, 1 + 10 * Math.cos(20 * y)],
  ],
};

const nonsmooth = (() => {
  const t = (30 * Math.PI) / 180;
  const c = Math.cos(t);
  const s = Math.sin(t);
  return {
    f: (x, y) => {
      const u = c * x + s * y;
      const v = -s * x + c * y;
      return Math.abs(u) + 2 * Math.abs(v);
    },
    grad: (x, y) => {
      const u = c * x + s * y;
      const v = -s * x + c * y;
      const su = Math.sign(u);
      const sv = Math.sign(v);
      return [c * su - 2 * s * sv, s * su + 2 * c * sv];
    },
    hess: () => [
      [0, 0],
      [0, 0],
    ],
  };
})();

const needle = {
  f: (x, y) => {
    const d = y - x * x;
    return d * d + 0.001 * x * x;
  },
  grad: (x, y) => {
    const d = y - x * x;
    return [-4 * x * d + 0.002 * x, 2 * d];
  },
  hess: (x, y) => {
    const d = y - x * x;
    return [
      [-4 * d + 8 * x * x + 0.002, -4 * x],
      [-4 * x, 2],
    ];
  },
};

const rosenbrock = {
  f: (x, y) => {
    const a = 1 - x;
    const b = y - x * x;
    return a * a + 100 * b * b;
  },
  grad: (x, y) => {
    const b = y - x * x;
    return [-2 * (1 - x) - 400 * x * b, 200 * b];
  },
  hess: (x, y) => {
    const b = y - x * x;
    return [
      [2 - 400 * b + 800 * x * x, -400 * x],
      [-400 * x, 200],
    ];
  },
};

/* ------------------------------------------------------------------ */
/* Graph construction helpers                                          */
/* ------------------------------------------------------------------ */

let autoId = 0;
function n(block, x, y, params = {}, id) {
  return { id: id || `n${autoId++}`, block, x, y, params };
}
function e(from, fromPort, to, toPort) {
  return { id: `e${autoId++}`, from, fromPort, to, toPort };
}

function buildStarter(level) {
  autoId = 0;
  if (level.template === 'compass') {
    const compass = n('compass', 240, 170, { delta0: 0.5 }, 'compass');
    return {
      nodes: [n('x_src', 20, 200, {}, 'src'), compass, n('x_sink', 520, 200, {}, 'sink')],
      edges: [e('src', 'x', 'compass', 'x'), e('compass', 'xnew', 'sink', 'x')],
    };
  }

  if (level.template === 'gd') {
    const grad = n('grad_fwd', 210, 70, { h: 1e-3 }, 'grad');
    const step = n('step_const', 210, 220, { alpha: 0.3 }, 'step');
    const update = n('update', 430, 140, { sign: 1 }, 'update');
    return {
      nodes: [
        n('x_src', 20, 170, {}, 'src'),
        grad,
        step,
        update,
        n('x_sink', 650, 140, {}, 'sink'),
      ],
      edges: [
        e('src', 'x', 'grad', 'x'),
        e('src', 'x', 'update', 'x'),
        e('grad', 'g', 'update', 'd'),
        e('step', 'alpha', 'update', 'a'),
        e('update', 'xnew', 'sink', 'x'),
      ],
    };
  }

  if (level.template === 'gd_bt') {
    const f = n('f', 210, 40, {}, 'f');
    const grad = n('grad_central', 210, 170, { h: 1e-4 }, 'grad');
    const bt = n('backtrack', 430, 40, { alpha0: 1, rho: 0.5 }, 'bt');
    const update = n('update', 430, 300, { sign: 1 }, 'update');
    return {
      nodes: [
        n('x_src', 20, 210, {}, 'src'),
        f,
        grad,
        bt,
        update,
        n('x_sink', 650, 300, {}, 'sink'),
      ],
      edges: [
        e('src', 'x', 'f', 'x'),
        e('src', 'x', 'grad', 'x'),
        e('src', 'x', 'bt', 'x'),
        e('grad', 'g', 'bt', 'd'),
        e('f', 'f', 'bt', 'f0'),
        e('src', 'x', 'update', 'x'),
        e('grad', 'g', 'update', 'd'),
        e('bt', 'alpha', 'update', 'a'),
        e('update', 'xnew', 'sink', 'x'),
      ],
    };
  }

  if (level.template === 'momentum') {
    const f = n('f', 200, 50, {}, 'f');
    const grad = n('grad_central', 200, 180, { h: 1e-4 }, 'grad');
    const mom = n('momentum', 400, 50, { beta: 0.9 }, 'mom');
    const bt = n('backtrack', 600, 50, { alpha0: 1, rho: 0.5 }, 'bt');
    const update = n('update', 600, 300, { sign: 1 }, 'update');
    return {
      nodes: [
        n('x_src', 20, 220, {}, 'src'),
        f,
        grad,
        mom,
        bt,
        update,
        n('x_sink', 800, 300, {}, 'sink'),
      ],
      edges: [
        e('src', 'x', 'f', 'x'),
        e('src', 'x', 'grad', 'x'),
        e('src', 'x', 'mom', 'x'),
        e('src', 'x', 'bt', 'x'),
        e('grad', 'g', 'mom', 'g'),
        e('mom', 'v', 'bt', 'd'),
        e('f', 'f', 'bt', 'f0'),
        e('src', 'x', 'update', 'x'),
        e('mom', 'v', 'update', 'd'),
        e('bt', 'alpha', 'update', 'a'),
        e('update', 'xnew', 'sink', 'x'),
      ],
    };
  }

  if (level.template === 'newton') {
    const f = n('f', 200, 40, {}, 'f');
    const grad = n('grad_central', 200, 150, { h: 1e-3 }, 'grad');
    const hess = n('hess_fd', 200, 320, { h: 1e-3 }, 'hess');
    const inv = n('mat_inv', 400, 320, {}, 'inv');
    const bt = n('backtrack', 600, 40, { alpha0: 1, rho: 0.5 }, 'bt');
    const mv = n('mat_vec', 600, 300, {}, 'mv');
    const update = n('update', 600, 460, { sign: 1 }, 'update');
    return {
      nodes: [
        n('x_src', 20, 260, {}, 'src'),
        f,
        grad,
        hess,
        inv,
        mv,
        bt,
        update,
        n('x_sink', 800, 460, {}, 'sink'),
      ],
      edges: [
        e('src', 'x', 'f', 'x'),
        e('src', 'x', 'grad', 'x'),
        e('src', 'x', 'hess', 'x'),
        e('hess', 'H', 'inv', 'M'),
        e('inv', 'Minv', 'mv', 'M'),
        e('grad', 'g', 'mv', 'v'),
        e('src', 'x', 'bt', 'x'),
        e('mv', 'y', 'bt', 'd'),
        e('f', 'f', 'bt', 'f0'),
        e('src', 'x', 'update', 'x'),
        e('mv', 'y', 'update', 'd'),
        e('bt', 'alpha', 'update', 'a'),
        e('update', 'xnew', 'sink', 'x'),
      ],
    };
  }

  if (level.template === 'bfgs') {
    const f = n('f', 200, 60, {}, 'f');
    const grad = n('grad_fwd', 200, 190, { h: 1e-4 }, 'grad');
    const bfgs = n('bfgs', 400, 190, {}, 'bfgs');
    const bt = n('backtrack', 600, 60, { alpha0: 1, rho: 0.5 }, 'bt');
    const update = n('update', 600, 310, { sign: 1 }, 'update');
    return {
      nodes: [
        n('x_src', 20, 230, {}, 'src'),
        f,
        grad,
        bfgs,
        bt,
        update,
        n('x_sink', 800, 310, {}, 'sink'),
      ],
      edges: [
        e('src', 'x', 'f', 'x'),
        e('src', 'x', 'grad', 'x'),
        e('src', 'x', 'bfgs', 'x'),
        e('grad', 'g', 'bfgs', 'g'),
        e('src', 'x', 'bt', 'x'),
        e('bfgs', 'd', 'bt', 'd'),
        e('f', 'f', 'bt', 'f0'),
        e('src', 'x', 'update', 'x'),
        e('bfgs', 'd', 'update', 'd'),
        e('bt', 'alpha', 'update', 'a'),
        e('update', 'xnew', 'sink', 'x'),
      ],
    };
  }

  // Fallback: identity loop so something always runs.
  return {
    nodes: [n('x_src', 20, 200, {}, 'src'), n('x_sink', 300, 200, {}, 'sink')],
    edges: [e('src', 'x', 'sink', 'x')],
  };
}

export function starterGraph(level) {
  const g = buildStarter(level);
  return { channels: [], ...g, channels: g.channels || [] };
}

/* ------------------------------------------------------------------ */
/* Level data                                                          */
/* ------------------------------------------------------------------ */

const BASE_BLOCKS = [
  'f',
  'probe',
  'num_const',
  'num_add',
  'num_mul',
  'num_min',
  'num_max',
  'num_cmp',
  'num_select',
  'vec_const',
  'vec_add',
  'vec_sub',
  'vec_scale',
  'vec_dot',
  'vec_norm',
  'vec_normalize',
  'vec_select',
  'num_div',
  'step_const',
  'step_decay',
  'update',
  'compass',
  'rand_vec',
  'iter_num',
];

const FULL_BLOCKS = [
  ...BASE_BLOCKS,
  'grad_fwd',
  'grad_central',
  'grad_analytic',
  'hess_fd',
  'backtrack',
  'mat_eye',
  'mat_inv',
  'mat_vec',
  'mat_mul',
  'mat_outer',
  'mat_add',
  'mat_scale',
  'mat_transpose',
  'mat_select',
  'momentum',
  'bfgs',
];

export const LEVELS = [
  {
    id: 'l1',
    chapter: 1,
    name: 'Gentle Bowl',
    blurb: 'A smooth convex bowl. No derivatives required — probe, compare, descend.',
    hint: 'The starter uses Compass Search. Tune its starting step, or wire your own probe-and-move loop.',
    objective: bowl,
    bounds: { x: [-4, 4], y: [-4, 4] },
    start: [2.5, 2],
    xstar: [0, 0],
    target: 1e-3,
    budget: 80,
    maxIters: 400,
    par: [80, 35, 18],
    template: 'compass',
    blocks: BASE_BLOCKS,
    newBlocks: ['compass', 'probe', 'update'],
    note: 'Only objective evaluations cost budget. Wires and arithmetic are free.',
  },
  {
    id: 'l2',
    chapter: 1,
    name: 'Tilted Ridge',
    blurb: 'The same bowl, stretched and rotated. Axis-aligned probing starts to zig-zag.',
    hint: 'Coordinate-style search pays for its blindness here. Shrink the step and be patient — or bring slopes next chapter.',
    objective: ridge,
    bounds: { x: [-3, 3], y: [-3, 3] },
    start: [2, 2],
    xstar: [0, 0],
    target: 2e-2,
    budget: 120,
    maxIters: 500,
    par: [120, 70, 50],
    template: 'compass',
    blocks: BASE_BLOCKS,
    newBlocks: [],
    note: 'Curvature, not distance, is the enemy. This map is worth revisiting later.',
  },
  {
    id: 'l3',
    chapter: 2,
    name: 'First Gradient',
    blurb: 'Finite differences turn three function values into a direction. Spend them wisely.',
    hint: 'Forward FD costs 3 evals per gradient. On this bowl, a step of 1.0 lands exactly at the bottom — try it.',
    objective: bowl,
    bounds: { x: [-4, 4], y: [-4, 4] },
    start: [3, 3],
    xstar: [0, 0],
    target: 1e-4,
    budget: 120,
    maxIters: 300,
    par: [120, 45, 12],
    template: 'gd',
    blocks: [...BASE_BLOCKS, 'grad_fwd'],
    newBlocks: ['grad_fwd'],
    note: 'The gradient node shares f(x) with any other node in the same iteration.',
  },
  {
    id: 'l4',
    chapter: 2,
    name: 'Rotated Valley',
    blurb: 'A long diagonal trough. A fixed step either crawls along it or explodes across it.',
    hint: 'Backtracking line search adapts the step for you. It costs evals — but far fewer than a diverging run.',
    objective: valley,
    bounds: { x: [-3.5, 3.5], y: [-3.5, 3.5] },
    start: [2.5, -1.5],
    xstar: [0, 0],
    target: 1e-4,
    budget: 240,
    maxIters: 500,
    par: [240, 95, 55],
    template: 'gd_bt',
    blocks: [...BASE_BLOCKS, 'grad_fwd', 'grad_central', 'backtrack'],
    newBlocks: ['grad_central', 'backtrack'],
    note: 'Central differences cost one extra eval but are far more accurate than forward differences.',
  },
  {
    id: 'l5',
    chapter: 2,
    name: 'Curved Valley',
    blurb: 'A banana-shaped basin. Plain gradient steps bounce between the walls.',
    hint: 'Momentum accumulates past gradients, smoothing the zig-zag along the valley floor.',
    objective: curvedValley,
    bounds: { x: [-2.2, 2.2], y: [-0.6, 3.2] },
    start: [-1.5, 2.25],
    xstar: [0, 0],
    target: 1e-3,
    budget: 400,
    maxIters: 900,
    par: [400, 280, 200],
    template: 'gd_bt',
    blocks: [...BASE_BLOCKS, 'grad_fwd', 'grad_central', 'backtrack', 'momentum'],
    newBlocks: ['momentum'],
    note: 'State channels persist between iterations and cost nothing. The Momentum shortcut is the same idea with one vector channel.',
  },
  {
    id: 'l6',
    chapter: 3,
    name: 'Narrow Corridor',
    blurb: 'Curvature ratio 400:1. Gradient descent spends its whole budget crossing the valley.',
    hint: 'Build a Newton step: FD Hessian → 2×2 Inverse → Matrix × vector (feed it the gradient). Send that direction to Backtracking and Move in place of the raw gradient.',
    objective: corridor,
    bounds: { x: [-3, 3], y: [-3, 3] },
    start: [2, 2],
    xstar: [0, 0],
    target: 1e-6,
    budget: 110,
    maxIters: 200,
    par: [110, 40, 20],
    template: 'gd_bt',
    blocks: [
      ...BASE_BLOCKS,
      'grad_fwd',
      'grad_central',
      'backtrack',
      'hess_fd',
      'mat_eye',
      'mat_inv',
      'mat_vec',
      'mat_mul',
      'mat_outer',
      'mat_add',
      'mat_scale',
      'mat_transpose',
      'mat_select',
    ],
    newBlocks: ['hess_fd', 'mat_inv', 'mat_vec'],
    note: 'The FD Hessian costs 9 evals. On a quadratic it is exact, so one step reaches the bottom.',
  },
  {
    id: 'l7',
    chapter: 3,
    name: 'Rosenbrock',
    blurb: 'The classic banana valley. First-order methods crawl; curvature-aware methods walk.',
    hint: 'BFGS is a quasi-Newton block: it learns a curvature estimate from successive gradients at zero extra eval cost.',
    objective: rosenbrock,
    bounds: { x: [-2, 2], y: [-1, 3] },
    start: [-1.2, 1],
    xstar: [1, 1],
    target: 1e-4,
    budget: 400,
    maxIters: 900,
    par: [400, 250, 160],
    template: 'gd_bt',
    blocks: [
      ...BASE_BLOCKS,
      'grad_fwd',
      'grad_central',
      'backtrack',
      'hess_fd',
      'mat_eye',
      'mat_inv',
      'mat_vec',
      'mat_mul',
      'mat_outer',
      'mat_add',
      'mat_scale',
      'mat_transpose',
      'mat_select',
      'bfgs',
    ],
    newBlocks: ['bfgs'],
    note: 'BFGS needs a gradient and the current point. It keeps the rest in its own memory.',
  },
  {
    id: 'l8',
    chapter: 3,
    name: 'The Tight Budget',
    blurb: 'Rosenbrock again, an order of magnitude more precise, with half the budget.',
    hint: 'An analytic gradient costs 2 evals instead of 4 and never suffers differencing error. Swap it in and let BFGS finish.',
    objective: rosenbrock,
    bounds: { x: [-2, 2], y: [-1, 3] },
    start: [-1.2, 1],
    xstar: [1, 1],
    target: 1e-6,
    budget: 230,
    maxIters: 900,
    par: [230, 150, 110],
    template: 'bfgs',
    blocks: [
      ...BASE_BLOCKS,
      'grad_fwd',
      'grad_central',
      'grad_analytic',
      'backtrack',
      'hess_fd',
      'mat_eye',
      'mat_inv',
      'mat_vec',
      'mat_mul',
      'mat_outer',
      'mat_add',
      'mat_scale',
      'mat_transpose',
      'mat_select',
      'bfgs',
    ],
    newBlocks: ['grad_analytic'],
    note: 'Exactness is a resource. Analytic derivatives trade budget for precision and stability.',
  },

  {
    id: 'f1',
    chapter: 4,
    name: 'Saddle',
    blurb: 'A stationary point that is not a minimum. The obvious descent may be the wrong one.',
    hint: null,
    objective: saddle,
    bounds: { x: [-2.5, 2.5], y: [-4, 4] },
    start: [0, 0],
    xstar: [0, 3.1623],
    target: -4.9,
    budget: 250,
    maxIters: 900,
    par: [250, 120, 40],
    template: 'gd_bt',
    blocks: FULL_BLOCKS,
    newBlocks: [],
    allowCustom: true,
    note: 'No hint. Diagnose the terrain and choose the method yourself.',
  },
  {
    id: 'f2',
    chapter: 4,
    name: 'Rough Bowl',
    blurb: 'A bowl covered in fine ripples. The step size decides whether you see the bowl or the noise.',
    hint: null,
    objective: rough,
    bounds: { x: [-2, 2], y: [-2, 2] },
    start: [0.28, 0.28],
    xstar: [0, 0],
    target: 1e-3,
    budget: 120,
    maxIters: 900,
    par: [120, 40, 12],
    template: 'gd_bt',
    blocks: FULL_BLOCKS,
    newBlocks: [],
    allowCustom: true,
    note: 'No hint. Diagnose the terrain and choose the method yourself.',
  },
  {
    id: 'f3',
    chapter: 4,
    name: 'Nonsmooth V',
    blurb: 'A kink at the bottom. Derivatives are piecewise at best.',
    hint: null,
    objective: nonsmooth,
    bounds: { x: [-3, 3], y: [-3, 3] },
    start: [2, 2],
    xstar: [0, 0],
    target: 1e-3,
    budget: 400,
    maxIters: 900,
    par: [400, 320, 260],
    template: 'compass',
    blocks: FULL_BLOCKS,
    newBlocks: [],
    allowCustom: true,
    note: 'No hint. Diagnose the terrain and choose the method yourself.',
  },
  {
    id: 'f4',
    chapter: 4,
    name: 'Needle',
    blurb: 'A 200:1 valley and a very tight precision target. Cheap directions will not be enough.',
    hint: null,
    objective: needle,
    bounds: { x: [-2, 2], y: [-1, 3.2] },
    start: [-1.5, 2.25],
    xstar: [0, 0],
    target: 1e-8,
    budget: 300,
    maxIters: 900,
    par: [300, 230, 175],
    template: 'gd_bt',
    blocks: FULL_BLOCKS,
    newBlocks: [],
    allowCustom: true,
    note: 'No hint. Diagnose the terrain and choose the method yourself.',
  },
  {
    id: 'f5',
    chapter: 4,
    name: 'Rosenbrock, Unplugged',
    blurb: 'The banana valley again, with the quasi-Newton shortcut removed from the toolbox.',
    hint: null,
    objective: rosenbrock,
    bounds: { x: [-2, 2], y: [-1, 3] },
    start: [-1.2, 1],
    xstar: [1, 1],
    target: 1e-4,
    budget: 320,
    maxIters: 900,
    par: [320, 250, 160],
    template: 'gd_bt',
    blocks: FULL_BLOCKS.filter((id) => id !== 'bfgs'),
    newBlocks: [],
    allowCustom: true,
    note: 'No hint. The BFGS shortcut is missing; build the method yourself or use a different one.',
  },
];

export const LEVEL_BY_ID = Object.fromEntries(LEVELS.map((l) => [l.id, l]));

export function levelIndex(id) {
  return LEVELS.findIndex((l) => l.id === id);
}
