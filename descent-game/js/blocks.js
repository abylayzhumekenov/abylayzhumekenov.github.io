// Block registry. A block is a small typed function evaluated once per
// iteration. Only blocks that call the oracle cost budget.
//
// State is explicit: channels are declared on the graph, each channel has a
// source block (value at the start of the iteration) and a sink block (value
// handed to the next iteration). The graph is therefore a pure transition
// function (x, v, H, ...) -> (x', v', H', ...).

import {
  add,
  sub,
  scale,
  dot,
  norm,
  norm2,
  matVec,
  matMul,
  matAdd,
  matScale,
  transpose,
  identity,
  outer,
  inv2,
} from './math.js';

export const CATEGORY_ORDER = ['Evaluate', 'Vector', 'Scalar', 'Matrix', 'Step', 'State', 'Update'];

const num = (key, label, desc, extra = {}) => ({ key, label, type: 'num', desc, ...extra });
const vec = (key, label, desc, extra = {}) => ({ key, label, type: 'vec', desc, ...extra });
const mat = (key, label, desc, extra = {}) => ({ key, label, type: 'mat', desc, ...extra });

const pNum = (key, label, def, desc, extra = {}) => ({
  key,
  label,
  type: 'number',
  default: def,
  desc,
  ...extra,
});

function numParam(params, key, fallback) {
  const v = params?.[key];
  return Number.isFinite(v) ? v : fallback;
}

export const BLOCKS = {
  /* ---------------- boundary / state ---------------- */
  x_src: {
    id: 'x_src',
    name: 'Current x',
    cat: 'Evaluate',
    cost: '0',
    special: true,
    desc: 'The current iterate at the start of the iteration.',
    details:
      'This is the special x channel. It is initialised from the level start point and is the point the map, target and score all use.',
    inputs: [],
    outputs: [vec('x', 'x', 'The current iterate.')],
    compute: (ctx) => ({ x: ctx.x }),
  },
  x_sink: {
    id: 'x_sink',
    name: 'Next x',
    cat: 'Evaluate',
    cost: '0',
    special: true,
    desc: 'The iterate handed to the next iteration.',
    details:
      'Whatever reaches this sink becomes the next x. Reaching the target is evaluated here. It is required.',
    inputs: [vec('x', 'x', 'The next iterate.')],
    outputs: [],
    compute: (_ctx, i) => ({ x: i.x }),
  },
  state_src_num: {
    id: 'state_src_num',
    name: 'State in',
    cat: 'State',
    cost: '0',
    special: true,
    managed: true,
    desc: 'Reads a number channel at the start of the iteration.',
    details:
      'Created by the state channel bar. It outputs the value written to this channel at the end of the previous iteration. State is scoped to this run and resets with the run.',
    inputs: [],
    outputs: [num('value', 'value', 'The channel value from the previous iteration.')],
    compute: (ctx, _i, _p, node) => ({ value: ctx.channel(node.params?.channel) }),
  },
  state_sink_num: {
    id: 'state_sink_num',
    name: 'State out',
    cat: 'State',
    cost: '0',
    special: true,
    managed: true,
    desc: 'Writes a number channel for the next iteration.',
    details:
      'Created by the state channel bar. The input is collected after the whole graph has run and becomes the channel value next iteration.',
    inputs: [num('next', 'next', 'The value for the next iteration.')],
    outputs: [],
    compute: (_ctx, i) => ({ value: i.next }),
  },
  state_src_vec: {
    id: 'state_src_vec',
    name: 'State in',
    cat: 'State',
    cost: '0',
    special: true,
    managed: true,
    desc: 'Reads a vector channel at the start of the iteration.',
    details:
      'Created by the state channel bar. It outputs the vector written at the end of the previous iteration. Momentum and BFGS use vector channels.',
    inputs: [],
    outputs: [vec('value', 'value', 'The channel vector from the previous iteration.')],
    compute: (ctx, _i, _p, node) => ({ value: ctx.channel(node.params?.channel) }),
  },
  state_sink_vec: {
    id: 'state_sink_vec',
    name: 'State out',
    cat: 'State',
    cost: '0',
    special: true,
    managed: true,
    desc: 'Writes a vector channel for the next iteration.',
    details:
      'Created by the state channel bar. The input is collected after the whole graph has run and becomes the channel vector next iteration.',
    inputs: [vec('next', 'next', 'The vector for the next iteration.')],
    outputs: [],
    compute: (_ctx, i) => ({ value: i.next }),
  },
  state_src_mat: {
    id: 'state_src_mat',
    name: 'State in',
    cat: 'State',
    cost: '0',
    special: true,
    managed: true,
    desc: 'Reads a matrix channel at the start of the iteration.',
    details:
      'Created by the state channel bar. It outputs the matrix written at the end of the previous iteration. Quasi-Newton methods keep an inverse-Hessian estimate here.',
    inputs: [],
    outputs: [mat('value', 'value', 'The channel matrix from the previous iteration.')],
    compute: (ctx, _i, _p, node) => ({ value: ctx.channel(node.params?.channel) }),
  },
  state_sink_mat: {
    id: 'state_sink_mat',
    name: 'State out',
    cat: 'State',
    cost: '0',
    special: true,
    managed: true,
    desc: 'Writes a matrix channel for the next iteration.',
    details:
      'Created by the state channel bar. The input is collected after the whole graph has run and becomes the channel matrix next iteration.',
    inputs: [mat('next', 'next', 'The matrix for the next iteration.')],
    outputs: [],
    compute: (_ctx, i) => ({ value: i.next }),
  },

  /* ---------------- evaluate ---------------- */
  f: {
    id: 'f',
    name: 'f(x)',
    cat: 'Evaluate',
    cost: '1',
    desc: 'One objective evaluation. Memoised within the iteration.',
    details: 'The fundamental budget unit. Evaluating the same point twice in one iteration costs once.',
    inputs: [vec('x', 'x', 'Point at which to evaluate the objective.')],
    outputs: [num('f', 'f', 'The objective value f(x).')],
    compute: (ctx, i) => ({ f: ctx.f(i.x, 'f') }),
  },
  probe: {
    id: 'probe',
    name: 'Probe',
    cat: 'Evaluate',
    cost: '1',
    desc: 'Evaluate f at x + d. The raw material of 0th-order search.',
    details: 'A single objective evaluation offset from a base point. Build coordinate search or random search from this.',
    inputs: [
      vec('x', 'x', 'Base point.'),
      vec('d', 'd', 'Offset added before evaluation.'),
    ],
    outputs: [num('f', 'f', 'f(x + d).')],
    compute: (ctx, i) => ({ f: ctx.f(add(i.x, i.d), 'probe') }),
  },
  grad_fwd: {
    id: 'grad_fwd',
    name: 'Gradient · forward FD',
    cat: 'Evaluate',
    cost: '3',
    desc: 'Forward finite differences. Costs 3 evals in 2D (shares f(x)).',
    details:
      'Uses f(x), f(x+he₁), f(x+he₂). First-order accurate. Too small an h hits roundoff; too large an h biases the direction.',
    params: [pNum('h', 'h', 1e-4, 'Finite-difference step. Try 1e-6…1e-2.', { step: 1e-4, min: 0 })],
    inputs: [vec('x', 'x', 'Point at which to estimate the gradient.')],
    outputs: [vec('g', 'g', 'Estimated gradient.')],
    compute: (ctx, i, p) => {
      const h = Math.abs(numParam(p, 'h', 1e-4)) || 1e-4;
      const x = i.x;
      const f0 = ctx.f(x, 'fd');
      const f1 = ctx.f([x[0] + h, x[1]], 'fd');
      const f2 = ctx.f([x[0], x[1] + h], 'fd');
      return { g: [(f1 - f0) / h, (f2 - f0) / h] };
    },
  },
  grad_central: {
    id: 'grad_central',
    name: 'Gradient · central FD',
    cat: 'Evaluate',
    cost: '4',
    desc: 'Central finite differences. Costs 4 evals in 2D, error O(h²).',
    details:
      'Uses f(x±he₁) and f(x±he₂). Second-order accurate and much less biased than forward differences, at one extra evaluation.',
    params: [pNum('h', 'h', 1e-4, 'Finite-difference step. Try 1e-6…1e-2.', { step: 1e-4, min: 0 })],
    inputs: [vec('x', 'x', 'Point at which to estimate the gradient.')],
    outputs: [vec('g', 'g', 'Estimated gradient.')],
    compute: (ctx, i, p) => {
      const h = Math.abs(numParam(p, 'h', 1e-4)) || 1e-4;
      const [x, y] = i.x;
      const fx1 = ctx.f([x + h, y], 'fd');
      const fx0 = ctx.f([x - h, y], 'fd');
      const fy1 = ctx.f([x, y + h], 'fd');
      const fy0 = ctx.f([x, y - h], 'fd');
      return { g: [(fx1 - fx0) / (2 * h), (fy1 - fy0) / (2 * h)] };
    },
  },
  grad_analytic: {
    id: 'grad_analytic',
    name: 'Gradient · analytic',
    cat: 'Evaluate',
    cost: '2',
    desc: 'Exact gradient sensor. Costs 2 evals, no differencing error, no h to tune.',
    details:
      'Represents an analytic or autodiff gradient. It costs 2 evals but is exact, which matters when the target is tight or the objective is noisy.',
    inputs: [vec('x', 'x', 'Point at which to evaluate the exact gradient.')],
    outputs: [vec('g', 'g', 'The exact gradient.')],
    compute: (ctx, i) => ({ g: ctx.grad(i.x) }),
  },
  hess_fd: {
    id: 'hess_fd',
    name: 'Hessian · FD',
    cat: 'Evaluate',
    cost: '9',
    desc: 'Full 2×2 Hessian from 9 evaluations. Exact on quadratics.',
    details:
      'Central second differences. The nine points overlap with a central gradient, so a Newton iteration often costs about 10 unique evals rather than 13.',
    params: [pNum('h', 'h', 1e-3, 'Finite-difference step for second derivatives.', { step: 1e-3, min: 0 })],
    inputs: [vec('x', 'x', 'Point at which to estimate the Hessian.')],
    outputs: [mat('H', 'H', 'Estimated Hessian.')],
    compute: (ctx, i, p) => {
      const h = Math.abs(numParam(p, 'h', 1e-3)) || 1e-3;
      const [x, y] = i.x;
      const f00 = ctx.f([x, y], 'fd');
      const fx1 = ctx.f([x + h, y], 'fd');
      const fx0 = ctx.f([x - h, y], 'fd');
      const fy1 = ctx.f([x, y + h], 'fd');
      const fy0 = ctx.f([x, y - h], 'fd');
      const fp1 = ctx.f([x + h, y + h], 'fd');
      const fp0 = ctx.f([x + h, y - h], 'fd');
      const fq1 = ctx.f([x - h, y + h], 'fd');
      const fq0 = ctx.f([x - h, y - h], 'fd');
      const hxx = (fx1 - 2 * f00 + fx0) / (h * h);
      const hyy = (fy1 - 2 * f00 + fy0) / (h * h);
      const hxy = (fp1 - fp0 - fq1 + fq0) / (4 * h * h);
      return { H: [[hxx, hxy], [hxy, hyy]] };
    },
  },

  /* ---------------- scalar ---------------- */
  num_const: {
    id: 'num_const',
    name: 'Number',
    cat: 'Scalar',
    cost: '0',
    desc: 'A constant number.',
    inputs: [],
    outputs: [num('v', 'v', 'The constant.')],
    params: [pNum('v', 'value', 1, 'The value to emit.', { step: 0.1 })],
    compute: (_c, _i, p) => ({ v: numParam(p, 'v', 1) }),
  },
  num_add: {
    id: 'num_add',
    name: 'Add · scalar',
    cat: 'Scalar',
    cost: '0',
    desc: 'a + b',
    inputs: [num('a', 'a', 'Left operand.'), num('b', 'b', 'Right operand.')],
    outputs: [num('v', 'v', 'Sum.')],
    compute: (_c, i) => ({ v: (i.a || 0) + (i.b || 0) }),
  },
  num_mul: {
    id: 'num_mul',
    name: 'Multiply · scalar',
    cat: 'Scalar',
    cost: '0',
    desc: 'a · b',
    inputs: [num('a', 'a', 'Left operand.'), num('b', 'b', 'Right operand.')],
    outputs: [num('v', 'v', 'Product.')],
    compute: (_c, i) => ({ v: (i.a ?? 0) * (i.b ?? 0) }),
  },
  num_div: {
    id: 'num_div',
    name: 'Divide · scalar',
    cat: 'Scalar',
    cost: '0',
    desc: 'a / b, with a guarded zero denominator.',
    details: 'Returns 0 when |b| < 1e-12. Useful for 1/(yᵀs) in BFGS; pair with a comparison and a select to guard the update.',
    inputs: [num('a', 'a', 'Numerator.'), num('b', 'b', 'Denominator.')],
    outputs: [num('v', 'v', 'Quotient.')],
    compute: (_c, i) => {
      const b = i.b ?? 0;
      return { v: Math.abs(b) < 1e-12 ? 0 : (i.a ?? 0) / b };
    },
  },
  num_min: {
    id: 'num_min',
    name: 'Min',
    cat: 'Scalar',
    cost: '0',
    desc: 'The smaller of two numbers.',
    inputs: [num('a', 'a', 'First.'), num('b', 'b', 'Second.')],
    outputs: [num('v', 'v', 'min(a,b).')],
    compute: (_c, i) => ({ v: Math.min(i.a, i.b) }),
  },
  num_max: {
    id: 'num_max',
    name: 'Max',
    cat: 'Scalar',
    cost: '0',
    desc: 'The larger of two numbers.',
    inputs: [num('a', 'a', 'First.'), num('b', 'b', 'Second.')],
    outputs: [num('v', 'v', 'max(a,b).')],
    compute: (_c, i) => ({ v: Math.max(i.a, i.b) }),
  },
  num_cmp: {
    id: 'num_cmp',
    name: 'Compare a < b',
    cat: 'Scalar',
    cost: '0',
    desc: 'Outputs 1 when a < b, else 0.',
    inputs: [num('a', 'a', 'Left operand.'), num('b', 'b', 'Right operand.')],
    outputs: [num('v', 'v', '1 or 0.')],
    compute: (_c, i) => ({ v: i.a < i.b ? 1 : 0 }),
  },
  num_select: {
    id: 'num_select',
    name: 'Select · scalar',
    cat: 'Scalar',
    cost: '0',
    desc: 'Choose a or b based on a condition.',
    inputs: [num('c', 'if >0', 'Any positive value selects a.'), num('a', 'then', 'Chosen when c > 0.'), num('b', 'else', 'Chosen otherwise.')],
    outputs: [num('v', 'v', 'Selected value.')],
    compute: (_c, i) => ({ v: i.c > 0 ? i.a : i.b }),
  },
  iter_num: {
    id: 'iter_num',
    name: 'Iteration',
    cat: 'Scalar',
    cost: '0',
    desc: 'The current iteration number, starting at 0.',
    inputs: [],
    outputs: [num('v', 'k', 'Iteration counter.')],
    compute: (ctx) => ({ v: ctx.iter }),
  },

  /* ---------------- vector ---------------- */
  vec_const: {
    id: 'vec_const',
    name: 'Vector',
    cat: 'Vector',
    cost: '0',
    desc: 'A constant 2D vector.',
    inputs: [],
    outputs: [vec('v', 'v', 'The constant vector.')],
    params: [pNum('x', 'x', 1, 'x component.', { step: 0.1 }), pNum('y', 'y', 0, 'y component.', { step: 0.1 })],
    compute: (_c, _i, p) => ({ v: [numParam(p, 'x', 1), numParam(p, 'y', 0)] }),
  },
  vec_add: {
    id: 'vec_add',
    name: 'Add · vector',
    cat: 'Vector',
    cost: '0',
    desc: 'a + b',
    inputs: [vec('a', 'a', 'First vector.'), vec('b', 'b', 'Second vector.')],
    outputs: [vec('v', 'a+b', 'Sum.')],
    compute: (_c, i) => ({ v: add(i.a || [0, 0], i.b || [0, 0]) }),
  },
  vec_sub: {
    id: 'vec_sub',
    name: 'Subtract · vector',
    cat: 'Vector',
    cost: '0',
    desc: 'a − b',
    inputs: [vec('a', 'a', 'First vector.'), vec('b', 'b', 'Second vector.')],
    outputs: [vec('v', 'a−b', 'Difference.')],
    compute: (_c, i) => ({ v: sub(i.a || [0, 0], i.b || [0, 0]) }),
  },
  vec_scale: {
    id: 'vec_scale',
    name: 'Scale · vector',
    cat: 'Vector',
    cost: '0',
    desc: 's · v',
    inputs: [vec('v', 'v', 'Vector.'), num('s', 's', 'Scalar multiplier.')],
    outputs: [vec('v', 's·v', 'Scaled vector.')],
    compute: (_c, i) => ({ v: scale(i.v || [0, 0], i.s ?? 0) }),
  },
  vec_dot: {
    id: 'vec_dot',
    name: 'Dot product',
    cat: 'Vector',
    cost: '0',
    desc: 'a · b',
    inputs: [vec('a', 'a', 'First vector.'), vec('b', 'b', 'Second vector.')],
    outputs: [num('v', 'a·b', 'Scalar product.')],
    compute: (_c, i) => ({ v: dot(i.a || [0, 0], i.b || [0, 0]) }),
  },
  vec_norm: {
    id: 'vec_norm',
    name: 'Norm',
    cat: 'Vector',
    cost: '0',
    desc: 'Euclidean length of a vector.',
    inputs: [vec('v', 'v', 'Vector.')],
    outputs: [num('v', '‖v‖', 'Length.')],
    compute: (_c, i) => ({ v: norm(i.v || [0, 0]) }),
  },
  vec_normalize: {
    id: 'vec_normalize',
    name: 'Normalize',
    cat: 'Vector',
    cost: '0',
    desc: 'v / ‖v‖',
    inputs: [vec('v', 'v', 'Vector.')],
    outputs: [vec('v', 'v/‖v‖', 'Unit vector; zero if the input is zero.')],
    compute: (_c, i) => {
      const v = i.v || [0, 0];
      const n = norm(v);
      return { v: n < 1e-12 ? [0, 0] : [v[0] / n, v[1] / n] };
    },
  },
  vec_select: {
    id: 'vec_select',
    name: 'Select · vector',
    cat: 'Vector',
    cost: '0',
    desc: 'Choose a or b based on a condition.',
    inputs: [num('c', 'if >0', 'Any positive value selects a.'), vec('a', 'then', 'Chosen when c > 0.'), vec('b', 'else', 'Chosen otherwise.')],
    outputs: [vec('v', 'v', 'Selected vector.')],
    compute: (_c, i) => ({ v: i.c > 0 ? i.a : i.b }),
  },

  /* ---------------- matrix ---------------- */
  mat_eye: {
    id: 'mat_eye',
    name: 'Identity',
    cat: 'Matrix',
    cost: '0',
    desc: 'The 2×2 identity matrix.',
    inputs: [],
    outputs: [mat('M', 'I', 'Identity matrix.')],
    compute: () => ({ M: identity() }),
  },
  mat_inv: {
    id: 'mat_inv',
    name: 'Inverse · 2×2',
    cat: 'Matrix',
    cost: '0',
    desc: 'Inverse of a 2×2 matrix, regularised if singular.',
    details: 'If the determinant is near zero, the matrix is nudged toward the identity before inverting.',
    inputs: [mat('M', 'M', 'Matrix to invert.')],
    outputs: [mat('Minv', 'M⁻¹', 'Inverse.')],
    compute: (_c, i) => ({ Minv: inv2(i.M || identity()) }),
  },
  mat_vec: {
    id: 'mat_vec',
    name: 'Matrix × vector',
    cat: 'Matrix',
    cost: '0',
    desc: 'M · v',
    inputs: [mat('M', 'M', 'Matrix.'), vec('v', 'v', 'Vector.')],
    outputs: [vec('y', 'Mv', 'Product.')],
    compute: (_c, i) => ({ y: matVec(i.M || identity(), i.v || [0, 0]) }),
  },
  mat_mul: {
    id: 'mat_mul',
    name: 'Matrix multiply',
    cat: 'Matrix',
    cost: '0',
    desc: 'A · B',
    inputs: [mat('A', 'A', 'Left matrix.'), mat('B', 'B', 'Right matrix.')],
    outputs: [mat('M', 'AB', 'Product.')],
    compute: (_c, i) => ({ M: matMul(i.A || identity(), i.B || identity()) }),
  },
  mat_outer: {
    id: 'mat_outer',
    name: 'Outer product',
    cat: 'Matrix',
    cost: '0',
    desc: 'a · bᵀ',
    inputs: [vec('a', 'a', 'Column vector.'), vec('b', 'b', 'Row vector.')],
    outputs: [mat('M', 'abᵀ', 'Rank-1 matrix.')],
    compute: (_c, i) => ({ M: outer(i.a || [0, 0], i.b || [0, 0]) }),
  },
  mat_add: {
    id: 'mat_add',
    name: 'Add · matrix',
    cat: 'Matrix',
    cost: '0',
    desc: 'A + B',
    inputs: [mat('A', 'A', 'First matrix.'), mat('B', 'B', 'Second matrix.')],
    outputs: [mat('M', 'A+B', 'Sum.')],
    compute: (_c, i) => ({ M: matAdd(i.A || identity(), i.B || identity()) }),
  },
  mat_scale: {
    id: 'mat_scale',
    name: 'Scale · matrix',
    cat: 'Matrix',
    cost: '0',
    desc: 's · M',
    inputs: [mat('M', 'M', 'Matrix.'), num('s', 's', 'Scalar multiplier.')],
    outputs: [mat('M', 's·M', 'Scaled matrix.')],
    compute: (_c, i) => ({ M: matScale(i.M || identity(), i.s ?? 0) }),
  },
  mat_transpose: {
    id: 'mat_transpose',
    name: 'Transpose',
    cat: 'Matrix',
    cost: '0',
    desc: 'Mᵀ',
    inputs: [mat('M', 'M', 'Matrix.')],
    outputs: [mat('M', 'Mᵀ', 'Transpose.')],
    compute: (_c, i) => ({ M: transpose(i.M || identity()) }),
  },
  mat_select: {
    id: 'mat_select',
    name: 'Select · matrix',
    cat: 'Matrix',
    cost: '0',
    desc: 'Choose A or B based on a condition.',
    details: 'Useful for guarding a BFGS update: keep the old curvature estimate when yᵀs is not positive.',
    inputs: [num('c', 'if >0', 'Any positive value selects A.'), mat('a', 'then', 'Chosen when c > 0.'), mat('b', 'else', 'Chosen otherwise.')],
    outputs: [mat('M', 'M', 'Selected matrix.')],
    compute: (_c, i) => ({ M: i.c > 0 ? i.a : i.b }),
  },

  /* ---------------- step ---------------- */
  step_const: {
    id: 'step_const',
    name: 'Step size',
    cat: 'Step',
    cost: '0',
    desc: 'A constant learning rate.',
    params: [pNum('alpha', 'α', 0.1, 'Step size used by Move.', { step: 0.05, min: 0 })],
    inputs: [],
    outputs: [num('alpha', 'α', 'Constant step.')],
    compute: (_c, _i, p) => ({ alpha: Math.max(0, numParam(p, 'alpha', 0.1)) }),
  },
  step_decay: {
    id: 'step_decay',
    name: 'Decaying step',
    cat: 'Step',
    cost: '0',
    desc: 'α₀ · γ^k.',
    params: [
      pNum('alpha0', 'α₀', 0.5, 'Initial step size.', { step: 0.05, min: 0 }),
      pNum('gamma', 'γ', 0.98, 'Decay factor per iteration.', { step: 0.01, min: 0, max: 1.5 }),
    ],
    inputs: [],
    outputs: [num('alpha', 'αₖ', 'Step at the current iteration.')],
    compute: (ctx, _i, p) => {
      const a0 = Math.max(0, numParam(p, 'alpha0', 0.5));
      const g = numParam(p, 'gamma', 0.98);
      return { alpha: a0 * Math.pow(g, ctx.iter) };
    },
  },
  backtrack: {
    id: 'backtrack',
    name: 'Backtracking',
    cat: 'Step',
    cost: '1+',
    desc: 'Shrink α until f(x − αd) decreases. Charges each trial evaluation.',
    details:
      'Trial points are x − α·d. Starting at α₀, each rejected trial multiplies α by ρ. The margin c requires a small predicted decrease; set c = 0 to accept any decrease. Returns α, the f at the accepted trial, and ok (1 if the condition was met).',
    params: [
      pNum('alpha0', 'α₀', 1, 'First trial step.', { step: 0.1, min: 0 }),
      pNum('rho', 'ρ', 0.5, 'Multiply α by this after each rejected trial.', { step: 0.05, min: 0.05, max: 0.95 }),
      pNum('c', 'margin c', 1e-4, 'Required decrease margin; 0 accepts any decrease.', { step: 1e-4, min: 0 }),
      pNum('maxIter', 'max trials', 20, 'Maximum number of trial evaluations.', { step: 1, min: 1, max: 40 }),
    ],
    inputs: [
      vec('x', 'x', 'Current point.'),
      vec('d', 'd', 'Descent direction. The trial point is x − αd.'),
      num('f0', 'f₀', 'Current f(x). Optional; if omitted the block evaluates it.', { optional: true }),
    ],
    outputs: [
      num('alpha', 'α', 'Accepted step size.'),
      num('f', 'f', 'f at the accepted trial.'),
      num('accepted', 'ok', '1 if the decrease condition was met.'),
    ],
    compute: (ctx, i, p) => {
      const alpha0 = Math.max(0, numParam(p, 'alpha0', 1));
      let a = alpha0;
      const rho = Math.min(0.95, Math.max(0.05, numParam(p, 'rho', 0.5)));
      const c = Math.max(0, numParam(p, 'c', 1e-4));
      const maxIter = Math.max(1, Math.round(numParam(p, 'maxIter', 20)));
      const x = i.x || [0, 0];
      const d = i.d || [0, 0];
      const f0 = i.f0 !== undefined ? i.f0 : ctx.f(x, 'f');
      if (!Number.isFinite(f0)) return { alpha: 0, f: f0, accepted: 0 };
      const dn = norm2(d);
      let best = { a: 0, f: f0 };
      let accepted = 0;
      for (let k = 0; k < maxIter; k++) {
        const fn = ctx.f(sub(x, scale(d, a)), 'backtrack');
        if (fn < best.f) best = { a, f: fn };
        if (fn <= f0 - c * a * dn) return { alpha: a, f: fn, accepted: 1 };
        a *= rho;
      }
      return { alpha: best.a, f: best.f, accepted };
    },
  },

  /* ---------------- stateful shortcuts ---------------- */
  momentum: {
    id: 'momentum',
    name: 'Momentum',
    cat: 'State',
    cost: '0',
    shortcut: true,
    desc: 'Heavy-ball accumulator: v ← βv + g. A shortcut for a primitive state-channel graph.',
    details:
      'Keeps v internally. Decompose it to see the same computation built from a vector channel, Number, Scale and Add. Cost is zero either way.',
    params: [pNum('beta', 'β', 0.9, 'Momentum decay per iteration.', { step: 0.01, min: 0, max: 0.999 })],
    inputs: [vec('g', 'g', 'Gradient to accumulate.')],
    outputs: [vec('v', 'v', 'Momentum direction to subtract.')],
    compute: (ctx, i, p, node) => {
      const key = `mom:${node.id}`;
      const beta = Math.min(0.999, Math.max(0, numParam(p, 'beta', 0.9)));
      const prev = ctx.getState(key, [0, 0]);
      const v = add(scale(prev, beta), i.g || [0, 0]);
      ctx.setState(key, v);
      return { v };
    },
  },
  bfgs: {
    id: 'bfgs',
    name: 'BFGS direction',
    cat: 'State',
    cost: '0',
    shortcut: true,
    desc: 'Quasi-Newton: maintains an inverse-Hessian estimate and returns H·g. A shortcut for a primitive state-channel graph.',
    details:
      'First iteration returns g. Later iterations update H from s = x − x_prev and y = g − g_prev, skipping the update when yᵀs is not positive. No extra evaluations. Use it as the direction in x − α·d.',
    inputs: [
      vec('x', 'x', 'Current point.'),
      vec('g', 'g', 'Gradient at x.'),
    ],
    outputs: [vec('d', 'd', 'H·g, the direction to subtract.')],
    compute: (ctx, i, _p, node) => {
      const key = `bfgs:${node.id}`;
      let st = ctx.getState(key, null);
      const x = i.x || [0, 0];
      const g = i.g || [0, 0];
      if (!st) {
        ctx.setState(key, { x: [...x], g: [...g], H: identity() });
        return { d: [...g] };
      }
      let H = st.H;
      const s = sub(x, st.x);
      const y = sub(g, st.g);
      const sy = dot(s, y);
      if (sy > 1e-12 && Number.isFinite(sy)) {
        const rho = 1 / sy;
        const A = matAdd(identity(), matScale(outer(s, y), -rho));
        const next = matAdd(matMul(matMul(A, H), transpose(A)), matScale(outer(s, s), rho));
        const finite = next.every((r) => r.every((v) => Number.isFinite(v)));
        const big = Math.max(...next.flat().map((v) => Math.abs(v))) > 1e12;
        if (finite && !big) H = next;
      }
      const d = matVec(H, g);
      ctx.setState(key, { x: [...x], g: [...g], H });
      return { d };
    },
  },
  compass: {
    id: 'compass',
    name: 'Compass search',
    cat: 'Update',
    cost: '1–2',
    shortcut: true,
    desc: 'A stateful 0th-order search: probe ±δ along alternating axes, move to the best, shrink on failure.',
    details:
      'Keeps the axis, step and last value internally. After a full failed cycle (both axes), δ is multiplied by shrink. Steady-state cost is one or two probes per iteration.',
    params: [
      pNum('delta0', 'δ₀', 0.5, 'Initial probe step.', { step: 0.05, min: 1e-6 }),
      pNum('shrink', 'shrink', 0.5, 'Step shrink factor after a full failed cycle.', { step: 0.05, min: 0.05, max: 0.95 }),
    ],
    inputs: [vec('x', 'x', 'Current point.')],
    outputs: [
      vec('xnew', 'x′', 'Point after this probe.'),
      num('f', 'f', 'Best f seen on this move.'),
      num('delta', 'δ', 'Current probe step.'),
    ],
    compute: (ctx, i, p, node) => {
      const key = `compass:${node.id}`;
      const x = i.x || [0, 0];
      const xKey = `${x[0]}|${x[1]}`;
      let st = ctx.getState(key, null);
      if (!st) st = { axis: 0, delta: Math.abs(numParam(p, 'delta0', 0.5)) || 0.5, lastF: null, lastKey: null, failStreak: 0 };
      const fcur = st.lastKey === xKey && st.lastF !== null ? st.lastF : ctx.f(x, 'probe');
      const shrink = Math.min(0.95, Math.max(0.05, numParam(p, 'shrink', 0.5)));
      const dir = st.axis === 0 ? [1, 0] : [0, 1];
      let bestX = x;
      let bestF = fcur;
      let moved = false;
      const pPlus = [x[0] + dir[0] * st.delta, x[1] + dir[1] * st.delta];
      const fPlus = ctx.f(pPlus, 'probe');
      if (fPlus < bestF) {
        bestX = pPlus;
        bestF = fPlus;
        moved = true;
      } else {
        const pMinus = [x[0] - dir[0] * st.delta, x[1] - dir[1] * st.delta];
        const fMinus = ctx.f(pMinus, 'probe');
        if (fMinus < bestF) {
          bestX = pMinus;
          bestF = fMinus;
          moved = true;
        }
      }
      let delta = st.delta;
      let failStreak = st.failStreak || 0;
      if (moved) {
        failStreak = 0;
      } else {
        failStreak += 1;
        if (failStreak >= 2) {
          delta = Math.max(1e-12, delta * shrink);
          failStreak = 0;
        }
      }
      ctx.setState(key, {
        axis: 1 - st.axis,
        delta,
        lastF: bestF,
        lastKey: `${bestX[0]}|${bestX[1]}`,
        failStreak,
      });
      return { xnew: bestX, f: bestF, delta };
    },
  },

  /* ---------------- update ---------------- */
  update: {
    id: 'update',
    name: 'Move',
    cat: 'Update',
    cost: '0',
    desc: 'x′ = x − α·d (or +, with the sign flip).',
    details: 'The direction d is subtracted, so a gradient goes in directly and a Newton/BFGS direction is H·g.',
    params: [
      {
        key: 'sign',
        label: 'direction',
        type: 'select',
        default: 1,
        desc: 'Subtract or add the direction.',
        options: [
          { value: 1, label: 'x − α·d' },
          { value: -1, label: 'x + α·d' },
        ],
      },
    ],
    inputs: [
      vec('x', 'x', 'Current point.'),
      vec('d', 'd', 'Direction to move along.'),
      num('a', 'α', 'Step size.'),
    ],
    outputs: [vec('xnew', 'x′', 'Next point.')],
    compute: (_c, i, p) => {
      const x = i.x || [0, 0];
      const d = i.d || [0, 0];
      const a = i.a ?? 0;
      const sign = p?.sign === -1 ? -1 : 1;
      return { xnew: sub(x, scale(d, sign * a)) };
    },
  },

  rand_vec: {
    id: 'rand_vec',
    name: 'Random vector',
    cat: 'Vector',
    cost: '0',
    desc: 'Deterministic, seeded random direction in [−1, 1]².',
    inputs: [],
    outputs: [vec('v', 'v', 'Random vector.')],
    compute: (ctx) => ({ v: [ctx.random() * 2 - 1, ctx.random() * 2 - 1] }),
  },
};

export const BLOCK_LIST = Object.values(BLOCKS);

export function blockById(id) {
  return BLOCKS[id];
}

export function blockCostLabel(id) {
  return BLOCKS[id]?.cost ?? '0';
}
