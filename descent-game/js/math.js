// Small, dependency-free 2D linear algebra used by the simulation core.
// Vectors are [x, y]; matrices are [[a, b], [c, d]] (row-major).

export const EPS = 1e-12;

export const add = (a, b) => [a[0] + b[0], a[1] + b[1]];
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
export const scale = (a, s) => [a[0] * s, a[1] * s];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
export const norm = (a) => Math.hypot(a[0], a[1]);
export const norm2 = (a) => a[0] * a[0] + a[1] * a[1];

export function normalize(a) {
  const n = norm(a);
  return n < EPS ? [0, 0] : [a[0] / n, a[1] / n];
}

export function matVec(M, v) {
  return [
    M[0][0] * v[0] + M[0][1] * v[1],
    M[1][0] * v[0] + M[1][1] * v[1],
  ];
}

export function matMul(A, B) {
  return [
    [A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]],
    [A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]],
  ];
}

export const matAdd = (A, B) => [
  [A[0][0] + B[0][0], A[0][1] + B[0][1]],
  [A[1][0] + B[1][0], A[1][1] + B[1][1]],
];

export const matScale = (A, s) => [
  [A[0][0] * s, A[0][1] * s],
  [A[1][0] * s, A[1][1] * s],
];

export const transpose = (A) => [
  [A[0][0], A[1][0]],
  [A[0][1], A[1][1]],
];

export const identity = () => [
  [1, 0],
  [0, 1],
];

export const outer = (a, b) => [
  [a[0] * b[0], a[0] * b[1]],
  [a[1] * b[0], a[1] * b[1]],
];

export const det = (A) => A[0][0] * A[1][1] - A[0][1] * A[1][0];

export function inv2(A) {
  const d = det(A);
  if (!Number.isFinite(d) || Math.abs(d) < 1e-10) {
    // Regularise: nudge toward the identity rather than exploding.
    const m = Math.max(Math.abs(A[0][0]), Math.abs(A[0][1]), Math.abs(A[1][0]), Math.abs(A[1][1]), 1);
    return inv2(matAdd(A, matScale(identity(), 1e-3 * m)));
  }
  return [
    [A[1][1] / d, -A[0][1] / d],
    [-A[1][0] / d, A[0][0] / d],
  ];
}

export function rotatedQuad(lambda1, lambda2, thetaDeg) {
  const t = (thetaDeg * Math.PI) / 180;
  const c = Math.cos(t);
  const s = Math.sin(t);
  const A00 = lambda1 * c * c + lambda2 * s * s;
  const A01 = (lambda1 - lambda2) * c * s;
  const A11 = lambda1 * s * s + lambda2 * c * c;
  return {
    A: [
      [A00, A01],
      [A01, A11],
    ],
    f: (x, y) => 0.5 * (A00 * x * x + 2 * A01 * x * y + A11 * y * y),
    grad: (x, y) => [A00 * x + A01 * y, A01 * x + A11 * y],
    hess: () => [
      [A00, A01],
      [A01, A11],
    ],
  };
}

// Deterministic PRNG (mulberry32) so runs are reproducible.
export function makeRng(seed) {
  let a = seed >>> 0;
  return function random() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function fmtNum(v, digits = 4) {
  if (v === undefined) return '—';
  if (typeof v !== 'number') return String(v);
  if (!Number.isFinite(v)) return v > 0 ? '∞' : v < 0 ? '−∞' : 'NaN';
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1e5 || a < 1e-4) return v.toExponential(2).replace('e+', 'e').replace('e-', 'e−');
  const s = v.toPrecision(digits);
  return String(Number(s));
}

export function fmtVec(v, digits = 3) {
  if (!Array.isArray(v)) return '—';
  return `[${fmtNum(v[0], digits)}, ${fmtNum(v[1], digits)}]`;
}

export function fmtMat(M, digits = 3) {
  if (!Array.isArray(M)) return '—';
  return `[${fmtNum(M[0][0], digits)} ${fmtNum(M[0][1], digits)}; ${fmtNum(M[1][0], digits)} ${fmtNum(M[1][1], digits)}]`;
}
