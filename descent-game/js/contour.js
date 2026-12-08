// Canvas terrain renderer: heatmap + marching-squares isolines + solver trace.

const FIELD_N = 420;
const THUMB_N = 180;

const cache = new Map();

const PALETTE = [
  [0.0, [9, 15, 25]],
  [0.12, [12, 31, 47]],
  [0.26, [17, 59, 76]],
  [0.42, [26, 98, 106]],
  [0.56, [58, 133, 118]],
  [0.68, [112, 155, 118]],
  [0.79, [172, 166, 116]],
  [0.9, [219, 190, 140]],
  [1.0, [246, 231, 200]],
];

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function paletteAt(t) {
  t = Math.max(0, Math.min(1, t));
  for (let i = 1; i < PALETTE.length; i++) {
    if (t <= PALETTE[i][0]) {
      const [t0, c0] = PALETTE[i - 1];
      const [t1, c1] = PALETTE[i];
      const u = (t - t0) / (t1 - t0 || 1);
      return [lerp(c0[0], c1[0], u), lerp(c0[1], c1[1], u), lerp(c0[2], c1[2], u)];
    }
  }
  return PALETTE[PALETTE.length - 1][1];
}

const LUT = new Uint8ClampedArray(256 * 3);
for (let i = 0; i < 256; i++) {
  const [r, g, b] = paletteAt(i / 255);
  LUT[i * 3] = r;
  LUT[i * 3 + 1] = g;
  LUT[i * 3 + 2] = b;
}

function buildField(level, N) {
  const [x0, x1] = level.bounds.x;
  const [y0, y1] = level.bounds.y;
  const values = new Float64Array(N * N);
  let min = Infinity;
  let max = -Infinity;
  for (let j = 0; j < N; j++) {
    const y = y1 - ((j + 0.5) / N) * (y1 - y0);
    for (let i = 0; i < N; i++) {
      const x = x0 + ((i + 0.5) / N) * (x1 - x0);
      let v = level.objective.f(x, y);
      if (!Number.isFinite(v)) v = 1e12;
      values[j * N + i] = v;
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }
  return { N, values, min, max };
}

function isoLevels(min, max, count = 15) {
  const span = Math.max(1e-9, max - min);
  const out = [];
  const K = 6;
  const denom = Math.exp(K) - 1;
  for (let k = 1; k <= count; k++) {
    const u = k / (count + 1);
    const v = min + span * ((Math.exp(K * u) - 1) / denom);
    out.push(v);
  }
  return out;
}

/**
 * Marching squares. `emit(x1, y1, x2, y2)` receives segments in grid coordinates.
 */
function marchingSquares(values, N, level, emit) {
  const at = (i, j) => values[j * N + i];
  for (let j = 0; j < N - 1; j++) {
    for (let i = 0; i < N - 1; i++) {
      const v0 = at(i, j);
      const v1 = at(i + 1, j);
      const v2 = at(i + 1, j + 1);
      const v3 = at(i, j + 1);
      let idx = 0;
      if (v0 > level) idx |= 1;
      if (v1 > level) idx |= 2;
      if (v2 > level) idx |= 4;
      if (v3 > level) idx |= 8;
      if (idx === 0 || idx === 15) continue;

      const edge = (e) => {
        switch (e) {
          case 0: {
            const t = (level - v0) / (v1 - v0 || 1e-12);
            return [i + t, j];
          }
          case 1: {
            const t = (level - v1) / (v2 - v1 || 1e-12);
            return [i + 1, j + t];
          }
          case 2: {
            const t = (level - v3) / (v2 - v3 || 1e-12);
            return [i + t, j + 1];
          }
          default: {
            const t = (level - v0) / (v3 - v0 || 1e-12);
            return [i, j + t];
          }
        }
      };

      const seg = (a, b) => {
        const p = edge(a);
        const q = edge(b);
        emit(p[0], p[1], q[0], q[1]);
      };

      switch (idx) {
        case 1:
        case 14:
          seg(3, 0);
          break;
        case 2:
        case 13:
          seg(0, 1);
          break;
        case 3:
        case 12:
          seg(3, 1);
          break;
        case 4:
        case 11:
          seg(1, 2);
          break;
        case 6:
        case 9:
          seg(0, 2);
          break;
        case 7:
        case 8:
          seg(3, 2);
          break;
        case 5:
          seg(3, 0);
          seg(1, 2);
          break;
        case 10:
          seg(0, 1);
          seg(2, 3);
          break;
        default:
          break;
      }
    }
  }
}

function renderFieldCanvas(level, N) {
  const field = buildField(level, N);
  const { values, min, max } = field;
  const span = Math.max(1e-12, max - min);
  const off = document.createElement('canvas');
  off.width = N;
  off.height = N;
  const ctx = off.getContext('2d');
  const img = ctx.createImageData(N, N);

  // Heatmap.
  for (let k = 0; k < N * N; k++) {
    const v = values[k];
    const t = Math.log1p((v - min) / (span * 1e-4 + 1e-12)) / Math.log1p(1 / 1e-4);
    const idx = Math.max(0, Math.min(255, Math.round(t * 255)));
    img.data[k * 4] = LUT[idx * 3];
    img.data[k * 4 + 1] = LUT[idx * 3 + 1];
    img.data[k * 4 + 2] = LUT[idx * 3 + 2];
    img.data[k * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);

  // Isolines.
  const drawIso = (lv, style, width, dash) => {
    ctx.strokeStyle = style;
    ctx.lineWidth = width;
    ctx.setLineDash(dash || []);
    ctx.beginPath();
    marchingSquares(values, N, lv, (x1, y1, x2, y2) => {
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
    });
    ctx.stroke();
    ctx.setLineDash([]);
  };

  const levels = isoLevels(min, max, 16);
  levels.forEach((lv, i) => {
    drawIso(lv, i % 4 === 0 ? 'rgba(233,244,255,0.20)' : 'rgba(233,244,255,0.085)', i % 4 === 0 ? 0.9 : 0.6);
  });

  // Target contour.
  if (level.target > min && level.target < max) {
    drawIso(level.target, 'rgba(110,231,168,0.85)', 1.6, [5, 4]);
  }

  return off;
}

export function getFieldCanvas(level, size = FIELD_N) {
  const N = size;
  const key = `${level.id}:${N}:${level.bounds.x.join(',')}:${level.bounds.y.join(',')}`;
  if (cache.has(key)) return cache.get(key);
  const canvas = renderFieldCanvas(level, N);
  cache.set(key, canvas);
  return canvas;
}

export function renderThumbnail(canvas, level, w = 320, h = 190) {
  const src = getFieldCanvas(level, THUMB_N);
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.fillStyle = '#08101a';
  ctx.fillRect(0, 0, w, h);

  // Blurred cover fill so the banner is not empty.
  const scale = Math.max(w / src.width, h / src.height);
  const dw = src.width * scale;
  const dh = src.height * scale;
  ctx.save();
  ctx.filter = 'blur(7px) brightness(0.55) saturate(0.8)';
  ctx.drawImage(src, (w - dw) / 2, (h - dh) / 2, dw, dh);
  ctx.restore();
  ctx.fillStyle = 'rgba(5, 10, 16, 0.32)';
  ctx.fillRect(0, 0, w, h);

  // Full square terrain, letterboxed and sharp.
  const side = h;
  const x = (w - side) / 2;
  ctx.drawImage(src, x, 0, side, side);
  ctx.strokeStyle = 'rgba(120, 150, 180, 0.25)';
  ctx.lineWidth = 1;
  ctx.strokeRect(x + 0.5, 0.5, side - 1, side - 1);
}

export class ContourMap {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.level = null;
    this.field = null;
    this.start = [0, 0];
    this.steps = [];
    this.count = 0;
    this.dpr = Math.min(2, window.devicePixelRatio || 1);
    this._ro = new ResizeObserver(() => this.resize());
    this._ro.observe(canvas.parentElement || canvas);
  }

  destroy() {
    this._ro?.disconnect();
  }

  setLevel(level) {
    this.level = level;
    this.field = getFieldCanvas(level, FIELD_N);
    this.start = level.start;
    this.steps = [];
    this.count = 0;
    this.resize();
  }

  setTrace(start, steps, count) {
    this.start = start || this.start;
    this.steps = steps || [];
    this.count = Math.max(0, Math.min(count ?? this.steps.length, this.steps.length));
    this.draw();
  }

  resize() {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    const w = parent.clientWidth;
    const h = parent.clientHeight;
    this.dpr = Math.min(2, window.devicePixelRatio || 1);
    this.canvas.width = Math.max(1, Math.round(w * this.dpr));
    this.canvas.height = Math.max(1, Math.round(h * this.dpr));
    this.canvas.style.width = `${w}px`;
    this.canvas.style.height = `${h}px`;
    this.draw();
  }

  draw() {
    const { ctx, level } = this;
    if (!level) return;
    const w = this.canvas.width / this.dpr;
    const h = this.canvas.height / this.dpr;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const pad = 12;
    const availW = w - pad * 2;
    const availH = h - pad * 2;
    const [x0, x1] = level.bounds.x;
    const [y0, y1] = level.bounds.y;
    const bw = x1 - x0;
    const bh = y1 - y0;
    const fit = Math.min(availW / bw, availH / bh);
    const iw = bw * fit;
    const ih = bh * fit;
    const ox = pad + (availW - iw) / 2;
    const oy = pad + (availH - ih) / 2;
    const sx = (x) => ox + ((x - x0) / bw) * iw;
    const sy = (y) => oy + ((y1 - y) / bh) * ih;

    // Terrain.
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(this.field, ox, oy, iw, ih);
    ctx.restore();

    // Frame.
    ctx.strokeStyle = 'rgba(120, 150, 180, 0.22)';
    ctx.lineWidth = 1;
    ctx.strokeRect(ox + 0.5, oy + 0.5, iw - 1, ih - 1);

    ctx.save();
    ctx.beginPath();
    ctx.rect(ox, oy, iw, ih);
    ctx.clip();

    // Probes.
    const upto = Math.min(this.count, this.steps.length);
    for (let k = 0; k < upto; k++) {
      const s = this.steps[k];
      for (const p of s.probes || []) {
        const kind = p.kind || 'f';
        let color = 'rgba(90, 209, 200, 0.26)';
        if (kind === 'fd') color = 'rgba(240, 138, 93, 0.28)';
        else if (kind === 'backtrack') color = 'rgba(224, 108, 159, 0.28)';
        else if (kind === 'probe') color = 'rgba(90, 209, 200, 0.24)';
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(sx(p.x), sy(p.y), 1.45, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Path.
    const pts = [this.start];
    for (let k = 0; k < upto; k++) pts.push(this.steps[k].xAfter);
    if (pts.length > 1) {
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(sx(pts[0][0]), sy(pts[0][1]));
      for (let k = 1; k < pts.length; k++) ctx.lineTo(sx(pts[k][0]), sy(pts[k][1]));

      ctx.strokeStyle = 'rgba(242, 181, 68, 0.18)';
      ctx.lineWidth = 9;
      ctx.stroke();

      ctx.strokeStyle = 'rgba(242, 181, 68, 0.55)';
      ctx.lineWidth = 3.2;
      ctx.stroke();

      ctx.strokeStyle = 'rgba(255, 232, 180, 0.95)';
      ctx.lineWidth = 1.3;
      ctx.stroke();

      // Iterate dots.
      ctx.fillStyle = 'rgba(255, 214, 130, 0.9)';
      for (let k = 1; k < pts.length - 1; k++) {
        ctx.beginPath();
        ctx.arc(sx(pts[k][0]), sy(pts[k][1]), 1.7, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Start marker.
    const start = this.start;
    ctx.beginPath();
    ctx.arc(sx(start[0]), sy(start[1]), 5.5, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(8, 15, 25, 0.85)';
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = 'rgba(235, 245, 255, 0.95)';
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(sx(start[0]), sy(start[1]), 1.6, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(235, 245, 255, 0.95)';
    ctx.fill();

    // Target reticle.
    const star = level.xstar;
    const tx = sx(star[0]);
    const ty = sy(star[1]);
    ctx.strokeStyle = 'rgba(110, 231, 168, 0.9)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.arc(tx, ty, 8, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(tx - 11, ty);
    ctx.lineTo(tx - 4, ty);
    ctx.moveTo(tx + 4, ty);
    ctx.lineTo(tx + 11, ty);
    ctx.moveTo(tx, ty - 11);
    ctx.lineTo(tx, ty - 4);
    ctx.moveTo(tx, ty + 4);
    ctx.lineTo(tx, ty + 11);
    ctx.stroke();

    // Current point.
    const cur = pts[pts.length - 1];
    const cx = sx(cur[0]);
    const cy = sy(cur[1]);
    ctx.beginPath();
    ctx.arc(cx, cy, 10, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(242, 181, 68, 0.35)';
    ctx.lineWidth = 1.4;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(cx, cy, 4.6, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(255, 206, 112, 0.95)';
    ctx.shadowColor = 'rgba(242, 181, 68, 0.8)';
    ctx.shadowBlur = 12;
    ctx.fill();
    ctx.shadowBlur = 0;

    ctx.restore();
  }
}
