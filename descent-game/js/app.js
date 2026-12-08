// Application shell: level select, play screen, palette, playback, scoring.

import { LEVELS, LEVEL_BY_ID, CHAPTERS, starterGraph } from './levels.js';
import { CATEGORY_ORDER } from './blocks.js';
import { getBlockDef, allCustomBlocks, initCustomBlocks, removeCustomBlock } from './custom.js';
import { Engine, validateGraph } from './engine.js';
import { ContourMap, renderThumbnail } from './contour.js';
import { GraphEditor } from './editor.js';
import { fmtNum } from './math.js';
import {
  initStorage,
  loadProgress,
  saveProgress,
  loadSolver,
  loadSolvers,
  saveSolver,
  deleteSolver,
  hasSolver,
  loadSeen,
  saveSeen,
} from './storage.js';

const state = {
  levelId: null,
  progress: {},
  engine: null,
  editor: null,
  map: null,
  playback: 0,
  animating: false,
  animToken: 0,
  resultShown: false,
  resultDismissed: false,
  solverSaveTimer: null,
  dirty: false,
  restoredSaved: false,
  dom: {},
};

/* ------------------------------------------------------------------ */
/* helpers                                                             */
/* ------------------------------------------------------------------ */

function h(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

const SVG_NS = 'http://www.w3.org/2000/svg';

function levelIndexOf(id) {
  return LEVELS.findIndex((l) => l.id === id);
}

function isUnlocked(i) {
  return i === 0 || !!state.progress[LEVELS[i - 1].id]?.cleared;
}

function starsFor(level, evals) {
  if (evals <= level.par[2]) return 3;
  if (evals <= level.par[1]) return 2;
  return 1;
}

function starRow(n, cls = '') {
  const row = h('span', `stars ${cls}`.trim());
  for (let i = 0; i < 3; i++) {
    const s = h('span', i < n ? 'on' : 'off', i < n ? '★' : '☆');
    row.append(s);
  }
  return row;
}

function contourLogo() {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', '0 0 44 44');
  svg.classList.add('brand-svg');
  for (const r of [18, 13, 8, 3.5]) {
    const c = document.createElementNS(SVG_NS, 'circle');
    c.setAttribute('cx', '22');
    c.setAttribute('cy', '22');
    c.setAttribute('r', String(r));
    c.setAttribute('fill', 'none');
    c.setAttribute('stroke', 'currentColor');
    c.setAttribute('stroke-width', r === 3.5 ? '2' : '1');
    c.setAttribute('opacity', String(1 - r / 30));
    svg.append(c);
  }
  const dot = document.createElementNS(SVG_NS, 'circle');
  dot.setAttribute('cx', '22');
  dot.setAttribute('cy', '22');
  dot.setAttribute('r', '1.8');
  dot.setAttribute('fill', 'currentColor');
  svg.append(dot);
  return svg;
}

/* ------------------------------------------------------------------ */
/* boot                                                                */
/* ------------------------------------------------------------------ */

export function boot() {
  initStorage();
  initCustomBlocks();
  state.progress = loadProgress();
  // Dev hook: handy for headless tests and tinkering in the console.
  window.__descent = state;
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeHelp();
  });
  window.addEventListener('beforeunload', () => flushSolverSave());
  render();
  if (!loadSeen()) {
    setTimeout(() => openHelp(), 400);
  }
}

function render() {
  state.editor?.destroy();
  state.map?.destroy();
  state.editor = null;
  state.map = null;
  const root = document.getElementById('app');
  root.textContent = '';
  if (state.levelId) renderPlay(root);
  else renderLevels(root);
}

/* ------------------------------------------------------------------ */
/* level select                                                        */
/* ------------------------------------------------------------------ */

function renderLevels(root) {
  state.levelId = null;
  state.engine = null;
  state.editor = null;
  state.map = null;
  state.dom = {};

  const page = h('div', 'page level-select-page');

  const head = h('header', 'site-head');
  const brand = h('div', 'brand');
  const mark = h('span', 'brand-mark');
  mark.append(contourLogo());
  const brandText = h('div', 'brand-text');
  brandText.append(h('h1', '', 'Descent'), h('p', '', 'a numerical optimization playground'));
  brand.append(mark, brandText);
  const headActions = h('div', 'head-actions');
  const helpBtn = h('button', 'btn ghost', 'How to play');
  helpBtn.type = 'button';
  helpBtn.addEventListener('click', () => openHelp());
  headActions.append(helpBtn);
  head.append(brand, headActions);

  const hero = h('section', 'hero');
  const heroText = h('div', 'hero-text');
  heroText.append(
    h('span', 'kicker', 'FIELD NOTES · 2D OPTIMIZATION'),
    h('h2', '', 'Build the optimizer.'),
    h('h2', 'accent', 'Spend your evaluations wisely.'),
  );
  const heroCopy = h('p', 'hero-copy', 'Every map is a 2D objective. Wire blocks into a solver, then watch it descend. Only function evaluations cost budget — everything else is free.');
  hero.append(heroText, heroCopy);

  page.append(head, hero);

  const thumbJobs = [];
  for (const chapter of CHAPTERS) {
    const levels = LEVELS.filter((l) => l.chapter === chapter.id);
    const section = h('section', 'chapter');
    const chead = h('div', 'chapter-head');
    chead.append(
      h('span', 'chapter-num', String(chapter.id).padStart(2, '0')),
      (() => {
        const d = h('div', 'chapter-copy');
        d.append(h('h3', '', chapter.title), h('p', '', chapter.subtitle));
        return d;
      })(),
      h('div', 'chapter-rule'),
      h('span', 'chapter-blurb', chapter.blurb),
    );
    const grid = h('div', 'level-grid');
    for (const level of levels) grid.append(levelCard(level, thumbJobs));
    section.append(chead, grid);
    page.append(section);
  }

  const footer = h('footer', 'site-foot');
  footer.append(h('span', '', 'Zero dependencies · runs entirely in your browser · no installs'));
  const resetBtn = h('button', 'link-btn', 'reset progress');
  resetBtn.type = 'button';
  resetBtn.addEventListener('click', () => {
    if (!confirm('Reset all stars and unlocked maps?')) return;
    state.progress = {};
    saveProgress(state.progress);
    render();
  });
  footer.append(resetBtn);
  page.append(footer);

  root.append(page);

  requestAnimationFrame(() => {
    for (const job of thumbJobs) renderThumbnail(job.canvas, job.level, 320, 190);
  });
}

function levelCard(level, thumbJobs) {
  const idx = levelIndexOf(level.id);
  const unlocked = isUnlocked(idx);
  const saved = state.progress[level.id];
  const card = h('button', `level-card${unlocked ? '' : ' locked'}`);
  card.type = 'button';
  card.disabled = !unlocked;
  if (unlocked) card.addEventListener('click', () => startLevel(level.id));

  const map = h('div', 'card-map');
  const canvas = document.createElement('canvas');
  canvas.className = 'card-canvas';
  map.append(canvas);
  map.append(h('span', 'card-index', String(idx + 1).padStart(2, '0')));
  if (saved?.cleared) map.append(starRow(saved.stars, 'small'));
  if (!unlocked) {
    const lock = h('div', 'card-lock');
    lock.append(h('span', 'lock-icon', '⌁'), h('span', '', 'clear the previous map'));
    map.append(lock);
  }
  thumbJobs.push({ canvas, level });

  const body = h('div', 'card-body');
  body.append(h('h4', '', level.name), h('p', '', level.blurb));
  const meta = h('div', 'card-meta');
  meta.append(h('span', '', `${level.budget} evals`), h('span', '', `f ≤ ${fmtNum(level.target)}`));
  if (saved?.cleared) meta.append(h('span', 'best', `best ${saved.best}`));
  body.append(meta);

  card.append(map, body);
  return card;
}

/* ------------------------------------------------------------------ */
/* play screen                                                         */
/* ------------------------------------------------------------------ */

function startLevel(id) {
  if (state.levelId && state.editor) flushSolverSave();
  state.levelId = id;
  state.engine = null;
  state.playback = 0;
  state.animating = false;
  state.animToken++;
  state.resultShown = false;
  state.resultDismissed = false;
  state.dirty = false;
  state.dom = {};
  clearTimeout(state.solverSaveTimer);
  render();
}

function renderPlay(root) {
  const level = LEVEL_BY_ID[state.levelId];
  const chapter = CHAPTERS.find((c) => c.id === level.chapter);
  const page = h('div', 'page play-page');

  /* top bar */
  const head = h('header', 'play-head');
  const back = h('button', 'btn ghost back-btn', '← Maps');
  back.type = 'button';
  back.addEventListener('click', () => {
    flushSolverSave();
    state.animToken++;
    state.levelId = null;
    render();
  });

  const title = h('div', 'play-title');
  title.append(
    h('span', 'chapter-tag', `CH ${level.chapter} · ${chapter.title.toUpperCase()}`),
    h('h1', '', level.name),
  );

  const topStars = h('div', 'play-stars');
  const savedStars = state.progress[level.id]?.stars || 0;
  topStars.append(starRow(savedStars, 'top'));

  const budget = h('div', 'budget');
  const budgetTop = h('div', 'budget-top');
  const budgetLabel = h('span', 'budget-label', `0 / ${level.budget}`);
  budgetTop.append(h('span', 'budget-cap', 'EVALUATIONS'), budgetLabel);
  const track = h('div', 'budget-track');
  const fill = h('div', 'budget-fill');
  track.append(fill);
  budget.append(budgetTop, track);

  const actions = h('div', 'play-actions');
  const runBtn = h('button', 'btn primary', '▶ Run');
  runBtn.id = 'btn-run';
  runBtn.type = 'button';
  runBtn.addEventListener('click', () => runAllAnimated());
  const stepBtn = h('button', 'btn', 'Step');
  stepBtn.id = 'btn-step';
  stepBtn.type = 'button';
  stepBtn.addEventListener('click', () => stepOnce());
  const resetBtn = h('button', 'btn icon', '↺');
  resetBtn.id = 'btn-reset';
  resetBtn.type = 'button';
  resetBtn.title = 'Reset run';
  resetBtn.addEventListener('click', () => resetRun());
  const helpBtn = h('button', 'btn icon', '?');
  helpBtn.type = 'button';
  helpBtn.title = 'How to play';
  helpBtn.addEventListener('click', () => openHelp());
  actions.append(runBtn, stepBtn, resetBtn, helpBtn);

  head.append(back, title, topStars, budget, actions);

  /* map panel */
  const mapPanel = h('section', 'panel map-panel');
  const mapHead = h('div', 'panel-head');
  const mapHeadLeft = h('div', 'panel-head-left');
  mapHeadLeft.append(h('span', 'eyebrow', 'OBJECTIVE'), h('span', 'panel-title', 'f(x, y)'));
  const targetTag = h('div', 'target-tag');
  targetTag.append(h('span', 'target-dot'), h('span', '', `reach f ≤ ${fmtNum(level.target)}`));
  mapHead.append(mapHeadLeft, targetTag);

  const mapWrap = h('div', 'map-wrap');
  const canvas = document.createElement('canvas');
  canvas.className = 'map-canvas';
  canvas.id = 'map-canvas';
  mapWrap.append(canvas);
  const stats = h('div', 'map-stats');

  const mapFoot = h('div', 'map-foot');
  mapFoot.append(stats);

  mapPanel.append(mapHead, mapWrap, mapFoot);

  /* graph panel */
  const graphPanel = h('section', 'panel graph-panel');
  const graphHead = h('div', 'panel-head');
  graphHead.append(h('span', 'eyebrow', 'SOLVER'));
  const graphHeadRight = h('div', 'graph-head-right');
  const graphStatus = h('span', 'graph-status', '');
  const groupBtn = h('button', 'btn ghost group-btn', '⊞ group');
  groupBtn.type = 'button';
  groupBtn.title = 'Group selected blocks into a reusable custom block (shift-click to select)';
  groupBtn.addEventListener('click', () => {
    const ids = state.editor?.getSelection?.() || [];
    if (ids.length < 2) {
      alert('Shift-click two or more blocks to select them, then group.');
      return;
    }
    openGroupDialog();
  });
  if (level.allowCustom === false) groupBtn.classList.add('hidden');
  const starterBtn = h('button', 'btn ghost starter-btn', '↺ starter');
  starterBtn.type = 'button';
  starterBtn.title = 'Reset the solver to the starter graph';
  starterBtn.addEventListener('click', () => resetSolver());
  graphHeadRight.append(graphStatus, groupBtn, starterBtn);
  graphHead.append(graphHeadRight);
  const channelBar = h('div', 'channel-bar');
  const editorHost = h('div', 'editor-host');
  editorHost.id = 'editor-host';
  const inspector = h('div', 'inspector hidden');
  graphPanel.append(graphHead, channelBar, editorHost, inspector);

  /* palette */
  const palettePanel = h('aside', 'panel palette-panel');
  const palHead = h('div', 'panel-head');
  palHead.append(h('span', 'eyebrow', 'BLOCKS'));
  const palCount = h('span', 'pal-count', '');
  palHead.append(palCount);
  const palScroll = h('div', 'palette-scroll');
  const brief = h('div', 'brief map-brief');
  brief.append(h('p', 'brief-blurb', level.blurb));
  const hint = h('div', 'hint');
  hint.append(
    h('span', 'hint-tag', level.hint ? 'HINT' : 'NO HINT'),
    h('p', '', level.hint || 'Diagnose the terrain and choose the method yourself.'),
  );
  brief.append(hint);
  if (level.newBlocks?.length) {
    const newLine = h('div', 'new-line');
    newLine.append(h('span', 'hint-tag', 'NEW'), h('p', '', level.newBlocks.map((id) => getBlockDef(id)?.name || id).join(' · ')));
    brief.append(newLine);
  }
  brief.append(h('p', 'brief-note', level.note || ''));
  const parLine = h('div', 'par-line');
  parLine.append(h('span', 'hint-tag', 'PAR'));
  parLine.append(h('span', 'par-text', `★ ${level.par[0]} · ★★ ${level.par[1]} · ★★★ ${level.par[2]} evals`));
  brief.append(parLine);
  mapPanel.append(brief);
  palettePanel.append(palHead, palScroll);

  page.append(head, mapPanel, graphPanel, palettePanel);
  root.append(page);

  /* instantiate views */
  state.dom = {
    runBtn,
    stepBtn,
    resetBtn,
    budgetLabel,
    budgetFill: fill,
    budgetTrack: track,
    topStars,
    graphStatus,
    groupBtn,
    starterBtn,
    channelBar,
    inspector,
    palCount,
    mapWrap,
    mapFoot: stats,
    palette: palScroll,
    brief,
    resultHost: mapWrap,
  };

  state.map = new ContourMap(canvas);
  state.map.setLevel(level);

  state.editor = new GraphEditor(editorHost, {
    onChange: () => onGraphChange(),
    onSelect: (id) => showInspector(id),
    onLayout: () => scheduleSolverSave(),
  });
  updateAvailableBlocks();
  const saved = loadSolver(level.id);
  state.graph = saved && validateGraph(saved).length === 0 ? saved : starterGraph(level);
  state.restoredSaved = !!saved;
  state.editor.setGraph(state.graph);

  renderPalette();
  renderChannels();
  showInspector(null);
  resetRun();

  requestAnimationFrame(() => {
    state.map?.resize();
    state.editor?.fitView();
  });
}

/* ------------------------------------------------------------------ */
/* palette                                                             */
/* ------------------------------------------------------------------ */

function renderPalette() {
  const level = LEVEL_BY_ID[state.levelId];
  const host = state.dom.palette;
  if (!host) return;
  host.textContent = '';
  let count = 0;

  const addPaletteItem = (group, id, def, isCustom) => {
    const item = h('button', `pal-item${isCustom ? ' pal-custom' : ''}`);
    item.type = 'button';
    item.title = def.desc || def.name;
    const dot = h('span', 'pal-dot');
    dot.style.background = catColor(def.cat);
    const name = h('span', 'pal-name', def.name);
    if (!isCustom && level.newBlocks?.includes(id)) name.append(h('span', 'new-badge', 'NEW'));
    const cost = h('span', 'pal-cost', def.cost);
    item.append(dot, name, cost);
    if (isCustom) {
      const rm = h('span', 'pal-remove', '×');
      rm.title = `Remove custom block "${def.name}"`;
      rm.addEventListener('click', (e) => {
        e.stopPropagation();
        removeCustomBlockFlow(id);
      });
      item.append(rm);
    }
    item.addEventListener('click', () => state.editor?.addNode(id));
    group.append(item);
    count += 1;
  };

  for (const cat of CATEGORY_ORDER) {
    const ids = level.blocks.filter((id) => {
      const def = getBlockDef(id);
      return def && !def.special && def.cat === cat;
    });
    if (!ids.length) continue;
    const group = h('div', 'pal-group');
    group.append(h('h5', '', cat));
    for (const id of ids) {
      const def = getBlockDef(id);
      if (def) addPaletteItem(group, id, def, false);
    }
    host.append(group);
  }

  if (level.allowCustom !== false) {
    const customs = allCustomBlocks();
    if (customs.length) {
      const group = h('div', 'pal-group');
      group.append(h('h5', '', 'Custom'));
      for (const def of customs) {
        const bdef = getBlockDef(def.id);
        if (bdef) addPaletteItem(group, def.id, bdef, true);
      }
      host.append(group);
    }
  }

  const legend = h('div', 'pal-legend');
  for (const [label, color] of [
    ['number', '#f2b544'],
    ['vector', '#4fd1c5'],
    ['matrix', '#b39ddb'],
  ]) {
    const row = h('span', 'legend-row');
    const dot = h('span', 'legend-dot');
    dot.style.background = color;
    row.append(dot, h('span', '', label));
    legend.append(row);
  }
  host.append(legend);
  state.dom.palCount.textContent = `${count}`;
}

function updateAvailableBlocks() {
  const level = LEVEL_BY_ID[state.levelId];
  if (!level || !state.editor) return;
  const ids = [...level.blocks];
  if (level.allowCustom !== false) {
    for (const def of allCustomBlocks()) ids.push(def.id);
  }
  state.editor.setAvailableBlocks(ids);
}

function removeCustomBlockFlow(id) {
  const def = getBlockDef(id);
  if (!def) return;
  const graph = state.editor?.getGraph();
  if (graph?.nodes.some((n) => n.block === id)) {
    alert(`"${def.name}" is used in the current solver. Remove it there first.`);
    return;
  }
  const usedInCustom = allCustomBlocks().some(
    (d) => d.id !== id && (d.nodes || []).some((n) => n.block === id),
  );
  if (usedInCustom) {
    alert(`"${def.name}" is used inside another custom block. Remove that block first.`);
    return;
  }
  for (const [levelId, record] of Object.entries(loadSolvers())) {
    if (record?.graph?.nodes?.some((n) => n.block === id)) {
      alert(
        `"${def.name}" is used in the saved solver for ${LEVEL_BY_ID[levelId]?.name || levelId}. Reset that solver first.`,
      );
      return;
    }
  }
  if (!confirm(`Remove custom block "${def.name}" from your library?`)) return;
  removeCustomBlock(id);
  updateAvailableBlocks();
  renderPalette();
  showInspector(null);
}

function openGroupDialog() {
  closeHelp();
  const root = document.getElementById('modal-root');
  const overlay = h('div', 'modal-overlay');
  const modal = h('div', 'modal channel-modal');

  const head = h('div', 'modal-head');
  head.append(h('span', 'kicker', 'COMPOSE'), h('h2', '', 'Group into a custom block'));
  const close = h('button', 'btn icon', '×');
  close.type = 'button';
  close.addEventListener('click', () => closeHelp());
  head.append(close);

  const body = h('div', 'modal-body');
  body.append(
    h(
      'p',
      'channel-help',
      'The selected blocks become one reusable block. Inputs come from wires entering the selection; outputs go to wires leaving it. Internal state channels stay inside the block and are scoped per copy.',
    ),
  );

  const nameRow = h('div', 'form-row');
  const nameInput = h('input');
  nameInput.type = 'text';
  nameInput.value = 'Custom block';
  nameInput.placeholder = 'Momentum';
  nameRow.append(h('label', '', 'name'), nameInput);

  const descRow = h('div', 'form-row');
  const descInput = h('input');
  descInput.type = 'text';
  descInput.placeholder = 'v ← βv + g';
  descRow.append(h('label', '', 'note'), descInput);

  const error = h('p', 'form-error', '');
  const actions = h('div', 'modal-actions');
  const cancel = h('button', 'btn', 'Cancel');
  cancel.type = 'button';
  cancel.addEventListener('click', () => closeHelp());
  const add = h('button', 'btn primary', 'Create block');
  add.type = 'button';
  actions.append(cancel, add);
  body.append(nameRow, descRow, error, actions);

  add.addEventListener('click', () => {
    const res = state.editor?.groupSelection(nameInput.value.trim() || 'Custom block', descInput.value.trim());
    if (!res) return;
    if (res.error) {
      error.textContent = res.error;
      return;
    }
    closeHelp();
    renderPalette();
    updateAvailableBlocks();
  });

  modal.append(head, body);
  overlay.append(modal);
  overlay.addEventListener('click', (e) => {
    if (e.target === overlay) closeHelp();
  });
  root.append(overlay);
  setTimeout(() => nameInput.focus(), 30);
}

function catColor(cat) {
  return (
    {
      Custom: '#e6d7a8',
      Evaluate: '#4fd1c5',
      Scalar: '#f2b544',
      Vector: '#7dd3c0',
      Matrix: '#b39ddb',
      Step: '#f08a5d',
      State: '#e06c9f',
      Update: '#8ab4f8',
    }[cat] || '#8aa'
  );
}

/* ------------------------------------------------------------------ */
/* state channels                                                      */
/* ------------------------------------------------------------------ */

function typeColor(type) {
  return { num: '#f2b544', vec: '#4fd1c5', mat: '#b39ddb' }[type] || '#8aa';
}

function renderChannels() {
  const bar = state.dom.channelBar;
  if (!bar) return;
  bar.textContent = '';
  bar.append(h('span', 'channel-label', 'STATE'));

  const xChip = h('span', 'channel-chip builtin');
  const xDot = h('span', 'channel-dot');
  xDot.style.background = typeColor('vec');
  xChip.append(xDot, h('span', 'channel-name', 'x'), h('span', 'channel-type', 'vec'));
  xChip.title = 'The scored iterate. Initialised from the level start.';
  bar.append(xChip);

  const channels = (state.editor?.getGraph() || state.graph)?.channels || [];
  for (const ch of channels) {
    const chip = h('span', 'channel-chip');
    const dot = h('span', 'channel-dot');
    dot.style.background = typeColor(ch.type);
    chip.append(dot, h('span', 'channel-name', ch.id), h('span', 'channel-type', ch.type));
    chip.title = `init ${JSON.stringify(ch.init)}`;
    const rm = h('button', 'channel-remove', '×');
    rm.type = 'button';
    rm.title = `Remove channel ${ch.id}`;
    rm.addEventListener('click', () => removeChannel(ch.id));
    chip.append(rm);
    bar.append(chip);
  }

  const add = h('button', 'channel-add', '+ channel');
  add.type = 'button';
  add.title = 'Declare a new state channel';
  add.addEventListener('click', openChannelDialog);
  bar.append(add);
}

function removeChannel(id) {
  if (!confirm(`Remove state channel "${id}"? Its source/sink nodes will be removed.`)) return;
  const g = state.editor?.getGraph() || state.graph;
  state.editor?.checkpoint();
  g.channels = (g.channels || []).filter((c) => c.id !== id);
  state.editor?.removeChannelNodes(id);
  state.dirty = true;
  renderChannels();
  showInspector(null);
  onGraphChange();
}

function suggestChannelName() {
  const used = new Set(((state.editor?.getGraph() || state.graph)?.channels || []).map((c) => c.id));
  for (const base of ['v', 'u', 'w', 's', 'x_prev', 'g_prev', 'H']) {
    if (!used.has(base)) return base;
  }
  let i = 2;
  while (used.has(`v${i}`)) i += 1;
  return `v${i}`;
}

function openChannelDialog() {
  closeHelp();
  const root = document.getElementById('modal-root');
  const overlay = h('div', 'modal-overlay');
  const modal = h('div', 'modal channel-modal');

  const head = h('div', 'modal-head');
  head.append(h('span', 'kicker', 'STATE'), h('h2', '', 'New channel'));
  const close = h('button', 'btn icon', '×');
  close.type = 'button';
  close.addEventListener('click', () => closeHelp());
  head.append(close);

  const body = h('div', 'modal-body');
  body.append(
    h(
      'p',
      'channel-help',
      'A state channel is one value carried from iteration to iteration. A source node reads last iteration’s value; a sink node writes the next one. Momentum needs one vector channel; BFGS needs three vectors and a number.',
    ),
  );

  const nameRow = h('div', 'form-row');
  const nameInput = h('input');
  nameInput.type = 'text';
  nameInput.value = suggestChannelName();
  nameInput.placeholder = 'v';
  nameRow.append(h('label', '', 'name'), nameInput);

  const typeRow = h('div', 'form-row');
  const typeSelect = h('select');
  for (const t of ['vec', 'num', 'mat']) {
    const o = h('option');
    o.value = t;
    o.textContent = t;
    typeSelect.append(o);
  }
  typeRow.append(h('label', '', 'type'), typeSelect);

  const initRow = h('div', 'form-row init-row');
  const initHost = h('div', 'init-host');
  initRow.append(h('label', '', 'initial'), initHost);

  const error = h('p', 'form-error', '');
  const actions = h('div', 'modal-actions');
  const cancel = h('button', 'btn', 'Cancel');
  cancel.type = 'button';
  cancel.addEventListener('click', () => closeHelp());
  const add = h('button', 'btn primary', 'Add channel');
  add.type = 'button';
  actions.append(cancel, add);
  body.append(nameRow, typeRow, initRow, error, actions);

  const renderInit = () => {
    initHost.textContent = '';
    if (typeSelect.value === 'num') {
      const i = h('input');
      i.type = 'number';
      i.step = '0.1';
      i.value = '0';
      i.dataset.init = 'num';
      initHost.append(i);
    } else if (typeSelect.value === 'vec') {
      for (const [k, v] of [
        ['x', '0'],
        ['y', '0'],
      ]) {
        const i = h('input');
        i.type = 'number';
        i.step = '0.1';
        i.value = v;
        i.dataset.init = k;
        i.placeholder = k;
        initHost.append(i);
      }
    } else {
      const sel = h('select');
      for (const v of ['identity', 'zero']) {
        const o = h('option');
        o.value = v;
        o.textContent = v;
        sel.append(o);
      }
      sel.dataset.init = 'mat';
      initHost.append(sel);
    }
  };
  typeSelect.addEventListener('change', renderInit);
  renderInit();

  add.addEventListener('click', () => {
    const name = nameInput.value.trim();
    if (!name) {
      error.textContent = 'Give the channel a name.';
      return;
    }
    if (name === 'x') {
      error.textContent = 'x is built in and cannot be redeclared.';
      return;
    }
    const graph = state.editor?.getGraph() || state.graph;
    if ((graph.channels || []).some((c) => c.id === name)) {
      error.textContent = `A channel named "${name}" already exists.`;
      return;
    }
    const type = typeSelect.value;
    let init;
    if (type === 'num') {
      const i = initHost.querySelector('input');
      const v = parseFloat(i?.value ?? '0');
      init = Number.isFinite(v) ? v : 0;
    } else if (type === 'vec') {
      const [ix, iy] = initHost.querySelectorAll('input');
      const x = parseFloat(ix?.value ?? '0');
      const y = parseFloat(iy?.value ?? '0');
      init = [Number.isFinite(x) ? x : 0, Number.isFinite(y) ? y : 0];
    } else {
      const sel = initHost.querySelector('select');
      init = sel?.value === 'zero' ? [[0, 0], [0, 0]] : [[1, 0], [0, 1]];
    }
    const ch = { id: name, type, init };
    state.editor?.checkpoint();
    if (!graph.channels) graph.channels = [];
    graph.channels.push(ch);
    state.editor?.addChannelNodes(ch);
    closeHelp();
    state.dirty = true;
    renderChannels();
    onGraphChange();
  });

  modal.append(head, body);
  overlay.append(modal);
  overlay.addEventListener('click', (e) => {
    if (e.target === overlay) closeHelp();
  });
  root.append(overlay);
  setTimeout(() => nameInput.focus(), 30);
}

/* ------------------------------------------------------------------ */
/* block inspector                                                     */
/* ------------------------------------------------------------------ */

function showInspector(id) {
  const host = state.dom.inspector;
  if (!host) return;
  const node = id ? state.graph?.nodes?.find((n) => n.id === id) : null;
  const def = node ? getBlockDef(node.block) : null;
  if (!node || !def) {
    host.classList.add('hidden');
    host.textContent = '';
    return;
  }
  host.classList.remove('hidden');
  host.textContent = '';

  const head = h('div', 'inspector-head');
  const titleWrap = h('div', 'inspector-title');
  titleWrap.append(h('span', 'eyebrow', 'BLOCK'), h('h4', '', state.editor.nodeTitle(node, def)));
  const tags = h('div', 'inspector-tags');
  tags.append(h('span', 'inspector-tag', `cost ${def.cost}`));
  if (def.shortcut) tags.append(h('span', 'inspector-tag shortcut', 'shortcut'));
  if (def.custom) tags.append(h('span', 'inspector-tag custom', 'custom'));
  if (def.managed) tags.append(h('span', 'inspector-tag', 'managed'));
  if (def.special && !def.managed) tags.append(h('span', 'inspector-tag', 'boundary'));
  const close = h('button', 'btn icon inspector-close', '×');
  close.type = 'button';
  close.title = 'Close inspector';
  close.addEventListener('click', () => showInspector(null));
  head.append(titleWrap, tags, close);

  const details = h('p', 'inspector-details', def.details || def.desc || '');

  const grid = h('div', 'inspector-grid');
  const section = (label, rows, cls = '') => {
    if (!rows.length) return null;
    const sec = h('div', `inspector-section ${cls}`.trim());
    sec.append(h('h5', '', label));
    for (const r of rows) sec.append(r);
    return sec;
  };

  const portRow = (p, direction) => {
    const row = h('div', 'inspector-row');
    const badge = h('span', 'inspector-type', p.type);
    badge.style.color = typeColor(p.type);
    badge.style.borderColor = typeColor(p.type);
    const name = h('strong', '', p.label);
    const desc = h('span', 'inspector-desc', p.desc || '');
    row.append(badge, name, desc);
    return row;
  };

  const inSec = section('inputs', (def.inputs || []).map((p) => portRow(p, 'in')));
  const outSec = section('outputs', (def.outputs || []).map((p) => portRow(p, 'out')));

  const paramRows = [];
  for (const p of def.params || []) {
    const row = h('div', 'inspector-row param');
    const val = node.params?.[p.key] ?? p.default;
    let text = String(val);
    if (p.type === 'select') {
      const opt = (p.options || []).find((o) => String(o.value) === String(val));
      if (opt) text = opt.label;
    }
    row.append(h('strong', '', p.label), h('code', 'inspector-value', text), h('span', 'inspector-desc', p.desc || ''));
    paramRows.push(row);
  }
  const paramSec = section('parameters', paramRows);

  const graph = state.editor?.getGraph() || state.graph;
  const channel = node.params?.channel
    ? (graph.channels || []).find((c) => c.id === node.params.channel)
    : null;
  let channelSec = null;
  if (channel) {
    const row = h('div', 'inspector-row');
    const dot = h('span', 'channel-dot');
    dot.style.background = typeColor(channel.type);
    row.append(dot, h('strong', '', channel.id), h('span', 'inspector-desc', `type ${channel.type} · init ${JSON.stringify(channel.init)}`));
    channelSec = section('channel', [row]);
  }

  const sections = [inSec, outSec, paramSec, channelSec].filter(Boolean);
  grid.append(...sections);
  grid.style.gridTemplateColumns = inSec && outSec ? '1fr 1fr' : '1fr';
  host.append(head, details, grid);

  const actions = h('div', 'inspector-actions');
  if (!def.special) {
    const dup = h('button', 'btn', 'Duplicate');
    dup.type = 'button';
    dup.title = 'Duplicate this block (Ctrl/Cmd+D)';
    dup.addEventListener('click', () => {
      state.editor.duplicateNode(node.id);
    });
    actions.append(dup);
  }
  if (def.custom) {
    const unpack = h('button', 'btn', 'Unpack into blocks');
    unpack.type = 'button';
    unpack.addEventListener('click', () => {
      if (state.editor.unpackCustomBlock(node.id)) showInspector(null);
    });
    actions.append(unpack);
  }
  if (node.block === 'momentum' || node.block === 'bfgs') {
    const dec = h('button', 'btn', 'Decompose into primitives');
    dec.type = 'button';
    dec.addEventListener('click', () => {
      const ok = state.editor.decomposeNode(node.id);
      if (ok) showInspector(null);
    });
    actions.append(dec);
  }
  if (actions.children.length) host.append(actions);
}

function resetSolver() {
  const level = LEVEL_BY_ID[state.levelId];
  if (!level || !state.editor) return;
  const saved = hasSolver(level.id);
  if ((state.dirty || saved) && !confirm('Reset the solver to the starter graph? Your edits will be lost.')) return;
  clearTimeout(state.solverSaveTimer);
  state.solverSaveTimer = null;
  deleteSolver(level.id);
  state.graph = starterGraph(level);
  state.editor.setGraph(state.graph);
  state.dirty = false;
  state.restoredSaved = false;
  renderChannels();
  showInspector(null);
  resetRun();
}

/* ------------------------------------------------------------------ */
/* run lifecycle                                                       */
/* ------------------------------------------------------------------ */

function onGraphChange() {
  state.animToken++;
  state.animating = false;
  state.resultShown = false;
  state.resultDismissed = false;
  state.dirty = true;
  resetRun();
  updateAvailableBlocks();
  renderPalette();
  renderChannels();
  scheduleSolverSave();
  if (state.editor) showInspector(state.editor.selectedId);
}

function scheduleSolverSave() {
  if (!state.levelId) return;
  clearTimeout(state.solverSaveTimer);
  state.solverSaveTimer = setTimeout(flushSolverSave, 350);
}

function flushSolverSave() {
  if (!state.levelId || !state.editor) return;
  clearTimeout(state.solverSaveTimer);
  state.solverSaveTimer = null;
  saveSolver(state.levelId, state.editor.getGraph());
}

function resetRun() {
  const level = LEVEL_BY_ID[state.levelId];
  if (!state.editor) return;
  state.animToken++;
  state.animating = false;
  state.playback = 0;
  state.resultShown = false;
  state.resultDismissed = false;
  state.engine = new Engine(level, state.editor.getGraph());
  state.map?.setTrace(level.start, [], 0);
  hideResult();
  updateGraphStatus();
  syncPlayback();
  updateControls();
}

function runAllAnimated() {
  if (state.animating) return;
  const level = LEVEL_BY_ID[state.levelId];
  const problems = validateGraph(state.editor.getGraph());
  if (problems.length) {
    updateGraphStatus();
    return;
  }
  state.animToken++;
  const token = state.animToken;
  state.resultShown = false;
  state.resultDismissed = false;
  state.engine = new Engine(level, state.editor.getGraph());
  state.playback = 0;
  hideResult();
  state.engine.runAll();
  const N = state.engine.steps.length;
  if (N === 0) {
    syncPlayback();
    updateControls();
    return;
  }
  state.animating = true;
  updateControls();
  const t0 = performance.now();
  const dur = Math.min(2300, 500 + N * 22);
  const frame = (now) => {
    if (token !== state.animToken) return;
    const t = Math.min(1, (now - t0) / dur);
    state.playback = Math.max(0, Math.floor(t * N));
    syncPlayback();
    if (t < 1) {
      requestAnimationFrame(frame);
    } else {
      state.playback = N;
      state.animating = false;
      syncPlayback();
      updateControls();
    }
  };
  requestAnimationFrame(frame);
}

function stepOnce() {
  if (!state.engine || state.engine.done || state.animating) return;
  state.resultDismissed = false;
  state.engine.step();
  state.playback = state.engine.steps.length;
  syncPlayback();
  updateControls();
}

function syncPlayback() {
  const level = LEVEL_BY_ID[state.levelId];
  if (!level || !state.engine || !state.map) return;
  const steps = state.engine.steps;
  const count = Math.max(0, Math.min(state.playback, steps.length));
  state.map.setTrace(level.start, steps, count);

  const last = count === 0 ? null : steps[count - 1];
  const used = count === 0 ? 0 : steps[count - 1].evalsAfter;
  const x = count === 0 ? level.start : steps[count - 1].xAfter;
  state.editor?.setValues(last?.values || null);
  const f = level.objective.f(x[0], x[1]);
  const g = level.objective.grad(x[0], x[1]);
  const gnorm = Math.hypot(g[0], g[1]);

  if (state.dom.budgetLabel) state.dom.budgetLabel.textContent = `${used} / ${level.budget}`;
  if (state.dom.budgetFill) {
    const pct = Math.max(0, Math.min(100, (used / level.budget) * 100));
    state.dom.budgetFill.style.width = `${pct}%`;
    state.dom.budgetFill.dataset.level = pct > 92 ? 'danger' : pct > 68 ? 'warn' : 'ok';
  }
  if (state.dom.mapFoot) {
    state.dom.mapFoot.textContent = `iter ${count}  ·  evals ${used}/${level.budget}  ·  f ${fmtNum(f)}  ·  ‖∇f‖ ${fmtNum(gnorm)}`;
  }
  updateTopStars();

  if (count === steps.length && state.engine.done && !state.animating) {
    showResult();
  }
}

function updateTopStars() {
  const level = LEVEL_BY_ID[state.levelId];
  if (!level || !state.dom.topStars) return;
  const saved = state.progress[level.id];
  state.dom.topStars.textContent = '';
  state.dom.topStars.append(starRow(saved?.stars || 0, 'top'));
}

function updateGraphStatus() {
  if (!state.editor || !state.dom.graphStatus) return;
  const graph = state.editor.getGraph();
  const problems = validateGraph(graph);
  if (problems.length) {
    state.dom.graphStatus.textContent = `${problems.length} unconnected input${problems.length > 1 ? 's' : ''}`;
    state.dom.graphStatus.className = 'graph-status bad';
  } else {
    state.dom.graphStatus.textContent = `ready · ${graph.nodes.length} blocks`;
    state.dom.graphStatus.className = 'graph-status ok';
  }
  updateControls();
}

function updateControls() {
  if (!state.dom.runBtn) return;
  const graph = state.editor?.getGraph();
  const valid = graph && validateGraph(graph).length === 0;
  state.dom.runBtn.disabled = !valid || state.animating;
  state.dom.stepBtn.disabled = !valid || state.animating || !state.engine || state.engine.done;
}

/* ------------------------------------------------------------------ */
/* result card                                                         */
/* ------------------------------------------------------------------ */

function hideResult() {
  const old = state.dom.resultHost?.querySelector('.result-overlay');
  if (old) old.remove();
  state.resultShown = false;
}

function showResult() {
  if (state.resultShown || state.resultDismissed) return;
  const level = LEVEL_BY_ID[state.levelId];
  const engine = state.engine;
  if (!engine || !engine.done) return;
  const r = engine.result();
  state.resultShown = true;

  let earned = 0;
  if (r.reached) {
    earned = starsFor(level, r.evals);
    const prev = state.progress[level.id] || { cleared: false, stars: 0, best: Infinity };
    state.progress[level.id] = {
      cleared: true,
      stars: Math.max(prev.stars || 0, earned),
      best: Math.min(prev.best ?? Infinity, r.evals),
    };
    saveProgress(state.progress);
    updateTopStars();
  }

  const overlay = h('div', 'result-overlay');
  const card = h('div', 'result-card');

  const kicker = h('span', 'result-kicker', r.reached ? 'MAP CLEARED' : 'RUN ENDED');
  card.append(kicker, h('h2', '', r.reached ? 'Target reached.' : failureTitle(r)));

  if (r.reached) {
    const stars = h('div', 'result-stars');
    stars.append(starRow(earned, 'large'));
    const note = h('span', 'result-star-note');
    const parText =
      earned === 3 ? 'under par' : earned === 2 ? 'good efficiency' : 'within budget';
    note.textContent = parText;
    stars.append(note);
    card.append(stars);
  }

  const stats = h('div', 'result-stats');
  const addStat = (label, value) => {
    const d = h('div', 'stat');
    d.append(h('span', 'stat-label', label), h('strong', 'stat-value', value));
    stats.append(d);
  };
  addStat('evals', `${r.evals} / ${level.budget}`);
  addStat('iterations', String(r.iterations));
  addStat('final f', fmtNum(r.finalF));
  addStat('‖∇f‖', fmtNum(r.gradNorm));
  card.append(stats);

  const note = h('p', 'result-note', r.reached ? level.note : failureNote(r, level));
  card.append(note);

  const actions = h('div', 'result-actions');
  const edit = h('button', 'btn', 'Edit solver');
  edit.type = 'button';
  edit.addEventListener('click', () => {
    state.resultDismissed = true;
    overlay.remove();
    state.resultShown = false;
  });
  const retry = h('button', 'btn', 'Run again');
  retry.type = 'button';
  retry.addEventListener('click', () => {
    overlay.remove();
    state.resultShown = false;
    runAllAnimated();
  });
  actions.append(edit, retry);

  const idx = levelIndexOf(level.id);
  const next = LEVELS[idx + 1];
  if (next && (r.reached || isUnlocked(idx + 1))) {
    const nextBtn = h('button', 'btn primary', 'Next map →');
    nextBtn.type = 'button';
    nextBtn.addEventListener('click', () => startLevel(next.id));
    actions.append(nextBtn);
  } else if (r.reached && !next) {
    const done = h('button', 'btn primary', 'Back to maps');
    done.type = 'button';
    done.addEventListener('click', () => {
      flushSolverSave();
      state.levelId = null;
      render();
    });
    actions.append(done);
  }

  card.append(actions);
  overlay.append(card);
  state.dom.resultHost?.append(overlay);
}

function failureTitle(r) {
  switch (r.status) {
    case 'budget':
      return 'Out of budget.';
    case 'stalled':
      return 'Stalled.';
    case 'diverged':
      return 'Left the map.';
    case 'maxiter':
      return 'Iteration limit.';
    case 'error':
      return 'Graph error.';
    default:
      return 'Not there yet.';
  }
}

function failureNote(r, level) {
  const base = {
    budget: 'The evaluation budget ran out before reaching the target. Cheaper blocks or a better direction may help.',
    stalled: 'The iterate stopped moving. The step size may have collapsed, or the gradient estimate is too coarse.',
    diverged: 'The iterate blew up. A line search or a smaller step usually fixes this.',
    maxiter: 'The iteration cap was hit. Progress may be too slow per step.',
    error: r.error || 'The graph could not run.',
  }[r.status] || 'The run ended before reaching the target.';
  return `${base} ${level.hint || 'Study the path and the map; the failure mode is the clue.'}`;
}

/* ------------------------------------------------------------------ */
/* help modal                                                          */
/* ------------------------------------------------------------------ */

function openHelp() {
  closeHelp();
  const root = document.getElementById('modal-root');
  const overlay = h('div', 'modal-overlay');
  const modal = h('div', 'modal');

  const head = h('div', 'modal-head');
  head.append(h('span', 'kicker', 'FIELD MANUAL'), h('h2', '', 'How to play'));
  const close = h('button', 'btn icon', '×');
  close.type = 'button';
  close.addEventListener('click', () => closeHelp());
  head.append(close);

  const body = h('div', 'modal-body');
  const steps = [
    ['01', 'Read the map', 'The terrain is the objective f(x, y). Bright rings are level sets. The green dashed ring is the target; the amber path is your solver.'],
    ['02', 'Wire a solver', 'Drag from an output port (right) to a matching input port (left). Ports are typed: amber = number, teal = vector, violet = matrix. Click a wire to remove it.'],
    ['03', 'Spend evaluations', 'Only blocks that query the objective cost budget. Arithmetic, memory, and wiring are free. The budget bar counts every unique f(x) evaluation.'],
    ['04', 'Beat the par', 'Clear the target to earn a star. Use fewer evaluations for two or three. The starter solver always runs; making it cheaper is the game.'],
    ['05', 'Inspect and decompose', 'Select any block to read its ports and parameters. State is explicit: a channel has a source that reads last iteration’s value and a sink that writes the next. Momentum and BFGS are shortcuts that can be decomposed into the primitive graph.'],
    ['06', 'Keep and reuse', 'Your solver autosaves per level. Shift-click several blocks and press ⊞ group to save them as a reusable custom block. Ctrl/Cmd+Z undoes, Ctrl/Cmd+Shift+Z redoes, and Ctrl/Cmd+D duplicates the selected block.'],
  ];
  for (const [n, title, text] of steps) {
    const row = h('div', 'modal-step');
    row.append(h('span', 'modal-num', n), (() => {
      const d = h('div', 'modal-copy');
      d.append(h('h3', '', title), h('p', '', text));
      return d;
    })());
    body.append(row);
  }

  const legend = h('div', 'modal-legend');
  for (const [label, color] of [
    ['number', '#f2b544'],
    ['vector', '#4fd1c5'],
    ['matrix', '#b39ddb'],
  ]) {
    const row = h('span', 'legend-row');
    const dot = h('span', 'legend-dot');
    dot.style.background = color;
    row.append(dot, h('span', '', label));
    legend.append(row);
  }
  legend.append(h('span', 'legend-hint', 'Hover a block for its description. Delete removes a selected block.'));
  body.append(legend);

  const actions = h('div', 'modal-actions');
  const start = h('button', 'btn primary', 'Start descending');
  start.type = 'button';
  start.addEventListener('click', () => closeHelp());
  actions.append(start);
  body.append(actions);

  modal.append(head, body);
  overlay.append(modal);
  overlay.addEventListener('click', (e) => {
    if (e.target === overlay) closeHelp();
  });
  root.append(overlay);
  saveSeen();
}

function closeHelp() {
  const root = document.getElementById('modal-root');
  if (root) root.textContent = '';
}
