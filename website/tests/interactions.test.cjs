const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const crypto = require('node:crypto');

const {
  chartMarkup,
  webComparisonMarkup,
  applyFigure2Mode,
  replayFigure2,
  revealOnce
} = require('../dist/app.js');

const root = path.join(__dirname, '../dist');
const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
const script = fs.readFileSync(path.join(root, 'app.js'), 'utf8');
const dataScript = fs.readFileSync(path.join(root, 'data.js'), 'utf8');
const vectorsScript = fs.readFileSync(path.join(root, 'vectors.js'), 'utf8');
const figuresScript = fs.readFileSync(path.join(root, 'figures.js'), 'utf8');

const context = { window: {} };
vm.runInNewContext(dataScript, context);
const data = context.window.ADM_DATA;

test('every chart view renders finite coordinates with consistent % units', () => {
  let views = 0;
  for (const chart of Object.values(data.charts)) {
    for (const [key, view] of Object.entries(chart.views)) {
      const result = chartMarkup(chart, key);
      views++;
      assert.doesNotMatch(result.svg, /NaN|Infinity/);
      assert.doesNotMatch(result.svg, /\bpp\b/);
      view.series.forEach(s => {
        assert.equal(s.values.length, view.labels.length);
        s.values.forEach(v => assert.ok(v >= view.min && v <= view.max));
      });
      assert.equal((result.svg.match(/class="chart-bar"/g) || []).length, view.labels.length * view.series.length);
      assert.ok(view.note.length > 20);
      assert.ok(chart.source);
    }
  }
  assert.equal(views, 10);
});

test('headline web, beyond-web, and offline distillation data match arXiv:2612.11711v1 without Jev-ultrafast', () => {
  assert.equal(data.charts.web.views.local.series[1].values[3], 45.7);
  assert.equal(data.charts.web.views.stealth.series[1].values[3], 59.4);
  assert.equal(data.charts.web.views.rl8b.series[1].values[0], 80.0);
  assert.equal(data.charts.web.views.rl8b.series[1].values[3], 68.6);
  assert.doesNotMatch(html + dataScript, /jev-ultrafast/i);
  assert.equal(data.charts.transfer.views.all.labels.length, 5);
  assert.equal(data.charts.transfer.views.all.series[1].values[0], 60.1);
  assert.equal(data.charts.transfer.views.all.series[1].values[2], 93.3);
  assert.equal(data.charts.offline.views.mean.series[0].values[4], 45.1);
});

test('scroll reveal persists after viewport exit and unobserves revealed elements', () => {
  const classes = new Set();
  const element = { classList: { add: v => classes.add(v) } };
  const unobserved = [];
  const observer = { unobserve: e => unobserved.push(e) };
  revealOnce([{ target: element, isIntersecting: false }], observer);
  assert.equal(classes.size, 0);
  revealOnce([{ target: element, isIntersecting: true }], observer);
  assert.ok(classes.has('revealed'));
  assert.equal(unobserved[0], element);
  revealOnce([{ target: element, isIntersecting: false }], observer);
  assert.ok(classes.has('revealed'));
});

test('assets, fragment destinations, CSS fonts, and manifests resolve', () => {
  const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]);
  assert.equal(ids.length, new Set(ids).size);
  for (const [, href] of html.matchAll(/(?:src|href|data-zoom)="([^"]+)"/g)) {
    if (href.startsWith('http')) continue;
    if (href.startsWith('#')) assert.ok(ids.includes(href.slice(1)), href);
    else assert.ok(fs.existsSync(path.join(root, href)), href);
  }
  for (const [, key] of html.matchAll(/data-chart="([^"]+)"/g)) assert.ok(data.charts[key], key);
  const css = fs.readFileSync(path.join(root, 'styles.css'), 'utf8');
  for (const [, asset] of css.matchAll(/url\('([^']+)'\)/g)) assert.ok(fs.existsSync(path.join(root, asset)), asset);
  const cssNoComments = css.replace(/\/\*[\s\S]*?\*\//g, '');
  assert.doesNotMatch(cssNoComments, /scaleY\(/);
  for (const declaration of cssNoComments.matchAll(/font(?:-size)?\s*:[^;{}]+/g)) {
    for (const size of declaration[0].matchAll(/(\d+(?:\.\d+)?)px/g)) {
      assert.ok(Number(size[1]) >= 12, declaration[0]);
    }
  }
  const manifest = JSON.parse(fs.readFileSync(path.join(root, 'assets/paper/manifest.json')));
  for (const entry of manifest) {
    const bytes = fs.readFileSync(path.join(root, 'assets/paper', entry.asset));
    assert.equal(crypto.createHash('sha256').update(bytes).digest('hex'), entry.sha256);
  }
  assert.ok(fs.existsSync(path.join(root, 'assets/figure2-remade.svg')));
});

let JSDOM;
try { ({ JSDOM } = require('jsdom')); } catch {}

function page({ reduced = false, hasObserver = true } = {}) {
  const dom = new JSDOM(html, { runScripts: 'outside-only', url: 'file://' + path.join(root, 'index.html') });
  const w = dom.window;
  const observations = [];
  let reducedListener;
  w.matchMedia = () => ({ matches: reduced, addEventListener: (_, fn) => { reducedListener = fn; } });
  w.scrollTo = () => {};
  w.requestAnimationFrame = fn => fn();
  class Observer {
    constructor(fn) {
      this.fn = fn;
      this.observed = new Set();
      observations.push(this);
    }
    observe(e) { this.observed.add(e); }
    unobserve(e) { this.observed.delete(e); }
    disconnect() { this.observed.clear(); }
  }
  if (hasObserver) w.IntersectionObserver = Observer;
  w.HTMLDialogElement.prototype.showModal = function () { this.setAttribute('open', ''); };
  w.HTMLDialogElement.prototype.close = function () { this.removeAttribute('open'); };
  w.eval(dataScript);
  w.eval(vectorsScript);
  w.eval(figuresScript);
  w.eval(script);
  return { dom, w, d: w.document, observations, reduce: () => reducedListener({ matches: true }) };
}

test('simplified structure: left vertical nav, no top menu, no hero stats, no exact-values tables', { skip: !JSDOM }, () => {
  const { dom, d } = page();
  assert.deepEqual(
    [...d.querySelectorAll('main > section')].map(s => s.id),
    ['overview', 'results', 'evaluation', 'efficiency', 'actor']
  );
  assert.equal(d.querySelectorAll('aside nav a').length, 5);
  assert.equal(d.querySelector('.masthead-links'), null);
  assert.equal(d.querySelector('.headline-results'), null);
  assert.equal(d.querySelectorAll('.exact-values').length, 0);
  assert.ok(d.querySelectorAll('.zoom-square').length >= 6);
  assert.match(d.querySelector('.resource-links').textContent, /Models and Data/);
  assert.doesNotMatch(html, /\bpp\b/);
  dom.window.close();
});

test('interactive bar charts switch views cleanly for web, transfer, and offline distillation', { skip: !JSDOM }, () => {
  const { dom, d } = page();
  const web = d.querySelector('[data-chart=web]');
  assert.equal(web.querySelectorAll('.web-panel svg').length, 2);
  for (const tab of ['selectors', 'rl8b', 'matched', 'both']) {
    web.querySelector(`[data-web-tab="${tab}"]`).click();
    assert.equal(web.dataset.view, tab);
    if (tab === 'rl8b') {
      const note = web.querySelector('.chart-note').textContent;
      assert.match(note, /WebVoyager \/ Online-Mind2Web: one stealth-browser run/);
      assert.match(note, /DeepShop: three local-browser runs/);
      assert.match(note, /mean combines these settings/);
    }
  }
  const transfer = d.querySelector('[data-chart=transfer]');
  for (const tab of ['qwen', 'gigpo', 'all']) {
    transfer.querySelector(`[data-chart-tab="${tab}"]`).click();
    assert.equal(transfer.dataset.view, tab);
  }
  const offline = d.querySelector('[data-chart=offline]');
  for (const tab of ['benchmarks', 'mean']) {
    offline.querySelector(`[data-chart-tab="${tab}"]`).click();
    assert.equal(offline.dataset.view, tab);
  }
  dom.window.close();
});

test('simplified animated Figure 2 works with focus tabs and replay', { skip: !JSDOM }, () => {
  const { dom, d } = page();
  const f2 = d.querySelector('#figure2-explainer');
  assert.equal(f2.querySelectorAll('image').length, 0);
  assert.equal(f2.querySelectorAll('.f2-stage').length, 7);
  assert.ok(f2.querySelector('#f2-replay'));
  for (const mode of ['pre-exec', 'oracle', 'lookahead', 'student', 'all']) {
    f2.querySelector(`[data-f2-btn="${mode}"]`).click();
    assert.equal(f2.dataset.f2Mode, mode);
    assert.ok(f2.querySelector('#figure2-note').textContent.length > 30);
  }
  assert.equal(typeof applyFigure2Mode, 'function');
  assert.equal(typeof replayFigure2, 'function');
  dom.window.close();
});

test('five packaged paper SVGs render cleanly with original geometry', { skip: !JSDOM }, () => {
  const { dom, w, d } = page();
  assert.equal(d.querySelectorAll('[data-vector] .native-figure').length, 5);
  for (const [key, config] of Object.entries(w.ADM_VECTORS)) {
    const raw = fs.readFileSync(path.join(root, 'assets/vector', key + '.svg'), 'utf8');
    const original = new w.DOMParser().parseFromString(raw, 'image/svg+xml');
    const rendered = d.querySelector(`[data-vector="${key}"] .native-figure`) || new w.DOMParser().parseFromString(config.markup, 'image/svg+xml');
    assert.deepEqual(
      [...rendered.querySelectorAll('path')].map(p => p.getAttribute('d')),
      [...original.querySelectorAll('path')].map(p => p.getAttribute('d')),
      key
    );
    assert.equal(crypto.createHash('sha256').update(raw).digest('hex'), config.sha256);
  }
  dom.window.close();
});

test('every displayed numerical chart view matches the independently audited arXiv tables', () => {
  const audit = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures/arxiv-v1-audit.json'), 'utf8'));
  assert.equal(Object.keys(audit.chart_views).length, 10);
  for (const [key, expected] of Object.entries(audit.chart_views)) {
    const [chart, view] = key.split('/');
    const actual = JSON.parse(JSON.stringify(data.charts[chart].views[view].series.map(s => s.values)));
    assert.deepEqual(actual, expected.values, `${key}: ${expected.paper}`);
  }
});

test('oracle diagram uses labeling estimates, with separate held-out scores', { skip: !JSDOM }, () => {
  const { dom, d } = page();
  const audit = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures/arxiv-v1-audit.json'), 'utf8'));
  const inputs = d.querySelector('[data-f2-part="oracle-rollouts"]');
  assert.match(inputs.textContent, /Label rollouts 1–3/);
  const percentages = [...inputs.querySelectorAll('text')].map(t => t.textContent).filter(t => /^\d+(\.\d+)?%$/.test(t));
  assert.deepEqual(percentages, audit.schematic.oracle_label_rates);
  const scores = ['row-pre-exec', 'row-oracle', 'row-lookahead'].map(part => {
    const texts = [...d.querySelectorAll(`[data-f2-part="${part}"] text`)];
    return texts[texts.length - 1].textContent;
  });
  assert.deepEqual(scores, audit.schematic.held_out_scores);
  assert.match(d.querySelector('[data-f2-part="row-oracle"]').textContent, /Outcomes from rollouts 1–3/);
  dom.window.close();
});

test('citation is visible, supplementary references stay collapsed, and protocols remain explicit', { skip: !JSDOM }, () => {
  const { dom, d } = page();
  assert.ok(d.querySelector('.bibtex-details').open);
  assert.match(d.querySelector('#bibtex-code').textContent, /arXiv:2612.11711/);
  assert.match(d.querySelector('.actor-key').textContent, /OpenWebRL \(Yang et al., 2026\)/);
  assert.ok(!d.querySelector('#references').open);
  d.querySelector('[data-web-tab="rl8b"]').click();
  assert.match(d.querySelector('[data-chart="web"] .chart-note').textContent, /one stealth-browser run.*three local-browser runs/);
  assert.match(d.querySelector('#actor').textContent, /does not establish/);
  assert.doesNotMatch(d.querySelector('#efficiency h2').textContent, /same accuracy/);
  dom.window.close();
});
