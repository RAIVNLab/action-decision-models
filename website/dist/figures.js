/* Mounts sanitized paper SVG plots with clean sizing, captions, and bottom-right square enlarge. */
(function (global) {
  'use strict';
  const escape = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

  const ZOOM_ICON =
    '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">' +
    '<polyline points="10 2 14 2 14 6"/><line x1="14" y1="2" x2="9.5" y2="6.5"/>' +
    '<polyline points="6 14 2 14 2 10"/><line x1="2" y1="14" x2="6.5" y2="9.5"/>' +
    '</svg>';

  function initialize() {
    const captions = {
      overview: 'Figure 1 · Privileged lookahead supervises the teacher; the student ADM decides in the present.',
      'api-scaling': 'API test-time scaling · Success vs. API cost, browser steps, and latency.',
      'lookahead-supervision': 'Left: teacher choices on held-out rollouts. Right: student trained on ~1.4k states, evaluated on three web benchmarks · 95% intervals.',
      efficiency: 'System inference efficiency · Three-benchmark mean success vs. total parameters, PFLOPs/task, and model latency (rings mark the Pareto frontier).',
      'rl-learning': 'Online-Mind2Web · Local browsers, GPT-4.1 judge; aborted tasks excluded. Three-repeat checkpoint results (c,d); repetition excludes wait/done and need not be consecutive.'
    };

    const maxWidths = {
      'lookahead-supervision': '720px'
    };

    global.document.querySelectorAll('[data-vector]').forEach(figure => {
      const key = figure.dataset.vector;
      const config = global.ADM_VECTORS?.[key];
      if (!config) return;
      const caption = captions[key] || config.note;
      const maxWidthStyle = maxWidths[key] ? ` style="max-width:${maxWidths[key]};margin-inline:auto"` : '';
      figure.querySelector('.vector-mount').innerHTML =
        `<div class="figure-frame"${maxWidthStyle}>` +
        `<div class="vector-surface">${config.markup}</div>` +
        `<button class="zoom-square" type="button" data-zoom="assets/vector/${key}.svg" data-zoom-title="${escape(config.title)}" aria-label="Enlarge ${escape(config.title)}" title="Enlarge">${ZOOM_ICON}</button>` +
        `</div>` +
        `<figcaption><span>${escape(caption)}</span></figcaption>`;

      const svg = figure.querySelector('.native-figure');
      if (!svg) return;
      svg.setAttribute('role', 'img');
      svg.querySelectorAll('.vector-datum').forEach(mark => {
        mark.removeAttribute('tabindex');
        mark.removeAttribute('role');
        mark.removeAttribute('aria-pressed');
        mark.removeAttribute('aria-label');
      });
    });
  }

  global.ADM_FIGURES = { initialize };
})(typeof window === 'undefined' ? globalThis : window);
