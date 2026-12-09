'use strict';

const escapeHTML = value =>
  String(value).replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));

const formatNumber = value =>
  Number.isInteger(value) ? value.toFixed(1) : value.toFixed(2).replace(/0$/, '');

function chartMarkup(chart, key) {
  const view = chart.views[key];
  if (!view) throw new Error(`Unknown view: ${key}`);
  const width = 880;
  const left = 246;
  const right = 104;
  const top = 32;
  const bottom = 36;
  const nSeries = view.series.length;
  const nRows = view.labels.length;
  const barH = 15;
  const barStep = nSeries === 1 ? 22 : 21;
  const rowGap = nSeries === 1 ? (nRows >= 8 ? 16 : 26) : (nSeries === 2 ? 24 : 18);
  const rowHeight = barStep * nSeries + rowGap;
  const height = top + rowHeight * nRows + bottom;
  const x = value => left + ((value - view.min) / (view.max - view.min)) * (width - left - right);
  const zero = x(0);

  let svg = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${escapeHTML(
    chart.title + '. ' + view.metric
  )}" xmlns="http://www.w3.org/2000/svg">`;
  svg += `<text class="axis-title" x="${left}" y="15">${escapeHTML(view.metric)}</text>`;

  for (let i = 0; i <= 4; i++) {
    const value = view.min + ((view.max - view.min) * i) / 4;
    const px = x(value);
    svg += `<text class="axis-text" text-anchor="middle" x="${px}" y="${height - 12}">${Number(value.toFixed(1))}${
      i === 4 ? '%' : ''
    }</text>`;
  }

  view.labels.forEach((label, i) => {
    const y = top + i * rowHeight;
    const isHighlightRow = /ADM-4B|RPO|Mean$/i.test(label);
    const labelY = y + (nSeries === 1 ? 12 : 13);
    svg += `<text class="plot-label${isHighlightRow ? ' is-bold' : ''}" x="6" y="${labelY}">${escapeHTML(
      label
    )}</text>`;

    view.series.forEach((series, j) => {
      const value = series.values[i];
      const barY = y + j * barStep;
      const px = x(value);
      const fill = series.colors ? series.colors[i] : series.color;
      const labelX = Math.max(px, zero) + 8;

      let deltaText = '';
      if (series.deltas && series.deltas[i]) {
        deltaText = `(${series.deltas[i]})`;
      } else if (
        (j === 1 && nSeries >= 2 && /ADM/i.test(series.name)) ||
        (j === nSeries - 1 && nSeries === 3 && /RPO/i.test(series.name))
      ) {
        const diff = value - view.series[0].values[i];
        if (Math.abs(diff) >= 0.05) {
          deltaText = `(${diff > 0 ? '+' : ''}${diff.toFixed(1)}%)`;
        }
      }

      svg += `<g><title>${escapeHTML(label + ' · ' + series.name)}: ${formatNumber(value)}%</title>`;
      svg += `<rect class="chart-bar" style="--order:${i + j}" x="${Math.min(px, zero)}" y="${barY}" width="${Math.abs(
        px - zero
      )}" height="${barH}" rx="3" fill="${fill}"/>`;
      const deltaClass =
        deltaText && (deltaText.includes('−') || deltaText.includes('-0') || deltaText.includes('+0.0'))
          ? 'plot-delta-muted'
          : 'plot-delta';
      svg += `<text class="plot-value" x="${labelX}" y="${barY + barH - 2.5}">${formatNumber(value)}%${
        deltaText ? `<tspan class="${deltaClass}" dx="5">${escapeHTML(deltaText)}</tspan>` : ''
      }</text></g>`;
    });
  });

  svg += '</svg>';

  let legend = '';
  if (view.series.length > 1) {
    legend = view.series
      .map(s => `<span><i style="background:${s.color}"></i>${escapeHTML(s.name)}</span>`)
      .join('');
  } else if (view.series[0].colors && chart === globalThis.window?.ADM_DATA?.charts?.selectors) {
    legend =
      `<span><i style="background:#a8a3b2"></i>Actor alone</span>` +
      `<span><i style="background:#8e889b"></i>Open baselines</span>` +
      `<span><i style="background:#654fa1"></i>ADM (ours)</span>` +
      `<span><i style="background:#489379"></i>API selectors</span>`;
  } else if (view.series[0].colors) {
    legend =
      `<span><i style="background:#a8a3b2"></i>Base actor</span>` +
      `<span><i style="background:#8e889b"></i>SFT baselines</span>` +
      `<span><i style="background:#9575ee"></i>DPO</span>` +
      `<span><i style="background:#654fa1"></i>RPO (ours)</span>`;
  }

  return { svg, view, legend };
}

function webComparisonMarkup(chart) {
  const panels = ['local', 'stealth'].map(setting => {
    const view = chart.views[setting];
    const width = 424;
    const height = 356;
    const left = 6;
    const right = 54;
    const plotWidth = width - left - right;
    const x = value => left + (value / 100) * plotWidth;
    const name = setting === 'local' ? 'Local browsers' : 'Stealth browsers';
    const runs = setting === 'local' ? 'Three-run means · 30 steps' : 'One run · 30 steps';

    let svg = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${name}: actor versus ADM-4B overall task success on a shared 0–100 percent scale." xmlns="http://www.w3.org/2000/svg">`;
    for (const tick of [0, 25, 50, 75, 100]) {
      svg += `<text class="axis-text" text-anchor="middle" x="${x(tick)}" y="344">${tick}${tick === 100 ? '%' : ''}</text>`;
    }

    view.labels.forEach((label, i) => {
      const y = 14 + i * 77;
      const diff = view.series[1].values[i] - view.series[0].values[i];
      const isMean = i === 3;
      if (isMean) {
        svg += `<line class="web-mean-rule" x1="${left}" x2="${width - 2}" y1="${y - 14}" y2="${y - 14}"/>`;
        svg += `<rect class="web-mean-band" x="0" y="${y - 10}" width="${width}" height="72" rx="6"/>`;
      }
      svg += `<text class="plot-label${isMean ? ' is-bold' : ''}" x="${left}" y="${y + (isMean ? 4 : 0)}">${escapeHTML(label)}</text>`;
      svg += `<text class="web-gain${isMean ? ' is-mean' : ''}" text-anchor="end" x="${width - 4}" y="${y + (isMean ? 4 : 0)}">+${diff.toFixed(1)}%</text>`;
      view.series.forEach((series, j) => {
        const value = series.values[i];
        const barY = y + (isMean ? 14 : 10) + j * 21;
        svg += `<g><title>${escapeHTML(label + ' · ' + series.name)}: ${value.toFixed(1)}%</title>`;
        svg += `<rect class="chart-bar" style="--order:${i + j}" x="${left}" y="${barY}" width="${
          (value / 100) * plotWidth
        }" height="15" rx="3" fill="${isMean && j === 1 ? '#4b2e83' : series.color}"/>`;
        svg += `<text class="plot-value" x="${x(value) + 7}" y="${barY + 12.5}">${value.toFixed(1)}</text></g>`;
      });
    });

    svg += '</svg>';
    return {
      setting,
      svg,
      html: `<div class="web-panel" data-browser-panel="${setting}"><div class="web-panel-heading"><h4>${name}</h4><span>${runs}</span></div>${svg}</div>`
    };
  });
  return {
    html: panels.map(p => p.html).join(''),
    panels
  };
}

function applyFigure2Mode(container, modes, modeKey) {
  const mode = modes[modeKey] || modes.all;
  if (!mode || !container) return;
  const activeSet = new Set(mode.active);
  container.dataset.f2Mode = modeKey;
  container.querySelectorAll('[data-f2-part]').forEach(part => {
    const isActive = activeSet.has(part.dataset.f2Part);
    part.classList.toggle('f2-dimmed', !isActive);
    part.classList.toggle('f2-highlighted', modeKey !== 'all' && isActive);
  });
  container.querySelectorAll('[data-f2-btn]').forEach(btn => {
    btn.setAttribute('aria-pressed', String(btn.dataset.f2Btn === modeKey));
  });
  const noteEl = container.querySelector('#figure2-note');
  if (noteEl) {
    const doc = container.ownerDocument;
    const label = doc.createElement('strong');
    label.textContent = modeKey === 'all' ? 'Key idea: ' : `${mode.label}: `;
    noteEl.replaceChildren(label, doc.createTextNode(mode.note));
  }
}

function replayFigure2(container, modes) {
  if (!container) return;
  applyFigure2Mode(container, modes, 'all');
  container.classList.remove('revealed');
  void container.offsetWidth;
  container.classList.add('revealed');
}

function revealOnce(entries, observer) {
  entries.forEach(entry => {
    if (entry.isIntersecting) {
      entry.target.classList.add('revealed');
      observer.unobserve(entry.target);
    }
  });
}

function initializeSite() {
  const data = window.ADM_DATA;
  window.ADM_FIGURES?.initialize();

  // Helper: smoothly trigger horizontal bar-grow transition on tab switch
  const animateBarsIn = container => {
    if (!container || !container.classList.contains('revealed')) return;
    container.classList.add('bars-init');
    void container.offsetWidth;
    requestAnimationFrame(() => requestAnimationFrame(() => container.classList.remove('bars-init')));
  };

  // 1. Web results interactive tabs
  const webFig = document.querySelector('[data-chart="web"]');
  if (webFig) {
    const renderWebTab = (tab, animate = false) => {
      webFig.dataset.view = tab;
      webFig.querySelectorAll('[data-web-tab]').forEach(btn => {
        btn.setAttribute('aria-pressed', String(btn.dataset.webTab === tab));
      });
      const host = webFig.querySelector('.web-stage');
      const legendEl = webFig.querySelector('.chart-legend');
      const noteEl = webFig.querySelector('.chart-note');

      if (tab === 'both') {
        const result = webComparisonMarkup(data.charts.web);
        legendEl.innerHTML = chartMarkup(data.charts.web, 'local').legend;
        host.innerHTML = `<div class="web-comparison">${result.html}</div>`;
        noteEl.textContent =
          'Overall success across 1,045 live tasks (30 steps · N=1 actor vs. N=5 ADM-4B). Local and stealth are separate evaluations.';
      } else if (tab === 'selectors') {
        const result = chartMarkup(data.charts.selectors, 'local-all');
        legendEl.innerHTML = result.legend;
        host.innerHTML = `<div class="plot-scroll">${result.svg}</div>`;
        noteEl.textContent = result.view.note;
      } else if (tab === 'matched') {
        const result = chartMarkup(data.charts.selectors, 'matched-webarbiter');
        legendEl.innerHTML = result.legend;
        host.innerHTML = `<div class="plot-scroll">${result.svg}</div>`;
        noteEl.textContent = result.view.note;
      } else if (tab === 'rl8b') {
        const result = chartMarkup(data.charts.web, 'rl8b');
        legendEl.innerHTML = result.legend;
        host.innerHTML = `<div class="plot-scroll">${result.svg}</div>`;
        noteEl.textContent = result.view.note;
      }
      if (animate) animateBarsIn(webFig);
    };

    renderWebTab('both', false);
    webFig.querySelectorAll('[data-web-tab]').forEach(btn => {
      btn.addEventListener('click', () => renderWebTab(btn.dataset.webTab, true));
    });
  }

  // 2. Standard animated bar charts (Beyond the browser & Offline distillation)
  document.querySelectorAll('[data-chart]:not([data-chart="web"])').forEach(figure => {
    const chart = data.charts[figure.dataset.chart];
    if (!chart) return;
    const render = (key, animate = false) => {
      const result = chartMarkup(chart, key);
      figure.dataset.view = key;
      figure.querySelectorAll('[data-chart-tab]').forEach(btn => {
        btn.setAttribute('aria-pressed', String(btn.dataset.chartTab === key));
      });
      figure.querySelector('.chart-legend').innerHTML = result.legend;
      figure.querySelector('.plot-scroll').innerHTML = result.svg;
      figure.querySelector('.chart-note').textContent = result.view.note;
      if (animate) animateBarsIn(figure);
    };

    render(figure.dataset.view || Object.keys(chart.views)[0], false);
    figure.querySelectorAll('[data-chart-tab]').forEach(btn => {
      btn.addEventListener('click', () => render(btn.dataset.chartTab, true));
    });
  });

  // 3. Remade Figure 2 interactive focus + replay controller
  const f2 = document.querySelector('#figure2-explainer');
  if (f2 && data.figure2Modes) {
    applyFigure2Mode(f2, data.figure2Modes, 'all');
    f2.querySelectorAll('[data-f2-btn]').forEach(btn => {
      btn.addEventListener('click', () => {
        if (btn.dataset.f2Btn === 'all') {
          replayFigure2(f2, data.figure2Modes);
        } else {
          applyFigure2Mode(f2, data.figure2Modes, btn.dataset.f2Btn);
        }
      });
    });
    f2.querySelector('#f2-replay')?.addEventListener('click', () => replayFigure2(f2, data.figure2Modes));
  }

  // 4. Enlarge modal
  const dialog = document.querySelector('#figure-dialog');
  const dialogImage = document.querySelector('#dialog-image');
  const dialogTitle = document.querySelector('#dialog-title');
  if (dialog && dialogImage) {
    document.querySelectorAll('[data-zoom]').forEach(button => {
      button.addEventListener('click', () => {
        dialogImage.src = button.dataset.zoom;
        dialogImage.alt = button.dataset.zoomTitle || button.getAttribute('aria-label') || 'Enlarged figure';
        if (dialogTitle) dialogTitle.textContent = button.dataset.zoomTitle || 'Figure view';
        dialog.showModal();
      });
    });
    document.querySelector('#close-dialog')?.addEventListener('click', () => dialog.close());
    dialog.addEventListener('click', event => {
      if (event.target === dialog) {
        const r = dialog.getBoundingClientRect();
        if (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom) {
          dialog.close();
        }
      }
    });
  }

  // 5. Copy BibTeX (with sandbox fallback)
  const copyBtn = document.querySelector('#copy-bibtex');
  const bibEl = document.querySelector('#bibtex-code');
  if (copyBtn && bibEl) {
    copyBtn.addEventListener('click', async () => {
      const text = bibEl.textContent.trim();
      let ok = false;
      try {
        await navigator.clipboard.writeText(text);
        ok = true;
      } catch {
        try {
          const ta = document.createElement('textarea');
          ta.value = text;
          ta.style.position = 'fixed';
          ta.style.opacity = '0';
          document.body.appendChild(ta);
          ta.select();
          ok = document.execCommand('copy');
          ta.remove();
        } catch {}
      }
      copyBtn.textContent = ok ? 'Copied ✓' : 'Select & copy';
      setTimeout(() => {
        copyBtn.textContent = 'Copy BibTeX';
      }, 1800);
    });
  }

  // 6. Once-only scroll reveals + reduced motion
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  const elements = [...document.querySelectorAll('[data-reveal]')];
  const autoplay = elements.filter(el => el.hasAttribute('data-autoplay'));
  const scrollElements = elements.filter(el => !el.hasAttribute('data-autoplay'));
  let observer;

  if ('IntersectionObserver' in window && !reduced.matches) {
    observer = new IntersectionObserver(entries => revealOnce(entries, observer), {
      threshold: 0.12,
      rootMargin: '0px 0px -30px 0px'
    });
    document.documentElement.classList.add('motion-ready');
    // Ensure initial scaleX(0) state is painted before observing so near-fold charts still animate smoothly.
    void document.documentElement.offsetWidth;
    requestAnimationFrame(() => scrollElements.forEach(el => observer.observe(el)));
  }
  autoplay.forEach(el => el.classList.add('revealed'));
  elements.forEach(el =>
    el.addEventListener('focusin', () => {
      el.classList.add('revealed');
      observer?.unobserve(el);
    })
  );
  reduced.addEventListener?.('change', event => {
    if (event.matches) {
      document.documentElement.classList.remove('motion-ready');
      observer?.disconnect();
      elements.forEach(el => el.classList.add('revealed'));
    }
  });

  document.querySelector('#replay')?.addEventListener('click', () => {
    if (f2 && data.figure2Modes) applyFigure2Mode(f2, data.figure2Modes, 'all');
    if (observer && !reduced.matches) {
      observer.disconnect();
      elements.forEach(el => el.classList.remove('revealed'));
      document.documentElement.classList.add('motion-ready');
      window.scrollTo({ top: 0, behavior: 'instant' });
      void document.documentElement.offsetWidth;
      requestAnimationFrame(() => {
        autoplay.forEach(el => el.classList.add('revealed'));
        scrollElements.forEach(el => observer.observe(el));
      });
    } else {
      window.scrollTo({ top: 0, behavior: 'instant' });
    }
  });

  // 7. Reading progress & active left sidebar TOC
  const sections = [...document.querySelectorAll('main > section')];
  const links = [...document.querySelectorAll('aside nav a')];
  let ticking = false;
  function updateReading() {
    const available = document.documentElement.scrollHeight - window.innerHeight;
    const progressEl = document.querySelector('#progress');
    if (progressEl) {
      progressEl.style.width = `${available > 0 ? Math.min(100, Math.max(0, (window.scrollY / available) * 100)) : 100}%`;
    }
    if (sections.length) {
      let active = sections[0].id;
      sections.forEach(section => {
        if (section.getBoundingClientRect().top <= window.innerHeight * 0.3) active = section.id;
      });
      links.forEach(link => {
        if (link.hash === `#${active}`) link.setAttribute('aria-current', 'location');
        else link.removeAttribute('aria-current');
      });
    }
    ticking = false;
  }
  function schedule() {
    if (!ticking) {
      ticking = true;
      requestAnimationFrame(updateReading);
    }
  }
  window.addEventListener('scroll', schedule, { passive: true });
  window.addEventListener('resize', schedule);
  updateReading();
}

if (typeof document !== 'undefined') initializeSite();
if (typeof module !== 'undefined') {
  module.exports = { chartMarkup, webComparisonMarkup, applyFigure2Mode, replayFigure2, revealOnce, escapeHTML };
}
