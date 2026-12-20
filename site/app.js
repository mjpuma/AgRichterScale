/* AgRichter Scale explorer.
 * Reads data/agrichter.json (written by scripts/web/export_web_data.py) and draws the H-P envelope,
 * the buffer lines and the historical footprints, with a readout for a chosen affected area (M_D) and severity (share lost).
 * No science is computed here beyond interpolating the exported curves and scaling them by the loss share.
 */
(function () {
  'use strict';

  const SVGNS = 'http://www.w3.org/2000/svg';
  const BUFFERS = [
    { key: '1-month supply', color: '#d9941e', dash: '2 5', cls: 'dot' },
    { key: '3-month supply', color: '#e08214', dash: '9 6', cls: '' },
    { key: 'Total stocks', color: '#762a83', dash: '14 5 3 5', cls: '' },
  ];
  // Driver classes as in Fig. 2 (colour, marker)
  const DRIVERS = {
    'Climate & Weather': ['#1f77b4', 'circle'],
    'Conflict & Policy': ['#d62728', 'square'],
    'Pest & Disease': ['#2ca02c', 'diamond'],
    'Geophysical': ['#ff7f0e', 'triangle'],
    'Compound/Other': ['#7f7f7f', 'hexagon'],
  };
  const NAVY = '#08306b', FILL = '#c6dbef';

  const $ = (id) => document.getElementById(id);
  const state = { crop: 'allgrain', M: 5.0, frac: 1.0, eventId: '' };
  let DATA = null;

  // ---------- numbers ----------
  function interpLog(Ms, ks, M) {
    // log-linear interpolation of a monotone curve; null outside its range
    if (M < Ms[0] || M > Ms[Ms.length - 1]) return null;
    let i = 1;
    while (i < Ms.length && Ms[i] < M) i++;
    if (i >= Ms.length) return ks[ks.length - 1];
    const t = (M - Ms[i - 1]) / (Ms[i] - Ms[i - 1] || 1);
    return Math.pow(10, Math.log10(ks[i - 1]) + t * (Math.log10(ks[i]) - Math.log10(ks[i - 1])));
  }
  function crossing(Ms, ks, v) {
    // M at which the curve first reaches v, or null if it never does
    for (let i = 1; i < ks.length; i++) {
      if (ks[i] >= v) {
        const a = Math.log10(ks[i - 1]), b = Math.log10(ks[i]);
        const t = (Math.log10(v) - a) / (b - a || 1);
        return Ms[i - 1] + t * (Ms[i] - Ms[i - 1]);
      }
    }
    return null;
  }
  function fmtKcal(v) {
    if (v == null) return '–';
    const e = Math.floor(Math.log10(v));
    const m = v / Math.pow(10, e);
    return `${m.toFixed(2)} × 10<sup>${e}</sup> kcal`;
  }
  function fmtArea(a) {
    if (a >= 1e5) return Math.round(a / 1000).toLocaleString('en-US') + ',000';
    if (a >= 100) return Math.round(a).toLocaleString('en-US');
    return a.toPrecision(3);
  }
  function fmtPct(s) {
    if (s == null) return '–';
    const p = s * 100;
    return (p >= 10 ? p.toFixed(0) : p >= 1 ? p.toFixed(1) : p.toFixed(2)) + '%';
  }
  function refProduction(crop) {
    // share denominator: SPAM 2020 world production of the crop (kcal), as in Fig. 1
    return DATA.crops[crop].total_kcal;
  }
  function refLabel(crop) {
    return `world ${crop === 'allgrain' ? 'grain' : DATA.crops[crop].label.toLowerCase()} production (SPAM 2020)`;
  }

  // ---------- svg helpers ----------
  function el(tag, attrs, parent) {
    const n = document.createElementNS(SVGNS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  function text(parent, x, y, str, attrs) {
    const t = el('text', Object.assign({ x, y }, attrs || {}), parent);
    t.textContent = str;
    return t;
  }
  function markerPath(shape, x, y, r) {
    switch (shape) {
      case 'square': return `M${x - r * 0.85},${y - r * 0.85}h${1.7 * r}v${1.7 * r}h${-1.7 * r}Z`;
      case 'diamond': return `M${x},${y - r * 1.15}L${x + r},${y}L${x},${y + r * 1.15}L${x - r},${y}Z`;
      case 'triangle': return `M${x},${y - r * 1.15}L${x + r * 1.05},${y + r * 0.8}L${x - r * 1.05},${y + r * 0.8}Z`;
      case 'hexagon': {
        let d = '';
        for (let k = 0; k < 6; k++) {
          const a = Math.PI / 6 + k * Math.PI / 3;
          d += (k ? 'L' : 'M') + (x + r * 1.05 * Math.cos(a)).toFixed(2) + ',' + (y + r * 1.05 * Math.sin(a)).toFixed(2);
        }
        return d + 'Z';
      }
      default: return `M${x - r},${y}a${r},${r} 0 1,0 ${2 * r},0a${r},${r} 0 1,0 ${-2 * r},0`;
    }
  }
  function sup(n) {
    const map = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
    return String(n).split('').map((c) => map[c]).join('');
  }

  const tip = $('tooltip');
  function showTip(evt, html) {
    tip.innerHTML = html;
    tip.hidden = false;
    const pad = 14;
    let x = evt.clientX + pad, y = evt.clientY + pad;
    const r = tip.getBoundingClientRect();
    if (x + r.width > window.innerWidth - 8) x = evt.clientX - r.width - pad;
    if (y + r.height > window.innerHeight - 8) y = evt.clientY - r.height - pad;
    tip.style.left = x + 'px';
    tip.style.top = y + 'px';
  }
  function hideTip() { tip.hidden = true; }

  // ---------- envelope chart ----------
  const W = 820, H = 600, ML = 96, MR = 150, MT = 18, MB = 70;
  const X0 = 1, X1 = 7, Y0 = 8, Y1 = Math.log10(3e16);
  const sx = (M) => ML + (M - X0) / (X1 - X0) * (W - ML - MR);
  const sy = (k) => MT + (Y1 - Math.log10(k)) / (Y1 - Y0) * (H - MT - MB);
  const mFromX = (px) => X0 + (px - ML) / (W - ML - MR) * (X1 - X0);

  function drawEnvelope() {
    const c = DATA.crops[state.crop];
    const box = $('envChart');
    box.innerHTML = '';
    const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `H-P envelope for ${c.label}` }, box);
    const clipId = 'plotclip';
    const defs = el('defs', {}, svg);
    el('rect', { x: ML, y: MT, width: W - ML - MR, height: H - MT - MB }, el('clipPath', { id: clipId }, defs));
    const plot = el('g', { 'clip-path': `url(#${clipId})` }, svg);

    // grid and axes
    for (let e = 8; e <= 16; e += 2) {
      el('line', { x1: ML, x2: W - MR, y1: sy(10 ** e), y2: sy(10 ** e), stroke: '#eee' }, svg);
      text(svg, ML - 10, sy(10 ** e) + 6, '10' + sup(e), { 'text-anchor': 'end', 'font-size': 17 });
    }
    for (let m = 1; m <= 7; m++) {
      el('line', { x1: sx(m), x2: sx(m), y1: MT, y2: H - MB, stroke: '#eee' }, svg);
      text(svg, sx(m), H - MB + 24, String(m), { 'text-anchor': 'middle', 'font-size': 17 });
    }
    el('rect', { x: ML, y: MT, width: W - ML - MR, height: H - MT - MB, fill: 'none', stroke: '#333' }, svg);
    text(svg, (ML + W - MR) / 2, H - 18, 'Magnitude (MD)', { 'text-anchor': 'middle', 'font-size': 19 })
      .innerHTML = 'Magnitude (<tspan font-style="italic">M</tspan><tspan font-size="13" dy="4">D</tspan><tspan dy="-4">)</tspan>';
    text(svg, 22, (MT + H - MB) / 2, 'Production lost (kcal)', {
      'text-anchor': 'middle', 'font-size': 19, transform: `rotate(-90 22 ${(MT + H - MB) / 2})` });

    // envelope band and bounds
    const up = c.upper, lo = c.lower;
    let d = '';
    up.M.forEach((m, i) => { d += (i ? 'L' : 'M') + sx(m).toFixed(1) + ',' + sy(up.kcal[i]).toFixed(1); });
    for (let i = lo.M.length - 1; i >= 0; i--) d += 'L' + sx(lo.M[i]).toFixed(1) + ',' + sy(lo.kcal[i]).toFixed(1);
    // at severity f below 1 the band moves straight down by f (M_D, the area, is unchanged); full loss stays faint
    const f = state.frac;
    const band = (k) => {
      let p = '';
      up.M.forEach((m, i) => { p += (i ? 'L' : 'M') + sx(m).toFixed(1) + ',' + sy(up.kcal[i] * k).toFixed(1); });
      for (let i = lo.M.length - 1; i >= 0; i--) p += 'L' + sx(lo.M[i]).toFixed(1) + ',' + sy(lo.kcal[i] * k).toFixed(1);
      return p + 'Z';
    };
    if (f < 1) el('path', { d: band(1), fill: FILL, opacity: 0.35, stroke: 'none' }, plot);
    el('path', { d: band(f), fill: FILL, stroke: 'none' }, plot);
    const line = (curve, k) => curve.M.map((m, i) => (i ? 'L' : 'M') + sx(m).toFixed(1) + ',' + sy(curve.kcal[i] * k).toFixed(1)).join('');
    if (f < 1) {
      el('path', { d: line(up, 1), fill: 'none', stroke: '#9aa', 'stroke-width': 1.2, 'stroke-dasharray': '4 3' }, plot);
      el('path', { d: line(lo, 1), fill: 'none', stroke: '#9aa', 'stroke-width': 1.2, 'stroke-dasharray': '4 3' }, plot);
    }
    el('path', { d: line(up, f), fill: 'none', stroke: NAVY, 'stroke-width': 2.4 }, plot);
    el('path', { d: line(lo, f), fill: 'none', stroke: NAVY, 'stroke-width': 1.6 }, plot);

    // buffer lines, labelled in the right margin
    const labelYs = [];
    BUFFERS.forEach((b) => {
      const v = c.thresholds[b.key];
      el('line', { x1: ML, x2: W - MR, y1: sy(v), y2: sy(v), stroke: b.color, 'stroke-width': 2.4, 'stroke-dasharray': b.dash }, svg);
      let y = sy(v) + 6;
      labelYs.forEach((py) => { if (Math.abs(py - y) < 20) y = py - 20; });
      labelYs.push(y);
      text(svg, W - MR + 8, y, b.key, { fill: b.color, 'font-size': 16, 'font-weight': 600 });
    });

    // events: at severity f below 1 each footprint keeps its M_D and moves straight down to f x its exposure
    // (as in Fig. S5); the full-loss position stays as a faint outline
    const evG = el('g', {}, plot);
    c.events.forEach((e) => {
      const [col, shape] = DRIVERS[e.driver] || DRIVERS['Compound/Other'];
      const sel = e.id === state.eventId;
      const eM = e.M, eK = e.kcal * f;
      if (f < 1) {
        el('line', { x1: sx(e.M), y1: sy(e.kcal), x2: sx(eM), y2: sy(eK), stroke: '#9aa', 'stroke-width': 1 }, evG);
        el('path', { d: markerPath(shape, sx(e.M), sy(e.kcal), 5), fill: 'none', stroke: '#9aa', 'stroke-width': 1 }, evG);
      }
      const p = el('path', {
        d: markerPath(shape, sx(eM), sy(eK), sel ? 9.5 : 7.5),
        fill: col, stroke: sel ? '#000' : '#222', 'stroke-width': sel ? 2.4 : 0.8, cursor: 'pointer', tabindex: 0,
        'aria-label': e.name,
      }, evG);
      p.addEventListener('mousemove', (evt) => showTip(evt,
        `<b>${e.name}</b><br>${e.region}, ${e.years}<br>${e.driver}<br>Footprint: ${fmtArea(e.area_km2)} km² (M<sub>D</sub> ${e.M.toFixed(2)})` +
        (f < 1 ? `<br>At ${Math.round(f * 100)}% loss: ${fmtKcal(eK)} (full loss ${fmtKcal(e.kcal)})` : `<br>Exposure at full loss: ${fmtKcal(e.kcal)}`)));
      p.addEventListener('mouseleave', hideTip);
      p.addEventListener('click', (evt) => { evt.stopPropagation(); selectEvent(e.id); });
      // selected event name: to the left, below the marker if it sits near the top of the plot
      if (sel) text(evG, sx(eM) - 14, sy(eK) + (sy(eK) < MT + 40 ? 26 : -12), e.name, { 'text-anchor': 'end', 'font-size': 16, 'font-weight': 700,
        stroke: '#fff', 'stroke-width': 4, 'paint-order': 'stroke' });
    });

    // cursor at the chosen magnitude
    const M = state.M;
    if (M >= X0 && M <= X1) {
      el('line', { x1: sx(M), x2: sx(M), y1: MT, y2: H - MB, stroke: '#222', 'stroke-width': 1.3 }, svg);
      const u = interpLog(up.M, up.kcal, M), l = interpLog(lo.M, lo.kcal, M);
      [[u, 2.4], [l, 1.6]].forEach(([v]) => {
        if (v != null) el('circle', { cx: sx(M), cy: sy(v), r: 6, fill: '#fff', stroke: NAVY, 'stroke-width': 2.4 }, svg);
      });
    }

    // legend for driver classes present
    const present = Object.keys(DRIVERS).filter((k) => c.events.some((e) => e.driver === k));
    let ly = Math.max(MT + 150, Math.max(...labelYs) + 44);   // below the lowest buffer label
    text(svg, W - MR + 8, ly, 'Events', { 'font-size': 15, 'font-weight': 700 });
    present.forEach((k) => {
      ly += 24;
      const [col, shape] = DRIVERS[k];
      el('path', { d: markerPath(shape, W - MR + 16, ly - 5, 6.5), fill: col, stroke: '#222', 'stroke-width': 0.8 }, svg);
      const lbl = k.replace(' & ', ' & ');
      text(svg, W - MR + 28, ly, lbl, { 'font-size': 14 });
    });

    // click or drag on the plot to set the magnitude
    const hit = el('rect', { x: ML, y: MT, width: W - ML - MR, height: H - MT - MB, fill: 'transparent' }, svg);
    svg.insertBefore(hit, plot);
    let dragging = false;
    const setFromEvt = (evt) => {
      const pt = svg.createSVGPoint();
      pt.x = evt.clientX; pt.y = evt.clientY;
      const p = pt.matrixTransform(svg.getScreenCTM().inverse());
      const m = Math.min(Math.max(mFromX(p.x), X0), maxM());
      state.eventId = '';
      setM(m);
    };
    hit.addEventListener('pointerdown', (evt) => { dragging = true; hit.setPointerCapture(evt.pointerId); setFromEvt(evt); });
    hit.addEventListener('pointermove', (evt) => { if (dragging) setFromEvt(evt); });
    hit.addEventListener('pointerup', () => { dragging = false; });

    $('envCaption').innerHTML = `${c.label}: global H-P envelope from SPAM 2020. The shaded band spans the production a
      disruption of each size could remove, from the least productive land (lower line) to the most productive
      (upper line)${state.frac < 1 ? `, scaled to ${Math.round(state.frac * 100)}% loss (dashed grey: full loss)` : ''}.
      Horizontal lines are the buffers. Markers are historical event footprints at full loss (2020 exposure, not
      observed losses)${state.frac < 1 ? `, moved straight down to ${Math.round(state.frac * 100)}% loss at the same magnitude (grey: full loss), as in Fig. S5` : ''}; hover for details, click to select. Click or drag in the plot to set the magnitude.`;
  }

  // ---------- observed record ----------
  function drawObserved() {
    const fig = $('obsFigure');
    if (state.crop !== 'allgrain') { fig.hidden = true; return; }
    fig.hidden = false;
    const w = DATA.world, ref = DATA.crops.allgrain.total_kcal;
    const OW = 360, OH = 600, oml = 70, omr = 16, omt = 18, omb = 70;
    const yr0 = 1957, yr1 = 2028, s0 = Math.log10(0.005), s1 = 0;
    const ox = (y) => oml + (y - yr0) / (yr1 - yr0) * (OW - oml - omr);
    const oy = (s) => omt + (s1 - Math.log10(s)) / (s1 - s0) * (OH - omt - omb);
    const box = $('obsChart');
    box.innerHTML = '';
    const svg = el('svg', { viewBox: `0 0 ${OW} ${OH}`, role: 'img', 'aria-label': 'Observed shortfalls of world grain production' }, box);
    [0.01, 0.03, 0.1, 0.3, 1].forEach((s) => {
      el('line', { x1: oml, x2: OW - omr, y1: oy(s), y2: oy(s), stroke: '#eee' }, svg);
      text(svg, oml - 8, oy(s) + 6, (s * 100) + '%', { 'text-anchor': 'end', 'font-size': 17 });
    });
    [1960, 1990, 2020].forEach((y) => text(svg, ox(y), OH - omb + 24, String(y), { 'text-anchor': 'middle', 'font-size': 17 }));
    el('rect', { x: oml, y: omt, width: OW - oml - omr, height: OH - omt - omb, fill: 'none', stroke: '#333' }, svg);
    text(svg, (oml + OW - omr) / 2, OH - 18, 'Year (observed)', { 'text-anchor': 'middle', 'font-size': 19 });
    text(svg, 18, (omt + OH - omb) / 2, 'Share of world grain production', {
      'text-anchor': 'middle', 'font-size': 19, transform: `rotate(-90 18 ${(omt + OH - omb) / 2})` });
    const bufShare = { '1-month supply': w.one_month_kcal / ref, '3-month supply': w.three_month_kcal / ref, 'Total stocks': w.total_stocks_kcal / ref };
    BUFFERS.forEach((b) => el('line', { x1: oml, x2: OW - omr, y1: oy(bufShare[b.key]), y2: oy(bufShare[b.key]),
      stroke: b.color, 'stroke-width': 2.4, 'stroke-dasharray': b.dash }, svg));
    // the chosen disruption, as a share, for comparison
    const c = DATA.crops.allgrain;
    const u = interpLog(c.upper.M, c.upper.kcal, state.M), l = interpLog(c.lower.M, c.lower.kcal, state.M);
    if (u != null && l != null) {
      const a = Math.max(state.frac * u / ref, 0.005), b = Math.max(state.frac * l / ref, 0.005);
      if (a > 0.005) el('rect', { x: oml, width: OW - oml - omr, y: oy(Math.min(a, 1)), height: Math.max(oy(b) - oy(Math.min(a, 1)), 2),
        fill: FILL, opacity: 0.7 }, svg);
    }
    const sh = w.shortfalls.filter((s) => s.share >= 0.005);
    let worst = sh[0];
    sh.forEach((s) => {
      if (s.share > worst.share) worst = s;
      el('line', { x1: ox(s.year), x2: ox(s.year), y1: oy(0.005), y2: oy(s.share), stroke: '#888', 'stroke-width': 1 }, svg);
      const dot = el('circle', { cx: ox(s.year), cy: oy(s.share), r: 4.5, fill: '#fff', stroke: '#222', 'stroke-width': 1.3 }, svg);
      dot.addEventListener('mousemove', (evt) => showTip(evt, `<b>${s.year}</b><br>${fmtPct(s.share)} below trend`));
      dot.addEventListener('mouseleave', hideTip);
    });
    if (worst) text(svg, ox(worst.year), oy(worst.share) - 12, String(worst.year), { 'text-anchor': 'middle', 'font-size': 16 });
  }

  // ---------- readout: KPI tiles and buffer meters ----------
  const RMIN = -2, RMAX = 2;   // meter axis: 0.01x to 100x the buffer, log scale
  const rpos = (r) => 100 * (Math.min(Math.max(Math.log10(r), RMIN), RMAX) - RMIN) / (RMAX - RMIN);
  function fmtRatio(r) { return r >= 10 ? r.toFixed(0) + '×' : r >= 1 ? r.toFixed(1) + '×' : r.toFixed(2) + '×'; }

  function readout() {
    const c = DATA.crops[state.crop];
    const M = state.M, area = Math.pow(10, M), f = state.frac;
    const u = interpLog(c.upper.M, c.upper.kcal, M), l = interpLog(c.lower.M, c.lower.kcal, M);
    // severity f scales the production lost; the area, and so M_D, does not change
    const U = u == null ? null : f * u, L = l == null ? null : f * l;
    const ref = refProduction(state.crop);
    const pctArea = 100 * area / c.total_area_km2;
    $('kM').innerHTML = `M<sub>D</sub> ${M.toFixed(2)}`;
    $('kMsub').textContent = M >= 6 ? 'continental scale' : M >= 5 ? 'large national to multi-country' : M >= 4 ? 'national to regional' : 'local to national';
    $('kA').textContent = fmtArea(area) + ' km²';
    $('kAsub').textContent = `${pctArea < 0.1 ? pctArea.toFixed(3) : pctArea.toFixed(1)}% of world ${c.label.toLowerCase()} area`;
    $('formula').innerHTML = `<b>M<sub>D</sub> = log<sub>10</sub>(${fmtArea(area)} km²) = ${M.toFixed(2)}</b>. ` +
      `Production lost = ${Math.round(f * 100)}% of what that area produces.`;
    if (U != null) {
      const ex = Math.floor(Math.log10(U)), d = (v) => { const x = v / Math.pow(10, ex); return x >= 1 ? x.toFixed(1) : x.toPrecision(2); };
      $('kP').innerHTML = `${d(L)}–${d(U)}<span style="font-size:0.7em;font-weight:600"> ×10<sup>${ex}</sup></span>`;
      $('kPsub').textContent = `kcal at ${Math.round(f * 100)}% loss, least to most productive land`;
      $('kS').textContent = `${fmtPct(L / ref)}–${fmtPct(U / ref)}`;
    } else {
      $('kP').textContent = '–'; $('kPsub').textContent = 'larger than the world harvested area'; $('kS').textContent = '–';
    }
    $('kSsub').textContent = `of ${refLabel(state.crop)}`;

    const box = $('meters');
    box.innerHTML = '';
    const ticks = [0.01, 0.1, 1, 10, 100];
    BUFFERS.forEach((b) => {
      const v = c.thresholds[b.key];
      // at severity f the buffer is reached where f x the bound equals it
      const mu = crossing(c.upper.M, c.upper.kcal, v / f);
      const ml = crossing(c.lower.M, c.lower.kcal, v / f);
      const span = mu == null ? 'not reached by any area' : ml == null ? `reached from M<sub>D</sub> ${mu.toFixed(2)}, most productive land only` :
        `reached from M<sub>D</sub> ${mu.toFixed(2)} to ${ml.toFixed(2)}`;
      let verdict = '';
      if (U != null) {
        const ru = U / v, rl = L / v;
        verdict = rl >= 1 ? `<span class="over">Used up wherever it falls</span>` : ru >= 1 ? `<span class="part">Used up only if it falls on productive land</span>` :
          `<span class="under">Not used up</span>`;
      }
      const row = document.createElement('div');
      row.className = 'meter';
      let track = '', ends = '';
      if (U != null) {
        const a = rpos(L / v), z = rpos(U / v), one = rpos(1);
        const cut = z > a ? Math.min(Math.max((one - a) / (z - a) * 100, 0), 100) : (U / v >= 1 ? 0 : 100);
        track = `<div class="m-bar" style="left:${a}%;width:${Math.max(z - a, 0.8)}%;background:linear-gradient(90deg,#8fb7dc ${cut}%,#d6604d ${cut}%)"></div>
          <div class="m-dot" style="left:${z}%"></div>`;
        // end labels under the bar; one label when the two ends nearly meet
        ends = z - a > 30 ? `<span class="e-lo" style="left:${a}%">◂ least productive land</span><span class="e-hi" style="left:${z}%">most productive land ▸</span>` :
          `<span class="e-mid" style="left:${(a + z) / 2}%">least to most productive land</span>`;
      }
      const lost = U != null ? `Lost: ${fmtRatio(L / v)} to ${fmtRatio(U / v)} the ${b.key}` : 'Larger than the world harvested area';
      row.innerHTML = `<div class="m-name"><span class="swatch ${b.cls}" style="border-color:${b.color}"></span><b style="color:${b.color}">${b.key}</b>
          <small>${fmtKcal(v)}, ${fmtPct(v / ref)} of production. ${span[0].toUpperCase() + span.slice(1)}</small></div>
        <div><div class="m-lost">${lost}</div>
          <div class="m-track"><div class="m-over" style="left:${rpos(1)}%;right:0"></div>${track}<div class="m-one" style="left:${rpos(1)}%"></div>
            <span class="m-onelab" style="left:${rpos(1)}%">buffer used up ▸</span></div>
          <div class="m-ends">${ends}</div>
          <div class="m-axis">${ticks.map((t) => `<span style="left:${rpos(t)}%">${t}×</span>`).join('')}</div></div>
        <div class="m-verdict">${verdict}</div>`;
      box.appendChild(row);
    });

    const e = c.events.find((x) => x.id === state.eventId);
    $('eventNote').innerHTML = e ?
      `<b>${e.name}</b> (${e.region}, ${e.years}). Its footprint covers ${fmtArea(e.area_km2)} km² of 2020 ${c.label.toLowerCase()} land holding ${fmtKcal(e.kcal)}. ` +
      `Its magnitude is M<sub>D</sub> ${e.M.toFixed(2)}. ` +
      (f < 1 ? `At ${Math.round(f * 100)}% loss the production lost is ${fmtKcal(e.kcal * f)}: ` : 'Fully lost, that is ') +
      `${BUFFERS.map((b) => `${fmtRatio(e.kcal * f / c.thresholds[b.key])} the ${b.key}`).join(', ')}. ` +
      `This is exposure in today's farmland, not the loss observed at the time.${e.note ? ' ' + e.note : ''}` : '';
  }

  // ---------- map ----------
  const MAP = { W: 1440, LATMAX: 84, LATMIN: -58, world: null, foot: null, layers: {}, mode: 'upper' };
  MAP.K = MAP.W / 360;
  MAP.H = Math.round((MAP.LATMAX - MAP.LATMIN) * MAP.K);
  const RAMP = ['#f3efcf', '#d4e49a', '#93c96b', '#4c9a4f', '#1d6537', '#0b3d22'];
  function rampColor(t) {
    t = Math.min(Math.max(t, 0), 1) * (RAMP.length - 1);
    const i = Math.min(Math.floor(t), RAMP.length - 2), f = t - i;
    const h = (s) => [1, 3, 5].map((k) => parseInt(s.substr(k, 2), 16));
    const a = h(RAMP[i]), b = h(RAMP[i + 1]);
    return `rgb(${a.map((x, k) => Math.round(x + f * (b[k] - x))).join(',')})`;
  }
  const getJSON = (u) => fetch(u).then((r) => r.json());
  function loadLayer(crop) {
    if (MAP.layers[crop]) return Promise.resolve(MAP.layers[crop]);
    return getJSON(`data/map_${crop}.json`).then((d) => {
      const n = d.cells.length / 4, L = { nx: d.nx, res: d.res, cell: new Int32Array(n), p: new Int16Array(n), up: new Int16Array(n), lo: new Int16Array(n) };
      for (let k = 0; k < n; k++) { L.cell[k] = d.cells[4 * k]; L.p[k] = d.cells[4 * k + 1]; L.up[k] = d.cells[4 * k + 2]; L.lo[k] = d.cells[4 * k + 3]; }
      const ps = Array.from(L.p).sort((a, b) => a - b);
      L.pmin = ps[Math.floor(ps.length * 0.05)]; L.pmax = ps[Math.floor(ps.length * 0.995)];
      MAP.layers[crop] = L;
      return L;
    });
  }
  function drawMap() {
    const cv = $('map');
    const L = MAP.layers[state.crop];
    if (!cv || !MAP.world || !L) return;
    cv.width = MAP.W; cv.height = MAP.H;
    const ctx = cv.getContext('2d');
    ctx.fillStyle = '#eaf1f7'; ctx.fillRect(0, 0, MAP.W, MAP.H);
    const land = new Path2D(MAP.world.path);
    ctx.save();
    ctx.setTransform(MAP.K, 0, 0, MAP.K, 180 * MAP.K, MAP.LATMAX * MAP.K);
    ctx.fillStyle = '#e6e4dc'; ctx.fill(land);
    ctx.restore();
    const mode = MAP.mode, Mx = Math.round(state.M * 100), s = L.res * MAP.K;
    const fp = mode === 'event' && state.eventId ? new Set(MAP.foot.events[state.eventId] || []) : null;
    const dim = mode !== 'prod';
    const hi = mode === 'upper' ? '#08306b' : mode === 'lower' ? '#d94801' : '#c0392b';
    let nHi = 0;
    for (let k = 0; k < L.cell.length; k++) {
      const c = L.cell[k], i = c % L.nx, j = (c - i) / L.nx;
      const x = (i * L.res) * MAP.K, y = (j * L.res - (90 - MAP.LATMAX)) * MAP.K;
      if (y < -s || y > MAP.H) continue;
      const on = mode === 'upper' ? L.up[k] <= Mx : mode === 'lower' ? L.lo[k] <= Mx : false;
      if (on) { nHi++; continue; }
      ctx.globalAlpha = dim ? 0.45 : 1;
      ctx.fillStyle = rampColor((L.p[k] - L.pmin) / (L.pmax - L.pmin));
      ctx.fillRect(x, y, s + 0.4, s + 0.4);
    }
    ctx.globalAlpha = 1;
    if (mode === 'upper' || mode === 'lower') {
      ctx.fillStyle = hi;
      for (let k = 0; k < L.cell.length; k++) {
        if ((mode === 'upper' ? L.up[k] : L.lo[k]) > Mx) continue;
        const c = L.cell[k], i = c % L.nx, j = (c - i) / L.nx;
        ctx.fillRect(i * L.res * MAP.K, (j * L.res - (90 - MAP.LATMAX)) * MAP.K, s + 0.4, s + 0.4);
      }
    }
    if (fp) {
      ctx.fillStyle = hi;
      fp.forEach((c) => {
        const i = c % MAP.foot.nx, j = (c - i) / MAP.foot.nx;
        ctx.fillRect(i * MAP.foot.res * MAP.K, (j * MAP.foot.res - (90 - MAP.LATMAX)) * MAP.K, s + 0.4, s + 0.4);
      });
    }
    ctx.save();
    ctx.setTransform(MAP.K, 0, 0, MAP.K, 180 * MAP.K, MAP.LATMAX * MAP.K);
    ctx.strokeStyle = 'rgba(90,100,110,0.55)'; ctx.lineWidth = 0.18; ctx.stroke(land);
    ctx.restore();
    // legend and caption
    const crop = DATA.crops[state.crop].label.toLowerCase();
    const ramp = `<div><b>${DATA.crops[state.crop].label} production</b></div><div class="ramp" style="background:linear-gradient(90deg,${RAMP.join(',')})"></div><div class="lr"><span>low</span><span>high</span></div>`;
    const e = DATA.crops[state.crop].events.find((x) => x.id === state.eventId);
    const sw = (col, txt) => `<div style="margin-top:6px"><span class="sw" style="background:${col}"></span>${txt}</div>`;
    $('mapLegend').innerHTML = ramp + (mode === 'upper' ? sw(hi, `Most productive land, ${fmtArea(Math.pow(10, state.M))} km²`) :
      mode === 'lower' ? sw(hi, `Least productive land, ${fmtArea(Math.pow(10, state.M))} km²`) :
        mode === 'event' && e ? sw(hi, `${e.name} footprint`) : '');
    $('mapCaption').innerHTML = mode === 'upper' ?
      `The upper bound at M<sub>D</sub> ${state.M.toFixed(2)}: the most productive ${crop} land, taken highest yield first until it adds up to the area. A 0.5° cell is shaded once any of its land is taken, so the shading overstates the area a little.` :
      mode === 'lower' ? `The lower bound at M<sub>D</sub> ${state.M.toFixed(2)}: the least productive ${crop} land, taken lowest yield first until it adds up to the area. A 0.5° cell is shaded once any of its land is taken.` :
        mode === 'event' && e ? `${e.name}: the countries and states of its footprint (0.5° cells with grain land). ${e.note || ''}` :
          `SPAM 2020 ${crop} production per 0.5° cell (kcal, log scale).`;
    document.querySelectorAll('#mapModes button').forEach((btn) => {
      btn.setAttribute('aria-pressed', String(btn.dataset.mode === mode));
      if (btn.dataset.mode === 'event') btn.disabled = !state.eventId;
    });
  }

  // ---------- state ----------
  function maxM() { return Math.log10(DATA.crops[state.crop].total_area_km2); }
  function setM(m, fromInput) {
    state.M = m;
    if (fromInput !== 'mag') $('mag').value = state.M.toFixed(2);
    if (fromInput !== 'area') $('area').value = fmtArea(Math.pow(10, state.M));
    $('magSlider').value = state.M.toFixed(3);
    if (!state.eventId) { $('event').value = ''; if (MAP.mode === 'event') MAP.mode = 'upper'; }
    render();
  }
  function selectEvent(id) {
    state.eventId = id;
    MAP.mode = id ? 'event' : (MAP.mode === 'event' ? 'upper' : MAP.mode);
    $('event').value = id;
    const e = DATA.crops[state.crop].events.find((x) => x.id === id);
    if (e) setM(Math.log10(e.area_km2)); else render();
  }
  function fillEvents() {
    const sel = $('event');
    const keep = state.eventId;
    sel.innerHTML = '<option value="">None</option>';
    [...DATA.crops[state.crop].events].sort((a, b) => b.M - a.M).forEach((e) => {
      const o = document.createElement('option');
      o.value = e.id;
      o.textContent = `${e.name} (M ${e.M.toFixed(2)})`;
      sel.appendChild(o);
    });
    if (DATA.crops[state.crop].events.some((e) => e.id === keep)) sel.value = keep; else state.eventId = '';
  }
  function render() {
    drawEnvelope();
    drawObserved();
    readout();
    drawMap();
    const q = new URLSearchParams({ crop: state.crop, M: state.M.toFixed(2) });
    if (state.frac < 1) q.set('loss', Math.round(state.frac * 100));
    if (state.eventId) q.set('event', state.eventId);
    history.replaceState(null, '', '?' + q.toString());
  }

  function parseArea(s) {
    const v = parseFloat(String(s).replace(/[,\s]/g, '').replace(/km2|km²/i, ''));
    return isFinite(v) && v > 0 ? v : null;
  }

  function init(data) {
    DATA = data;
    const cropSel = $('crop');
    Object.entries(DATA.crops).forEach(([k, c]) => {
      const o = document.createElement('option');
      o.value = k; o.textContent = c.label;
      cropSel.appendChild(o);
    });
    const q = new URLSearchParams(location.search);
    if (DATA.crops[q.get('crop')]) state.crop = q.get('crop');
    if (q.get('loss')) state.frac = Math.min(Math.max(+q.get('loss') / 100, 0.05), 1);
    cropSel.value = state.crop;
    $('frac').value = Math.round(state.frac * 100);
    $('fracOut').textContent = Math.round(state.frac * 100) + '%';
    fillEvents();
    $('generated').textContent = `Data exported ${DATA.generated}.`;

    cropSel.addEventListener('change', () => {
      state.crop = cropSel.value; fillEvents();
      loadLayer(state.crop).then(drawMap);
      setM(Math.min(state.M, maxM()));
    });
    document.querySelectorAll('#mapModes button').forEach((btn) => btn.addEventListener('click', () => {
      MAP.mode = btn.dataset.mode; drawMap();
    }));
    Promise.all([getJSON('data/world.json'), getJSON('data/footprints.json'), loadLayer(state.crop)]).then(([w, f]) => {
      MAP.world = w; MAP.foot = f; drawMap();
    });
    $('mag').addEventListener('input', () => {
      const m = parseFloat($('mag').value);
      if (isFinite(m) && m > 0) { state.eventId = ''; setM(Math.min(m, maxM()), 'mag'); }
    });
    $('area').addEventListener('change', () => {
      const a = parseArea($('area').value);
      if (a) { state.eventId = ''; setM(Math.min(Math.log10(a), maxM()), 'area'); }
    });
    $('magSlider').addEventListener('input', () => { state.eventId = ''; setM(Math.min(+$('magSlider').value, maxM())); });
    // severity changes the production lost, not the area or M_D
    $('frac').addEventListener('input', () => {
      state.frac = +$('frac').value / 100;
      $('fracOut').textContent = $('frac').value + '%';
      render();
    });
    $('event').addEventListener('change', () => selectEvent($('event').value));

    const ev = q.get('event');
    if (ev && DATA.crops[state.crop].events.some((e) => e.id === ev)) selectEvent(ev);
    else setM(q.get('M') ? Math.min(+q.get('M'), maxM()) : 5.0);
  }

  fetch('data/agrichter.json').then((r) => r.json()).then(init).catch((err) => {
    $('kM').textContent = 'Could not load the data file (data/agrichter.json): ' + err;
  });
})();
