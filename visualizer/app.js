'use strict';
/* Spectral law of G_p(L) against the paper's bounds.
   Data: ../data/spectra/meta.json and eig.bin, written by harvest/compute_spectra.py; ../data/edge/2-3-5-7/edge.json, written by harvest/compute_edge.py (normalized joint eigentuples x_l = a_l/sqrt(l)). */

const $ = id => document.getElementById(id);
let ELLS = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31];
const GRID = { 2: 32, 3: 16, 4: 8, 5: 5, 6: 4, 7: 3, 8: 2, 9: 2, 10: 2, 11: 2 };
const CMP_DASH = [[8, 4], [2, 3]];      // cells per axis for the joint box discrepancy
let META = null, EIG = null, NCOL = 6, EDGE = null;
let CUR = null;                                        // everything derived from the chosen L
let gen = 0;

/* ---------- mathematics ---------- */

// CDF of the Kesten-McKay law of l, normalized to [-2, 2] (Corollary cor:ChangeofVariables, closed form of the sine series).
function kmCdf(l, x) {
  if (x <= -2) return 0;
  if (x >= 2) return 1;
  const t = Math.acos(x / 2) / (2 * Math.PI), phi = 4 * Math.PI * t;
  const Phi = t + (1 - l) / (4 * Math.PI) * Math.atan2(Math.sin(phi) / l, 1 - Math.cos(phi) / l);
  return 1 - 2 * Phi;
}
function kmPdf(l, x) {
  if (x <= -2 || x >= 2) return 0;
  return (l + 1) * Math.sqrt(4 - x * x) / (2 * Math.PI * (l + 2 + 1 / l - x * x));
}

// Limit law of the non-trivial spectrum of G_p(L): law of sum_j sqrt(l_j) X_j, X_j independent Kesten-McKay.
function buildLimit(L) {
  const b = L.reduce((a, l) => a + Math.sqrt(l), 0), r = L.length;
  if (r === 1) {
    const sq = Math.sqrt(L[0]);
    return { b, exact: true, cdf: y => kmCdf(L[0], y / sq), pdf: y => kmPdf(L[0], y / sq) / sq };
  }
  const N = 16384, h = 4 * b / N;
  let acc = null;
  for (const l of L) {
    const sq = Math.sqrt(l), n = Math.ceil(4 * sq / h - 1e-9), m = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      const lo = -2 * sq + k * h, hi = Math.min(lo + h, 2 * sq);
      m[k] = kmCdf(l, hi / sq) - kmCdf(l, lo / sq);
    }
    if (!acc) { acc = m; continue; }
    const out = new Float64Array(acc.length + n - 1);
    for (let i = 0; i < acc.length; i++) {
      const a = acc[i]; if (a === 0) continue;
      for (let k = 0; k < n; k++) out[i + k] += a * m[k];
    }
    acc = out;
  }
  // atom K sits at -2b + (K + r/2) h; spread it uniformly over one cell
  const cum = new Float64Array(acc.length + 1);
  for (let i = 0; i < acc.length; i++) cum[i + 1] = cum[i] + acc[i];
  const tot = cum[acc.length], sh = (r - 1) / 2, len = acc.length;
  return {
    b, exact: false,
    cdf: y => { const u = (y + 2 * b) / h - sh, K = Math.floor(u); return K < 0 ? 0 : K >= len ? 1 : (cum[K] + (u - K) * acc[K]) / tot; },
    pdf: y => { const K = Math.floor((y + 2 * b) / h - sh); return K < 0 || K >= len ? 0 : acc[K] / (h * tot); }
  };
}

// sup over intervals of | #(points in I)/s - mass(I) |, exact (closed intervals for an excess, open ones for a deficit)
function intervalDisc(ys, cdf) {
  const s = ys.length;
  let minDn = 0, minDnX = -Infinity, maxUp = 0, maxUpX = -Infinity;
  let ex = -1, exA = 0, exB = 0, de = -1, deA = 0, deB = 0;
  for (let i = 0; i < s; i++) {
    const F = cdf(ys[i]), dn = i / s - F, up = (i + 1) / s - F;
    if (maxUp - dn > de) { de = maxUp - dn; deA = maxUpX; deB = ys[i]; }
    if (dn < minDn) { minDn = dn; minDnX = ys[i]; }
    if (up - minDn > ex) { ex = up - minDn; exA = minDnX; exB = ys[i]; }
    if (up > maxUp) { maxUp = up; maxUpX = ys[i]; }
  }
  if (maxUp > de) { de = maxUp; deA = maxUpX; deB = Infinity; }
  return ex >= de ? { D: ex, a: exA, b: exB, excess: true } : { D: de, a: deA, b: deB, excess: false };
}

// constants of the paper's discrepancy theorem (label thm:AllPurposeDistribution, number TBD)
function constants(L) {
  const r = L.length; let rho = 1, plog = 1, c3 = 0;
  for (const l of L) { rho *= l / (l - 1); plog *= Math.log(l); c3 += l * Math.log(l) / (l + 1); }
  return {
    r,
    C1: 272 * rho / (Math.pow(r, r) * plog),
    C2: 320 * r * Math.pow(2, r),
    C3: 36 * r * Math.pow(2, r) * c3,
    thr: Math.max(...L.map(l => Math.pow(l, 6 * r)))
  };
}
function boundTerms(c, t) {            // t = ln p
  return [c.C1 * Math.pow(t, c.r + 1) * Math.exp(-0.75 * t), c.C2 * Math.exp(-11 / 12 * t), c.C3 / t];
}
function boundTotal(c, t) { const v = boundTerms(c, t); return v[0] + v[1] + v[2]; }
function boundCrossing(c) {            // ln p from which the bound stays below 1
  let lo = 4 * (c.r + 1) / 3, hi = 100 * c.C3 + 1000;
  for (let i = 0; i < 200; i++) { const mid = (lo + hi) / 2; if (boundTotal(c, mid) >= 1) lo = mid; else hi = mid; }
  return hi;
}

// joint box discrepancy on a grid of equal-mass cells (max over grid boxes of |sum of cell differences|)
function boxMax(T, d, G, bufs) {
  if (d === 1) {
    let P = 0, mx = 0, mn = 0;
    for (let k = 0; k < G; k++) { P += T[k]; if (P > mx) mx = P; if (P < mn) mn = P; }
    return mx - mn;
  }
  const n = T.length / G, S = bufs[d - 1]; let best = 0;
  for (let lo = 0; lo < G; lo++) {
    S.fill(0);
    for (let hi = lo; hi < G; hi++) {
      const o = hi * n;
      for (let q = 0; q < n; q++) S[q] += T[o + q];
      const v = boxMax(S, d - 1, G, bufs);
      if (v > best) best = v;
    }
  }
  return best;
}
function boxDisc(item, cur) {
  const { r, G, cuts, cols, bufs } = cur, T = bufs[r], n = T.length, s = item.s;
  T.fill(-1 / n);
  for (let k = 0; k < s; k++) {
    let idx = 0;
    for (let j = 0; j < r; j++) {
      const x = EIG[(item.off + k) * NCOL + cols[j]], cj = cuts[j];
      let lo = 0, hi = G - 1;
      while (lo < hi) { const m = (lo + hi) >> 1; if (cj[m] < x) lo = m + 1; else hi = m; }
      idx = idx * G + lo;
    }
    T[idx] += 1 / s;
  }
  return boxMax(T, r, G, bufs);
}

/* ---------- derived data for a set L ---------- */

function derive(L, scaled) {
  const r = L.length, cols = L.map(l => ELLS.indexOf(l)), sq = L.map(Math.sqrt);
  const lim = buildLimit(L), b = lim.b;
  const dL = L.reduce((a, l) => a + l + 1, 0), RL = 2 * Math.sqrt(dL - 1);
  const cur = { L, r, cols, lim, b, dL, RL, items: [], byP: new Map(), boxDone: r === 1 };
  // comparison laws: Kesten-McKay law of the (q+1)-regular tree on [-2 sqrt q, 2 sqrt q]
  cur.cmp = [['product', L.reduce((a, l) => a * l, 1)], ['sum', L.reduce((a, l) => a + l, 0)]].map(([kind, q]) => {
    const sq = scaled ? b : Math.sqrt(q);
    return { kind, q, edge: 2 * sq, name: 'KM law, q = ' + q + ' (' + kind + (scaled ? ', rescaled' : '') + ')', cdf: y => kmCdf(q, y / sq), pdf: y => kmPdf(q, y / sq) / sq };
  });
  for (let i = 0; i < META.primes.length; i++) {
    const p = META.primes[i];
    if (L.includes(p)) continue;
    const s = META.dims[i], off = META.offsets[i], ys = new Float64Array(s);
    for (let k = 0; k < s; k++) { let y = 0; for (let j = 0; j < r; j++) y += sq[j] * EIG[(off + k) * NCOL + cols[j]]; ys[k] = y; }
    ys.sort();
    const ku = intervalDisc(ys, lim.cdf);
    const it = { p, s, off, ys, ku, maxAbs: Math.max(Math.abs(ys[0]), Math.abs(ys[s - 1])), box: r === 1 ? ku.D : null };
    it.ram = it.maxAbs <= RL + 1e-9;
    it.kc = cur.cmp.map(c => intervalDisc(ys, c.cdf).D);
    cur.items.push(it); cur.byP.set(p, it);
  }
  if (r >= 2) {
    const G = GRID[r]; cur.G = G;
    cur.cuts = L.map(l => {
      const c = new Float64Array(G - 1);
      for (let k = 1; k < G; k++) { let lo = -2, hi = 2; for (let i = 0; i < 60; i++) { const m = (lo + hi) / 2; if (kmCdf(l, m) < k / G) lo = m; else hi = m; } c[k - 1] = (lo + hi) / 2; }
      return c;
    });
    cur.bufs = []; for (let d = 1; d <= r; d++) cur.bufs[d] = new Float64Array(Math.pow(G, d));
    // N_L of Corollary cor:NotRamanujanFull
    const a = (RL + 2 * b) / 2; let mu = 1;
    for (const l of L) mu *= 1 - kmCdf(l, a / b);
    cur.muIL = mu;
  }
  // power-law fit of the interval discrepancy over p >= 100
  let n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (const it of cur.items) if (it.p >= 100 && it.ku.D > 0) { const x = Math.log(it.p), y = Math.log(it.ku.D); n++; sx += x; sy += y; sxx += x * x; sxy += x * y; }
  if (n > 2) { const sl = (n * sxy - sx * sy) / (n * sxx - sx * sx); cur.fit = { alpha: -sl, c: Math.exp((sy - sl * sx) / n) }; }
  cur.edge = [];
  if (EDGE && L.every(l => EDGE.ells.includes(l))) {
    const mask = L.reduce((a, l) => a + (1 << EDGE.ells.indexOf(l)), 0);
    EDGE.primes.forEach((p, i) => {
      if (cur.byP.has(p) || L.includes(p)) return;
      const hi = EDGE.max[i][mask - 1], lo = EDGE.min[i][mask - 1], maxAbs = Math.max(hi, -lo);
      cur.edge.push({ p, s: p % 12 === 1 ? (p - 13) / 12 : Math.floor((p + 1) / 12), maxAbs, hi, lo, ram: maxAbs <= RL + 1e-9, lanczos: true });
    });
  }
  const rams = cur.items.filter(it => it.ram);
  cur.ramCount = rams.length; cur.lastRam = rams.length ? rams[rams.length - 1].p : null;
  return cur;
}

function runBoxes(myGen) {
  const cur = CUR; let i = cur.items.length - 1;
  (function step() {
    if (myGen !== gen) return;
    const t0 = performance.now();
    while (i >= 0 && performance.now() - t0 < 30) { cur.items[i].box = boxDisc(cur.items[i], cur); i--; }
    if (i >= 0) { $('status').textContent = 'Joint box discrepancy: ' + (cur.items.length - 1 - i) + ' of ' + cur.items.length + ' primes'; renderAll(false); setTimeout(step, 0); }
    else { cur.boxDone = true; setStatus(); renderAll(true); }
  })();
}

/* ---------- formatting ---------- */

const SUP = { '-': '\u207b', '0': '\u2070', '1': '\u00b9', '2': '\u00b2', '3': '\u00b3', '4': '\u2074', '5': '\u2075', '6': '\u2076', '7': '\u2077', '8': '\u2078', '9': '\u2079' };
const sup = k => String(k).split('').map(ch => SUP[ch] || ch).join('');
function fmt(v, sig = 3) {
  if (v === null || v === undefined || !isFinite(v)) return '\u2013';
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1e5 || a < 1e-3) {
    let k = Math.floor(Math.log10(a)), m = v / Math.pow(10, k);
    if (Math.abs(m) >= 9.995) { m /= 10; k++; }
    return m.toFixed(sig - 1) + '\u00d710' + sup(k);
  }
  return String(parseFloat(v.toPrecision(sig)));
}
const fix = (v, d = 4) => v.toFixed(d);
function pow10(x) {                       // "10^x" for a real exponent x, with a mantissa when x is not huge
  if (x < 6) return fmt(Math.pow(10, x));
  const k = Math.floor(x), m = Math.pow(10, x - k);
  return (k < 1e4 ? m.toFixed(1) + '\u00d7' : '') + '10' + sup(k);
}
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const setL = L => '{' + L.join(', ') + '}';

/* ---------- a small canvas plot ---------- */

class Plot {
  constructor(id) {
    this.c = $(id); this.tip = $(id + 'tip'); this.hover = null; this.render = null; this.onclick = null;
    this.c.addEventListener('pointermove', e => { const r = this.c.getBoundingClientRect(); this.hover = { x: e.clientX - r.left, y: e.clientY - r.top }; if (this.render) this.render(); });
    this.c.addEventListener('pointerleave', () => { this.hover = null; this.tip.style.display = 'none'; if (this.render) this.render(); });
    this.c.addEventListener('click', () => { if (this.onclick) this.onclick(); });
  }
  begin(o) {
    const dpr = window.devicePixelRatio || 1, w = this.c.clientWidth, h = this.c.clientHeight;
    if (this.c.width !== Math.round(w * dpr) || this.c.height !== Math.round(h * dpr)) { this.c.width = Math.round(w * dpr); this.c.height = Math.round(h * dpr); }
    const g = this.g = this.c.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
    this.o = o; this.w = w; this.h = h;
    this.m = { l: 58, r: 18, t: 24, b: 42 };
    this.pw = w - this.m.l - this.m.r; this.ph = h - this.m.t - this.m.b;
    this.col = { ink: css('--ink'), ink2: css('--ink-2'), grid: css('--grid'), axis: css('--axis'), surface: css('--surface') };
    g.font = '12px ' + css('--font'); g.lineWidth = 1;
    const xt = o.xticks || (o.xlog ? logTicks(o.xd) : linTicks(o.xd, Math.max(3, Math.floor(this.pw / 90))));
    const yt = o.yticks || (o.ylog ? logTicks(o.yd) : linTicks(o.yd, Math.max(3, Math.floor(this.ph / 48))));
    g.strokeStyle = this.col.grid; g.fillStyle = this.col.ink2;
    g.textAlign = 'right'; g.textBaseline = 'middle';
    for (const t of yt) { const y = Math.round(this.Y(t.v)) + 0.5; g.beginPath(); g.moveTo(this.m.l, y); g.lineTo(this.m.l + this.pw, y); g.stroke(); g.fillText(t.s, this.m.l - 8, y); }
    g.textAlign = 'center'; g.textBaseline = 'top';
    for (const t of xt) { const x = Math.round(this.X(t.v)) + 0.5; g.beginPath(); g.moveTo(x, this.m.t + this.ph); g.lineTo(x, this.m.t + this.ph + 4); g.stroke(); g.fillText(t.s, x, this.m.t + this.ph + 8); }
    g.strokeStyle = this.col.axis; g.beginPath(); g.moveTo(this.m.l, this.m.t + this.ph + 0.5); g.lineTo(this.m.l + this.pw, this.m.t + this.ph + 0.5); g.stroke();
    if (o.xlabel) { g.textAlign = 'right'; g.textBaseline = 'bottom'; g.fillText(o.xlabel, this.m.l + this.pw, h - 2); }
    if (o.ylabel) { g.textAlign = 'left'; g.textBaseline = 'top'; g.fillText(o.ylabel, 4, 0); }
  }
  X(v) { const [a, b] = this.o.xd; const t = this.o.xlog ? Math.log(v / a) / Math.log(b / a) : (v - a) / (b - a); return this.m.l + t * this.pw; }
  Y(v) { const [a, b] = this.o.yd; const t = this.o.ylog ? Math.log(v / a) / Math.log(b / a) : (v - a) / (b - a); return this.m.t + (1 - t) * this.ph; }
  invX(px) { const [a, b] = this.o.xd, t = (px - this.m.l) / this.pw; return this.o.xlog ? a * Math.pow(b / a, t) : a + t * (b - a); }
  inside() { const hv = this.hover; return hv && hv.x >= this.m.l && hv.x <= this.m.l + this.pw && hv.y >= this.m.t && hv.y <= this.m.t + this.ph; }
  clip() { const g = this.g; g.save(); g.beginPath(); g.rect(this.m.l, this.m.t - 1, this.pw, this.ph + 2); g.clip(); }
  unclip() { this.g.restore(); }
  line(xs, ys, color, width = 2, dash = null) {
    const g = this.g; this.clip(); g.strokeStyle = color; g.lineWidth = width; g.lineJoin = 'round'; g.setLineDash(dash || []);
    g.beginPath(); let pen = false;
    for (let i = 0; i < xs.length; i++) {
      const ok = isFinite(ys[i]) && (!this.o.ylog || ys[i] > 0) && (!this.o.xlog || xs[i] > 0);
      if (!ok) { pen = false; continue; }
      const x = this.X(xs[i]), y = Math.max(-1e4, Math.min(1e4, this.Y(ys[i])));
      if (pen) g.lineTo(x, y); else { g.moveTo(x, y); pen = true; }
    }
    g.stroke(); g.setLineDash([]); this.unclip();
  }
  dots(xs, ys, color, rad = 2.5, hollow = null) {
    const g = this.g; this.clip(); g.lineWidth = 1.5;
    for (let i = 0; i < xs.length; i++) {
      if (!isFinite(ys[i]) || ys[i] === null || (this.o.ylog && !(ys[i] > 0))) continue;
      g.beginPath(); g.arc(this.X(xs[i]), this.Y(ys[i]), rad, 0, 6.2832);
      if (hollow && hollow[i]) { g.fillStyle = this.col.surface; g.fill(); g.strokeStyle = color; g.stroke(); } else { g.fillStyle = color; g.fill(); }
    }
    this.unclip();
  }
  hline(v, label, dash = [5, 4], align = 'right', above = true) {
    const g = this.g, y = Math.round(this.Y(v)) + 0.5;
    if (y < this.m.t - 1 || y > this.m.t + this.ph + 1) return;
    g.strokeStyle = this.col.ink2; g.lineWidth = 1; g.setLineDash(dash); g.beginPath(); g.moveTo(this.m.l, y); g.lineTo(this.m.l + this.pw, y); g.stroke(); g.setLineDash([]);
    if (label) this.label(label, align === 'right' ? this.m.l + this.pw - 6 : this.m.l + 6, y + (above ? -5 : 5), align, above ? 'bottom' : 'top');
  }
  vline(v, label, dash = [5, 4], row = 0, align = null) {
    const g = this.g, x = Math.round(this.X(v)) + 0.5;
    if (x < this.m.l - 1 || x > this.m.l + this.pw + 1) return;
    g.strokeStyle = this.col.ink2; g.lineWidth = 1; g.setLineDash(dash); g.beginPath(); g.moveTo(x, this.m.t); g.lineTo(x, this.m.t + this.ph); g.stroke(); g.setLineDash([]);
    if (label) { const al = align || (x > this.m.l + this.pw * 0.6 ? 'right' : 'left'); this.label(label, x + (al === 'right' ? -6 : 6), this.m.t + 4 + row * 16, al, 'top'); }
  }
  label(text, x, y, align = 'left', base = 'top', color = null) {
    const g = this.g; g.font = '12px ' + css('--font'); g.textAlign = align; g.textBaseline = base;
    g.lineWidth = 4; g.strokeStyle = this.col.surface; g.lineJoin = 'round'; g.strokeText(text, x, y);
    g.fillStyle = color || this.col.ink2; g.fillText(text, x, y);
  }
  cross(px) { const g = this.g; g.strokeStyle = this.col.ink2; g.lineWidth = 1; g.beginPath(); g.moveTo(Math.round(px) + 0.5, this.m.t); g.lineTo(Math.round(px) + 0.5, this.m.t + this.ph); g.stroke(); }
  showTip(title, rows) {
    const tip = this.tip; tip.textContent = '';
    const t = document.createElement('div'); t.className = 't'; t.textContent = title; tip.appendChild(t);
    for (const [name, val, color] of rows) {
      const row = document.createElement('div'); row.className = 'row';
      const s = document.createElement('span');
      if (color) { const k = document.createElement('i'); k.style.borderTopColor = color; s.appendChild(k); }
      s.appendChild(document.createTextNode(name));
      const bEl = document.createElement('b'); bEl.textContent = val;
      row.appendChild(s); row.appendChild(bEl); tip.appendChild(row);
    }
    tip.style.display = 'block';
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    let x = this.hover.x + 14; if (x + tw > this.w - 4) x = this.hover.x - 14 - tw;
    let y = this.hover.y - th - 10; if (y < 0) y = this.hover.y + 14;
    tip.style.left = Math.max(0, x) + 'px'; tip.style.top = y + 'px';
  }
}
function linTicks([a, b], n) {
  const raw = (b - a) / n, mag = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / mag;
  const step = (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * mag, out = [];
  for (let v = Math.ceil(a / step - 1e-9) * step; v <= b + step * 1e-9; v += step) { const u = Math.abs(v) < step * 1e-9 ? 0 : v; out.push({ v: u, s: String(parseFloat(u.toPrecision(10))) }); }
  return out;
}
function logTicks([a, b]) {
  const k0 = Math.ceil(Math.log10(a) - 1e-9), k1 = Math.floor(Math.log10(b) + 1e-9), out = [];
  const step = Math.max(1, Math.ceil((k1 - k0 + 1) / 9));
  for (let k = k0; k <= k1; k += step) out.push({ v: Math.pow(10, k), s: k >= -2 && k <= 3 ? String(Math.pow(10, k)) : '10' + sup(k) });
  if (out.length < 3) for (let k = k0 - 1; k <= k1; k++) for (const mlt of [2, 5]) { const v = mlt * Math.pow(10, k); if (v >= a && v <= b) out.push({ v, s: String(parseFloat(v.toPrecision(3))) }); }
  return out;
}

/* ---------- state from the controls ---------- */

const P1 = new Plot('c1'), P2 = new Plot('c2'), P3 = new Plot('c3'), P4 = new Plot('c4');
function readL() { return ELLS.filter(l => $('L' + l) && $('L' + l).checked); }
function readView() { return $('vCdf').checked ? 'cdf' : $('vDiff').checked ? 'diff' : 'density'; }
function readCmp() { return [$('cmpProd').checked, $('cmpSum').checked]; }
function curItem() {
  let i = Math.max(0, Math.min(META.primes.length - 1, +$('pIdx').value | 0));
  let it = CUR.byP.get(META.primes[i]);
  if (!it) it = CUR.items.find(x => x.p > META.primes[i]) || CUR.items[CUR.items.length - 1];
  return it;
}
function setP(p) {
  let best = 0;
  for (let i = 0; i < META.primes.length; i++) if (Math.abs(META.primes[i] - p) < Math.abs(META.primes[best] - p)) best = i;
  $('pIdx').value = best; $('pIdx').dispatchEvent(new Event('input', { bubbles: true }));
}
function setStatus() {
  $('status').textContent = META.primes.length + ' primes computed, ' + META.rows.toLocaleString('en-US') + ' joint eigentuples';
}
function legend(id, entries) {
  const el = $(id); el.textContent = '';
  for (const [cls, color, text] of entries) {
    const s = document.createElement('span'), i = document.createElement('i');
    if (cls) i.className = cls;
    if (cls === 'box') i.style.background = color; else i.style.borderColor = color;
    if (cls === 'dot fill') i.style.background = color;
    s.appendChild(i); s.appendChild(document.createTextNode(text)); el.appendChild(s);
  }
}

/* ---------- tiles ---------- */

function tile(k, v, d, cls, pill) {
  const el = document.createElement('div'); el.className = 'tile' + (cls ? ' ' + cls : '');
  const a = document.createElement('div'); a.className = 'k'; a.textContent = k;
  const b = document.createElement('div'); b.className = 'v'; b.textContent = v;
  if (pill) { const p = document.createElement('span'); p.className = 'pill' + (pill.on ? ' on' : ''); p.textContent = pill.text; b.appendChild(p); }
  const c = document.createElement('div'); c.className = 'd'; c.textContent = d;
  el.appendChild(a); el.appendChild(b); el.appendChild(c); return el;
}
function renderTiles() {
  const it = curItem(), cur = CUR, c = constants(cur.L), t = Math.log(it.p), bt = boundTerms(c, t), B = bt[0] + bt[1] + bt[2];
  const box = $('tiles'); box.textContent = '';
  box.appendChild(tile('Graph G\u209a(L), L = ' + setL(cur.L), 'p = ' + it.p, (it.s + 1) + ' vertices, ' + it.s + ' non-trivial eigenvalues, out-degree ' + cur.dL));
  box.appendChild(tile('Largest non-trivial |\u03bb|', fix(it.maxAbs),
    cur.r === 1 ? 'Edge and Ramanujan bound 2\u221a\u2113 = ' + fix(2 * cur.b) : 'Ramanujan bound ' + fix(cur.RL) + ', spectral edge ' + fix(2 * cur.b),
    '', { on: !it.ram, text: it.ram ? 'Ramanujan' : 'Not Ramanujan' }));
  const lo = Math.max(it.ku.a, -2 * cur.b), hi = Math.min(it.ku.b, 2 * cur.b);
  box.appendChild(tile('Interval discrepancy, measured', fmt(it.ku.D),
    (it.ku.excess ? 'Too many' : 'Too few') + ' eigenvalues in ' + (it.ku.excess ? '[' : '(') + fix(lo, 3) + ', ' + fix(hi, 3) + (it.ku.excess ? ']' : ')') + (cur.r === 1 ? '. For one prime this is the box discrepancy.' : '')));
  if (cur.r >= 2) box.appendChild(tile('Joint box discrepancy, measured', it.box === null ? '\u2026' : fmt(it.box),
    'Largest over boxes of a ' + cur.G + sup(cur.r) + ' grid of equal-mass cells (a lower estimate of the supremum)'));
  readCmp().forEach((on, k) => { if (on) box.appendChild(tile('Interval discrepancy to the ' + cur.cmp[k].name, fmt(it.kc[k]),
    'Kesten\u2013McKay law of the ' + (cur.cmp[k].q + 1) + '-regular tree, ' + ($('cmpScale').checked ? 'rescaled to [' : 'on [') + '\u2212' + fix(cur.cmp[k].edge, 3) + ', ' + fix(cur.cmp[k].edge, 3) + ']')); });
  box.appendChild(tile('Bound of the discrepancy theorem at this p', fmt(B),
    fmt(bt[0]) + ' + ' + fmt(bt[1]) + ' + ' + fmt(bt[2]) + '. Proved for p \u2265 ' + (c.thr < 1e15 ? c.thr.toLocaleString('en-US') : pow10(Math.log10(c.thr))) + (it.p >= c.thr ? ', which holds here.' : ', so not yet at this p.'), 'bound'));
  const meas = it.box !== null ? it.box : it.ku.D;
  box.appendChild(tile('Bound \u00f7 measured', it.box === null ? '\u2026' : fmt(B / meas) + '\u00d7',
    'The bound is below 1 only from p \u2248 ' + pow10(boundCrossing(c) / Math.LN10), 'bound'));
}

/* ---------- chart 1: the spectral law ---------- */

function renderLaw() {
  const it = curItem(), cur = CUR, lim = cur.lim, b = cur.b, view = readView(), ys = it.ys, s = it.s, P = P1;
  const real = css('--s-real'), limc = css('--s-limit');
  const cmp = cur.cmp.filter((c, k) => readCmp()[k]), dashOf = c => CMP_DASH[cur.cmp.indexOf(c)];
  const W = 2 * b;                               // the axis is always the spectrum's interval
  const xd = [-W * 1.04, W * 1.04], NS = 1000;
  const xs = new Float64Array(NS + 1); for (let i = 0; i <= NS; i++) xs[i] = -W + 2 * W * i / NS;
  const cmpLabel = (c, yOf) => { const x = Math.min(c.edge, W) * 0.55 * (cur.cmp.indexOf(c) ? -1 : 1); P.label('q = ' + c.q, P.X(x), P.Y(yOf(x)) - 6, 'center', 'bottom', P.col.ink); };
  const ecdf = x => { let lo = 0, hi = s; while (lo < hi) { const m = (lo + hi) >> 1; if (ys[m] <= x) lo = m + 1; else hi = m; } return lo / s; };
  const band = () => {
    const lo = Math.max(it.ku.a, -2 * b), hi = Math.min(it.ku.b, 2 * b), g = P.g;
    g.fillStyle = css('--wash'); g.fillRect(P.X(lo), P.m.t, Math.max(1, P.X(hi) - P.X(lo)), P.ph);
    P.label('largest discrepancy', (P.X(lo) + P.X(hi)) / 2, P.m.t + 4, 'center', 'top');
  };
  const refs = () => {
    if (cur.r === 1) { P.vline(2 * b, '2\u221a\u2113 = ' + fix(2 * b, 3), [5, 4], 0, 'right'); P.vline(-2 * b, null); }
    else { P.vline(2 * b, 'edge 2\ud835\udd1f = ' + fix(2 * b, 3), [5, 4], 0, 'right'); P.vline(-2 * b, null); P.vline(cur.RL, 'Ramanujan ' + fix(cur.RL, 3), [2, 3], 1, 'right'); P.vline(-cur.RL, null, [2, 3]); }
  };
  let bins = null;
  if (view === 'density') {
    const B = Math.max(10, Math.min(140, Math.round(2.2 * Math.sqrt(s)))), w = 4 * b / B, cnt = new Float64Array(B);
    for (let k = 0; k < s; k++) cnt[Math.max(0, Math.min(B - 1, Math.floor((ys[k] + 2 * b) / w)))]++;
    const pdf = Array.from(xs, lim.pdf); let ymax = 0;
    for (const v of pdf) if (v > ymax) ymax = v;
    for (let k = 0; k < B; k++) ymax = Math.max(ymax, cnt[k] / (s * w));
    for (const c of cmp) if (c.edge <= W * 1.0001) ymax = Math.max(ymax, c.pdf(0));
    P.begin({ xd, yd: [0, ymax * 1.1], xlabel: 'eigenvalue \u03bb', ylabel: 'density' });
    band();
    const g = P.g; g.fillStyle = real; g.globalAlpha = 0.6;
    for (let k = 0; k < B; k++) {
      if (!cnt[k]) continue;
      const x0 = P.X(-2 * b + k * w), x1 = P.X(-2 * b + (k + 1) * w), y = P.Y(cnt[k] / (s * w));
      g.fillRect(x0 + 0.75, y, Math.max(1, x1 - x0 - 1.5), P.m.t + P.ph - y);
    }
    g.globalAlpha = 1;
    if (s <= 400) { g.strokeStyle = real; g.lineWidth = 1; g.beginPath(); for (let k = 0; k < s; k++) { const x = Math.round(P.X(ys[k])) + 0.5; g.moveTo(x, P.m.t + P.ph + 1); g.lineTo(x, P.m.t + P.ph - 7); } g.stroke(); }
    P.line(xs, pdf, limc, 2.5);
    for (const c of cmp) { P.line(xs, Array.from(xs, c.pdf), P.col.ink, 1.75, dashOf(c)); cmpLabel(c, c.pdf); }
    refs();
    bins = { B, w, cnt };
  } else if (view === 'cdf') {
    P.begin({ xd, yd: [0, 1], xlabel: 'eigenvalue \u03bb', ylabel: 'cumulative share' });
    band();
    P.line(xs, Array.from(xs, lim.cdf), limc, 2.5);
    for (const c of cmp) { P.line(xs, Array.from(xs, c.cdf), P.col.ink, 1.75, dashOf(c)); cmpLabel(c, c.cdf); }
    const ex = [xd[0]], ey = [0];
    for (let k = 0; k < s; k++) { ex.push(ys[k], ys[k]); ey.push(k / s, (k + 1) / s); }
    ex.push(xd[1]); ey.push(1);
    P.line(ex, ey, real, 1.75);
    refs();
  } else {
    const ex = [], ey = []; let m = 0;
    for (let k = 0; k < s; k++) { const F = lim.cdf(ys[k]); ex.push(ys[k], ys[k]); ey.push(k / s - F, (k + 1) / s - F); m = Math.max(m, Math.abs(k / s - F), Math.abs((k + 1) / s - F)); }
    if (s > 0) { ex.unshift(-2 * b); ey.unshift(0); ex.push(2 * b); ey.push(0); }
    const cd = cmp.map(c => Array.from(xs, x => ecdf(x) - c.cdf(x)));
    for (const a of cd) for (const v of a) m = Math.max(m, Math.abs(v));
    m = (m || 1e-3) * 1.15;
    P.begin({ xd, yd: [-m, m], xlabel: 'eigenvalue \u03bb', ylabel: 'measured CDF \u2212 limit CDF' });
    band();
    P.hline(0, null, []);
    cmp.forEach((c, i) => { P.line(xs, cd[i], P.col.ink, 1.75, dashOf(c)); const x = Math.min(c.edge, W) * 0.55 * (cur.cmp.indexOf(c) ? -1 : 1); P.label('q = ' + c.q, P.X(x), P.Y(ecdf(x) - c.cdf(x)) - 6, 'center', 'bottom', P.col.ink); });
    P.line(ex, ey, real, 1.75);
    refs();
  }
  if (P.inside()) {
    const x = Math.max(-W, Math.min(W, P.invX(P.hover.x)));
    P.cross(P.hover.x);
    if (view === 'density') {
      const k = Math.max(0, Math.min(bins.B - 1, Math.floor((x + 2 * b) / bins.w))), inS = Math.abs(x) <= 2 * b;
      if (!inS) P.showTip('\u03bb = ' + fix(x, 3) + ' (outside the spectrum)', cmp.map(c => ['density of ' + c.name, fmt(c.pdf(x))]));
      else
      P.showTip('\u03bb in [' + fix(-2 * b + k * bins.w, 3) + ', ' + fix(-2 * b + (k + 1) * bins.w, 3) + ')', [
        ['eigenvalues', String(bins.cnt[k])], ['measured density', fmt(bins.cnt[k] / (s * bins.w)), real], ['limit density at \u03bb', fmt(lim.pdf(x)), limc],
        ['limit mass of bin', fmt(lim.cdf(-2 * b + (k + 1) * bins.w) - lim.cdf(-2 * b + k * bins.w))], ['measured share', fmt(bins.cnt[k] / s)]]
        .concat(cmp.map(c => ['density of ' + c.name, fmt(c.pdf(x))])));
    } else {
      const Fe = ecdf(x), Fl = lim.cdf(x);
      P.showTip('\u03bb = ' + fix(x, 3), [['measured CDF', fix(Fe), real], ['limit CDF', fix(Fl), limc], ['difference', fmt(Fe - Fl)]]
        .concat(cmp.map(c => ['measured \u2212 ' + c.name, fmt(Fe - c.cdf(x))])));
    }
  }
}

/* ---------- chart 2: discrepancy against the bound ---------- */

function nearestItem(P) {
  const x = Math.log(P.invX(P.hover.x)); let best = null, bd = Infinity;
  for (const it of CUR.items) { const d = Math.abs(Math.log(it.p) - x); if (d < bd) { bd = d; best = it; } }
  return best;
}
function renderDisc() {
  const cur = CUR, items = cur.items, P = P2, c = constants(cur.L), sel = curItem();
  const real = css('--s-real'), boxc = css('--s-box'), bc = css('--s-bound');
  const ps = items.map(it => it.p), D = items.map(it => it.ku.D), Bx = items.map(it => it.box), Bd = items.map(it => boundTotal(c, Math.log(it.p)));
  let lo = Infinity, hi = 1;
  for (let i = 0; i < items.length; i++) { if (D[i] > 0) lo = Math.min(lo, D[i]); if (Bx[i] > 0) lo = Math.min(lo, Bx[i]); hi = Math.max(hi, Bd[i]); }
  P.begin({ xlog: true, ylog: true, xd: [ps[0] * 0.85, ps[ps.length - 1] * 1.2], yd: [lo / 2, hi * 3], xlabel: 'prime p (log scale)', ylabel: 'discrepancy (log scale)' });
  P.hline(1, 'trivial bound 1', [5, 4], 'right', false);
  if (c.thr > ps[0] && c.thr < ps[ps.length - 1]) P.vline(c.thr, 'bound proved from p = ' + (c.thr < 1e15 ? c.thr.toLocaleString('en-US') : pow10(Math.log10(c.thr))), [2, 3], 1);
  const below = Bd.map((v, i) => ps[i] <= c.thr * 1.0000001 ? v : NaN), above = Bd.map((v, i) => ps[i] >= c.thr ? v : NaN);
  P.line(ps, below, bc, 2, [6, 4]); P.line(ps, above, bc, 2.5);
  readCmp().forEach((on, k) => { if (!on) return; const v = items.map(it => it.kc[k]); P.line(ps, v, P.col.ink, 1.5, CMP_DASH[k]);
    P.label('to KM, q = ' + cur.cmp[k].q, P.X(ps[ps.length - 1]) - 4, P.Y(v[v.length - 1]) + (k ? 6 : -6), 'right', k ? 'top' : 'bottom', P.col.ink); });
  P.dots(ps, D, real, 2.3);
  if (cur.r >= 2) P.dots(ps, Bx, boxc, 2.3);
  const g = P.g; g.strokeStyle = P.col.ink; g.lineWidth = 1.5;
  g.beginPath(); g.arc(P.X(sel.p), P.Y(sel.ku.D), 5.5, 0, 6.2832); g.stroke();
  if (P.inside()) {
    const it = nearestItem(P); P.hoverItem = it; P.cross(P.X(it.p));
    const B = boundTotal(c, Math.log(it.p)), rows = [['interval discrepancy', fmt(it.ku.D), real]];
    if (cur.r >= 2) rows.push(['joint box discrepancy', it.box === null ? '\u2026' : fmt(it.box), boxc]);
    readCmp().forEach((on, k) => { if (on) rows.push(['to ' + cur.cmp[k].name, fmt(it.kc[k])]); });
    rows.push(['bound', fmt(B), bc], ['bound \u00f7 measured', it.box === null ? '\u2026' : fmt(B / it.box) + '\u00d7']);
    P.showTip('p = ' + it.p + ', s(p,2) = ' + it.s + ' (click to select)', rows);
  } else P.hoverItem = null;
}

/* ---------- chart 4: largest eigenvalue ---------- */

function renderEdge() {
  const cur = CUR, P = P4, sel = curItem(), real = css('--s-real'), gap = $('eGap').checked;
  const all = cur.items.concat(cur.edge), top = 2 * cur.b;
  const ps = all.map(it => it.p), M = all.map(it => gap ? top - it.maxAbs : it.maxAbs);
  const xd = [ps[0] * 0.85, ps[ps.length - 1] * 1.2];
  if (gap) {
    let lo = Infinity, hi = 0; for (const v of M) if (v > 0) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    P.begin({ xlog: true, ylog: true, xd, yd: [lo / 2, hi * 2], xlabel: 'prime p (log scale)', ylabel: 'edge \u2212 largest non-trivial |\u03bb| (log scale)' });
    if (cur.r >= 2) P.hline(top - cur.RL, 'Ramanujan bound: gap ' + fix(top - cur.RL, 3), [2, 3], 'left', false);
  } else {
    const lo = Math.min(cur.RL, ...M), pad = (top - lo) * 0.08 || 0.1;
    P.begin({ xlog: true, xd, yd: [lo - pad, top + pad * 1.6], xlabel: 'prime p (log scale)', ylabel: 'largest non-trivial |\u03bb|' });
    if (cur.r === 1) P.hline(top, '2\u221a\u2113 = ' + fix(top, 3) + ' (edge and Ramanujan bound)', [5, 4], 'left');
    else { P.hline(top, 'spectral edge 2\ud835\udd1f = ' + fix(top, 3), [5, 4], 'left'); P.hline(cur.RL, 'Ramanujan bound = ' + fix(cur.RL, 3), [2, 3], 'right', false); }
  }
  if (cur.edge.length) P.vline(cur.items[cur.items.length - 1].p * 1.15, 'Lanczos only \u2192', [2, 3], gap ? 0 : 2, 'left');
  P.dots(ps, M, real, 2.6, all.map(it => it.ram));
  const g = P.g; g.strokeStyle = P.col.ink; g.lineWidth = 1.5; g.beginPath(); g.arc(P.X(sel.p), P.Y(gap ? top - sel.maxAbs : sel.maxAbs), 5.5, 0, 6.2832); g.stroke();
  if (P.inside()) {
    const x = Math.log(P.invX(P.hover.x)); let it = null, bd = Infinity;
    for (const c of all) { const dd = Math.abs(Math.log(c.p) - x); if (dd < bd) { bd = dd; it = c; } }
    P.hoverItem = it.lanczos ? null : it; P.cross(P.X(it.p));
    P.showTip('p = ' + it.p + ', s(p,2) = ' + it.s + (it.lanczos ? ' (Lanczos, extremes only)' : ' (click to select)'),
      [['largest |\u03bb|', it.maxAbs.toFixed(6), real], ['edge \u2212 largest |\u03bb|', fmt(top - it.maxAbs)], ['Ramanujan', it.ram ? 'yes' : 'no']]
        .concat(it.lanczos ? [['largest \u03bb', it.hi.toFixed(6)], ['smallest \u03bb', it.lo.toFixed(6)]] : []));
  } else P.hoverItem = null;
}

/* ---------- chart 3: the bound far beyond the data ---------- */

function renderFar() {
  const cur = CUR, P = P3, c = constants(cur.L), bc = css('--s-bound');
  const tStar = boundCrossing(c), xStar = tStar / Math.LN10, xmax = Math.max(10, xStar * 2.2), N = 600;
  const xs = [], T = [[], [], []], tot = []; let ymax = 1;
  for (let i = 0; i <= N; i++) { const x = Math.pow(xmax, i / N), v = boundTerms(c, x * Math.LN10); xs.push(x); for (let k = 0; k < 3; k++) T[k].push(v[k]); tot.push(v[0] + v[1] + v[2]); ymax = Math.max(ymax, tot[i]); }
  const yd = [1e-4, ymax * 4];
  const tk = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 1e4, 2e4, 5e4].filter(v => v <= xmax).map(v => ({ v, s: '10' + sup(v) }));
  P.begin({ xlog: true, ylog: true, xd: [1, xmax], yd, xticks: tk, xlabel: 'prime p (log of log scale)', ylabel: 'bound on the discrepancy (log scale)' });
  P.hline(1, 'trivial bound 1', [5, 4], 'left', false);
  const pmax = META.primes[META.primes.length - 1];
  P.vline(Math.log10(pmax), 'largest computed p', [2, 3], 0, 'right');
  P.vline(Math.log10(c.thr), 'proved from p = ' + (c.thr < 1e15 ? c.thr.toLocaleString('en-US') : pow10(Math.log10(c.thr))), [2, 3], 0, 'left');
  P.vline(xStar, 'bound = 1 at p \u2248 ' + pow10(xStar), [5, 4], 0, 'right');
  const dash = [[7, 3], [2, 3], [10, 3, 2, 3]], names = ['C\u2081 ln(p)^(r+1) / p^(3/4)', 'C\u2082 / p^(11/12)', 'C\u2083 / ln p'];
  for (let k = 0; k < 3; k++) P.line(xs, T[k], P.col.ink2, 1.5, dash[k]);
  P.line(xs, tot, bc, 2.5);
  // direct labels on the three terms
  const lab = (k, x, dy, al) => { const v = Math.max(boundTerms(c, x * Math.LN10)[k], yd[0] * 30); P.label(names[k], P.X(x) + (dy === 0 ? 8 : 0), P.Y(v) + dy, al, dy < 0 ? 'bottom' : dy === 0 ? 'middle' : 'top'); };
  const xr = f => Math.pow(xmax, f);
  lab(0, Math.log10(c.thr) * 1.6, 0, 'left'); lab(1, 2.2, 8, 'left'); lab(2, xr(0.72), -8, 'center');
  if (P.inside()) {
    const x = P.invX(P.hover.x), v = boundTerms(c, x * Math.LN10); P.cross(P.hover.x);
    P.showTip('p \u2248 ' + pow10(x), [['first term', fmt(v[0])], ['second term', fmt(v[1])], ['third term', fmt(v[2])], ['bound', fmt(v[0] + v[1] + v[2]), bc]]);
  }
}

/* ---------- captions, legends, table ---------- */

function renderText() {
  const cur = CUR, it = curItem(), c = constants(cur.L), view = readView(), L = setL(cur.L);
  $('c1title').textContent = 'Spectral law of G\u209a(L) for L = ' + L + ', p = ' + it.p;
  const l1 = [[view === 'density' ? 'box' : '', css('--s-real'), view === 'diff' ? 'measured CDF minus limit CDF, ' + it.s + ' eigenvalues' : 'measured: ' + it.s + ' non-trivial eigenvalues']];
  if (view !== 'diff') l1.push(['', css('--s-limit'), 'limit: pushforward of \u03bc_L']);
  readCmp().forEach((on, k) => { if (on) l1.push([k ? 'dot3' : 'dash', css('--ink'), cur.cmp[k].name]); });
  l1.push(['box', css('--wash'), 'interval with the largest discrepancy']);
  legend('c1legend', l1);
  $('c1sub').textContent = (view === 'density' ? 'Histogram of the non-trivial eigenvalues, normalized to total area 1, with the limit density. ' : view === 'cdf' ? 'Share of non-trivial eigenvalues up to \u03bb, with the limit CDF. ' : 'Measured CDF minus limit CDF. The interval discrepancy is the largest rise or fall of this curve. ')
    + (cur.lim.exact ? 'The limit is the Kesten\u2013McKay law of ' + cur.L[0] + ' on [\u22122\u221a\u2113, 2\u221a\u2113], in closed form.' : 'The limit is the convolution of the ' + cur.r + ' Kesten\u2013McKay laws.')
    + (readCmp().some(x => x) ? ($('cmpScale').checked ? ' Comparison laws are stretched from [\u22122\u221aq, 2\u221aq] to the interval [\u22122\ud835\udd1f, 2\ud835\udd1f] of the spectrum, so only their shape is compared.' : ' Comparison laws are drawn at their true scale, on [\u22122\u221aq, 2\u221aq]; the axis stays on the spectrum, so a wider law runs off both sides.') + (cur.r === 1 ? ' For one prime both coincide with the limit.' : '') : '');
  const l2 = [['dot', css('--s-real'), cur.r === 1 ? 'measured discrepancy (interval = box for one prime)' : 'measured interval discrepancy of the spectrum of G\u209a(L)']];
  if (cur.r >= 2) l2.push(['dot', css('--s-box'), 'measured joint box discrepancy (grid estimate)']);
  readCmp().forEach((on, k) => { if (on) l2.push([k ? 'dot3' : 'dash', css('--ink'), 'interval discrepancy to the ' + cur.cmp[k].name]); });
  l2.push(['', css('--s-bound'), 'bound of the paper\'s discrepancy theorem'], ['dash', css('--s-bound'), 'same formula below its proved range']);
  legend('c2legend', l2);
  $('c2sub').textContent = (cur.fit ? 'Fit of the measured interval discrepancy over p \u2265 100: about ' + fmt(cur.fit.c, 2) + ' \u00b7 p^(\u2212' + cur.fit.alpha.toFixed(2) + '). ' : '')
    + (cur.r >= 2 ? 'The theorem bounds the joint box discrepancy; it gives no upper bound for intervals of the summed spectrum. ' : '')
    + 'C\u2081 = ' + fmt(c.C1, 4) + ', C\u2082 = ' + fmt(c.C2, 4) + ', C\u2083 = ' + fmt(c.C3, 4) + '.';
  legend('c4legend', cur.r === 1 ? [['dot', css('--s-real'), 'G\u209a(\u2113), always Ramanujan']] : [['dot fill', css('--s-real'), 'not Ramanujan'], ['dot', css('--s-real'), 'Ramanujan']]);
  const dense = META.dense_upto;
  let s4 = cur.r === 1 ? 'Every non-trivial eigenvalue has |\u03bb| < 2\u221a\u2113, so each graph is Ramanujan; the plot shows how fast the edge is approached.'
    : cur.ramCount + ' of the ' + cur.items.length + ' computed graphs are Ramanujan' + (cur.lastRam ? '; the last is p = ' + cur.lastRam + (dense ? ' (every prime up to ' + dense + ' is computed)' : '') : '') + '. ';
  if (cur.r >= 2) {
    const lg = 1.25 * c.C3 / cur.muIL / Math.LN10;      // N_L = ceil(exp(5 C_3 / (4 mu_L(I'_L))))
    s4 += 'The paper (corollary label cor:NotRamanujanFull, number TBD) proves non-Ramanujan from N_L \u2248 ' + pow10(lg) + ' (\u03bc_L(I\u2032) = ' + fmt(cur.muIL, 2) + ').';
  }
  if (cur.edge.length) s4 += ' Beyond p = ' + cur.items[cur.items.length - 1].p + ' only the two extreme eigenvalues are computed, by Lanczos, up to p = ' + cur.edge[cur.edge.length - 1].p + '.';
  else if (EDGE && cur.r >= 1 && !cur.L.every(l => EDGE.ells.includes(l))) s4 += ' Lanczos points for larger p exist for L inside {' + EDGE.ells.join(', ') + '}.';
  if (cur.edge.length > 2) {   // decay of the distance to the edge over the Lanczos range and the top of the dense range
    const pts = cur.items.concat(cur.edge).filter(it => it.p >= 1e4 && 2 * cur.b - it.maxAbs > 0); let n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (const it of pts) { const x = Math.log(it.p), y = Math.log(2 * cur.b - it.maxAbs); n++; sx += x; sy += y; sxx += x * x; sxy += x * y; }
    s4 += ' Fit over p ≥ 10⁴: edge − largest |λ| ≈ ' + fmt(Math.exp((sy - (n * sxy - sx * sy) / (n * sxx - sx * sx) * sx) / n), 2) + ' · p^(' + ((n * sxy - sx * sy) / (n * sxx - sx * sx)).toFixed(2) + ').';
  }
  $('c4sub').textContent = s4;
  legend('c3legend', [['', css('--s-bound'), 'bound'], ['dash', css('--ink-2'), 'its three terms (labelled on the plot)']]);
  const xn = pow10(boundCrossing(c) / Math.LN10);
  $('c3sub').textContent = 'The third term C\u2083 / ln p decides when the bound drops below 1: at p \u2248 ' + xn + '.';
}
function renderTable() {
  const cur = CUR, c = constants(cur.L), tb = $('table'); tb.textContent = '';
  const head = ['p', 's(p,2)', 'largest |\u03bb|', 'Ramanujan', 'interval discrepancy', 'joint box discrepancy', 'bound', 'to ' + cur.cmp[0].name, 'to ' + cur.cmp[1].name];
  const tr = document.createElement('tr'); for (const h of head) { const th = document.createElement('th'); th.textContent = h; tr.appendChild(th); } tb.appendChild(tr);
  for (const it of cur.items) {
    const row = document.createElement('tr');
    for (const v of [it.p, it.s, fix(it.maxAbs), it.ram ? 'yes' : 'no', fmt(it.ku.D), it.box === null ? '\u2026' : fmt(it.box), fmt(boundTotal(c, Math.log(it.p))), fmt(it.kc[0]), fmt(it.kc[1])]) { const td = document.createElement('td'); td.textContent = v; row.appendChild(td); }
    tb.appendChild(row);
  }
}

/* ---------- wiring ---------- */

let lastKey = '';
function renderAll(full = true) {
  if (!CUR) return;
  renderTiles(); renderLaw(); renderDisc(); renderEdge(); renderFar();
  if (full) { renderText(); if ($('tableBox').open) renderTable(); }
}
function update() {
  if (!META) return;
  let L = readL();
  if (!L.length) { $('L2').checked = true; L = [2]; }
  const key = L.join(',') + ($('cmpScale').checked ? 's' : '');
  if (key !== lastKey) {
    lastKey = key; gen++;
    CUR = derive(L, $('cmpScale').checked);
    if (CUR.r >= 2) runBoxes(gen); else setStatus();
  }
  const it = curItem();
  if (document.activeElement !== $('pNum')) $('pNum').value = it.p;
  renderAll(true);
}
P1.render = renderLaw; P2.render = renderDisc; P3.render = renderFar; P4.render = renderEdge;
P2.onclick = () => { if (P2.hoverItem) setP(P2.hoverItem.p); };
P4.onclick = () => { if (P4.hoverItem) setP(P4.hoverItem.p); };
for (const id of ELLS.map(l => 'L' + l).concat(['vDensity', 'vCdf', 'vDiff', 'cmpProd', 'cmpSum', 'cmpScale', 'eVal', 'eGap'])) $(id).addEventListener('change', update);
$('pIdx').addEventListener('input', update);
$('pPrev').addEventListener('click', () => { if (!CUR) return; const it = curItem(), k = CUR.items.indexOf(it); setP(CUR.items[Math.max(0, k - 1)].p); });
$('pNext').addEventListener('click', () => { if (!CUR) return; const it = curItem(), k = CUR.items.indexOf(it); setP(CUR.items[Math.min(CUR.items.length - 1, k + 1)].p); });
$('pNum').addEventListener('change', () => { const v = +$('pNum').value; if (META && v > 0) { setP(v); $('pNum').value = curItem().p; } });
$('tableBox').addEventListener('toggle', () => { if (CUR && $('tableBox').open) renderTable(); });
addEventListener('resize', () => renderAll(false));
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => renderAll(true));
new MutationObserver(() => renderAll(true)).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

document.querySelectorAll('[data-tex]').forEach(el => {
  try { window.katex.render(el.dataset.tex, el, { throwOnError: false }); } catch (e) { el.textContent = el.dataset.tex; }
});

(async function load() {
  try {
    const [meta, buf, edge] = await Promise.all([fetch('../data/spectra/meta.json').then(r => r.json()), fetch('../data/spectra/eig.bin').then(r => r.arrayBuffer()),
      fetch('../data/edge/2-3-5-7/edge.json').then(r => r.ok ? r.json() : null).catch(() => null)]);
    EDGE = edge;
    EIG = new Float32Array(buf); NCOL = meta.ells.length; META = meta; ELLS = meta.ells;
    for (const el of document.querySelectorAll('[id^=L]')) if (/^L\d+$/.test(el.id) && !ELLS.includes(+el.id.slice(1))) { el.checked = false; el.closest('label').style.display = 'none'; }
    const untouched = +$('pIdx').max === 0;
    $('pIdx').max = meta.primes.length - 1;
    if (untouched && +$('pIdx').value === 0) $('pIdx').value = meta.primes.length - 1;
    let dense = 0; for (let i = 0; i < meta.primes.length - 1 && meta.primes[i + 1] - meta.primes[i] < 200; i++) dense = meta.primes[i + 1];
    META.dense_upto = meta.dense_upto || null;
    const pm = meta.primes;
    $('dataNote').textContent = 'Computed: ' + (META.dense_upto ? 'every prime 11 \u2264 p \u2264 ' + META.dense_upto + ' with s(p,2) \u2265 1, and ' + pm.filter(p => p > META.dense_upto).length + ' primes spaced on a log scale up to ' + pm[pm.length - 1] : pm.length + ' primes from ' + pm[0] + ' to ' + pm[pm.length - 1]) + '; ' + meta.rows.toLocaleString('en-US') + ' eigentuples in all.';
    update();
  } catch (e) {
    $('status').textContent = 'Could not load data/spectra/meta.json and eig.bin. Run python3 -m http.server in the top folder of the repository and open /visualizer/.';
  }
})();
