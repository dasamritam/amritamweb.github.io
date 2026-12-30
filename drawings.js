// Five small live drawings. Each is computed while you watch, takes its colours from the page
// and stays sharp at any size. Drawings.mount(canvas, kind) adds one.
(() => {
  const TAU = Math.PI * 2, clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
  const ss = (a, b, x) => { x = clamp((x - a) / (b - a)); return x * x * (3 - 2 * x); };
  const rng = s => () => { s |= 0; s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const gauss = r => Math.sqrt(-2 * Math.log(r() + 1e-9)) * Math.cos(TAU * r());
  // solve A x = b for a small dense system
  const solve = (A, b) => { A = A.map((r, i) => [...r, b[i]]); const n = A.length; for (let i = 0; i < n; i++) { let p = i; for (let j = i + 1; j < n; j++) if (Math.abs(A[j][i]) > Math.abs(A[p][i])) p = j; [A[i], A[p]] = [A[p], A[i]]; for (let j = 0; j < n; j++) if (j !== i) { const f = A[j][i] / A[i][i]; if (f) for (let k = i; k <= n; k++) A[j][k] -= f * A[i][k]; } } return A.map((r, i) => r[n] / r[i]); };
  const c = (rgb, a = 1) => `rgba(${rgb},${a})`;
  const label = (x, s, X, Y, col, align = 'left') => { x.font = '500 11px Inter, system-ui, sans-serif'; x.textAlign = align; x.fillStyle = col; x.fillText(s, X, Y); };

  // 1. A field on a disc, simulated as a wave equation. The loop closes and the field settles into the wanted profile.
  function field() {
    const N = 33, L = 11, e = new Float32Array(N * N), v = new Float32Array(N * N), on = [], prof = new Float32Array(N * N);
    for (let j = 1; j < N - 1; j++) for (let i = 1; i < N - 1; i++) { const X = i / (N - 1) * 2 - 1, Y = j / (N - 1) * 2 - 1, r = X * X + Y * Y; if (r < .97) { on.push(j * N + i); prof[j * N + i] = 1.05 * [[.52, 0], [-.52, 0], [0, .52], [0, -.52]].reduce((s, [a, b]) => s + Math.exp(-13 * ((X - a) ** 2 + (Y - b) ** 2)), 0) * Math.min(1, (1 - r) * 4); } }
    let r = rng(4), kick = 0, t = 0;
    const step = dt => {
      const T = t % L, closed = T > 4.2 && T < 10.2;
      if (!closed && (kick -= dt) < 0 && T < 4) { kick = .42; const a = r() * TAU, q = .75 * Math.sqrt(r()), X0 = q * Math.cos(a), Y0 = q * Math.sin(a), s = r() < .4 ? -3 : 3.9; for (const k of on) { const X = (k % N) / (N - 1) * 2 - 1, Y = (k / N | 0) / (N - 1) * 2 - 1; v[k] += s * Math.exp(-26 * ((X - X0) ** 2 + (Y - Y0) ** 2)); } }
      const goal = closed ? 1 : 0, K = closed ? 9 : 0, D = closed ? 4.4 : .5;
      for (const k of on) { const lap = e[k - 1] + e[k + 1] + e[k - N] + e[k + N] - 4 * e[k], w = goal * prof[k]; v[k] += dt * (26 * (lap - (closed ? prof[k - 1] + prof[k + 1] + prof[k - N] + prof[k + N] - 4 * prof[k] : 0)) - D * v[k] - K * (e[k] - w)); }
      for (const k of on) e[k] += dt * v[k];
      t += dt;
    };
    return { L, still: 9.4, step, reset() { e.fill(0); v.fill(0); r = rng(4); t = kick = 0; }, draw(x, w, h, C, big) {
      const S = Math.min(w * .44, h * .72), cy = h * .62, tilt = .46, Z = S * .52, T = t % L, shut = ss(4.2, 4.7, T) * (1 - ss(10.2, 10.7, T));
      x.lineJoin = 'round';
      const g = x.createLinearGradient(0, cy - S * tilt - Z, 0, cy + S * tilt); g.addColorStop(0, c(C.hot)); g.addColorStop(.5, c(C.a, .95)); g.addColorStop(1, c(C.a, .6));
      const every = big || S > 90 ? 1 : 2;
      for (let j = 1; j < N - 1; j += every) {
        const Y = j / (N - 1) * 2 - 1, half = Math.sqrt(Math.max(0, 1 - Y * Y)); if (half < .12) continue;
        const by = cy + Y * S * tilt, pts = [];
        for (let i = 0; i < N; i++) { const X = i / (N - 1) * 2 - 1; if (Math.abs(X) <= half) pts.push([w / 2 + X * S, by - 1.45 * Math.tanh(e[j * N + i] / 1.45) * Z]); }
        const row = () => { x.beginPath(); pts.forEach((p, i) => x[i ? 'lineTo' : 'moveTo'](p[0], p[1])); };
        // this row hides what lies behind it
        row(); x.lineTo(pts.at(-1)[0], by + S * .12); x.lineTo(pts[0][0], by + S * .12); x.closePath(); x.globalCompositeOperation = 'destination-out'; x.fillStyle = '#000'; x.fill(); x.globalCompositeOperation = 'source-over';
        row(); x.strokeStyle = g; x.lineWidth = big ? 1.25 : 1; x.stroke();
      }
      // the controller acts from the rim
      for (let i = 0; i < 20; i++) { const a = i / 20 * TAU; x.beginPath(); x.arc(w / 2 + 1.06 * S * Math.cos(a), cy + 1.1 * S * tilt * Math.sin(a), big ? 2.2 : 1.6, 0, TAU); x.fillStyle = c(shut > .5 ? C.hot : C.hi, .28 + .72 * shut); x.fill(); }
      if (big) label(x, shut > .5 ? 'loop closed' : 'loop open', 10, 18, c(shut > .5 ? C.hot : C.hi, .85));
    } };
  }

  // 2. The same few samples, twice: a black box guesses between them, a model that knows the physics does not.
  function surrogate() {
    const M = 90, L = 9, xs = [.13, .47, .82, .3], runs = [7, 12, 40].map(seed => {
      const r = rng(seed), a = [.75, .55, .42, .3].map(s => s * (r() < .5 ? -1 : 1) * (.75 + .5 * r())), f = u => a.reduce((s, q, k) => s + q * Math.sin((k + 1) * Math.PI * u), 0);
      const y = xs.map(u => f(u) + .02 * gauss(r)), fit = (kern, n) => {
        const X = xs.slice(0, n), A = X.map((p, i) => X.map((q, j) => kern(p, q) + (i === j ? .0008 : 0))), al = n ? solve(A, y.slice(0, n)) : [];
        return Array.from({ length: M + 1 }, (_, i) => { const u = i / M, kv = X.map(q => kern(u, q)), b = n ? solve(A, kv) : []; return [kv.reduce((s, q, j) => s + q * al[j], 0), 2 * Math.sqrt(Math.max(0, kern(u, u) - kv.reduce((s, q, j) => s + q * b[j], 0)))]; });
      };
      const phys = (p, q) => [.6, .34, .2, .1].reduce((s, w, k) => s + w * Math.sin((k + 1) * Math.PI * p) * Math.sin((k + 1) * Math.PI * q), 0), box = (p, q) => .7 * Math.exp(-(((p - q) / .075) ** 2) / 2);
      return { f, y, phys: Array.from({ length: 5 }, (_, n) => fit(phys, n)), box: Array.from({ length: 5 }, (_, n) => fit(box, n)) };
    });
    let t = 0;
    return { L, still: 6, step(dt) { t += dt; }, reset() { t = 0; }, draw(x, w, h, C, big) {
      const R = runs[Math.floor(t / L) % runs.length], T = t % L, gone = 1 - ss(8.3, 8.95, T), q = clamp((T - .6) / 1.15, 0, 4), n = Math.floor(q), m = ss(.25, .8, q - n);
      const X = u => w * (.04 + .92 * u), Y = v => h * .53 - v * h * .235, mix = k => R[k][n].map((p, i) => { const s = R[k][Math.min(4, n + 1)][i]; return [p[0] + (s[0] - p[0]) * m, p[1] + (s[1] - p[1]) * m]; });
      const P = mix('phys'), B = mix('box'), line = (pts, col, lw, dash = []) => { x.setLineDash(dash); x.beginPath(); pts.forEach((p, i) => x[i ? 'lineTo' : 'moveTo'](X(i / M), Y(p))); x.strokeStyle = col; x.lineWidth = lw; x.stroke(); x.setLineDash([]); };
      x.globalAlpha = gone; x.lineJoin = 'round';
      x.beginPath(); P.forEach((p, i) => x[i ? 'lineTo' : 'moveTo'](X(i / M), Y(p[0] + p[1]))); for (let i = M; i >= 0; i--) x.lineTo(X(i / M), Y(P[i][0] - P[i][1])); x.closePath(); x.fillStyle = c(C.a, .2); x.fill();
      line(P.map((_, i) => R.f(i / M)), c(C.hi, .55), big ? 1.6 : 1.2, [1.5, 4]);
      line(B.map(p => p[0]), c(C.hi, .5), big ? 1.3 : 1); line(P.map(p => p[0]), c(C.a), big ? 2.6 : 2);
      for (let i = 0; i < 4; i++) { const k = ss(i - .15, i + .25, q); if (k) { x.beginPath(); x.arc(X(xs[i]), Y(R.y[i]) - (1 - k) * h * .3, big ? 3.8 : 2.8, 0, TAU); x.fillStyle = c(C.hot, k); x.fill(); } }
      if (big) { label(x, 'with physics', 10, 18, c(C.a)); label(x, 'black box', 88, 18, c(C.hi, .65)); label(x, 'truth', 150, 18, c(C.hi, .45)); }
      x.globalAlpha = 1;
    } };
  }

  // 3. Gain of a nonlinear resonator. The harder it is driven, the lower and further its peak: a Bode diagram for each amplitude.
  function bode() {
    const L = 9, M = 130, A = 9, F = Array.from({ length: A }, (_, i) => .03 * 1.42 ** i), w0 = i => .35 * 9 ** (i / M);
    const cur = F.map(f => Array.from({ length: M + 1 }, (_, i) => { const o = w0(i); let lo = 0, hi = 40; for (let k = 0; k < 46; k++) { const a = (lo + hi) / 2, s = 1 + 1.2 * a * a - o * o, d = .13 * o + 1.15 * o * a * a; (a * Math.hypot(s, d) < f) ? lo = a : hi = a; } return lo / f; }));
    let t = 0;
    return { L, still: 2.3, step(dt) { t += dt; }, reset() { t = 0; }, draw(x, w, h, C, big) {
      const T = t % L, q = (.5 - .5 * Math.cos(TAU * T / L)) * (A - 1.001), n = Math.floor(q), m = q - n, G = 8.2, X = i => w * i / M, Y = g => h * .95 - Math.min(g, G) / G * h * .86;
      const live = cur[0].map((_, i) => cur[n][i] + (cur[n + 1][i] - cur[n][i]) * m), run = (g, col, lw, dash = []) => { x.setLineDash(dash); x.beginPath(); g.forEach((v, i) => x[i ? 'lineTo' : 'moveTo'](X(i), Y(v))); x.strokeStyle = col; x.lineWidth = lw; x.stroke(); x.setLineDash([]); };
      x.lineJoin = 'round'; cur.forEach((g, i) => run(g, c(C.a, i ? .26 : .5), 1, i ? [] : [3, 4]));
      x.beginPath(); live.forEach((v, i) => x[i ? 'lineTo' : 'moveTo'](X(i), Y(v))); x.lineTo(w, h * .95); x.lineTo(0, h * .95); x.fillStyle = c(C.a, .13); x.fill();
      run(live, c(C.a), big ? 2.6 : 2); const pk = live.reduce((b, v, i) => v > live[b] ? i : b, 0);
      x.beginPath(); x.arc(X(pk), Y(live[pk]), big ? 4 : 3, 0, TAU); x.fillStyle = c(C.hot); x.fill();
      // the input that drives it
      const a = .06 + .94 * q / (A - 1), x0 = w * .66, x1 = w * .95, y = h * .26; x.beginPath(); for (let i = 0; i <= 60; i++) { const u = i / 60; x[i ? 'lineTo' : 'moveTo'](x0 + (x1 - x0) * u, y - Math.sin(u * 19 - t * 6) * a * h * .15); } x.strokeStyle = c(C.hi, .85); x.lineWidth = big ? 1.5 : 1.2; x.stroke();
      if (big) label(x, 'drive amplitude', x1, y + h * .15 + 18, c(C.hi, .65), 'right');
    } };
  }

  // 4. Forty oscillators locked in one rhythm. The dose rises only as long as the rhythm is too strong, then stays.
  function rhythm() {
    const N = 40, L = 13, th = new Float64Array(N), om = new Float64Array(N), H = 150; let t, dose, hist, dh, acc, sample, R, psi;
    const reset = () => { const r = rng(11); for (let i = 0; i < N; i++) { th[i] = .35 * gauss(r); om[i] = TAU * .85 + 1.25 * gauss(r); } t = dose = acc = sample = 0; hist = []; dh = []; R = 1; psi = 0; };
    reset();
    const step = dt => {
      if (t > L) reset();
      let a = 0, b = 0; for (let i = 0; i < N; i++) { a += Math.cos(th[i]); b += Math.sin(th[i]); } a /= N; b /= N; R = Math.hypot(a, b); psi = Math.atan2(b, a);
      const K = 6 * (1 - 1.25 * dose); for (let i = 0; i < N; i++) th[i] += dt * (om[i] + K * R * Math.sin(psi - th[i]));
      t += dt; if (t > 2.4 && (acc += dt) > 1.15) { acc = 0; if (R > .3 && dose < 1) dose = Math.min(1, dose + .26); }
      if ((sample += dt) > L / H) { sample = 0; hist.push(R * Math.cos(psi)); dh.push(dose); }
    };
    return { L, still: 12.2, step, reset, draw(x, w, h, C, big) {
      const fade = 1 - ss(L - .5, L, t), r = Math.min(h * .36, w * .19), cx = w * .235, cy = h * .5; x.globalAlpha = fade;
      x.beginPath(); x.arc(cx, cy, r, 0, TAU); x.strokeStyle = c(C.hi, .22); x.lineWidth = 1; x.stroke();
      x.beginPath(); x.moveTo(cx, cy); x.lineTo(cx + r * R * Math.cos(psi), cy - r * R * Math.sin(psi)); x.strokeStyle = c(C.hot, .9); x.lineWidth = big ? 2.2 : 1.6; x.stroke();
      for (let i = 0; i < N; i++) { x.beginPath(); x.arc(cx + r * Math.cos(th[i]), cy - r * Math.sin(th[i]), big ? 3 : 2.1, 0, TAU); x.fillStyle = c(C.a, .85); x.fill(); }
      const x0 = w * .5, x1 = w * .97, X = i => x0 + (x1 - x0) * i / H, ym = h * .32, am = h * .2, yb = h * .9;
      x.fillStyle = c(C.hi, .09); x.fillRect(x0, ym - .3 * am, x1 - x0, .6 * am);
      x.beginPath(); hist.forEach((v, i) => x[i ? 'lineTo' : 'moveTo'](X(i), ym - v * am)); x.strokeStyle = c(C.a); x.lineWidth = big ? 1.9 : 1.5; x.lineJoin = 'round'; x.stroke();
      x.beginPath(); x.moveTo(x0, yb); dh.forEach((v, i) => x.lineTo(X(i), yb - v * h * .22)); x.lineTo(X(Math.max(0, dh.length - 1)), yb); x.closePath(); x.fillStyle = c(C.a, .2); x.fill();
      x.beginPath(); dh.forEach((v, i) => x[i ? 'lineTo' : 'moveTo'](X(i), yb - v * h * .22)); x.strokeStyle = c(C.hot); x.lineWidth = big ? 2 : 1.6; x.stroke();
      if (big) { label(x, 'rhythm', x0, 14, c(C.hi, .65)); label(x, 'dose', x0, h * .6, c(C.hi, .65)); }
      x.globalAlpha = 1;
    } };
  }

  // 5. One weak link in a network, found from measurements at the terminals alone: the belief in each link after each test.
  function network() {
    const r = rng(23), P = [], E = [], L = 11;
    for (let j = 0; j < 4; j++) for (let i = 0; i < 6; i++) P.push([(i + .5 + (j % 2 ? .28 : -.2) + (r() - .5) * .42) / 6.1, (j + .5 + (r() - .5) * .5) / 4]);
    for (let a = 0; a < P.length; a++) for (let b = a + 1; b < P.length; b++) { const d = Math.hypot((P[a][0] - P[b][0]) * 1.5, P[a][1] - P[b][1]); if (d < .36 && r() < .92) E.push([a, b]); }
    const n = P.length, term = [0, 5, 23, 18, 12, 11], tests = [[0, 2], [1, 3], [4, 5], [0, 3], [1, 4], [2, 5]];
    const volt = (bad, s) => { const A = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => i === j ? 1e-4 : 0)), b = new Array(n).fill(0); E.forEach(([p, q], k) => { const g = k === bad ? .06 : 1; A[p][p] += g; A[q][q] += g; A[p][q] -= g; A[q][p] -= g; }); b[term[tests[s][0]]] = 1; b[term[tests[s][1]]] = -1; const v = solve(A, b); return term.map(i => v[i] - v[term[tests[s][1]]]); };
    const table = tests.map((_, s) => E.map((_, k) => volt(k, s)));
    const faults = [Math.floor(E.length * .45), Math.floor(E.length * .72), Math.floor(E.length * .23)].map(k => { const q = rng(k), logp = new Array(E.length).fill(0), seq = [E.map(() => 1)]; tests.forEach((_, s) => { const y = table[s][k].map(v => v + .03 * gauss(q)); E.forEach((_, j) => { logp[j] -= table[s][j].reduce((z, v, i) => z + (v - y[i]) ** 2, 0) / (2 * .16 ** 2); }); const mx = Math.max(...logp); seq.push(logp.map(v => Math.exp(v - mx))); }); return { k, seq }; });
    let t = 0;
    return { L, still: 9, step(dt) { t += dt; }, reset() { t = 0; }, draw(x, w, h, C, big) {
      const f = faults[Math.floor(t / L) % 3], T = t % L, q = clamp((T - .8) / 1.05, 0, 6), s = Math.min(5, Math.floor(q)), m = q >= 6 ? 1 : ss(.35, .85, q - s), gone = 1 - ss(L - .7, L - .05, T), X = i => w * (.03 + .94 * P[i][0]), Y = i => h * (.05 + .9 * P[i][1]);
      x.globalAlpha = gone; x.lineCap = 'round';
      E.forEach(([a, b], k) => { const p = f.seq[s][k] + (f.seq[s + 1][k] - f.seq[s][k]) * m; x.beginPath(); x.moveTo(X(a), Y(a)); x.lineTo(X(b), Y(b)); x.strokeStyle = c(C.hi, .17); x.lineWidth = 1; x.stroke(); if (p > .02) { x.strokeStyle = c(p > .9 && q > 3 ? C.hot : C.a, .15 + .85 * p); x.lineWidth = (big ? 1.4 : 1) + p * (big ? 2.4 : 1.8) * (q > 1 ? 1 : .3); x.stroke(); } });
      P.forEach((_, i) => { x.beginPath(); x.arc(X(i), Y(i), big ? 2.4 : 1.8, 0, TAU); x.fillStyle = c(C.hi, .5); x.fill(); });
      term.forEach((i, k) => { const hit = q > 0 && q < 6 && tests[s].includes(k), u = q - s; x.beginPath(); x.arc(X(i), Y(i), big ? 5 : 3.8, 0, TAU); x.fillStyle = c(C.bg); x.fill(); x.strokeStyle = c(hit ? C.hot : C.hi, hit ? 1 : .6); x.lineWidth = 1.5; x.stroke(); if (hit) { x.beginPath(); x.arc(X(i), Y(i), (big ? 5 : 4) + u * (big ? 18 : 12), 0, TAU); x.strokeStyle = c(C.hot, .7 * (1 - u)); x.stroke(); } });
      const [a, b] = E[f.k], found = ss(6, 6.5, (T - .8) / 1.05); if (found) { const px = (X(a) + X(b)) / 2, py = (Y(a) + Y(b)) / 2; x.beginPath(); x.arc(px, py, (big ? 20 : 14) + (1 - found) * 22, 0, TAU); x.strokeStyle = c(C.hot, found); x.lineWidth = 1.6; x.stroke(); }
      x.globalAlpha = 1;
    } };
  }

  const KINDS = { field, surrogate, bode, rhythm, network }, live = new Set(), calm = matchMedia('(prefers-reduced-motion: reduce)');
  const read = d => { const s = getComputedStyle(d.cv), g = k => s.getPropertyValue(k).trim(); d.C = { a: g('--accent-rgb'), hot: g('--hot-rgb'), hi: g('--text-rgb'), bg: g('--ground-rgb') }; };
  const paint = d => { const w = d.cv.clientWidth, h = d.cv.clientHeight, r = Math.min(2, devicePixelRatio || 1); if (!w) return; if (d.cv.width !== Math.round(w * r) || d.cv.height !== Math.round(h * r)) { d.cv.width = Math.round(w * r); d.cv.height = Math.round(h * r); } const x = d.cv.getContext('2d'); x.setTransform(r, 0, 0, r, 0, 0); x.clearRect(0, 0, w, h); d.g.draw(x, w, h, d.C, d.big); };
  const run = (d, s) => { for (let k = Math.round(s * 60); k > 0; k--) d.g.step(1 / 60); };
  function mount(cv, kind, { big = false, playing = true } = {}) {
    const d = { cv, big, g: KINDS[kind](), playing, seen: false, play(on) { if (on && !d.playing) d.g.reset(); d.playing = on; if (!on) { d.g.reset(); run(d, d.g.still); paint(d); } }, stop() { d.playing = false; }, colours() { read(d); paint(d); } };
    read(d); if (!playing || calm.matches) { run(d, d.g.still); d.playing = false; } live.add(d);
    new IntersectionObserver(e => { d.seen = e[0].isIntersecting; if (d.seen) paint(d); }).observe(cv); new ResizeObserver(() => paint(d)).observe(cv);
    return d;
  }
  let last = 0; (function loop(ms) { requestAnimationFrame(loop); const dt = Math.min(.05, (ms - last) / 1000 || 0); last = ms; live.forEach(d => { if (!d.cv.isConnected) return live.delete(d); if (d.playing && d.seen && !calm.matches) { d.left = (d.left || 0) + dt; while (d.left > 1 / 60) { d.g.step(1 / 60); d.left -= 1 / 60; } paint(d); } }); })(0);
  window.Drawings = { mount };
  addEventListener('themechange', () => live.forEach(d => d.colours()));

  // ── where they stand on the page: every canvas with data-drawing ──
  document.querySelectorAll('.research-fig [data-drawing]').forEach(c => mount(c, c.dataset.drawing, { big: true }));
  // in the corners one small drawing moves at a time, clockwise; pointing at a corner plays the large one on its card
  const nodes = [...document.querySelectorAll('.t-node')], minis = nodes.map(n => mount(n.querySelector('.t-mini'), n.querySelector('.t-mini').dataset.drawing, { playing: false }));
  nodes.forEach(n => {
    const cv = n.querySelector('.t-card-img'), card = mount(cv, cv.dataset.drawing, { big: true, playing: false });
    const open = () => card.play(true), shut = () => { if (!n.matches(':hover,:focus-visible')) card.play(false); };
    n.addEventListener('mouseenter', open); n.addEventListener('focus', open); n.addEventListener('mouseleave', shut); n.addEventListener('blur', shut);
  });
  const order = [0, 2, 3, 1]; let turn = -1;
  const next = () => { turn = (turn + 1) % 4; nodes.forEach((n, i) => { const on = i === order[turn]; n.classList.toggle('now', on); minis[i].play(on); }); };
  if (nodes.length) { next(); setInterval(next, 9000); }
})();
