// The picture beside the manifesto.
(() => {
  const ss = (a, b, x) => {
    x = Math.min(1, Math.max(0, (x - a) / (b - a)));
    return x * x * (3 - 2 * x);
  };
  const calm = matchMedia('(prefers-reduced-motion: reduce)');

  // ── the state of a physical system: the approximation knows it at a few points, the system is the whole wave ──
  const cv = document.querySelector('#box');
  if (!cv) return;
  const x = cv.getContext('2d'),
    sec = document.querySelector('#manifesto');
  let bf = 0,
    open = 0,
    ink = '',
    was = '';
  const height = (u, v, t) =>
    0.62 * Math.exp(-5 * (u - 0.55 * Math.sin(1.7 * v + 0.5 * t)) ** 2) * (1 - 0.35 * v) +
    0.2 * Math.sin(6.5 * u - 2 * v + 1.1 * t) -
    0.25;
  function box(ms) {
    if (!calm.matches) bf = requestAnimationFrame(box);
    const w = cv.clientWidth,
      h = cv.clientHeight,
      r = Math.min(2, devicePixelRatio || 1);
    if (cv.width !== Math.round(w * r)) {
      cv.width = Math.round(w * r);
      cv.height = Math.round(h * r);
    }
    x.setTransform(r, 0, 0, r, 0, 0);
    x.clearRect(0, 0, w, h);
    if (was !== theme.accent) {
      was = theme.accent;
      ink = getComputedStyle(cv).getPropertyValue('--hot-rgb').trim();
    }
    const b = cv.getBoundingClientRect(),
      seen = calm.matches ? 1 : ss(0.3, 0.66, (innerHeight - b.top) / (innerHeight + b.height));
    open = calm.matches ? 1 : open + (seen - open) * 0.06;
    const T = ms / 1000,
      a = 0.62 + 0.12 * Math.sin(T * 0.22),
      S = Math.min(w, h) * 0.272,
      ca = Math.cos(a),
      sa = Math.sin(a),
      ce = Math.cos(0.5),
      se = Math.sin(0.5);
    // a point in space, time and value, seen from slightly above
    const pr = (X, Y, Z) => {
      const p = X * ca - Y * sa,
        q = X * sa + Y * ca,
        z = q * ce - Z * se,
        k = 6 / (6 + z);
      return [w / 2 + p * S * k, h * (w < 300 ? 0.395 : 0.42) - (Z * ce + q * se) * S * k];
    };
    const poly = (P, alpha, lw) => {
      x.beginPath();
      P.forEach((q, i) => x[i ? 'lineTo' : 'moveTo'](q[0], q[1]));
      x.strokeStyle = `rgba(${theme.accent},${alpha})`;
      x.lineWidth = lw;
      x.stroke();
    };
    const Z = (u, v) => 1.25 * height(u, v, T),
      F = -1.05,
      n = 4;
    poly(
      [
        [-1, -1],
        [1, -1],
        [1, 1],
        [-1, 1],
        [-1, -1],
      ].map(q => pr(q[0], q[1], F)),
      0.4,
      1,
    );
    for (let j = n; j >= 0; j--)
      for (let i = 0; i <= n; i++) {
        const u = -1 + (2 * i) / n,
          v = -1 + (2 * j) / n;
        poly([pr(u, v, F), pr(u, v, Z(u, v))], 0.34 - 0.22 * open, 1);
      }
    if (open > 0.01)
      for (let j = 0; j <= 24; j++) {
        const v = 1 - j / 12,
          P = [];
        for (let i = 0; i <= 60; i++) {
          const u = -1 + i / 30;
          P.push(pr(u, v, Z(u, v)));
        }
        poly(P, open * (0.25 + (0.65 * j) / 24), 1.2);
      }
    for (let j = n; j >= 0; j--)
      for (let i = 0; i <= n; i++) {
        const u = -1 + (2 * i) / n,
          v = -1 + (2 * j) / n,
          q = pr(u, v, Z(u, v));
        x.beginPath();
        x.arc(q[0], q[1], w < 300 ? 2.6 : 3.2, 0, 7);
        x.fillStyle = `rgba(${ink},1)`;
        x.fill();
      }
    const s = pr(0, -1.36, F),
      t = pr(-1.36, 0, F),
      y = h - 7,
      z = w < 300 ? 12 : 13;
    x.font = `500 11px ${theme.font}`;
    x.textAlign = 'center';
    x.fillStyle = `rgba(${theme.accent},.8)`;
    x.fillText(words('space', 'ruimte'), s[0], s[1] + 4);
    x.fillText(words('time', 'tijd'), t[0], t[1] + 4);
    // what is what: the points are the approximation, the wave is the system
    x.font = `500 ${z}px ${theme.font}`;
    x.textAlign = 'left';
    const L = x.measureText(words('approximation', 'benadering')).width + 14,
      R = x.measureText(words('system', 'systeem')).width + 26,
      l = (w - L - R - 22) / 2;
    x.beginPath();
    x.arc(l + 4, y - 4, 3.2, 0, 7);
    x.fillStyle = `rgba(${ink},1)`;
    x.fill();
    x.fillText(words('approximation', 'benadering'), l + 14, y);
    x.beginPath();
    for (let i = 0; i <= 18; i++) x[i ? 'lineTo' : 'moveTo'](l + L + 22 + i, y - 4 - 3 * Math.sin((i / 18) * 6.283));
    x.strokeStyle = x.fillStyle = `rgba(${theme.accent},1)`;
    x.lineWidth = 1.8;
    x.stroke();
    x.fillText(words('system', 'systeem'), l + L + 22 + 26, y);
  }
  addEventListener('themechange', () => {
    if (calm.matches) requestAnimationFrame(box);
  });
  new IntersectionObserver(e => {
    if (e[0].isIntersecting) {
      if (!bf) bf = requestAnimationFrame(box);
    } else {
      cancelAnimationFrame(bf);
      bf = 0;
    }
  }).observe(sec);
})();
