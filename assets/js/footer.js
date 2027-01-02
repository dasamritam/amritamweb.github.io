// The footer: the state of a distributed system, each line a later moment. It is disturbed at the back and at rest at the front.
// Damped wave equation on an interval with fixed ends, solved with 48 modes; a click on the surface disturbs it at that place.
(() => {
  const box = document.querySelector('.foot-state'),
    c = box.querySelector('canvas'),
    calm = matchMedia('(prefers-reduced-motion: reduce)'),
    N = 48,
    M = 240,
    ROWS = 16,
    DT = 0.234;
  let g,
    W = 0,
    H = 0,
    gap = 5, // between two lines
    top = 50, // first line
    A = 44, // height of the waves
    rows = [],
    now = 0,
    t0 = null,
    raf = 0,
    seen = false;
  const disturb = list => {
    const start = u => list.reduce((y, [at, width, k]) => y + k * Math.exp(-(((u - at) / width) ** 2)), 0),
      q = Array.from({ length: N }, (_, n) => {
        let s = 0;
        for (let i = 1; i < 300; i++) s += start(i / 300) * Math.sin(((n + 1) * Math.PI * i) / 300);
        return s / 150;
      });
    const state = (u, t) =>
      q.reduce((y, a, n) => {
        const k = (n + 1) * Math.PI;
        return y + a * Math.sin(k * u) * Math.cos(0.42 * k * t) * Math.exp(-(0.62 + 0.0004 * k * k) * t);
      }, 0);
    rows = Array.from({ length: ROWS }, (_, j) => Float32Array.from({ length: M + 1 }, (_, i) => state(i / M, j * DT)));
  };
  const paint = () => {
    if (!g) return;
    const css = getComputedStyle(box),
      rgb = k => css.getPropertyValue(k).split(',').map(Number),
      a = rgb('--accent-rgb'),
      b = rgb('--second-rgb'),
      ink = g.createLinearGradient(0, 0, W, 0);
    for (let i = 0; i <= 8; i++)
      ink.addColorStop(0.34 + 0.04 * i, `rgb(${a.map((x, k) => Math.round(x + ((b[k] - x) * i) / 8))})`); // theory on the left, applications on the right
    g.clearRect(0, 0, W, H);
    g.strokeStyle = ink;
    g.fillStyle = css.getPropertyValue('--ground');
    for (let j = 0; j < ROWS && now > j; j++) {
      const on = Math.min(1, now - j),
        s = 0.74 + (0.26 * j) / (ROWS - 1),
        y0 = top + gap * j,
        x0 = W / 2 - W * (0.51 + (0.1 * j) / (ROWS - 1)), // every line runs over both edges of the page
        x1 = W - x0,
        line = () => {
          g.beginPath();
          rows[j].forEach((v, i) => g.lineTo(x0 + ((x1 - x0) * i) / M, y0 - A * s * v * on));
        };
      line();
      g.lineTo(x1, y0 + gap * 2);
      g.lineTo(x0, y0 + gap * 2);
      g.globalAlpha = 1;
      g.fill();
      line();
      g.globalAlpha = 0.35 + (0.65 * j) / (ROWS - 1);
      g.lineWidth = j === ROWS - 1 ? 2.4 : 1.3;
      g.stroke();
    }
    g.globalAlpha = 1;
  };
  const step = t => {
    t0 ??= t;
    now = Math.min(ROWS, ((t - t0) / 2700) * ROWS);
    paint();
    raf = now < ROWS ? requestAnimationFrame(step) : 0;
  };
  const play = () => {
    cancelAnimationFrame(raf);
    t0 = null;
    if (calm.matches) {
      now = ROWS;
      paint();
    } else raf = requestAnimationFrame(step);
  };
  const size = () => {
    const w = box.clientWidth;
    if (!w || w === W) return;
    const small = innerWidth < 760,
      d = Math.min(2, devicePixelRatio || 1);
    W = w;
    gap = small ? 4.4 : 5;
    top = small ? 38 : 50;
    A = small ? 33 : 44;
    H = small ? 166 : 187;
    c.width = W * d;
    c.height = H * d;
    g = c.getContext('2d');
    g.setTransform(d, 0, 0, d, 0, 0);
    paint();
  };
  disturb([
    [0.3, 0.045, 1.25],
    [0.68, 0.07, 0.8],
  ]);
  new ResizeObserver(size).observe(box);
  new MutationObserver(paint).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  new IntersectionObserver(
    e => {
      if (!seen && e.at(-1).isIntersecting) {
        seen = true;
        play();
      }
    },
    { threshold: 0.25 },
  ).observe(box);
  box.addEventListener('click', e => {
    if (e.target.closest('a')) return;
    const r = box.getBoundingClientRect();
    disturb([[Math.min(0.95, Math.max(0.05, 0.5 + ((e.clientX - r.left) / r.width - 0.5) / 1.02)), 0.05, 1.4]]);
    play();
  });
})();
