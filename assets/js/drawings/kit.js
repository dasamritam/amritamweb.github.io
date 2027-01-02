// Tools that all drawings share: small helpers, the clock that runs them, and the two ways to put a drawing on the page.
//   Drawings.figure(kind, make)  a figure that repeats after some seconds, on <canvas data-drawing="kind">
//   Drawings.live(name, make)    the wide drawing of a block, which may answer to the visitor, on <canvas data-form="name">
// Every drawing takes its colors from the page, so it follows the switch between light and dark.
const Drawings = (() => {
  const TAU = Math.PI * 2,
    calm = matchMedia('(prefers-reduced-motion: reduce)'),
    clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
  const ss = (a, b, v) => {
      v = clamp((v - a) / (b - a));
      return v * v * (3 - 2 * v);
    },
    mix = (a, b, m) => a + (b - a) * m,
    fr = v => v - Math.floor(v);
  const c = (rgb, a = 1) => `rgba(${rgb},${a})`,
    $ = s => document.querySelector(s);
  const trace = (x, p, shut) => {
    x.beginPath();
    p.forEach((q, i) => x[i ? 'lineTo' : 'moveTo'](q[0], q[1]));
    if (shut) x.closePath();
  };
  const line = (x, p, col, lw = 1.5, dash) => {
    if (dash) x.setLineDash(dash);
    trace(x, p);
    x.strokeStyle = col;
    x.lineWidth = lw;
    x.stroke();
    if (dash) x.setLineDash([]);
  };
  const area = (x, p, fill, edge, lw = 1) => {
    trace(x, p, 1);
    if (fill) {
      x.fillStyle = fill;
      x.fill();
    }
    if (edge) {
      x.strokeStyle = edge;
      x.lineWidth = lw;
      x.stroke();
    }
  };
  const disc = (x, X, Y, r, col) => {
    x.beginPath();
    x.arc(X, Y, Math.max(0, r), 0, TAU);
    x.fillStyle = col;
    x.fill();
  };
  const say = (x, s, X, Y, col, al = 'left', size = 13, wt = 500) => {
    x.font = `${wt} ${size}px Inter, system-ui, sans-serif`;
    x.textAlign = al;
    x.fillStyle = col;
    x.fillText(s, X, Y);
  };
  const rng = s => () => {
    s |= 0;
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const gauss = r => Math.sqrt(-2 * Math.log(r() + 1e-9)) * Math.cos(TAU * r());
  const label = (x, s, X, Y, col, align = 'left') => {
    x.font = '500 11px Inter, system-ui, sans-serif';
    x.textAlign = align;
    x.fillStyle = col;
    x.fillText(s, X, Y);
  };
  // solve A x = b for a small dense system
  const solve = (A, b) => {
    A = A.map((r, i) => [...r, b[i]]);
    const n = A.length;
    for (let i = 0; i < n; i++) {
      let p = i;
      for (let j = i + 1; j < n; j++) if (Math.abs(A[j][i]) > Math.abs(A[p][i])) p = j;
      [A[i], A[p]] = [A[p], A[i]];
      for (let j = 0; j < n; j++)
        if (j !== i) {
          const f = A[j][i] / A[i][i];
          if (f) for (let k = i; k <= n; k++) A[j][k] -= f * A[i][k];
        }
    }
    return A.map((r, i) => r[n] / r[i]);
  };
  // a figure that only depends on its time t; k is its scale
  const clock = (L, still, draw) => () => {
    let t = 0;
    return {
      L,
      still,
      step(d) {
        t += d;
      },
      reset() {
        t = 0;
      },
      draw(x, w, h, C, big) {
        x.lineCap = x.lineJoin = 'round';
        draw(x, w, h, C, t, Math.min(w / 360, h / 240), big);
      },
    };
  };

  // ── figures that repeat ──
  const kinds = {},
    figures = new Set();
  const colors = cv => {
    const s = getComputedStyle(cv),
      g = k => s.getPropertyValue(k).trim();
    return {
      a: g('--accent-rgb'),
      hot: g('--hot-rgb'),
      hi: g('--text-rgb'),
      bg: g('--ground-rgb'),
      dark: +g('--ground-rgb').split(',')[0] < 128,
    };
  };
  const paintFigure = d => {
    const w = d.cv.clientWidth,
      h = d.cv.clientHeight,
      r = Math.min(2, devicePixelRatio || 1);
    if (!w) return;
    if (d.cv.width !== Math.round(w * r) || d.cv.height !== Math.round(h * r)) {
      d.cv.width = Math.round(w * r);
      d.cv.height = Math.round(h * r);
    }
    const x = d.cv.getContext('2d');
    x.setTransform(r, 0, 0, r, 0, 0);
    x.clearRect(0, 0, w, h);
    d.g.draw(x, w, h, d.C, d.big);
  };
  const run = (d, s) => {
    for (let k = Math.round(s * 60); k > 0; k--) d.g.step(1 / 60);
  };
  function mount(cv, kind, { playing = true } = {}) {
    const d = {
      cv,
      big: true,
      g: kinds[kind](),
      playing,
      seen: false,
      play(on) {
        if (on && !d.playing) d.g.reset();
        d.playing = on;
        if (!on) {
          d.g.reset();
          run(d, d.g.still);
          paintFigure(d);
        }
      },
    };
    d.C = colors(cv);
    if (!playing || calm.matches) {
      run(d, d.g.still);
      d.playing = false;
    }
    figures.add(d);
    new IntersectionObserver(e => {
      d.seen = e.at(-1).isIntersecting;
      if (d.seen) paintFigure(d);
    }).observe(cv);
    new ResizeObserver(() => paintFigure(d)).observe(cv);
    return d;
  }
  function figure(kind, make) {
    kinds[kind] = make;
    document.querySelectorAll(`.research-fig [data-drawing="${kind}"]`).forEach(cv => mount(cv, kind));
  }

  // ── the wide drawings of the blocks ──
  const wide = [];
  const paint = d => {
    const w = d.cv.clientWidth,
      h = d.cv.clientHeight,
      r = Math.min(2, devicePixelRatio || 1);
    if (!w) return;
    if (d.w !== w || d.h !== h) {
      d.w = w;
      d.h = h;
      d.cv.width = Math.round(w * r);
      d.cv.height = Math.round(h * r);
      d.s.size?.(w, h);
    }
    const x = d.cv.getContext('2d');
    x.setTransform(r, 0, 0, r, 0, 0);
    x.clearRect(0, 0, w, h);
    x.lineCap = x.lineJoin = 'round';
    d.s.draw(x, w, h, d.C);
  };
  function live(name, make) {
    const cv = $(`canvas[data-form="${name}"]`);
    if (!cv) return;
    const d = { cv, w: 0, h: 0, seen: false };
    d.paint = () => paint(d);
    d.C = colors(cv);
    d.s = make(d);
    wide.push(d);
    if (calm.matches) d.s.still?.();
    new IntersectionObserver(
      e => {
        d.seen = e.at(-1).isIntersecting;
        if (d.seen) paint(d);
      },
      { rootMargin: '80px' },
    ).observe(cv);
    new ResizeObserver(() => paint(d)).observe(cv);
    if (d.s.tap) {
      cv.style.cursor = 'pointer';
      cv.addEventListener('click', e => {
        const b = cv.getBoundingClientRect();
        d.s.tap(e.clientX - b.left, e.clientY - b.top, b.width, b.height);
        if (calm.matches) d.s.still?.();
        paint(d);
      });
    }
  }

  // ── one clock for all; only what is on the screen moves ──
  let last = 0;
  (function loop(ms) {
    requestAnimationFrame(loop);
    const dt = Math.min(0.05, (ms - last) / 1000 || 0);
    last = ms;
    if (calm.matches) return;
    figures.forEach(d => {
      if (d.playing && d.seen) {
        d.left = (d.left || 0) + dt;
        while (d.left > 1 / 60) {
          d.g.step(1 / 60);
          d.left -= 1 / 60;
        }
        paintFigure(d);
      }
    });
    wide.forEach(d => {
      if (d.seen) {
        d.s.step(dt);
        paint(d);
      }
    });
  })(0);
  addEventListener('themechange', () => {
    figures.forEach(d => {
      d.C = colors(d.cv);
      paintFigure(d);
    });
    wide.forEach(d => {
      d.C = colors(d.cv);
      d.s.theme?.();
      if (d.w) paint(d);
    });
  });

  return {
    figure,
    live,
    mount,
    calm,
    TAU,
    clamp,
    ss,
    mix,
    fr,
    c,
    $,
    trace,
    line,
    area,
    disc,
    say,
    label,
    rng,
    gauss,
    solve,
    clock,
  };
})();
