// Surrogate modeling: the card in the opening, and the drawing in which the visitor adds measurements.
(() => {
  const { TAU, clamp, ss, mix, c, $, line, area, disc, label, rng, gauss, solve } = Drawings;

  // The same few samples, twice: a black box guesses between them, a model that knows the physics does not.
  Drawings.figure('surrogate', () => {
    const M = 90,
      L = 9,
      xs = [0.13, 0.47, 0.82, 0.3],
      runs = [7, 12, 40].map(seed => {
        const r = rng(seed),
          a = [0.75, 0.55, 0.42, 0.3].map(s => s * (r() < 0.5 ? -1 : 1) * (0.75 + 0.5 * r())),
          f = u => a.reduce((s, q, k) => s + q * Math.sin((k + 1) * Math.PI * u), 0);
        const y = xs.map(u => f(u) + 0.02 * gauss(r)),
          fit = (kern, n) => {
            const X = xs.slice(0, n),
              A = X.map((p, i) => X.map((q, j) => kern(p, q) + (i === j ? 0.0008 : 0))),
              al = n ? solve(A, y.slice(0, n)) : [];
            return Array.from({ length: M + 1 }, (_, i) => {
              const u = i / M,
                kv = X.map(q => kern(u, q)),
                b = n ? solve(A, kv) : [];
              return [
                kv.reduce((s, q, j) => s + q * al[j], 0),
                2 * Math.sqrt(Math.max(0, kern(u, u) - kv.reduce((s, q, j) => s + q * b[j], 0))),
              ];
            });
          };
        const phys = (p, q) =>
            [0.6, 0.34, 0.2, 0.1].reduce(
              (s, w, k) => s + w * Math.sin((k + 1) * Math.PI * p) * Math.sin((k + 1) * Math.PI * q),
              0,
            ),
          box = (p, q) => 0.7 * Math.exp(-(((p - q) / 0.075) ** 2) / 2);
        return {
          f,
          y,
          phys: Array.from({ length: 5 }, (_, n) => fit(phys, n)),
          box: Array.from({ length: 5 }, (_, n) => fit(box, n)),
        };
      });
    let t = 0;
    return {
      L,
      still: 6,
      step(dt) {
        t += dt;
      },
      reset() {
        t = 0;
      },
      draw(x, w, h, C, big) {
        const R = runs[Math.floor(t / L) % runs.length],
          T = t % L,
          gone = 1 - ss(8.3, 8.95, T),
          q = clamp((T - 0.6) / 1.15, 0, 4),
          n = Math.floor(q),
          m = ss(0.25, 0.8, q - n);
        const X = u => w * (0.04 + 0.92 * u),
          Y = v => h * 0.53 - v * h * 0.235,
          mix = k =>
            R[k][n].map((p, i) => {
              const s = R[k][Math.min(4, n + 1)][i];
              return [p[0] + (s[0] - p[0]) * m, p[1] + (s[1] - p[1]) * m];
            });
        const P = mix('phys'),
          B = mix('box'),
          line = (pts, col, lw, dash = []) => {
            x.setLineDash(dash);
            x.beginPath();
            pts.forEach((p, i) => x[i ? 'lineTo' : 'moveTo'](X(i / M), Y(p)));
            x.strokeStyle = col;
            x.lineWidth = lw;
            x.stroke();
            x.setLineDash([]);
          };
        x.globalAlpha = gone;
        x.lineJoin = 'round';
        x.beginPath();
        P.forEach((p, i) => x[i ? 'lineTo' : 'moveTo'](X(i / M), Y(p[0] + p[1])));
        for (let i = M; i >= 0; i--) x.lineTo(X(i / M), Y(P[i][0] - P[i][1]));
        x.closePath();
        x.fillStyle = c(C.a, 0.2);
        x.fill();
        line(
          P.map((_, i) => R.f(i / M)),
          c(C.hi, 0.55),
          big ? 1.6 : 1.2,
          [1.5, 4],
        );
        line(
          B.map(p => p[0]),
          c(C.hi, 0.5),
          big ? 1.3 : 1,
        );
        line(
          P.map(p => p[0]),
          c(C.a),
          big ? 2.6 : 2,
        );
        for (let i = 0; i < 4; i++) {
          const k = ss(i - 0.15, i + 0.25, q);
          if (k) {
            x.beginPath();
            x.arc(X(xs[i]), Y(R.y[i]) - (1 - k) * h * 0.3, big ? 3.8 : 2.8, 0, TAU);
            x.fillStyle = c(C.hot, k);
            x.fill();
          }
        }
        if (big) {
          label(x, words('physics-guided', 'met fysica'), 10, 18, c(C.a));
          label(x, words('black box', 'zonder fysica'), w - words(82, 104), 18, c(C.hi, 0.65), 'right');
          label(x, words('true system', 'werkelijk systeem'), w - 10, 18, c(C.hi, 0.45), 'right');
        }
        x.globalAlpha = 1;
      },
    };
  });

  // ── surrogate modeling: Gaussian process regression with two kernels, on the measurements that the visitor adds ──
  Drawings.live('fit', d => {
    const M = 180,
      sys = [
        [0.7, -0.52, 0.34, -0.2],
        [0.42, 0.62, -0.36, 0.2],
        [-0.6, 0.44, 0.4, 0.16],
      ],
      out = { p: $('[data-out=physics]'), b: $('[data-out=box]') },
      P = [0.6, 0.34, 0.2, 0.1];
    const K = {
      p: (p, q) => P.reduce((s, w, k) => s + w * Math.sin((k + 1) * Math.PI * p) * Math.sin((k + 1) * Math.PI * q), 0),
      b: (p, q) => 0.6 * Math.exp(-(((p - q) / 0.1) ** 2) / 2),
    };
    let n = 0,
      X,
      now,
      to,
      m,
      t,
      own = false,
      fresh = 0;
    const f = u => sys[n].reduce((s, q, k) => s + q * Math.sin((k + 1) * Math.PI * u), 0);
    const fit = k => {
      const A = X.map((p, i) => X.map((q, j) => K[k](p, q) + (i === j ? 5e-4 : 0))),
        al = X.length ? solve(A, X.map(f)) : [];
      return Array.from({ length: M + 1 }, (_, i) => {
        const u = i / M,
          v = X.map(q => K[k](u, q)),
          g = X.length ? solve(A, v) : [];
        return [
          v.reduce((s, q, j) => s + q * al[j], 0),
          2 * Math.sqrt(Math.max(0, K[k](u, u) - v.reduce((s, q, j) => s + q * g[j], 0))),
        ];
      });
    };
    const err = g => Math.sqrt(g.reduce((s, q, i) => s + (q[0] - f(i / M)) ** 2, 0) / (M + 1)).toFixed(2).replace('.', words('.', ','));
    const update = () => {
      now = to;
      to = { p: fit('p'), b: fit('b') };
      now ||= to;
      m = 0;
      if (out.p) {
        out.p.textContent = err(to.p);
        out.b.textContent = err(to.b);
      }
    };
    const add = u => {
      u = clamp(u, 0.02, 0.98);
      if (X.length > 11 || X.some(q => Math.abs(q - u) < 0.012)) return;
      X.push(u);
      fresh = 0;
      update();
    };
    const widest = () => {
      let b = 0,
        at = 0.5;
      to.p.forEach((q, i) => {
        const s = q[1] + 0.3 * to.b[i][1];
        if (s > b + 1e-6) {
          b = s;
          at = i / M;
        }
      });
      return at;
    };
    const reset = k => {
      n = k % sys.length;
      X = [0.2, 0.52];
      t = 0;
      to = now = null;
      update();
      m = 1;
    };
    reset(0);
    $('[data-act=add]')?.addEventListener('click', () => {
      own = true;
      add(widest());
      d.paint();
    });
    $('[data-act=again]')?.addEventListener('click', () => {
      own = true;
      reset(n + 1);
      d.paint();
    });
    return {
      still() {
        m = 1;
      },
      step(dt) {
        m = Math.min(1, m + dt / 0.55);
        t += dt;
        fresh += dt;
        if (!own) {
          if (t > 2.6 && X.length < 6) {
            add(widest());
            t = 0;
          }
          if (t > 6) reset(n + 1);
        }
      },
      tap(px, py, w) {
        own = true;
        add((px / w - 0.04) / 0.92);
      },
      draw(x, w, h, C) {
        const e = 1 - (1 - m) ** 3,
          XX = u => w * (0.04 + 0.92 * u),
          Y = v => h * 0.56 - v * h * 0.25,
          g = k => to[k].map((q, i) => [mix(now[k][i][0], q[0], e), mix(now[k][i][1], q[1], e)]),
          p = g('p'),
          b = g('b');
        area(
          x,
          [...p.map((q, i) => [XX(i / M), Y(q[0] + q[1])]), ...p.map((q, i) => [XX(i / M), Y(q[0] - q[1])]).reverse()],
          c(C.a, 0.16),
        );
        line(
          x,
          [
            [XX(0), Y(0)],
            [XX(1), Y(0)],
          ],
          c(C.hi, 0.16),
          1,
        );
        line(
          x,
          p.map((_, i) => [XX(i / M), Y(f(i / M))]),
          c(C.hi, 0.8),
          1.6,
          [2, 6],
        );
        line(
          x,
          b.map((q, i) => [XX(i / M), Y(q[0])]),
          c(C.hi, 0.38),
          1.8,
        );
        line(
          x,
          p.map((q, i) => [XX(i / M), Y(q[0])]),
          c(C.a),
          w < 600 ? 2.6 : 3.4,
        );
        X.forEach((u, i) => {
          const l = i === X.length - 1 ? Math.max(0, 1 - fresh / 0.5) : 0,
            y = Y(f(u));
          line(
            x,
            [
              [XX(u), y],
              [XX(u), h * 0.97],
            ],
            c(C.a, 0.28),
            1,
          );
          disc(x, XX(u), y - l * l * h * 0.2, 6, c(C.bg));
          disc(x, XX(u), y - l * l * h * 0.2, 4.4, c(C.hot));
        });
      },
    };
  });
})();
