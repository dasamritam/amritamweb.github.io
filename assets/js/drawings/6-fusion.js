// Transport phenomena in fusion reactors: a tokamak cut open.
(() => {
  const { TAU, clamp, mix, fr, c, $, line, area, disc, say } = Drawings;

  // ── fusion: a tokamak cut open. The pulse in the cut solves the radial heat equation with a coefficient that varies in space ──
  Drawings.live('torus', d => {
    const A = 0.37,
      KA = 1.6,
      DE = 0.35,
      EL = 0.36,
      F1 = -0.24,
      F2 = Math.PI * 2 - 1.36,
      NR = 44,
      U = new Float64Array(NR + 1),
      dep = 0.34;
    let bg,
      geo,
      t = 0,
      Hm = 0,
      sm;
    const P = (r, th, f) => {
      const q = 1 + A * r * Math.cos(th + DE * Math.sin(th)),
        z = KA * A * r * Math.sin(th),
        Y = q * Math.sin(f);
      return [
        geo.x + geo.s * q * Math.cos(f),
        geo.y - geo.s * (z * Math.cos(EL) + Y * Math.sin(EL)),
        Y * Math.cos(EL) - z * Math.sin(EL),
      ];
    };
    const ring = (r, f, n = 60) => Array.from({ length: n }, (_, i) => P(r, (i / n) * TAU, f));
    const on = () => t % 6 < 2.4;
    const heat = dt => {
      const k = 0.1,
        h = 1 / NR,
        n = Math.max(1, Math.ceil((dt * k * 3.2) / (h * h) / 0.4)),
        q = dt / n;
      for (let m = 0; m < n; m++) {
        const V = U.slice();
        for (let i = 0; i < NR; i++) {
          const r = i * h,
            a = r + h / 2,
            b = Math.max(0, r - h / 2),
            ca = k * (0.35 + 2.6 * a * a),
            cb = k * (0.35 + 2.6 * b * b);
          U[i] =
            V[i] +
            q *
              ((i
                ? (a * ca * (V[i + 1] - V[i]) - b * cb * (V[i] - V[i - 1])) / (r * h * h)
                : (4 * ca * (V[1] - V[0])) / (h * h)) +
                (on() ? 3.4 * Math.exp(-(((r - dep) / 0.07) ** 2)) : 0));
        }
        U[NR] = 0;
      }
      Hm += dt * ((on() ? 1 : 0) - Hm) * 0.9;
    };
    const back = (w, h, C) => {
      const r = Math.min(2, devicePixelRatio || 1);
      bg = document.createElement('canvas');
      bg.width = w * r;
      bg.height = h * r;
      const x = bg.getContext('2d');
      x.setTransform(r, 0, 0, r, 0, 0);
      x.lineJoin = 'round';
      const Q = [],
        nf = 34,
        nt = 26;
      for (let i = 0; i < nf; i++)
        for (let j = 0; j < nt; j++) {
          const a = mix(F1, F2, i / nf),
            b = mix(F1, F2, (i + 1) / nf),
            p = (j / nt) * TAU,
            q = ((j + 1) / nt) * TAU,
            g = [P(1, p, a), P(1, p, b), P(1, q, b), P(1, q, a)];
          Q.push([g.reduce((s, v) => s + v[2], 0) / 4, g]);
        }
      const zs = Q.map(q => q[0]),
        z0 = Math.min(...zs),
        z1 = Math.max(...zs);
      Q.sort((p, q) => q[0] - p[0]).forEach(([z, g]) => {
        const n = 1 - (z - z0) / (z1 - z0);
        area(x, g, c(C.bg), null);
        area(x, g, c(C.a, 0.03 + 0.1 * n), c(C.a, 0.1 + 0.42 * n), 1);
      });
    };
    return {
      theme() {
        bg = null;
      },
      size(w, h) {
        sm = w < 900;
        geo = sm
          ? { x: w * 0.02, y: h * 0.5, s: Math.min(w * 0.5, h * 0.66) }
          : { x: w * 0.1, y: h * 0.5, s: Math.min(w * 0.3, h * 0.68) };
        bg = null;
      },
      still() {
        t = 0;
        for (let i = 0; i < 100; i++) heat(0.02);
        t = 2;
      },
      step(dt) {
        t += dt;
        heat(dt);
      },
      draw(x, w, h, C) {
        if (!bg) back(w, h, C);
        x.drawImage(bg, 0, 0, w, h);
        area(x, ring(1, F1), c(C.bg), c(C.a), 2);
        const n = 22;
        for (let i = n; i > 0; i--) {
          const r = i / n,
            v = clamp(U[Math.round((r - 0.5 / n) * NR)] * 1.15);
          area(x, ring(r, F1), c(C.a, 0.035 + 0.3 * v), i % 3 ? null : c(C.a, 0.35), 1);
          if (v > 0.45) line(x, [...ring(r, F1), P(r, 0, F1)], c(C.hot, (v - 0.45) * 1.1), 1.6);
        }
        // the beam: down from the top of the page, over the mirror, into the plasma
        const ta = 1.02 + 0.1 * Hm,
          q = P(dep, ta, F1),
          m = sm ? [w * 0.86, h * 0.2] : [w * 0.452, h * 0.17],
          s = [m[0] - (sm ? 6 : 14), -10],
          b = on() ? 1 : 0.16,
          W = sm ? 7 : 12,
          un = (p, r) => {
            const l = Math.hypot(r[0] - p[0], r[1] - p[1]);
            return [(r[0] - p[0]) / l, (r[1] - p[1]) / l];
          };
        const beam = (p, r, w0, w1) => {
          const [ux, uy] = un(p, r);
          area(
            x,
            [
              [p[0] - uy * w0, p[1] + ux * w0],
              [r[0] - uy * w1, r[1] + ux * w1],
              [r[0] + uy * w1, r[1] - ux * w1],
              [p[0] + uy * w0, p[1] - ux * w0],
            ],
            c(C.hot, 0.3 * b),
            null,
          );
          line(x, [p, r], c(C.hot, 0.9 * b), 1.4);
        };
        beam(s, m, W, W);
        beam(m, q, W, 2.5);
        if (on())
          for (let i = 0; i < 6; i++) {
            const u = fr(t * 0.7 + i / 6) * 2,
              [p, r, v] = u < 1 ? [s, m, u] : [m, q, u - 1];
            disc(x, mix(p[0], r[0], v), mix(p[1], r[1], v), sm ? 2.2 : 3, c(C.hot));
          }
        const i1 = un(m, s),
          o1 = un(m, q),
          nx = i1[0] + o1[0],
          ny = i1[1] + o1[1],
          l = Math.hypot(nx, ny),
          N = [nx / l, ny / l],
          T = [-N[1], N[0]],
          R = sm ? 24 : 44,
          th = sm ? 7 : 12,
          bend = R * 0.26 * Hm,
          pt = (u, z) => {
            const k = bend * (1 - u * u) + z;
            return [m[0] + T[0] * u * R + N[0] * (k - bend), m[1] + T[1] * u * R + N[1] * (k - bend)];
          },
          us = Array.from({ length: 17 }, (_, i) => i / 8 - 1);
        area(x, [...us.map(u => pt(u, 0)), ...us.map(u => pt(u, -th)).reverse()], c(C.hi, 0.22), c(C.hi, 0.9), 1.5);
        line(
          x,
          us.slice(4, 13).map(u => pt(u, 0)),
          c(C.hot, Hm),
          sm ? 3 : 5,
        );
        line(
          x,
          [pt(-1, bend + 2), pt(1, bend + 2)].map(p => [p[0], p[1]]),
          c(C.hi, 0.4),
          1,
          [3, 4],
        );
        const cv = d.cv.getBoundingClientRect(),
          to = (k, p) => {
            const e = $(`[data-callout=${k}]`),
              g = e.getBoundingClientRect(),
              X = g.left - cv.left - 18,
              Y = g.top - cv.top + 12;
            line(x, [p, [Math.max(p[0] + 20, X - 70), Y], [X, Y]], c(C.hi, 0.55), 1);
            disc(x, p[0], p[1], 3.4, c(C.hi));
          };
        if (!sm) {
          to('mirror', pt(0.96, -th / 2));
          to('plasma', P(0.78, -0.35, F1));
        } else {
          say(x, words('mirror', 'spiegel'), m[0] + 20, m[1] + R + 16, c(C.hi, 0.85), 'right', 12);
        }
        const p = P(1, -1.5, F1);
        say(x, words('heat transport', 'warmtetransport'), p[0], p[1] + (sm ? 20 : 26), c(C.a), 'center', sm ? 12 : 14);
      },
    };
  });
})();
