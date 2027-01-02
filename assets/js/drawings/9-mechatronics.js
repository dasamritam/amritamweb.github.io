// High-performance mechatronics: DC motor, hybrid stepper motor and over-actuated motion stage.
(() => {
  const { TAU, clamp, ss, mix, c, line, area, disc, say, clock } = Drawings;

  // ── mechatronics: one position controller, one motor with friction, two amplitudes ──
  Drawings.live('servo', d => {
    const A = [0.09, 1.1],
      om = 2.1,
      S = A.map(a => ({ a, q: 0, v: 0, h: [] }));
    let t = 0,
      acc = 0;
    const step = () => {
      const dt = 1 / 960;
      for (let i = 0; i < 16; i++) {
        t += dt;
        S.forEach(s => {
          const e = s.a * Math.sin(om * t) - s.q,
            f = 30 * e + 3 * (s.a * om * Math.cos(om * t) - s.v) - 1.5 * Math.tanh(s.v / 0.004) - 0.6 * s.v;
          s.v += dt * f;
          s.q += dt * s.v;
        });
      }
      S.forEach(s => {
        s.h.push([Math.sin(om * t), s.q / s.a]);
        if (s.h.length > 330) s.h.shift();
      });
    };
    for (let i = 0; i < 500; i++) step();
    return {
      step(dt) {
        acc += dt;
        let q = 0;
        while (acc > 1 / 60 && q++ < 4) {
          step();
          acc -= 1 / 60;
        }
      },
      draw(x, w, h, C) {
        const sm = w < 560;
        S.forEach((s, i) => {
          const x0 = (i * w) / 2,
            W = w / 2,
            cx = x0 + W / 2,
            cy = h * 0.39,
            R = Math.min(W * 0.3, h * 0.21),
            g = s.h[s.h.length - 1],
            at = (r, v) => [cx + r * Math.sin(v * 1.05), cy - r * Math.cos(v * 1.05)];
          x.beginPath();
          x.arc(cx, cy, R, 0, TAU);
          x.fillStyle = c(C.hi, 0.07);
          x.fill();
          x.strokeStyle = c(C.hi, 0.8);
          x.lineWidth = 1.6;
          x.stroke();
          for (let j = 0; j < 24; j++) {
            const a = (j / 24) * TAU;
            line(
              x,
              [
                [cx + R * 1.07 * Math.cos(a), cy + R * 1.07 * Math.sin(a)],
                [cx + R * 1.13 * Math.cos(a), cy + R * 1.13 * Math.sin(a)],
              ],
              c(C.hi, 0.35),
              1,
            );
          }
          line(x, [[cx, cy], at(R * 1.22, g[0])], c(C.hi, 0.8), 1.6, [4, 5]);
          line(x, [[cx, cy], at(R * 0.92, g[1])], c(C.a), 4);
          disc(x, ...at(R * 0.92, g[1]), 6, c(C.hot));
          disc(x, cx, cy, 5, c(C.hi));
          say(x, i ? words('large amplitude', 'grote amplitude') : words('small amplitude', 'kleine amplitude'), cx, cy - R * 1.22 - 16, c(C.hi, 0.85), 'center', sm ? 12 : 14);
          const p = (k, j) => s.h.map((q, m) => [x0 + W * (0.08 + (0.84 * m) / 329), h * 0.8 - q[k] * h * 0.09]);
          line(x, p(0), c(C.hi, 0.7), 1.4, [4, 5]);
          line(x, p(1), c(C.a), 2.6);
        });
        line(
          x,
          [
            [w / 2, h * 0.1],
            [w / 2, h * 0.94],
          ],
          c(C.hi, 0.18),
          1,
        );
        const L = sm ? 12 : 13;
        say(x, words('reference', 'referentie'), w * 0.04, h - 12, c(C.hi, 0.75), 'left', L);
        say(x, words('position', 'positie'), w * 0.04 + (sm ? 66 : 74), h - 12, c(C.a), 'left', L);
      },
    };
  });

  // a hybrid stepper motor: the field turns the rotor, and the estimate of the angle settles on the angle of the rotor
  const motor = (x, w, h, C, t, k) => {
    const cx = w / 2,
      cy = h * 0.47,
      R = Math.min(w * 0.36, h * 0.33),
      th = t * 0.45,
      T = t % 10,
      er = 1.1 * Math.exp(-T * 0.9) * Math.cos(T * 2.2),
      at = (r, a) => [cx + r * Math.cos(a), cy + r * Math.sin(a)];
    x.beginPath();
    x.arc(cx, cy, R, 0, TAU);
    x.strokeStyle = c(C.hi, 0.8);
    x.lineWidth = 1.6 * k;
    x.stroke();
    for (let i = 0; i < 8; i++) {
      const a = (i * TAU) / 8,
        on = Math.max(0, Math.cos(th - a)) ** 3;
      x.save();
      x.translate(cx, cy);
      x.rotate(a);
      x.beginPath();
      x.roundRect(R * 0.7, -R * 0.13, R * 0.3, R * 0.26, 2 * k);
      x.fillStyle = c(C.a, 0.1 + 0.7 * on);
      x.fill();
      x.strokeStyle = c(C.a, 0.8);
      x.lineWidth = 1.2 * k;
      x.stroke();
      x.restore();
    }
    const N = 14;
    x.beginPath();
    for (let i = 0; i < N * 4; i++) {
      const q = at(R * (i % 4 < 2 ? 0.62 : 0.54), th + ((i + 0.5) / (N * 4)) * TAU);
      x[i ? 'lineTo' : 'moveTo'](q[0], q[1]);
    }
    x.closePath();
    x.fillStyle = c(C.hi, 0.08);
    x.fill();
    x.strokeStyle = c(C.hi, 0.85);
    x.lineWidth = 1.4 * k;
    x.stroke();
    line(x, [[cx, cy], at(R * 0.52, th)], c(C.hi, 0.95), 2.4 * k);
    x.setLineDash([4 * k, 4 * k]);
    line(x, [[cx, cy], at(R * 1.14, th + er)], c(C.hot), 2 * k);
    x.setLineDash([]);
    disc(x, ...at(R * 1.14, th + er), 3.4 * k, c(C.hot));
    disc(x, cx, cy, 3.4 * k, c(C.hi));
  };
  Drawings.figure(
    'motor',
    clock(20, 8.2, (x, w, h, C, t, k) => {
      motor(x, w, h, C, t, k);
      x.font = `500 ${Math.min(14, Math.max(12, 13 * k))}px ${theme.font}`;
      x.textAlign = 'center';
      x.fillStyle = c(C.hot);
      x.fillText(words('estimated angle', 'geschatte hoek'), w * 0.5, h * 0.47 + Math.min(w * 0.36, h * 0.33) + 30 * Math.max(1, k * 0.8));
    }),
  );

  // ── the over-actuated motion stage, after M. Jans et al., euspen 2026 ──
  // The plate moves in the first five bending modes of a free plate with this outline. A disturbance hits the plate;
  // active damping is velocity feedback through the five actuators, projected on the forces that give no net force and no net moment.
  Drawings.live('stage', d => {
    const D = {
        r: [1.0, 1.2716, 1.8472, 2.546, 2.7165],
        m: [
          [
            [1, 1, 1.7377],
            [1, 3, -0.103],
            [1, 5, 0.0175],
            [1, 7, -0.0019],
            [1, 9, 0.0003],
            [3, 1, -0.103],
            [3, 3, -0.0099],
            [3, 5, 0.0019],
            [3, 7, -0.0021],
            [5, 1, 0.0175],
            [5, 3, 0.0019],
            [5, 5, 0.0034],
            [7, 1, -0.0019],
            [7, 3, -0.0021],
            [9, 1, 0.0003],
          ],
          [
            [0, 2, 0.7932],
            [0, 4, -0.0663],
            [0, 6, 0.0071],
            [2, 0, -0.7932],
            [2, 4, -0.0119],
            [2, 6, 0.003],
            [4, 0, 0.0663],
            [4, 2, 0.0119],
            [4, 6, 0.0027],
            [6, 0, -0.0071],
            [6, 2, -0.003],
            [6, 4, -0.0027],
          ],
          [
            [0, 0, 0.0629],
            [0, 2, 0.8943],
            [0, 4, -0.1324],
            [0, 6, 0.0155],
            [0, 8, -0.0007],
            [2, 0, 0.8943],
            [2, 2, -0.0655],
            [2, 4, 0.0151],
            [2, 6, 0.0056],
            [2, 8, -0.0006],
            [4, 0, -0.1324],
            [4, 2, 0.0151],
            [4, 4, -0.013],
            [4, 6, 0.0008],
            [6, 0, 0.0155],
            [6, 2, 0.0056],
            [6, 4, 0.0008],
            [8, 0, -0.0007],
            [8, 2, -0.0006],
          ],
          [
            [0, 1, 0.1055],
            [0, 3, -0.1911],
            [0, 5, 0.0291],
            [0, 7, -0.0041],
            [0, 9, 0.0004],
            [1, 0, 0.1194],
            [1, 2, 1.582],
            [1, 4, -0.2384],
            [1, 6, 0.0364],
            [1, 8, -0.0013],
            [2, 1, 1.3982],
            [2, 3, -0.1793],
            [2, 5, 0.0362],
            [2, 7, -0.0014],
            [3, 0, -0.2162],
            [3, 2, -0.2029],
            [3, 4, 0.0078],
            [3, 6, -0.0039],
            [4, 1, -0.2107],
            [4, 3, 0.0069],
            [4, 5, -0.0042],
            [5, 0, 0.0329],
            [5, 2, 0.0409],
            [5, 4, -0.0048],
            [6, 1, 0.0322],
            [6, 3, -0.0034],
            [7, 0, -0.0047],
            [7, 2, -0.0016],
            [8, 1, -0.0011],
            [9, 0, 0.0004],
          ],
          [
            [0, 1, 0.1194],
            [0, 3, -0.2162],
            [0, 5, 0.0329],
            [0, 7, -0.0047],
            [0, 9, 0.0004],
            [1, 0, -0.1055],
            [1, 2, -1.3982],
            [1, 4, 0.2107],
            [1, 6, -0.0322],
            [1, 8, 0.0011],
            [2, 1, 1.582],
            [2, 3, -0.2029],
            [2, 5, 0.0409],
            [2, 7, -0.0016],
            [3, 0, 0.1911],
            [3, 2, 0.1793],
            [3, 4, -0.0069],
            [3, 6, 0.0034],
            [4, 1, -0.2384],
            [4, 3, 0.0078],
            [4, 5, -0.0048],
            [5, 0, -0.0291],
            [5, 2, -0.0362],
            [5, 4, 0.0042],
            [6, 1, 0.0364],
            [6, 3, -0.0039],
            [7, 0, 0.0041],
            [7, 2, 0.0014],
            [8, 1, -0.0013],
            [9, 0, -0.0004],
          ],
        ],
      },
      a = 0.25,
      ch = 0.08,
      B = 0.359,
      bc = 0.112,
      Hb = 0.088,
      zs = 0.058,
      th = 0.016,
      pol = (n, v) => {
        let p = 1,
          q = v;
        if (!n) return 1;
        for (let k = 1; k < n; k++) [p, q] = [q, ((2 * k + 1) * v * q - k * p) / (k + 1)];
        return q;
      };
    const phi = (X, Y) => D.m.map(m => m.reduce((s, [i, j, q]) => s + q * pol(i, X / a) * pol(j, Y / a), 0)),
      act = [
        [-0.134, 0.134],
        [0.134, 0.134],
        [0.134, -0.134],
        [-0.134, -0.134],
        [-0.15, 0],
      ],
      sen = [
        [-0.099, 0.25, 0, 1],
        [-0.25, -0.099, -1, 0],
        [0.25, 0.099, 1, 0],
      ],
      F = act.map(p => phi(...p));
    // null-space projector for net force and moments: I - B'(BB')^-1 B
    const Bm = [act.map(() => 1), act.map(p => p[0]), act.map(p => p[1])],
      G = Bm.map(r => Bm.map(s => r.reduce((t, v, i) => t + v * s[i], 0))),
      inv = M => {
        const A = M.map((r, i) => [...r, ...r.map((_, j) => +(i === j))]),
          n = A.length;
        for (let i = 0; i < n; i++) {
          const p = A[i][i];
          A[i] = A[i].map(v => v / p);
          for (let j = 0; j < n; j++)
            if (j !== i) {
              const f = A[j][i];
              A[j] = A[j].map((v, k) => v - f * A[i][k]);
            }
        }
        return A.map(r => r.slice(n));
      },
      Gi = inv(G);
    const P = act.map((_, i) =>
      act.map((_, j) => +(i === j) - Bm.reduce((s, r, m) => s + r[i] * Gi[m].reduce((t, v, n) => t + v * Bm[n][j], 0), 0)),
    );
    const om = D.r.map(r => r * TAU * 0.95),
      z0 = 0.006,
      za = 0.24,
      w = om.map((o, k) => (2 * za * o) / P.reduce((s, r, i) => s + F[i][k] * r.reduce((t, v, j) => t + v * F[j][k], 0), 0)),
      hit = [0.235, 0.17],
      hk = phi(...hit);
    const q = [0, 0, 0, 0, 0],
      v = [0, 0, 0, 0, 0],
      u = [0, 0, 0, 0, 0],
      T = [5.6, 16],
      hits = [0.7, 10.2];
    let t = 0,
      acc = 0;
    const on = () => t > T[0],
      step = dt => {
        const t1 = t + dt;
        for (const s of hits) if (t <= s && t1 > s) hk.forEach((p, k) => (v[k] -= p * 0.021 * 5.2));
        const g = on() ? clamp((t - T[0]) / 0.25) : 0,
          f = act.map((_, i) => v.reduce((s, x, k) => s - w[k] * F[i][k] * x, 0));
        for (let i = 0; i < 5; i++) u[i] = g * P[i].reduce((s, x, j) => s + x * f[j], 0);
        for (let k = 0; k < 5; k++) {
          v[k] += dt * (-om[k] * om[k] * q[k] - 2 * z0 * om[k] * v[k] + u.reduce((s, x, i) => s + F[i][k] * x, 0));
          q[k] += dt * v[k];
        }
        t = t1;
        if (t > T[1]) {
          t = 0;
        }
      };
    const oct = (h, c) => [
      [h, -h + c],
      [h, h - c],
      [h - c, h],
      [-h + c, h],
      [-h, h - c],
      [-h, -h + c],
      [-h + c, -h],
      [h - c, -h],
    ];
    // plate: cells of a grid, cut at the corners; edge points
    const N = 14,
      cells = [],
      V = new Map(),
      id = (X, Y) => {
        const k = X.toFixed(4) + ',' + Y.toFixed(4);
        if (!V.has(k)) V.set(k, { X, Y, p: phi(X, Y) });
        return V.get(k);
      },
      cut = p => {
        for (const [sx, sy] of [
          [1, 1],
          [1, -1],
          [-1, 1],
          [-1, -1],
        ]) {
          const g = r => sx * r[0] + sy * r[1] - (2 * a - ch),
            o = [];
          p.forEach((r, i) => {
            const s = p[(i + 1) % p.length],
              x = g(r),
              y = g(s);
            if (x <= 1e-9) o.push(r);
            if ((x < -1e-9 && y > 1e-9) || (x > 1e-9 && y < -1e-9)) {
              const m = x / (x - y);
              o.push([mix(r[0], s[0], m), mix(r[1], s[1], m)]);
            }
          });
          p = o;
          if (!p.length) break;
        }
        return p;
      };
    for (let i = 0; i < N; i++)
      for (let j = 0; j < N; j++) {
        const g = (k, l) => [-a + (2 * a * k) / N, -a + (2 * a * l) / N],
          p = cut([g(i, j), g(i + 1, j), g(i + 1, j + 1), g(i, j + 1)]);
        if (p.length > 2) cells.push(p.map(r => id(...r)));
      }
    const rim = oct(a, ch).flatMap((p, i, o) => {
        const s = o[(i + 1) % 8],
          n = Math.hypot(s[0] - p[0], s[1] - p[1]) > 0.15 ? 12 : 4;
        return Array.from({ length: n }, (_, k) => id(mix(p[0], s[0], k / n), mix(p[1], s[1], k / n)));
      }),
      at = act.map(p => id(...p)),
      sp = sen.map(p => id(p[0], p[1])),
      hp = id(...hit);
    const def = e => e.p.reduce((s, x, k) => s + x * q[k], 0),
      R2 = Math.SQRT1_2,
      flex = [
        [a - ch / 2, -a + ch / 2, R2, -R2],
        [a - ch / 2, a - ch / 2, R2, R2],
        [-a, 0, -1, 0],
      ];
    return {
      still() {
        for (let i = 0; i < 1650; i++) step(1 / 960);
      },
      step(dt) {
        acc += Math.min(dt, 0.1);
        while (acc > 1 / 960) {
          step(1 / 960);
          acc -= 1 / 960;
        }
      },
      draw(x, w, h, C) {
        const sm = w < 620,
          k = sm ? Math.min(w / 1.09, h / 1.02) : Math.min((w / 2 - 114) / 0.66, h / 0.86),
          cx = w / 2,
          cy = h * (sm ? 0.485 : 0.475),
          I = (X, Y, Z) => [cx + k * 0.866 * (X + Y), cy + k * (0.5 * (X - Y) - Z)],
          top = (e, z = zs) => I(e.X, e.Y, z + def(e)),
          L = sm ? 12 : 14;
        x.lineJoin = x.lineCap = 'round';
        const solid = (p, f, e = 0.8, l = 1.4) => {
            area(x, p, c(C.bg), null);
            area(x, p, f, c(C.hi, e), l);
          },
          ell = (X, Y, Z, r, n = 40) =>
            Array.from({ length: n }, (_, i) => I(X + r * Math.cos((i / n) * TAU), Y + r * Math.sin((i / n) * TAU), Z));
        // base frame: top face and the faces in view
        const O = oct(B, bc),
          face = (p, r, f) => solid([I(...p, 0), I(...r, 0), I(...r, -Hb), I(...p, -Hb)], c(C.hi, f));
        face(O[6], O[7], 0.2);
        face(O[0], O[1], 0.14);
        face(O[7], O[0], 0.25);
        solid(
          O.map(p => I(...p, 0)),
          c(C.hi, 0.07),
        );
        // folded leaf springs: one leaf to the plate, one down to the frame
        const spring = ([X, Y, nx, ny]) => {
          const b = 0.05,
            e = 0.062,
            tx = -ny,
            ty = nx,
            z = zs - th / 2,
            p = (s, o, zz) => I(X + nx * o + tx * b * s, Y + ny * o + ty * b * s, zz),
            ends = [-1, 1].map(s => z + def(id(X + tx * b * s, Y + ty * b * s))),
            A = [p(-1, 0, ends[0]), p(1, 0, ends[1]), p(1, e, z), p(-1, e, z)],
            Q = [p(-1, e, z), p(1, e, z), p(1, e, 0), p(-1, e, 0)],
            f = c(C.a, 0.2),
            g = c(C.a, 0.38);
          for (const [r, s] of nx - ny > 0
            ? [
                [A, f],
                [Q, g],
              ]
            : [
                [Q, g],
                [A, f],
              ]) {
            area(x, r, c(C.bg), null);
            area(x, r, s, c(C.a), 1.5);
          }
        };
        // position sensors: a bracket on the frame that looks at the edge of the plate
        const bracket = i => {
          const [X, Y, nx, ny] = sen[i],
            e = sp[i],
            tx = -ny,
            ty = nx,
            b = 0.016,
            o0 = 0.034,
            o1 = 0.058,
            z1 = zs + 0.036,
            p = (s, o, z) => I(X + nx * o + tx * b * s, Y + ny * o + ty * b * s, z),
            f = c(C.hi, 0.42),
            g = c(C.hi, 0.26),
            pr = [
              [-1, o1, 0],
              [1, o1, 0],
              [1, o1, z1],
              [-1, o1, z1],
            ],
            fr = [
              [-1, o0, 0],
              [1, o0, 0],
              [1, o0, z1],
              [-1, o0, z1],
            ],
            sd = s => [
              [s, o0, 0],
              [s, o1, 0],
              [s, o1, z1],
              [s, o0, z1],
            ],
            tp = [
              [-1, o0, z1],
              [1, o0, z1],
              [1, o1, z1],
              [-1, o1, z1],
            ],
            fc = nx - ny > 0 ? [pr, sd(ny > 0 ? -1 : -1), sd(1), tp] : [fr, sd(1), sd(-1), tp];
          fc.forEach((r, n) => {
            const s = r.map(v => p(...v));
            area(x, s, c(C.bg), null);
            area(x, s, n === 3 ? g : f, c(C.hi), 1);
          });
          const s = p(0, o0, z1 - 0.008),
            m = I(X - nx * 0.012, Y - ny * 0.012, z1 - 0.008),
            r = I(X - nx * 0.012, Y - ny * 0.012, zs + def(e));
          line(x, [s, m], c(C.hi), 3);
          line(x, [m, r], c(C.hi, 0.9), 1.4, [2, 3]);
          disc(x, r[0], r[1], 2.6, c(C.hi));
        };
        // actuators: coil in the frame and a pin to the plate
        act.forEach(([X, Y], i) => {
          area(x, ell(X, Y, 0, 0.056), c(C.hi, 0.1), c(C.hi, 0.5), 1.2);
          const r = 0.03,
            zt = 0.03,
            lo = ell(X, Y, 0, r),
            up = ell(X, Y, zt, r),
            l = I(X, Y, 0),
            s = k * r * 1.2247;
          area(x, lo, c(C.bg), null);
          area(
            x,
            [
              [l[0] - s, l[1]],
              [l[0] - s, l[1] - k * zt],
              [l[0] + s, l[1] - k * zt],
              [l[0] + s, l[1]],
              ...lo.filter(p => p[1] > l[1]).sort((p, r) => r[0] - p[0]),
            ],
            c(C.a, 0.5),
            c(C.a),
            1.2,
          );
          area(x, up, c(C.bg), null);
          area(x, up, c(C.a, 0.28), c(C.a), 1.2);
          line(x, [I(X, Y, zt), I(X, Y, zs - th + def(at[i]))], c(C.a), sm ? 3 : 5);
        });
        spring(flex[2]);
        bracket(0);
        bracket(1);
        // the stage
        const bot = rim.map(e => top(e, zs - th)),
          tp = rim.map(e => top(e)),
          n = rim.length;
        for (let i = 0; i < n; i++) {
          const j = (i + 1) % n,
            e = rim[i],
            f = rim[j];
          if (e.X + f.X - e.Y - f.Y > 0.12) {
            const p = [tp[i], tp[j], bot[j], bot[i]];
            area(x, p, c(C.bg), null);
            area(x, p, c(C.hi, 0.3), null);
          }
        }
        area(x, tp, c(C.bg, 0.5), null);
        cells.forEach(p => {
          const m = p.reduce((s, e) => s + def(e), 0) / p.length,
            g = clamp(Math.abs(m) / 0.035);
          area(
            x,
            p.map(e => top(e)),
            c(m > 0 ? C.a : C.hot, 0.05 + 0.5 * g),
            c(C.hi, 0.13),
            0.7,
          );
        });
        line(x, [...tp, tp[0]], c(C.hi, 0.95), 1.8);
        const fb = rim
          .map((e, i) => [e, bot[i]])
          .filter(([e]) => e.Y < 1e-6 - a || e.X > a - 1e-6 || e.X - e.Y > 2 * a - ch - 1e-6)
          .filter(([e]) => e.X + e.Y < 2 * a - ch + 1e-6 && e.X + e.Y > ch - 2 * a - 1e-6)
          .sort((p, r) => p[1][0] - r[1][0])
          .map(p => p[1]);
        line(x, fb, c(C.hi, 0.8), 1.3);
        // forces of the actuators on the plate
        const arrow = (p, l, col, W) => {
          if (Math.abs(l) < 2.5) return;
          const s = Math.sign(l),
            b = Math.min(9, Math.abs(l) * 0.6),
            e = [p[0], p[1] - l];
          line(x, [p, [e[0], e[1] + s * b * 0.8]], col, W);
          area(x, [e, [e[0] - b * 0.55, e[1] + s * b], [e[0] + b * 0.55, e[1] + s * b]], col, null);
        };
        at.forEach((e, i) => {
          const p = top(e);
          disc(x, p[0], p[1], sm ? 2.6 : 3.6, c(C.a));
          const l = clamp(u[i] * k * 0.13, -k * 0.1, k * 0.1);
          if (l >= 0) arrow(p, l, c(C.a), sm ? 2.4 : 3.2);
          else arrow([p[0], p[1] + l - 3], l, c(C.a), sm ? 2.4 : 3.2);
        });
        spring(flex[0]);
        spring(flex[1]);
        bracket(2);
        // the disturbance
        const H = hits.reduce((m, s) => Math.max(m, ss(s - 0.6, s - 0.25, t) * (1 - ss(s + 0.9, s + 1.3, t))), 0),
          hs = hits.reduce((m, s) => (t > s - 0.6 && t < s + 1.4 ? t - s : m), -9),
          hy = hs < 0 ? k * 0.09 * Math.min(1, hs * hs * 14) : 0,
          p0 = top(hp);
        if (H > 0.01) {
          const y = p0[1] - 3 - hy;
          line(
            x,
            [
              [p0[0], y - k * 0.15],
              [p0[0], y - 9],
            ],
            c(C.hi, H),
            3,
          );
          area(
            x,
            [
              [p0[0], y],
              [p0[0] - 6, y - 11],
              [p0[0] + 6, y - 11],
            ],
            c(C.hi, H),
            null,
          );
          say(x, words('disturbance', 'verstoring'), p0[0] + (sm ? 0 : 9), y - k * 0.15 + (sm ? -6 : 4), c(C.hi, H), sm ? 'center' : 'left', L);
        }
        // names
        const tag = (s, X, Y, al, to) => {
          to.forEach(p => line(x, [[X, Y], p], c(C.hi, 0.5), 1));
          say(
            x,
            s,
            X + (al === 'left' ? 7 : al === 'right' ? -7 : 0),
            Y + (al === 'center' ? (Y < cy ? -7 : 15) : 4),
            c(C.hi, 0.85),
            al,
            L,
          );
        };
        const s0 = I(sen[0][0], sen[0][1] + 0.05, zs + 0.03),
          f1 = I(flex[1][0] + 0.04, flex[1][1] + 0.04, zs),
          a3 = top(at[3]),
          a4 = top(at[4]),
          st = top(id(-0.1, -0.225));
        if (!sm) {
          const xl = cx - k * 0.66,
            xr = cx + k * 0.66;
          tag(words('three sensors', 'drie sensoren'), xr, cy - k * 0.31, 'left', [s0]);
          tag(words('three flexures', 'drie bladveren'), xr, cy - k * 0.06, 'left', [f1]);
          tag(words('five actuators', 'vijf actuatoren'), xl, cy - k * 0.06, 'right', [a3]);
          tag(words('motion stage', 'positioneertafel'), xl, cy + k * 0.1, 'right', [st]);
          tag(words('base frame', 'basisframe'), xl, cy + k * 0.24, 'right', [I(-0.12, -B, -Hb * 0.5)]);
        } else {
          tag(words('three sensors', 'drie sensoren'), w - 70, 22, 'center', [s0]);
          tag(words('five actuators', 'vijf actuatoren'), 62, 22, 'center', [a4]);
          tag(words('three flexures', 'drie bladveren'), w - 50, h * 0.76, 'center', [I(flex[1][0] + 0.04, flex[1][1] + 0.04, 0)]);
          tag(words('base frame', 'basisframe'), 44, h * 0.76, 'center', [I(-0.16, -B, -Hb * 0.7)]);
        }
        say(
          x,
          on() ? words('with active damping', 'met actieve demping') : words('without active damping', 'zonder actieve demping'),
          cx,
          h - 8,
          on() ? c(C.a) : c(C.hi, 0.85),
          'center',
          sm ? 13 : 15,
        );
      },
    };
  });
})();
