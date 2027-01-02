// Thermo-fluidics in inkjet printing: sheets of paper between printhead and fixation unit.
(() => {
  const { TAU, clamp, ss, mix, fr, c, line, area, disc, say } = Drawings;

  // ── inkjet printing: sheets pass the printhead and the hot air; temperature and moisture of the paper along the path ──
  Drawings.live('sheet', d => {
    let t = 0,
      th;
    const curve = (w, a, b) => {
      let T = 0,
        m = 1;
      const o = [];
      for (let i = 0; i <= 200; i++) {
        const u = i / 200,
          on = ss(a - 0.02, a + 0.02, u) * (1 - ss(b - 0.02, b + 0.02, u)),
          wet = u > 0.2 ? 1 : 0,
          e = 9 * m * T * wet;
        o.push([u, T, m]);
        T += (on * 5.2 * (1 - T) - (1 - on) * 0.9 * T - 0.28 * e) / 200;
        m = Math.max(0, m - e / 200);
      }
      return o;
    };
    return {
      size(w) {
        th = curve(w, 0.46, 0.86);
      },
      still() {
        t = 9;
      },
      step(dt) {
        t += dt;
      },
      draw(x, w, h, C) {
        const sm = w < 700,
          D = h * (sm ? 0.24 : 0.27),
          y0 = h * (sm ? 0.6 : 0.62),
          K = D * 0.95,
          Ls = sm ? 190 : 330,
          gap = sm ? 26 : 44,
          sp = sm ? 26 : 44,
          Q = (u, v) => [u + v * K, y0 - v * D * 0.62],
          xp = w * 0.2,
          a = w * 0.46,
          b = w * 0.86,
          off = (t * sp) % (Ls + gap),
          nu = sm ? 15 : 26,
          nv = sm ? 8 : 12;
        for (let u = -40; u < w + 40; u += sm ? 26 : 40) {
          const p = Q(u, -0.12),
            q = Q(u, 1.12);
          line(
            x,
            [
              [p[0], p[1] + 9],
              [q[0], q[1] + 9],
            ],
            c(C.hi, 0.16),
            sm ? 4 : 6,
          );
        }
        // hot air and printhead: what stands behind the sheets
        const box = (u0, u1, H, y) => {
          const f = [
              [u0, y],
              [u1, y],
              [u1, y - H],
              [u0, y - H],
            ],
            g = v => [v[0] + K * 0.75, v[1] - D * 0.46];
          area(x, [f[3], f[2], g(f[2]), g(f[3])], c(C.bg), c(C.hi, 0.55), 1.2);
          area(x, [f[1], f[2], g(f[2]), g(f[1])], c(C.bg), c(C.hi, 0.55), 1.2);
          area(x, [f[1], f[2], g(f[2]), g(f[1])], c(C.hi, 0.1));
          area(x, f, c(C.bg), c(C.hi, 0.8), 1.5);
        };
        for (let s = -1; s < w / (Ls + gap) + 1; s++) {
          const u0 = s * (Ls + gap) + off - gap;
          if (u0 > w + 20 || u0 + Ls + K < -20) continue;
          const f = [Q(u0, 0), Q(u0 + Ls, 0), Q(u0 + Ls, 1), Q(u0, 1)];
          area(
            x,
            f.map(p => [p[0] + 3, p[1] + 9]),
            c(C.hi, 0.08),
          );
          area(x, f, C.dark ? c(C.hi, 0.1) : '#fff', c(C.hi, 0.5), 1.2);
          for (let i = 0; i < nu; i++) {
            const u = u0 + ((i + 0.5) / nu) * Ls;
            if (u < xp || u > w + 5) continue;
            const wet = 1 - ss(a, b, u),
              land = ss(xp, xp + 8, u);
            for (let j = 0; j < nv; j++) {
              const X = (i + 0.5) / nu,
                v = (j + 0.5) / nv,
                k = 0.5 + 0.5 * Math.sin(X * 9 + 3.4 * Math.sin(v * 3.1 + X * 2.2)),
                r = (sm ? 3.4 : 5) * (0.25 + 0.75 * k) * land,
                p = Q(u, v);
              x.beginPath();
              x.ellipse(p[0], p[1] - wet * r * 0.3, r * (1 - 0.12 * (1 - wet)), r * (0.5 + 0.22 * wet), 0, 0, TAU);
              x.fillStyle = c(C.a, 0.5 + 0.5 * wet);
              x.fill();
              if (wet > 0.15 && r > 2)
                disc(x, p[0] - r * 0.3, p[1] - wet * r * 0.3 - r * 0.2, r * 0.22, `rgba(255,255,255,${0.85 * wet})`);
            }
          }
        }
        // drops, air, vapor
        const top = y0 - D * 0.62 - (sm ? 26 : 44);
        for (let j = 0; j < nv; j++)
          for (let q = 0; q < 2; q++) {
            const v = (j + 0.5) / nv,
              p = Q(xp, v),
              u = fr(t * 2.1 + j * 0.37 + q / 2),
              Y = mix(top + D * 0.3, p[1], u * u * 0.6 + u * 0.4),
              on = fr((xp - off + gap) / (Ls + gap)) < Ls / (Ls + gap);
            if (on) disc(x, p[0], Y - v * 6, sm ? 1.4 : 2, c(C.a, 0.95));
          }
        const nz = sm ? 5 : 9;
        for (let i = 0; i < nz; i++) {
          const u = mix(a, b, (i + 0.5) / nz) + K * 0.35;
          for (let q = 0; q < 3; q++) {
            const f = fr(t * 0.8 + q / 3 + i * 0.21),
              Y = mix(top + 6, y0 - D * 0.42, f);
            line(
              x,
              [
                [u, Y],
                [u, Y + (sm ? 7 : 12)],
              ],
              c(C.hot, 0.7 * Math.sin(Math.PI * f)),
              sm ? 1.4 : 2,
            );
          }
        }
        for (let i = 0; i < (sm ? 12 : 26); i++) {
          const f = fr(t * 0.22 + i * 0.618),
            u = mix(a, b, fr(i * 0.381)) + K * 0.5 + 7 * Math.sin(f * 8 + i);
          disc(
            x,
            u,
            y0 - D * 0.5 - f * (top > 0 ? D * 0.55 : 20),
            (sm ? 1.4 : 2) * (1 + f),
            c(C.a, 0.45 * Math.sin(Math.PI * f)),
          );
        }
        const H = sm ? 30 : 52;
        box(xp - (sm ? 20 : 34), xp + (sm ? 20 : 34), H, top);
        box(a, b, H * 0.62, top);
        say(x, words('printhead', 'printkop'), xp + K * 0.3, top - H - D * 0.46 - 10, c(C.hi, 0.85), 'center', sm ? 12 : 14);
        say(x, words('hot air', 'hete lucht'), (a + b) / 2 + K * 0.3, top - H * 0.62 - D * 0.46 - 10, c(C.hot), 'center', sm ? 12 : 14);
        if (!sm) say(x, words('evaporation', 'verdamping'), w - (sm ? 10 : 28), top - H * 0.62 - D * 0.46 - 10, c(C.a), 'right', sm ? 12 : 14);
        // along the path
        const yb = h - 8,
          ht = h - 8 - (y0 + (sm ? 34 : 48)),
          Tm = Math.max(...th.map(q => q[1])),
          pT = th.map(q => [q[0] * w, yb - (q[1] / Tm) * ht * 0.92]),
          pm = th.filter(q => q[0] >= 0.2).map(q => [q[0] * w, yb - q[2] * ht * 0.92]);
        line(
          x,
          [
            [0, yb],
            [w, yb],
          ],
          c(C.hi, 0.3),
          1,
        );
        line(x, pm, c(C.a), sm ? 2 : 2.6);
        line(x, pT, c(C.hot), sm ? 2 : 2.6);
        for (let s = -1; s < w / (Ls + gap) + 1; s++) {
          const u = (s * (Ls + gap) + off - gap + Ls / 2) / w,
            i = Math.round(clamp(u) * 200);
          if (u > 0 && u < 1) {
            disc(x, u * w, pT[i][1], sm ? 3.4 : 4.6, c(C.hot));
            if (u > 0.2) disc(x, u * w, yb - th[i][2] * ht * 0.92, sm ? 3.4 : 4.6, c(C.a));
          }
        }
        const L = sm ? 12 : 14;
        say(x, words('moisture of the ink', 'vocht in de inkt'), w * 0.205 + 4, yb - ht * 0.92 - 8, c(C.a), 'left', L);
        say(x, words('paper temperature', 'papiertemperatuur'), w * (sm ? 0.97 : 0.885), yb - ht * 0.92 - 8, c(C.hot), 'right', L);
      },
    };
  });
})();
