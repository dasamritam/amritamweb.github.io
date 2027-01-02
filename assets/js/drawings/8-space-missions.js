// Control for space missions: fuel that sloshes in the tank of a spacecraft.
(() => {
  const { TAU, clamp, c, $, line, area, disc, say, rng } = Drawings;

  // ── space: fuel as particles (smoothed-particle hydrodynamics in two dimensions). The walls push the fuel, and the fuel pushes back on the spacecraft ──
  Drawings.live('slosh', d => {
    const n = 250,
      h = 0.2,
      r0 = 3.4,
      k = 3.2e-4,
      kn = 2.6e-3,
      X = new Float64Array(n),
      Y = new Float64Array(n),
      U = new Float64Array(n),
      W = new Float64Array(n),
      R = 0.97,
      r = rng(5);
    let bx = 0,
      by = 0,
      vx = 0,
      vy = 0,
      fx = 0,
      fy = 0,
      lx = 0,
      ly = 0,
      th = [0, 0],
      burn = 0,
      t = 0,
      own = false,
      turn = 0,
      acc = 0;
    for (let i = 0; i < n; i++) {
      const a = TAU * i * 0.381966,
        q = 0.66 * Math.sqrt((i + 0.5) / n);
      X[i] = q * Math.cos(a) - 0.15 + 0.01 * r();
      Y[i] = q * Math.sin(a) + 0.22;
    }
    const step = () => {
      const m = 0.0014;
      let ix = 0,
        iy = 0;
      const ax = -0.0011 * bx - 0.03 * vx + (burn > 0 ? th[0] : 0) + m * lx,
        ay = -0.0011 * by - 0.03 * vy + (burn > 0 ? th[1] : 0) + m * ly;
      burn--; // the fuel weighs 0.35 times the spacecraft
      const ox = X.slice(),
        oy = Y.slice();
      for (let i = 0; i < n; i++) {
        U[i] -= ax;
        W[i] -= ay;
        X[i] += U[i];
        Y[i] += W[i];
      }
      for (let i = 0; i < n; i++) {
        let p = 0,
          q = 0;
        const nb = [];
        for (let j = 0; j < n; j++)
          if (j !== i) {
            const dx = X[j] - X[i],
              dy = Y[j] - Y[i],
              s = dx * dx + dy * dy;
            if (s < h * h && s > 1e-12) {
              const e = Math.sqrt(s),
                g = 1 - e / h;
              p += g * g;
              q += g * g * g;
              nb.push(j, dx / e, dy / e, g);
            }
          }
        const P = k * (p - r0),
          Q = kn * q;
        let sx = 0,
          sy = 0;
        for (let l = 0; l < nb.length; l += 4) {
          const g = nb[l + 3],
            D = (P * g + Q * g * g) / 2,
            j = nb[l],
            ux = D * nb[l + 1],
            uy = D * nb[l + 2];
          X[j] += ux;
          Y[j] += uy;
          sx -= ux;
          sy -= uy;
        }
        X[i] += sx;
        Y[i] += sy;
      }
      for (let i = 0; i < n; i++) {
        const e = Math.hypot(X[i], Y[i]);
        if (e > R) {
          const dx = X[i] * (1 - R / e),
            dy = Y[i] * (1 - R / e);
          X[i] -= dx;
          Y[i] -= dy;
          ix += dx;
          iy += dy;
        }
        U[i] = (X[i] - ox[i]) * 0.9985;
        W[i] = (Y[i] - oy[i]) * 0.9985;
        const v = Math.hypot(U[i], W[i]);
        if (v > 0.05) {
          U[i] *= 0.05 / v;
          W[i] *= 0.05 / v;
        }
      }
      vx += ax;
      vy += ay;
      bx += vx;
      by += vy;
      lx = ix;
      ly = iy;
      fx = fx * 0.9 + ix * 0.1;
      fy = fy * 0.9 + iy * 0.1;
    };
    const push = (a, s = 1) => {
      th = [Math.cos(a) * 0.0011 * s, Math.sin(a) * 0.0011 * s];
      burn = 26;
    };
    return {
      still() {
        push(0.2);
        for (let i = 0; i < 90; i++) step();
      },
      step(dt) {
        t += dt;
        acc += dt;
        let q = 0;
        while (acc > 1 / 60 && q++ < 3) {
          step();
          acc -= 1 / 60;
        }
        if (!own && t > 4.5) {
          push([0, Math.PI, -2.2, 0.9][turn++ % 4]);
          t = 0;
        }
      },
      energy: () => U.reduce((s, u, i) => s + u * u + W[i] * W[i], 0),
      tap(px, py, w, h) {
        own = true;
        push(Math.atan2(h / 2 - py, w / 2 - px));
      },
      draw(x, w, h, C) {
        const S = Math.min(h * 0.3, w * 0.178),
          g = S * 0.25,
          cx = w / 2 + clamp(bx, -1.4, 1.4) * g * 1.6,
          cy = h / 2 + clamp(by, -1.4, 1.4) * g * 1.6,
          B = S * 1.2;
        r;
        const rs = rng(9);
        if (C.dark) for (let i = 0; i < 70; i++) disc(x, rs() * w, rs() * h, 0.5 + rs() * 0.9, c(C.hi, 0.12 + 0.4 * rs()));
        x.save();
        x.translate(cx, cy);
        [-1, 1].forEach(s => {
          line(
            x,
            [
              [s * B, 0],
              [s * B * 1.16, 0],
            ],
            c(C.hi, 0.8),
            3,
          );
          const np = Math.min(4, Math.floor((w / 2 - B * 1.16 - 6) / (B * 0.56)));
          for (let i = 0; i < (s < 0 ? np : 4); i++) {
            const x0 = s * (B * 1.16 + i * B * 0.56),
              y1 = B * 0.42;
            area(
              x,
              [
                [x0, -y1],
                [x0 + s * B * 0.53, -y1],
                [x0 + s * B * 0.53, y1],
                [x0, y1],
              ],
              c(C.hi, 0.07),
              c(C.hi, 0.6),
              1.4,
            );
            for (let j = 1; j < 3; j++)
              line(
                x,
                [
                  [x0, -y1 + (j * y1 * 2) / 3],
                  [x0 + s * B * 0.53, -y1 + (j * y1 * 2) / 3],
                ],
                c(C.hi, 0.22),
                1,
              );
            line(
              x,
              [
                [x0 + s * B * 0.265, -y1],
                [x0 + s * B * 0.265, y1],
              ],
              c(C.hi, 0.22),
              1,
            );
          }
        });
        x.beginPath();
        x.roundRect(-B, -B, 2 * B, 2 * B, B * 0.1);
        x.fillStyle = c(C.bg);
        x.fill();
        x.fillStyle = c(C.hi, 0.05);
        x.fill();
        x.strokeStyle = c(C.hi, 0.9);
        x.lineWidth = 2;
        x.stroke();
        if (burn > 0) {
          const a = Math.atan2(-th[1], -th[0]),
            m = Math.max(Math.abs(Math.cos(a)), Math.abs(Math.sin(a))),
            q = B / m,
            e = [Math.cos(a) * q, Math.sin(a) * q],
            l = S * (0.5 + 0.12 * Math.sin(burn)),
            nx = -Math.sin(a),
            ny = Math.cos(a);
          area(
            x,
            [
              [e[0] + nx * S * 0.1, e[1] + ny * S * 0.1],
              [e[0] + Math.cos(a) * l, e[1] + Math.sin(a) * l],
              [e[0] - nx * S * 0.1, e[1] - ny * S * 0.1],
            ],
            c(C.hot, 0.75),
          );
        }
        x.beginPath();
        x.arc(0, 0, S * 1.03, 0, TAU);
        x.fillStyle = c(C.hi, 0.05);
        x.fill();
        x.strokeStyle = c(C.a);
        x.lineWidth = 2.2;
        x.stroke();
        for (let i = 0; i < n; i++) {
          const v = clamp(Math.hypot(U[i], W[i]) / 0.012);
          disc(x, X[i] * S, Y[i] * S, S * 0.043, c(C.a, 0.5 + 0.5 * v));
          if (v > 0.45) disc(x, X[i] * S, Y[i] * S, S * 0.026, c(C.hot, (v - 0.45) * 1.4));
        }
        const f = Math.hypot(fx, fy),
          L = S * 1.1 * Math.tanh(f * 9);
        if (L > S * 0.12) {
          const ux = fx / f,
            uy = fy / f,
            p = [ux * S * 1.03, uy * S * 1.03],
            q = [p[0] + ux * L, p[1] + uy * L],
            a = Math.max(7, S * 0.07);
          line(x, [p, q], c(C.hi), 3);
          line(
            x,
            [[q[0] - ux * a - uy * a, q[1] - uy * a + ux * a], q, [q[0] - ux * a + uy * a, q[1] - uy * a - ux * a]],
            c(C.hi),
            3,
          );
        }
        x.restore();
        const sm = w < 700;
        say(x, words('fuel tank', 'brandstoftank'), cx - B, cy - B - 12, c(C.a), 'left', sm ? 12 : 14);
        line(
          x,
          [
            [w / 2 - 58, h - 24],
            [w / 2 - 82, h - 24],
          ].reverse(),
          c(C.hi),
          3,
        );
        line(
          x,
          [
            [w / 2 - 64, h - 29],
            [w / 2 - 58, h - 24],
            [w / 2 - 64, h - 19],
          ],
          c(C.hi),
          3,
        );
        say(x, words('sloshing force', 'klotskracht'), w / 2 - 46, h - 19, c(C.hi, 0.85), 'left', sm ? 12 : 14);
      },
    };
  });

  // the two computation times grow at the same speed
  const race = $('.race');
  if (race)
    new IntersectionObserver(
      (e, o) => {
        if (e[0].isIntersecting) {
          race.classList.add('run');
          o.disconnect();
        }
      },
      { threshold: 0.6 },
    ).observe(race);
})();
