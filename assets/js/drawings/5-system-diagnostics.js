// System diagnostics: a fault on a transmission line.
(() => {
  const { TAU, clamp, ss, mix, fr, c, line, disc, say } = Drawings;

  // ── system diagnostics: the telegrapher's equation on a line with a fault. Below the line, time runs downwards ──
  Drawings.live('wire', d => {
    // travelling waves on a line without distortion: P runs to the right, M to the left, voltage P + M and current P - M (wave impedance 1)
    const N = 240,
      Rs = 0.3,
      RL = 2.6,
      loss = Math.exp(-0.12 / N),
      G = 5,
      every = 3,
      ROWS = 340,
      DV = new Float32Array(ROWS * N),
      DT = new Float32Array(ROWS * N),
      pic = document.createElement('canvas');
    pic.width = N;
    pic.height = ROWS;
    const px = pic.getContext('2d'),
      seq = [0.62, 0.36, 0.8];
    let P = new Float64Array(N),
      M = new Float64Array(N),
      k = Math.round(seq[0] * N),
      row,
      end,
      meas,
      t,
      turn = 0,
      own = false,
      rgb,
      carry;
    const adv = g => {
      const p = P[N - 1] * loss,
        m = M[0] * loss,
        a = P[k - 1] * loss,
        b = M[k] * loss,
        v = (2 * (a + b)) / (2 + g);
      for (let i = N - 1; i > 0; i--) P[i] = P[i - 1] * loss;
      for (let i = 0; i < N - 1; i++) M[i] = M[i + 1] * loss;
      P[k] = v - b;
      M[k - 1] = v - a;
      P[0] = (1 + m * (Rs - 1)) / (1 + Rs);
      M[N - 1] = (p * (RL - 1)) / (RL + 1);
    };
    const V = i => P[i] + M[i];
    for (let i = 0; i < 9000; i++) adv(0);
    const P0 = P.slice(),
      M0 = M.slice(),
      V0 = Float64Array.from(P0, (_, i) => V(i));
    const start = at => {
      k = Math.round(clamp(at, 0.08, 0.95) * N);
      P.set(P0);
      M.set(M0);
      row = t = carry = 0;
      meas = [];
      px.clearRect(0, 0, N, ROWS);
    };
    const put = r => {
      const im = px.createImageData(N, 1);
      for (let i = 0; i < N; i++) {
        const v = clamp(DV[r * N + i]),
          f = clamp(DT[r * N + i] * 6),
          o = i * 4;
        for (let j = 0; j < 3; j++) im.data[o + j] = mix(rgb.a[j], rgb.hot[j], f);
        im.data[o + 3] = 255 * clamp(0.62 * v + 0.6 * f);
      }
      px.putImageData(im, 0, r);
    };
    const next = () => {
      const old = Float64Array.from(P, (_, i) => V(i));
      for (let j = 0; j < every; j++) adv(G);
      for (let i = 0; i < N; i++) {
        DV[row * N + i] = Math.max(0, V0[i] - V(i));
        DT[row * N + i] = Math.abs(V(i) - old[i]);
      }
      meas.push([V(0), P[0] - M[0]]);
      put(row);
      row++;
    };
    const theme = () => {
      rgb = { a: d.C.a.split(',').map(Number), hot: d.C.hot.split(',').map(Number) };
      for (let r = 0; r < (row || 0); r++) put(r);
    };
    theme();
    start(seq[0]);
    return {
      theme,
      still() {
        while (row < ROWS) next();
        t = 99;
      },
      step(dt) {
        t += dt;
        if (t > 1.3 && row < ROWS) {
          carry += (dt * ROWS) / 11;
          while (carry > 1 && row < ROWS) {
            next();
            carry--;
          }
        }
        if (row >= ROWS && (end += dt) > (own ? 1e9 : 4.5)) {
          turn++;
          start(seq[turn % 3]);
        }
        if (row < ROWS) end = 0;
      },
      tap(x, y, w) {
        const g = this.g(w);
        own = true;
        start((x - g[0]) / (w - g[0]));
      },
      g(w) {
        const pad = w < 700 ? 16 : Math.max(76, (w - 1052) / 2);
        return [pad + (w < 700 ? 62 : 120), pad];
      },
      draw(x, w, h, C) {
        const sm = w < 700,
          [xl, pad] = this.g(w),
          L = w - xl,
          yg = h * (sm ? 0.36 : 0.4),
          X = i => xl + (L * i) / N,
          yt = yg + (sm ? 26 : 34),
          D = h - yt - (sm ? 6 : 10),
          n = sm ? 4 : w < 1000 ? 6 : 8,
          ph = yg * 0.82;
        // towers
        const tower = (X0, a = 0.62) => {
          const y = yg,
            W = ph * 0.13,
            top = y - ph;
          [
            [-1, 1],
            [1, -1],
          ].forEach(([s]) =>
            line(
              x,
              [
                [X0 + s * W, y],
                [X0 + s * W * 0.32, y - ph * 0.55],
                [X0 + s * W * 0.2, top],
              ],
              c(C.hi, a),
              1.3,
            ),
          );
          for (let i = 0; i < 6; i++) {
            const u = i / 6,
              v = (i + 1) / 6,
              q = s => W * mix(1, 0.24, Math.min(1, s * 1.25));
            line(
              x,
              [
                [X0 - q(u), y - ph * u],
                [X0 + q(v), y - ph * v],
              ],
              c(C.hi, a * 0.55),
              1,
            );
            line(
              x,
              [
                [X0 + q(u), y - ph * u],
                [X0 - q(v), y - ph * v],
              ],
              c(C.hi, a * 0.55),
              1,
            );
          }
          [0.62, 0.8, 0.97].forEach((u, i) =>
            line(
              x,
              [
                [X0 - ph * [0.3, 0.24, 0.16][i], y - ph * u],
                [X0 + ph * [0.3, 0.24, 0.16][i], y - ph * u],
              ],
              c(C.hi, a),
              1.5,
            ),
          );
        };
        line(
          x,
          [
            [pad, yg],
            [w, yg],
          ],
          c(C.hi, 0.28),
          1,
        );
        // conductors: bright where the voltage is as before the fault, hot at the wave front
        const V1 = i => (row ? DV[(row - 1) * N + i] : 0),
          F1 = i => (row ? DT[(row - 1) * N + i] : 0),
          span = L / (n - 0.5);
        for (let q = 0; q < 3; q++)
          for (let i = 0; i < N - 1; i += 2) {
            const at = j => {
                const s = fr((X(j) - xl) / span);
                return yg - ph * [0.62, 0.8, 0.97][q] + ph * 0.05 + ph * 0.34 * s * (1 - s);
              },
              f = clamp(F1(i) * 7),
              v = clamp(V1(i) * 1.3);
            line(
              x,
              [
                [X(i), at(i)],
                [X(i + 2), at(i + 2)],
              ],
              f > 0.12 ? c(C.hot, 0.5 + 0.5 * f) : c(C.a, 0.95 - 0.72 * v),
              1.6 + 3 * f,
            );
          }
        for (let i = 0; i < n; i++) tower(xl + i * span);
        // fault
        const xf = X(k),
          on = ss(1, 1.3, t);
        if (on) {
          const b = yg - ph * 0.52,
            z = [
              [xf + 5, b],
              [xf - 6, b + ph * 0.2],
              [xf + 3, b + ph * 0.2],
              [xf - 5, yg - 2],
            ];
          line(x, z, c(C.hot, on), sm ? 2.2 : 3);
        }
        line(
          x,
          [
            [xf, yg],
            [xf, yt + D],
          ],
          c(C.hi, 0.5),
          1,
          [2, 6],
        );
        const fx = clamp(xf, xl + 20, w - (sm ? 30 : 60));
        say(x, words('fault', 'fout'), fx + 10, yg + 18, c(C.hot), 'left', 13, 600);
        // space and time
        x.imageSmoothingEnabled = true;
        x.drawImage(pic, 0, 0, N, ROWS, xl, yt, L, D);
        const now = yt + (D * row) / ROWS;
        if (row && row < ROWS)
          line(
            x,
            [
              [pad, now],
              [w, now],
            ],
            c(C.hi, 0.5),
            1,
          );
        // what the station sees
        const mw = xl - pad - (sm ? 8 : 16),
          tr = j =>
            meas
              .map((m, i) => [pad + mw * (j ? clamp((m[1] - 0.15) / 3.2) : clamp(m[0])), yt + (D * i) / ROWS])
              .filter((_, i) => !(i % 2) || i === meas.length - 1);
        if (meas.length > 1) {
          line(x, tr(1), c(C.hi, 0.85), 1.8);
          line(x, tr(0), c(C.a), 2.4);
        }
        disc(x, xl, yg, 5.5, c(C.bg));
        x.beginPath();
        x.arc(xl, yg, 5.5, 0, TAU);
        x.strokeStyle = c(C.hi);
        x.lineWidth = 2;
        x.stroke();
        if (!sm) {
          say(x, words('voltage', 'spanning'), pad, yt - 11, c(C.a), 'left', 12);
          say(x, words('current', 'stroom'), xl - 16, yt - 11, c(C.hi, 0.85), 'right', 12);
          say(x, words('time', 'tijd'), xl + 12, yt + D - 12, c(C.hi, 0.75));
          x.save();
          line(
            x,
            [
              [xl + 26, yt + D - 58],
              [xl + 26, yt + D - 32],
            ],
            c(C.hi, 0.75),
            1.3,
          );
          line(
            x,
            [
              [xl + 22, yt + D - 37],
              [xl + 26, yt + D - 32],
              [xl + 30, yt + D - 37],
            ],
            c(C.hi, 0.75),
            1.3,
          );
          x.restore();
        }
      },
    };
  });
})();
