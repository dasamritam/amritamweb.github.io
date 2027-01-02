// Research manifesto: the same beam under two designs, in 3D.
(() => {
  const { TAU, c, line, clock } = Drawings;

  // Three closed loops on a clamped beam that is released from a bent position.
  // Beam: w_tt + 0.2 w_t + 2e-4 w_xxxxt + w_xxxx = b f on [0, 1], clamped at 0 and free at 1; force f at x = 0.3, y = w_t measured at x = 0.7.
  // Design on the approximation: LQG for the first two bending modes. Largest real part: -2.52 on the two modes, +5.39 on the beam.
  // Design on the beam equation: the same feedback gain, but the observer is the beam equation itself, corrected by 8 (y - v_t(0.7)) at the sensor.
  // The energy of the estimation error then decreases for every bending mode, and the beam is stable: largest real part -0.48.
  // Without a controller the same beam keeps swinging: largest real part -0.10 (the outline in the drawing).
  // Computed with SciPy; the same with 8 modes and with 40 to 80 finite elements.
  const Beam = (() => {
    const K = [17.31382, 257.99894, 24.22311, 22.6894],
      G = [-0.00774, 0.01302, 4.81807, 18.76138],
      T = 1.7,
      NT = 1021,
      NX = 49,
      dt = 0.0005,
      memo = {},
      k0 = 8;
    const B = [1.87510407, 4.69409113, 7.85475744, 10.99554073, 14.13716839, 17.27875953, 20.42035225, 23.5619449],
      om = B.map(b => b * b),
      dm = om.map(o => 0.2 + 2e-4 * o * o);
    const phi = (k, s) => {
      const b = B[k],
        q = (Math.cos(b) + Math.cosh(b)) / (Math.sin(b) + Math.sinh(b));
      return ((1 - q) * Math.exp(b * s) + (1 + q) * Math.exp(-b * s)) / 2 - Math.cos(b * s) + q * Math.sin(b * s);
    };
    const act = B.map((_, k) => phi(k, 0.3)),
      sen = B.map((_, k) => phi(k, 0.7)),
      force = (n, m, z) =>
        m === 0 ? 0 : -(K[0] * z[2 * n] + K[1] * z[2 * n + 1] + K[2] * z[2 * n + m] + K[3] * z[2 * n + m + 1]);
    // n modes for the beam, m modes for the observer inside the controller
    const rhs = (n, m, z) => {
      const d = new Float64Array(2 * n + 2 * m),
        o = 2 * n,
        f = force(n, m, z);
      let e = 0;
      for (let k = 0; k < n; k++) {
        d[k] = z[n + k];
        d[n + k] = -(om[k] ** 2) * z[k] - dm[k] * z[n + k] + act[k] * f;
        e += sen[k] * z[n + k];
      }
      for (let k = 0; k < m; k++) e -= sen[k] * z[o + m + k];
      for (let k = 0; k < m; k++) {
        d[o + k] = z[o + m + k] + (m === 2 ? G[k] * e : 0);
        d[o + m + k] = -(om[k] ** 2) * z[o + k] - dm[k] * z[o + m + k] + act[k] * f + (m === 2 ? G[2 + k] : k0 * sen[k]) * e;
      }
      return d;
    };
    return {
      T,
      NT,
      NX,
      run(n, m, end = T) {
        const id = n + ' ' + m;
        if (memo[id]) return memo[id];
        let z = new Float64Array(2 * n + 2 * m);
        const J = Math.min(NT, Math.round((end / T) * (NT - 1)) + 1),
          W = new Float32Array(J * NX),
          F = new Float32Array(J),
          sub = Math.ceil(T / (NT - 1) / dt),
          H = T / (NT - 1) / sub,
          add = (a, b, h) => a.map((v, i) => v + h * b[i]),
          shape = B.map((_, k) => Array.from({ length: NX }, (_, i) => phi(k, i / (NX - 1))));
        for (let k = 0; k < n; k++) {
          let a = 0,
            q = 0;
          for (let i = 0; i < 2000; i++) {
            const s = (i + 0.5) / 2000,
              p = phi(k, s);
            a += ((s * s * (3 - s)) / 2) * p;
            q += p * p;
          }
          z[k] = a / q;
        } // the shape held by a force at the tip
        for (let j = 0; j < J; j++) {
          for (let i = 0; i < NX; i++) {
            let v = 0;
            for (let k = 0; k < n; k++) v += z[k] * shape[k][i];
            W[j * NX + i] = v;
          }
          F[j] = force(n, m, z);
          for (let q = 0; q < sub; q++) {
            const a = rhs(n, m, z),
              b = rhs(n, m, add(z, a, H / 2)),
              c1 = rhs(n, m, add(z, b, H / 2)),
              e = rhs(n, m, add(z, c1, H));
            z = z.map((v, i) => v + (H / 6) * (a[i] + 2 * b[i] + 2 * c1[i] + e[i]));
          }
        }
        return (memo[id] = { W, F, J });
      },
    };
  })();
  const HOLD = 1.2,
    RUN = 13.4,
    STOP = 1.1,
    LOOP = 18; // seconds: held, then slowed down so that the vibration can be followed; the unstable run is stopped at time 1.1
  const ROWS = [
    [2, 2, Beam.T, words('Approximation', 'Benadering'), [words('controller designed', 'regelaar op basis'), words('on the approximation', 'van de benadering')], words('stable', 'stabiel')],
    [8, 2, STOP, words('System', 'Systeem'), [words('the same controller', 'dezelfde regelaar')], words('unstable', 'instabiel')],
    [8, 8, Beam.T, words('System', 'Systeem'), [words('controller designed', 'regelaar op basis'), words('on the system', 'van het systeem')], words('stable', 'stabiel')],
  ];
  Drawings.figure(
    'guarantee',
    clock(LOOP, 17, (x, w, h, C, t) => {
      const two = w < 600,
        u = Math.min(1, Math.max(0, (t - HOLD) / RUN)),
        a = (two ? 0.16 : 0.34) + (two ? 0.02 : 0.045) * Math.sin((t / LOOP) * TAU),
        p = two ? 0.6 : 0.43,
        D = two ? (w < 300 ? 1.36 : 0.78) : 0.42,
        S = two ? Math.min(w * 0.47, (w - 140) / (1.02 + 0.35 * D)) : Math.min(w * 0.5, h * 0.983),
        amp = two ? 0.12 : 0.105,
        wd = two ? 0.19 : 0.15,
        th = two ? 0.04 : 0.028;
      const ca = Math.cos(a),
        sa = Math.sin(a),
        cp = Math.cos(p),
        sp = Math.sin(p),
        ox = two ? 19 : w * 0.15,
        oy = h * (two ? 0.76 : 0.61);
      const pr = (X, Y, Z) => {
        const d = -X * sa + Y * ca;
        return [ox + S * (X * ca + Y * sa), oy - S * (Z * cp + d * sp)];
      };
      const face = (P, fill, edge) => {
        x.beginPath();
        P.forEach((q, i) => x[i ? 'lineTo' : 'moveTo'](q[0], q[1]));
        x.closePath();
        if (fill) {
          x.fillStyle = fill;
          x.fill();
        }
        if (edge) {
          x.strokeStyle = edge;
          x.lineWidth = 1;
          x.stroke();
        }
      };
      const mix = (rgb, to, m) =>
          rgb
            .split(',')
            .map((v, i) => Math.round(+v + (to[i] - v) * m))
            .join(','),
        bg = C.bg.split(',').map(Number),
        Z0 = two ? -0.24 : -0.19,
        y0 = -0.12,
        y1 = 2 * D + wd + 0.12;
      // floor and wall
      for (let i = 0; i <= 5; i++) line(x, [pr(i * 0.22, y0, Z0), pr(i * 0.22, y1, Z0)], c(C.hi, 0.09), 1);
      for (let i = 0; i <= 5; i++) {
        const Y = y0 + ((y1 - y0) * i) / 5;
        line(x, [pr(0, Y, Z0), pr(1.1, Y, Z0)], c(C.hi, 0.09), 1);
      }
      face([pr(0, y0, Z0), pr(0, y1, Z0), pr(0, y1, 0.15), pr(0, y0, 0.15)], c(C.hi, 0.1), c(C.hi, 0.4));
      face([pr(0, y0, Z0), pr(-0.06, y0, Z0), pr(-0.06, y0, 0.15), pr(0, y0, 0.15)], c(C.hi, 0.2), c(C.hi, 0.4));
      face([pr(0, y0, 0.15), pr(-0.06, y0, 0.15), pr(-0.06, y1, 0.15), pr(0, y1, 0.15)], c(C.hi, 0.28), c(C.hi, 0.4));
      ROWS.forEach(([n, m, end, name, how, state], i) => {
        const { W, F, J } = Beam.run(n, m, end),
          nn = Math.min(J - 1, u * (Beam.NT - 1)),
          j = Math.floor(nn),
          f = nn - j,
          j1 = Math.min(J - 1, j + 1),
          done = nn >= J - 1 || (i !== 1 && u >= 1),
          ghost = i === 0,
          col = ghost ? C.hot : C.a,
          Y = (2 - i) * D,
          N = Beam.NX,
          at = s => amp * (W[j * N + s] * (1 - f) + W[j1 * N + s] * f),
          Q = Array.from({ length: N }, (_, s) => [s / (N - 1), at(s)]);
        // shadow on the floor
        face(
          [
            ...Q.map(q => pr(q[0], Y, Z0)),
            ...Q.slice()
              .reverse()
              .map(q => pr(q[0], Y + wd, Z0)),
          ],
          c(C.hi, 0.07),
        );
        // rest position, and where the beam has been during the last period
        x.setLineDash([4, 5]);
        line(x, [pr(0, Y + wd / 2, 0), pr(1, Y + wd / 2, 0)], c(C.hi, 0.4), 1.1);
        x.setLineDash([]);
        const past = Math.min(j, 68);
        if (past > 2 && !ghost) {
          const lo = [],
            hi = [];
          for (let s = 0; s < N; s++) {
            let A = 9,
              B = -9;
            for (let q = j - past; q <= j; q += 2) {
              const v = W[q * N + s];
              if (v < A) A = v;
              if (v > B) B = v;
            }
            hi.push(pr(s / (N - 1), Y + wd / 2, amp * B));
            lo.unshift(pr(s / (N - 1), Y + wd / 2, amp * A));
          }
          face([...hi, ...lo], c(col, 0.13));
        }
        // the beam: upper or lower side, front side, end
        const dark = bg[0] < 128,
          top = dark ? mix(col, [255, 255, 255], 0.16) : col,
          front = mix(col, [0, 0, 0], dark ? 0.42 : 0.34),
          al = ghost ? 0.34 : 1,
          e = th / 2;
        if (ghost)
          face(
            [
              ...Q.map(q => pr(q[0], Y, q[1] + e)),
              ...Q.slice()
                .reverse()
                .map(q => pr(q[0], Y + wd, q[1] + e)),
            ],
            c(top, al),
          );
        else
          for (let s = 0; s < N - 1; s++) {
            const [X0, z0] = Q[s],
              [X1, z1] = Q[s + 1],
              slope = (z1 - z0) / (X1 - X0);
            face(
              [
                pr(X0, Y, z0 + e),
                pr(X1 + 0.003, Y, z1 + 0.003 * slope + e),
                pr(X1 + 0.003, Y + wd, z1 + 0.003 * slope + e),
                pr(X0, Y + wd, z0 + e),
              ],
              c(mix(top, [0, 0, 0], Math.max(0, Math.min(0.34, 0.1 + slope * 0.45)))),
            );
          }
        face(
          [
            ...Q.map(q => pr(q[0], Y, q[1] + e)),
            ...Q.slice()
              .reverse()
              .map(q => pr(q[0], Y, q[1] - e)),
          ],
          c(front, al),
          ghost ? c(col, 0.9) : null,
        );
        {
          const z = Q[N - 1][1];
          face(
            [pr(1, Y, z + e), pr(1, Y + wd, z + e), pr(1, Y + wd, z - e), pr(1, Y, z - e)],
            c(mix(col, [0, 0, 0], 0.16), al),
            ghost ? c(col, 0.9) : null,
          );
          if (ghost) {
            line(
              x,
              Q.map(q => pr(q[0], Y + wd, q[1] + e)),
              c(col, 0.9),
              1,
            );
          }
        }
        if (i === 2) {
          const O = Beam.run(8, 0).W,
            o = Array.from({ length: N }, (_, s) => [s / (N - 1), amp * (O[j * N + s] * (1 - f) + O[j1 * N + s] * f)]),
            oc = c(C.hi, 0.62);
          [
            [0, e],
            [0, -e],
            [wd, e],
          ].forEach(([dy, dz]) =>
            line(
              x,
              o.map(q => pr(q[0], Y + dy, q[1] + dz)),
              oc,
              1.2,
            ),
          );
          const z = o[N - 1][1];
          face([pr(1, Y, z + e), pr(1, Y + wd, z + e), pr(1, Y + wd, z - e), pr(1, Y, z - e)], null, oc);
        }
        // the sensor, and the force of the controller
        const yc = Y + wd / 2,
          sn = pr(0.7, yc, at(Math.round(0.7 * (N - 1))) + e);
        x.beginPath();
        x.ellipse(sn[0], sn[1], two ? 3.6 : 6, two ? 2.2 : 3.4, 0, 0, TAU);
        x.fillStyle = c(C.bg);
        x.fill();
        x.strokeStyle = c(C.hi);
        x.lineWidth = two ? 1.3 : 2;
        x.stroke();
        const g = done ? 0 : Math.tanh((F[j] * (1 - f) + F[j1] * f) / 12) * (u > 0 ? 0.17 : 0),
          sg = Math.sign(g) || 1;
        if (Math.abs(g) > 0.012) {
          const z = at(Math.round(0.3 * (N - 1))) - sg * (e + 0.008),
            P = pr(0.3, sg > 0 ? Y : yc, z),
            R = pr(0.3, sg > 0 ? Y : yc, z - g),
            ar = two ? 4.5 : 7,
            lw = two ? 2 : 2.8;
          line(x, [R, P], c(C.hi), lw);
          line(x, [[P[0] - ar, P[1] + sg * ar], P, [P[0] + ar, P[1] + sg * ar]], c(C.hi), lw);
        }
        // what is what
        const out = (X, Y, fs) => {
          x.strokeStyle = c(C.hi, 0.62);
          x.lineWidth = 1.2;
          x.strokeRect(X + 0.5, Y - fs * 0.62, fs * 1.5, fs * 0.5);
          x.font = `500 ${fs}px ${theme.font}`;
          x.fillStyle = c(C.hi, 0.72);
          x.fillText(words('without controller', 'zonder regelaar'), X + fs * 1.5 + 6, Y);
        };
        const L = pr(1, Y + wd, 0),
          lx = L[0] + (two ? 9 : 30),
          ly = L[1] + (two ? -6 : 0),
          fs = two ? 12 : 18;
        x.textAlign = 'left';
        x.font = `600 ${fs}px ${theme.font}`;
        x.fillStyle = c(col);
        x.fillText(name, lx, ly);
        if (two) {
          x.font = `500 10.5px ${theme.font}`;
          x.fillStyle = c(C.hi, 0.72);
          how.forEach((q, k) => x.fillText(q, lx, ly + 13 * (k + 1)));
          if (done) {
            x.font = `600 ${fs}px ${theme.font}`;
            x.fillStyle = c(C.hi);
            x.fillText(state, lx, ly + 15 + 13 * how.length);
          }
          if (i === 2) out(w - 128, h - 10, 10.5);
        } else {
          const nw = x.measureText(name).width;
          if (done) {
            x.fillStyle = c(C.hi);
            x.fillText(state, lx + nw + 10, ly);
          }
          x.font = `500 14px ${theme.font}`;
          x.fillStyle = c(C.hi, 0.72);
          how.forEach((q, k) => x.fillText(q, lx, ly + 22 + 18 * k));
          if (i === 2) out(lx, ly + 62, 14);
        }
      });
    }),
  );
})();
