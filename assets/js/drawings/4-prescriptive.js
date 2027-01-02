// Prescriptive control systems: the card in the opening, and the dose titration.
(() => {
  const { calm, TAU, clamp, ss, c, line, area, disc, say, label, rng, gauss } = Drawings;

  // Forty oscillators locked in one rhythm. The dose rises only as long as the rhythm is too strong, then stays.
  Drawings.figure('rhythm', () => {
    const N = 40,
      L = 13,
      th = new Float64Array(N),
      om = new Float64Array(N),
      H = 150;
    let t, dose, hist, dh, acc, sample, R, psi;
    const reset = () => {
      const r = rng(11);
      for (let i = 0; i < N; i++) {
        th[i] = 0.35 * gauss(r);
        om[i] = TAU * 0.85 + 1.25 * gauss(r);
      }
      t = dose = acc = sample = 0;
      hist = [];
      dh = [];
      R = 1;
      psi = 0;
    };
    reset();
    const step = dt => {
      if (t > L) reset();
      let a = 0,
        b = 0;
      for (let i = 0; i < N; i++) {
        a += Math.cos(th[i]);
        b += Math.sin(th[i]);
      }
      a /= N;
      b /= N;
      R = Math.hypot(a, b);
      psi = Math.atan2(b, a);
      const K = 6 * (1 - 1.25 * dose);
      for (let i = 0; i < N; i++) th[i] += dt * (om[i] + K * R * Math.sin(psi - th[i]));
      t += dt;
      if (t > 2.4 && (acc += dt) > 1.15) {
        acc = 0;
        if (R > 0.3 && dose < 1) dose = Math.min(1, dose + 0.26);
      }
      if ((sample += dt) > L / H) {
        sample = 0;
        hist.push(R * Math.cos(psi));
        dh.push(dose);
      }
    };
    return {
      L,
      still: 12.2,
      step,
      reset,
      draw(x, w, h, C, big) {
        const fade = 1 - ss(L - 0.5, L, t),
          r = Math.min(h * 0.36, w * 0.19),
          cx = w * 0.235,
          cy = h * 0.5;
        x.globalAlpha = fade;
        x.beginPath();
        x.arc(cx, cy, r, 0, TAU);
        x.strokeStyle = c(C.hi, 0.22);
        x.lineWidth = 1;
        x.stroke();
        x.beginPath();
        x.moveTo(cx, cy);
        x.lineTo(cx + r * R * Math.cos(psi), cy - r * R * Math.sin(psi));
        x.strokeStyle = c(C.hot, 0.9);
        x.lineWidth = big ? 2.2 : 1.6;
        x.stroke();
        for (let i = 0; i < N; i++) {
          x.beginPath();
          x.arc(cx + r * Math.cos(th[i]), cy - r * Math.sin(th[i]), big ? 3 : 2.1, 0, TAU);
          x.fillStyle = c(C.a, 0.85);
          x.fill();
        }
        const x0 = w * 0.5,
          x1 = w * 0.97,
          X = i => x0 + ((x1 - x0) * i) / H,
          ym = h * 0.32,
          am = h * 0.2,
          yb = h * 0.9;
        x.fillStyle = c(C.hi, 0.09);
        x.fillRect(x0, ym - 0.3 * am, x1 - x0, 0.6 * am);
        x.beginPath();
        hist.forEach((v, i) => x[i ? 'lineTo' : 'moveTo'](X(i), ym - v * am));
        x.strokeStyle = c(C.a);
        x.lineWidth = big ? 1.9 : 1.5;
        x.lineJoin = 'round';
        x.stroke();
        x.beginPath();
        x.moveTo(x0, yb);
        dh.forEach((v, i) => x.lineTo(X(i), yb - v * h * 0.22));
        x.lineTo(X(Math.max(0, dh.length - 1)), yb);
        x.closePath();
        x.fillStyle = c(C.a, 0.2);
        x.fill();
        x.beginPath();
        dh.forEach((v, i) => x[i ? 'lineTo' : 'moveTo'](X(i), yb - v * h * 0.22));
        x.strokeStyle = c(C.hot);
        x.lineWidth = big ? 2 : 1.6;
        x.stroke();
        if (big) {
          label(x, words('oscillation', 'oscillatie'), x1, 14, c(C.hi, 0.65), 'right');
          label(x, words('dose', 'dosis'), x0, h * 0.6, c(C.hi, 0.65));
        }
        x.globalAlpha = 1;
      },
    };
  });

  // ── prescriptive control: sixty coupled oscillators; the dose is raised only while the oscillation leaves the target range ──
  Drawings.live('titration', d => {
    let H,
      t = 0,
      T = 24;
    const hold = 5,
      sp = 1.5;
    const run = () => {
      const r = rng(11),
        N = 60,
        th = Array.from({ length: N }, () => 0.3 * gauss(r)),
        om = Array.from({ length: N }, () => TAU * 0.95 + 1.05 * gauss(r)),
        dt = 1 / 60,
        out = [];
      let dose = 0,
        acc = 0,
        a,
        b;
      for (let k = 0; k * dt < T; k++) {
        a = b = 0;
        for (const q of th) {
          a += Math.cos(q);
          b += Math.sin(q);
        }
        a /= N;
        b /= N;
        const R = Math.hypot(a, b),
          p = Math.atan2(b, a),
          g = 6 * (1 - 1.2 * dose);
        for (let i = 0; i < N; i++) th[i] += dt * (om[i] + g * R * Math.sin(p - th[i]));
        if (k * dt > T * 0.2 && (acc += dt) > T * 0.085) {
          acc = 0;
          if (R > 0.24 && dose < 1) dose = Math.min(1, dose + 0.2);
        }
        if (!(k % 2)) out.push([k * dt, R * Math.cos(p), dose]);
      }
      return out;
    };
    return {
      size(w) {
        T = clamp(w / 48, 9, 30);
        H = run();
        if (calm.matches) t = T;
      },
      still() {
        t = T;
      },
      step(dt) {
        t += dt * sp;
        if (t > T + hold * sp) t = 0;
      },
      draw(x, w, h, C) {
        const sm = w < 700,
          pad = sm ? 32 : Math.max(64, (w - 1052) / 2),
          X = s => (w * s) / T,
          ym = h * 0.36,
          am = h * 0.25,
          yb = h - 14,
          n = H.findIndex(q => q[0] > t),
          P = n < 0 ? H : H.slice(0, n),
          gone = 1 - ss(T + hold * sp - 0.7, T + hold * sp, t);
        if (P.length < 2) return;
        x.globalAlpha = gone;
        x.fillStyle = c(C.hi, 0.07);
        x.fillRect(0, ym - am * 0.3, w, am * 0.6);
        say(x, words('target range', 'doelbereik'), w - pad, ym - am * 0.3 - 9, c(C.hi, 0.7), 'right');
        say(x, words('neural oscillation', 'neurale oscillatie'), pad, ym - am - 14, c(C.a));
        const lp = P[P.length - 1],
          ds = P.map(q => [X(q[0]), yb - q[2] * h * 0.2]);
        line(
          x,
          P.map(q => [X(q[0]), ym - q[1] * am]),
          c(C.a),
          sm ? 2 : 2.6,
        );
        area(x, [...ds, [X(lp[0]), yb], [0, yb]], c(C.a, 0.14));
        line(x, ds, c(C.hot), sm ? 2.2 : 3);
        say(x, words('dose', 'dosis'), pad, yb - 12, c(C.hot));
        if (t < T) {
          line(
            x,
            [
              [X(lp[0]), ym - am * 1.05],
              [X(lp[0]), yb],
            ],
            c(C.hi, 0.22),
            1,
          );
          disc(x, X(lp[0]), ym - lp[1] * am, sm ? 4 : 5, c(C.hot));
          disc(x, X(lp[0]), yb - lp[2] * h * 0.2, sm ? 4 : 5, c(C.hot));
        }
        x.globalAlpha = 1;
      },
    };
  });
})();
