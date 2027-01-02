// Infinite-dimensional control systems: a field that is controlled to a wanted profile.
(() => {
  const { TAU, ss, c, label, rng } = Drawings;

  // A field on a disc, simulated as a wave equation. The loop closes and the field settles into the wanted profile.
  Drawings.figure('field', () => {
    const N = 33,
      L = 11,
      e = new Float32Array(N * N),
      v = new Float32Array(N * N),
      on = [],
      prof = new Float32Array(N * N);
    for (let j = 1; j < N - 1; j++)
      for (let i = 1; i < N - 1; i++) {
        const X = (i / (N - 1)) * 2 - 1,
          Y = (j / (N - 1)) * 2 - 1,
          r = X * X + Y * Y;
        if (r < 0.97) {
          on.push(j * N + i);
          prof[j * N + i] =
            1.05 *
            [
              [0.52, 0],
              [-0.52, 0],
              [0, 0.52],
              [0, -0.52],
            ].reduce((s, [a, b]) => s + Math.exp(-13 * ((X - a) ** 2 + (Y - b) ** 2)), 0) *
            Math.min(1, (1 - r) * 4);
        }
      }
    let r = rng(4),
      kick = 0,
      t = 0;
    const step = dt => {
      const T = t % L,
        closed = T > 4.2 && T < 10.2;
      if (!closed && (kick -= dt) < 0 && T < 4) {
        kick = 0.42;
        const a = r() * TAU,
          q = 0.75 * Math.sqrt(r()),
          X0 = q * Math.cos(a),
          Y0 = q * Math.sin(a),
          s = r() < 0.4 ? -3 : 3.9;
        for (const k of on) {
          const X = ((k % N) / (N - 1)) * 2 - 1,
            Y = (((k / N) | 0) / (N - 1)) * 2 - 1;
          v[k] += s * Math.exp(-26 * ((X - X0) ** 2 + (Y - Y0) ** 2));
        }
      }
      const goal = closed ? 1 : 0,
        K = closed ? 9 : 0,
        D = closed ? 4.4 : 0.5;
      for (const k of on) {
        const lap = e[k - 1] + e[k + 1] + e[k - N] + e[k + N] - 4 * e[k],
          w = goal * prof[k];
        v[k] +=
          dt *
          (26 * (lap - (closed ? prof[k - 1] + prof[k + 1] + prof[k - N] + prof[k + N] - 4 * prof[k] : 0)) -
            D * v[k] -
            K * (e[k] - w));
      }
      for (const k of on) e[k] += dt * v[k];
      t += dt;
    };
    return {
      L,
      still: 9.4,
      step,
      reset() {
        e.fill(0);
        v.fill(0);
        r = rng(4);
        t = kick = 0;
      },
      draw(x, w, h, C, big) {
        const S = Math.min(w * 0.44, h * 0.72),
          cy = h * 0.62,
          tilt = 0.46,
          Z = S * 0.52,
          T = t % L,
          shut = ss(4.2, 4.7, T) * (1 - ss(10.2, 10.7, T));
        x.lineJoin = 'round';
        const g = x.createLinearGradient(0, cy - S * tilt - Z, 0, cy + S * tilt);
        g.addColorStop(0, c(C.hot));
        g.addColorStop(0.5, c(C.a, 0.95));
        g.addColorStop(1, c(C.a, 0.6));
        const every = big || S > 90 ? 1 : 2;
        for (let j = 1; j < N - 1; j += every) {
          const Y = (j / (N - 1)) * 2 - 1,
            half = Math.sqrt(Math.max(0, 1 - Y * Y));
          if (half < 0.12) continue;
          const by = cy + Y * S * tilt,
            pts = [];
          for (let i = 0; i < N; i++) {
            const X = (i / (N - 1)) * 2 - 1;
            if (Math.abs(X) <= half) pts.push([w / 2 + X * S, by - 1.45 * Math.tanh(e[j * N + i] / 1.45) * Z]);
          }
          const row = () => {
            x.beginPath();
            pts.forEach((p, i) => x[i ? 'lineTo' : 'moveTo'](p[0], p[1]));
          };
          // this row hides what lies behind it
          row();
          x.lineTo(pts.at(-1)[0], by + S * 0.12);
          x.lineTo(pts[0][0], by + S * 0.12);
          x.closePath();
          x.globalCompositeOperation = 'destination-out';
          x.fillStyle = '#000';
          x.fill();
          x.globalCompositeOperation = 'source-over';
          row();
          x.strokeStyle = g;
          x.lineWidth = big ? 1.25 : 1;
          x.stroke();
        }
        // the controller acts from the rim
        for (let i = 0; i < 20; i++) {
          const a = (i / 20) * TAU;
          x.beginPath();
          x.arc(w / 2 + 1.06 * S * Math.cos(a), cy + 1.1 * S * tilt * Math.sin(a), big ? 2.2 : 1.6, 0, TAU);
          x.fillStyle = c(shut > 0.5 ? C.hot : C.hi, 0.28 + 0.72 * shut);
          x.fill();
        }
        if (big) label(x, shut > 0.5 ? words('closed loop', 'gesloten lus') : words('open loop', 'open lus'), 10, 18, c(shut > 0.5 ? C.hot : C.hi, 0.85));
      },
    };
  });
})();
