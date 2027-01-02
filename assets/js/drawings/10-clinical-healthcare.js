// Clinical healthcare: closed-loop deep brain stimulation.
(() => {
  const { TAU, ss, mix, fr, c, line, disc, say } = Drawings;

  // ── clinical healthcare: the system for deep brain stimulation: electrode, wire under the skin, pulse generator ──
  Drawings.live('dbs', d => {
    const brain = new Path2D(
        'M12 5.2c-1-.9-2.4-1.5-3.9-1.5C5.2 3.7 2.9 6 2.9 8.9c0 .9.2 1.7.6 2.4-.5.8-.8 1.7-.8 2.6 0 2.6 2.1 4.8 4.8 4.8H12c0 0 4.5 0 4.5 0 2.7 0 4.8-2.2 4.8-4.8 0-.9-.3-1.8-.8-2.6.4-.7.6-1.5.6-2.4 0-2.9-2.3-5.2-5.2-5.2-1.5 0-2.9.6-3.9 1.5',
      ),
      gyri = new Path2D(
        'M12 5.4V18.4M6 7.2c1.5-.7 2.7.1 2.6 1.4M4.6 11.4c1.6-.9 3.4-.2 3.5 1.3M6.2 16c.3-1.4 1.6-2 2.9-1.5M10 10.4c-.9.4-1.4 1.2-1.2 2.1M18 7.2c-1.5-.7-2.7.1-2.6 1.4M19.4 11.4c-1.6-.9-3.4-.2-3.5 1.3M17.8 16c-.3-1.4-1.6-2-2.9-1.5M14 10.4c.9.4 1.4 1.2 1.2 2.1',
      );
    const half = [
        [
          [0, 0.55],
          [0.9, 0.55, 1.72, 1.15, 1.75, 2.35],
          [1.77, 2.75, 1.7, 3.1, 1.62, 3.35],
          [1.45, 4.5, 0.8, 5.2, 0, 5.22],
        ],
        [
          [1.0, 4.78],
          [0.92, 5.6, 0.95, 6.1, 1.25, 6.35],
          [2.1, 6.95, 3.6, 7.05, 4.1, 8.1],
          [4.5, 9.2, 4.6, 11, 4.7, 13],
        ],
      ],
      wire = [
        [0.98, 0.72],
        [1.9, 0.75, 2.02, 2.2, 1.84, 3.2],
        [1.6, 4.4, 1.1, 5, 1.12, 5.7],
        [1.16, 6.7, 1.75, 7.0, 2.0, 7.75],
      ];
    let t = 0;
    const bez = (p, q, u) => {
        const v = 1 - u;
        return [0, 1].map(i => v ** 3 * p[i] + 3 * v * v * u * q[i] + 3 * v * u * u * q[2 + i] + u ** 3 * q[4 + i]);
      },
      W = [];
    {
      let p = wire[0];
      wire.slice(1).forEach(q => {
        for (let i = 0; i <= 24; i++) W.push(bez(p, q, i / 24));
        p = q.slice(4);
      });
    }
    const cells = Array.from({ length: 46 }, (_, i) => {
      const a = i * 2.39996,
        r = 0.93 * Math.sqrt((i + 0.5) / 46);
      return [12 + 7.6 * r * Math.cos(a), 11.3 + 5.9 * r * Math.sin(a), fr(i * 0.618) * TAU];
    });
    return {
      still() {
        t = 9;
      },
      step(dt) {
        t += dt;
      },
      draw(x, w, h, C) {
        const s = Math.min(w / 9.6, h / 9.4),
          cx = w * 0.5,
          T = t % 16,
          on = ss(4, 8, T) * (1 - ss(14.4, 15.6, T)),
          P = (a, b) => [cx + a * s, (b - 0.1) * s + 12],
          b = (2.86 / 18.4) * s,
          sm = w < 480;
        [1, -1].forEach(f => {
          x.beginPath();
          half.forEach(g =>
            g.forEach((q, i) =>
              i
                ? x.bezierCurveTo(...P(f * q[0], q[1]), ...P(f * q[2], q[3]), ...P(f * q[4], q[5]))
                : x.moveTo(...P(f * q[0], q[1])),
            ),
          );
          x.strokeStyle = c(C.hi, 0.75);
          x.lineWidth = 2;
          x.stroke();
          x.beginPath();
          x.moveTo(...P(f * 1.73, 2.55));
          x.bezierCurveTo(...P(f * 2.15, 2.3), ...P(f * 2.05, 3.4), ...P(f * 1.62, 3.45));
          x.lineWidth = 1.6;
          x.stroke();
          line(x, [P(f * 0.55, 7.35), P(f * 1.7, 7.0), P(f * 3.1, 7.32)], c(C.hi, 0.3), 1.4);
        });
        x.save();
        const o = P(0, 2.12);
        x.translate(o[0] - 12 * b, o[1] - 11.2 * b);
        x.scale(b, b);
        x.fillStyle = c(C.a, 0.12);
        x.fill(brain);
        x.strokeStyle = c(C.a, 0.95);
        x.lineWidth = 2 / b;
        x.stroke(brain);
        x.strokeStyle = c(C.a, 0.4);
        x.lineWidth = 1.4 / b;
        x.stroke(gyri);
        x.restore();
        const G = (a, e) => [o[0] + (a - 12) * b, o[1] + (e - 11.2) * b];
        cells.forEach(q => {
          const p = G(q[0], q[1]),
            f = Math.max(0, Math.sin(t * 4.4 + q[2] * on)) ** 3;
          disc(x, p[0], p[1], s * (0.028 + 0.05 * f * (1 - 0.45 * on)), c(C.a, 0.3 + 0.7 * f));
        });
        // electrode, wire, pulse generator
        const tip = P(0.34, 2.62),
          en = P(0.98, 0.72);
        line(
          x,
          W.map(q => P(...q)),
          c(C.hi, 0.85),
          2.4,
        );
        line(x, [en, tip], c(C.hi), 3.4);
        for (let i = 0; i < 4; i++) {
          const u = 1 - i * 0.075;
          disc(x, mix(en[0], tip[0], u), mix(en[1], tip[1], u), s * 0.052, c(C.hot));
        }
        for (let i = 0; i < 3; i++) {
          const u = fr(t * 0.8 + i / 3);
          x.beginPath();
          x.arc(tip[0], tip[1], s * (0.1 + 0.75 * u), 0, TAU);
          x.strokeStyle = c(C.hot, on * 0.9 * (1 - u));
          x.lineWidth = 2;
          x.stroke();
        }
        const g = P(1.55, 7.75);
        x.beginPath();
        x.roundRect(g[0], g[1], s * 1.05, s * 0.86, s * 0.2);
        x.fillStyle = c(C.bg);
        x.fill();
        x.strokeStyle = c(C.hi);
        x.lineWidth = 2.4;
        x.stroke();
        const pu = [];
        for (let i = 0; i <= 40; i++) {
          const u = i / 40,
            k = fr(u * 4 - t * 0.6);
          pu.push([g[0] + s * (0.16 + 0.73 * u), g[1] + s * (0.52 - (k < 0.16 ? 0.26 * on : 0))]);
        }
        line(x, pu, c(C.hot), 1.8);
        for (let i = 0; i < 4; i++) {
          const u = fr(t * 0.16 + i / 4),
            q = W[Math.floor((1 - u) * (W.length - 1))],
            q2 = W[Math.floor(u * (W.length - 1))];
          if (on > 0.02) disc(x, ...P(...q), s * 0.06, c(C.hot, on));
          disc(x, ...P(...q2), s * 0.045, c(C.a));
        }
        const L = sm ? 12 : 14,
          l1 = P(-1.95, 1.35),
          l2 = P(1.42, 8.2);
        line(x, [[l1[0] - 6, l1[1]], P(0.52, 1.98)], c(C.hi, 0.5), 1);
        say(x, words('electrode', 'elektrode'), l1[0] - 12, l1[1] + 4, c(C.hi, 0.85), 'right', L);
        say(x, words('pulse generator', 'pulsgenerator'), l2[0], l2[1] + 5, c(C.hi, 0.85), 'right', L);
      },
    };
  });
})();
