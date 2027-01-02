// Nonlinear frequency-domain tools: the card in the opening, and the Bode diagram with the scaled relative graph.
(() => {
  const { TAU, mix, c, $, line, area, disc, say, label } = Drawings;

  // Gain of a nonlinear resonator. The harder it is driven, the lower and further its peak: a Bode diagram for each amplitude.
  Drawings.figure('bode', () => {
    const L = 9,
      M = 130,
      A = 9,
      F = Array.from({ length: A }, (_, i) => 0.03 * 1.42 ** i),
      w0 = i => 0.35 * 9 ** (i / M);
    const cur = F.map(f =>
      Array.from({ length: M + 1 }, (_, i) => {
        const o = w0(i);
        let lo = 0,
          hi = 40;
        for (let k = 0; k < 46; k++) {
          const a = (lo + hi) / 2,
            s = 1 + 1.2 * a * a - o * o,
            d = 0.13 * o + 1.15 * o * a * a;
          a * Math.hypot(s, d) < f ? (lo = a) : (hi = a);
        }
        return lo / f;
      }),
    );
    let t = 0;
    return {
      L,
      still: 2.3,
      step(dt) {
        t += dt;
      },
      reset() {
        t = 0;
      },
      draw(x, w, h, C, big) {
        const T = t % L,
          q = (0.5 - 0.5 * Math.cos((TAU * T) / L)) * (A - 1.001),
          n = Math.floor(q),
          m = q - n,
          G = 8.2,
          X = i => (w * i) / M,
          Y = g => h * 0.95 - (Math.min(g, G) / G) * h * 0.86;
        const live = cur[0].map((_, i) => cur[n][i] + (cur[n + 1][i] - cur[n][i]) * m),
          run = (g, col, lw, dash = []) => {
            x.setLineDash(dash);
            x.beginPath();
            g.forEach((v, i) => x[i ? 'lineTo' : 'moveTo'](X(i), Y(v)));
            x.strokeStyle = col;
            x.lineWidth = lw;
            x.stroke();
            x.setLineDash([]);
          };
        x.lineJoin = 'round';
        cur.forEach((g, i) => run(g, c(C.a, i ? 0.26 : 0.5), 1, i ? [] : [3, 4]));
        x.beginPath();
        live.forEach((v, i) => x[i ? 'lineTo' : 'moveTo'](X(i), Y(v)));
        x.lineTo(w, h * 0.95);
        x.lineTo(0, h * 0.95);
        x.fillStyle = c(C.a, 0.13);
        x.fill();
        run(live, c(C.a), big ? 2.6 : 2);
        const pk = live.reduce((b, v, i) => (v > live[b] ? i : b), 0);
        x.beginPath();
        x.arc(X(pk), Y(live[pk]), big ? 4 : 3, 0, TAU);
        x.fillStyle = c(C.hot);
        x.fill();
        // the input that drives it
        const a = 0.06 + (0.94 * q) / (A - 1),
          x0 = w * 0.66,
          x1 = w * 0.95,
          y = h * 0.26;
        x.beginPath();
        for (let i = 0; i <= 60; i++) {
          const u = i / 60;
          x[i ? 'lineTo' : 'moveTo'](x0 + (x1 - x0) * u, y - Math.sin(u * 19 - t * 6) * a * h * 0.15);
        }
        x.strokeStyle = c(C.hi, 0.85);
        x.lineWidth = big ? 1.5 : 1.2;
        x.stroke();
        if (big) label(x, words('input amplitude', 'ingangsamplitude'), x1, y + h * 0.15 + 18, c(C.hi, 0.65), 'right');
      },
    };
  });

  // ── nonlinear frequency tools: the frames of the original figure, one for every input amplitude ──
  Drawings.live('bode', d => {
    const s = $('#amp'),
      N = BODE_FRAMES.length,
      img = new Image();
    let q = 0,
      t = 0,
      own = false;
    img.onload = () => d.paint();
    img.src = '/assets/images/srg.webp';
    const tint = document.createElement('canvas');
    tint.width = 357;
    tint.height = 315;
    const tx = tint.getContext('2d', { willReadFrequently: false });
    s.addEventListener('input', () => {
      own = true;
      q = (+s.value / 100) * (N - 1);
      d.paint();
    });
    return {
      still() {
        q = 9;
        s.value = (100 * q) / (N - 1);
      },
      step(dt) {
        if (own) return;
        t += dt;
        q = (0.5 - 0.5 * Math.cos((TAU * t) / 16)) * (N - 1);
        s.value = (100 * q) / (N - 1);
      },
      draw(x, w, h, C) {
        const sm = w < 700,
          i = Math.min(N - 2, Math.floor(q)),
          m = q - i,
          base = h - 26,
          S = ((h - 26) * 0.93) / 233,
          X = k => (w * k) / (BODE_FRAMES[0].length - 1),
          Y = v => base - v * S,
          cur = BODE_FRAMES[i].map((v, k) => mix(v, BODE_FRAMES[i + 1][k], m)),
          pts = g => g.map((v, k) => [X(k), Y(v)]);
        for (let k = 0; k < N; k += 3) line(x, pts(BODE_FRAMES[k]), c(C.a, k ? (k <= q ? 0.3 : 0.1) : 0.5), 1, k ? null : [3, 5]);
        area(x, [...pts(cur), [w, base], [0, base]], c(C.a, 0.13));
        line(x, pts(cur), c(C.a), sm ? 2.6 : 3.6);
        line(
          x,
          [
            [0, base],
            [w, base],
          ],
          c(C.hi, 0.25),
          1,
        );
        const pk = cur.reduce((b, v, k) => (v > cur[b] ? k : b), 0);
        disc(x, X(pk), Y(cur[pk]), sm ? 4 : 6, c(C.hot));
        const pad = sm ? 16 : Math.max(64, (w - 1052) / 2);
        say(x, words('gain', 'versterking'), pad, Y(cur[0]) - 12, c(C.hi, 0.75));
        say(x, words('frequency', 'frequentie'), w - pad, h - 7, c(C.hi, 0.75), 'right');
        // the scaled relative graph
        const W = sm ? Math.min(150, w * 0.4) : w < 1100 ? 210 : 300,
          H = (W * 105) / 119,
          x0 = w - pad - W,
          y0 = sm ? 22 : 34;
        x.fillStyle = c(C.bg);
        x.fillRect(x0, y0, W, H);
        if (img.complete && img.width) {
          tx.globalCompositeOperation = 'source-over';
          tx.clearRect(0, 0, 357, 315);
          const k = Math.round(q);
          tx.drawImage(img, 357 * (k % 7), 315 * Math.floor(k / 7), 357, 315, 0, 0, 357, 315);
          tx.globalCompositeOperation = 'source-in';
          tx.fillStyle = c(C.a);
          tx.fillRect(0, 0, 357, 315);
          x.imageSmoothingQuality = 'high';
          x.drawImage(tint, x0, y0, W, H);
        }
        x.strokeStyle = c(C.hi, 0.3);
        x.lineWidth = 1;
        x.strokeRect(x0, y0, W, H);
        say(x, 'scaled relative graph', x0, y0 - 9, c(C.a), 'left', sm ? 12 : 13);
        const ox = x0 + (W * (319.5 - 291)) / 119,
          oy = y0 + (H * (77.2 - 25)) / 105,
          one = (W * 75.8) / 119;
        [
          [0, '0'],
          [1, '1'],
        ].forEach(([v, l]) => say(x, l, ox + v * one, y0 + H + 16, c(C.hi, 0.75), 'center', 12));
        if (!sm) {
          say(x, words('real', 'reëel'), x0 + W, y0 + H + 16, c(C.hi, 0.6), 'right', 12);
          say(x, words('imaginary', 'imaginair'), x0 - 10, oy + 4, c(C.hi, 0.6), 'right', 12);
        }
      },
    };
  });
})();
