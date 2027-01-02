// The drawing of the research programme. Its text comes from _data/blocks.yml; this file only draws the lines and moves the signal along them.
(() => {
  const $ = (s, r = document) => r.querySelector(s),
    $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const prog = $('#programme'),
    grid = $('.prog-grid'),
    core = $('.core'),
    svg = $('#wires');
  const tools = $$('.tool'),
    doms = $$('.dom');
  const calm = matchMedia('(prefers-reduced-motion: reduce)');
  const NS = 'http://www.w3.org/2000/svg';
  const ss = (a, b, x) => {
    x = Math.min(1, Math.max(0, (x - a) / (b - a)));
    return x * x * (3 - 2 * x);
  };

  // ── one response across three scales: it oscillates, diffuses, then spikes ──
  const wave = u => {
    const w = u < 0.36 ? Math.sin(u * 45) * (0.32 + 0.1 * Math.sin(u * 13)) * ss(0, 0.03, u) * (1 - ss(0.3, 0.37, u)) : 0;
    const g = u > 0.33 ? 0.62 * ss(0.33, 0.39, u) * Math.exp(-Math.max(0, u - 0.39) * 13) : 0;
    const s = u > 0.7 ? 0.88 * Math.exp(-(((u - 0.785) / 0.016) ** 2)) - 0.34 * Math.exp(-(((u - 0.835) / 0.024) ** 2)) : 0;
    return w + g + s;
  };

  let W = [],
    trace,
    comet,
    back;
  const el = (n, c, d) => {
    const e = document.createElementNS(NS, n);
    e.setAttribute('class', c);
    if (d) e.setAttribute('d', d);
    svg.appendChild(e);
    return e;
  };
  const pos = e => {
    let x = 0,
      y = 0,
      n = e;
    while (n && n !== grid) {
      x += n.offsetLeft;
      y += n.offsetTop;
      n = n.offsetParent;
    }
    return { x, y, w: e.offsetWidth, h: e.offsetHeight };
  };

  function draw() {
    svg.textContent = '';
    W = [];
    back = null;
    const c = pos(core),
      s = pos($('.core-screen')),
      my = s.y + s.h * 0.56,
      amp = Math.min(s.h * 0.5, 150, c.w * 0.45);
    let d = '';
    for (let i = 0; i <= 400; i++)
      d += (i ? 'L' : 'M') + (c.x + (c.w * i) / 400).toFixed(1) + ' ' + (my - amp * wave(i / 400)).toFixed(1);
    {
      const curve = (x0, y0, x1, y1) => {
        const m = (x0 + x1) / 2;
        return `M${x0} ${y0}C${m} ${y0} ${m} ${y1} ${x1} ${y1}`;
      };
      tools.forEach(t => {
        const r = pos(t);
        W.push({ e: el('path', 'wire', curve(r.x + r.w, r.y + r.h / 2, c.x, my)), k: t.dataset.k, side: 0 });
      });
      doms.forEach(t => {
        const r = pos(t);
        W.push({ e: el('path', 'wire app', curve(c.x + c.w, my, r.x, r.y + r.h / 2)), k: t.dataset.k, side: 1 });
      });
      const a = pos($('.doms')),
        b = pos($('.tools')),
        y = Math.max(a.y + a.h, b.y + b.h),
        x1 = a.x + a.w / 2,
        x0 = b.x + b.w / 2,
        yb = y + 35;
      back = el('path', 'w-back', `M${x1} ${y + 6}V${yb}H${x0}V${y + 12}`);
      el('path', 'w-head', `M${x0 - 5} ${y + 13}L${x0} ${y + 4}L${x0 + 5} ${y + 13}Z`);
    }
    const def = el('defs', '');
    def.innerHTML = ['trace', 'comet']
      .map(
        k =>
          `<linearGradient id="line-${k}" gradientUnits="userSpaceOnUse" x1="${c.x}" x2="${c.x + c.w}" y1="0" y2="0"><stop class="${k}-0" offset=".3"/><stop class="${k}-1" offset=".75"/></linearGradient>`,
      )
      .join('');
    trace = el('path', 'w-trace', d);
    trace.style.stroke = 'url(#line-trace)';
    if (!calm.matches) {
      comet = el('path', 'w-comet', d);
      comet.style.stroke = 'url(#line-comet)';
      W.forEach(w => {
        w.dot = el('circle', w.side ? 'w-dot app' : 'w-dot');
        w.dot.setAttribute('r', 2.6);
      });
      if (back) {
        back.dot = el('circle', 'w-dot');
        back.dot.setAttribute('r', 2.6);
      }
    } else comet = null;
    W.forEach(w => {
      w.len = w.e.getTotalLength();
    });
    trace.len = trace.getTotalLength();
    if (back) back.len = back.getTotalLength();
  }

  // ── the loop: tools drive the line, the line drives the domains, problems come back ──
  const at = (p, dot, u) => {
    const v = u > 0 && u < 1;
    dot.style.display = v ? '' : 'none';
    if (v) {
      const q = p.getPointAtLength(p.len * u);
      dot.setAttribute('cx', q.x);
      dot.setAttribute('cy', q.y);
    }
  };
  let raf = 0;
  function tick(ms) {
    raf = requestAnimationFrame(tick);
    if (!comet) return;
    const T = (ms / 7200) % 1;
    W.forEach(w => {
      w.e.len = w.len;
      at(w.e, w.dot, w.side ? (T - 0.52) / 0.17 : T / 0.17);
    });
    const c = (T - 0.15) / 0.4,
      on = c > 0 && c < 1.12,
      L = trace.len;
    comet.style.display = on ? '' : 'none';
    if (on) {
      const h = Math.min(L, c * L),
        t = Math.max(0, h - L * 0.1);
      comet.style.strokeDasharray = `0 ${t} ${Math.max(0.01, h - t)} ${L}`;
    }
    if (back) at(back, back.dot, (T - 0.7) / 0.29);
  }

  let rs;
  addEventListener('resize', () => {
    clearTimeout(rs);
    rs = setTimeout(draw, 120);
  });
  calm.addEventListener('change', draw);
  new IntersectionObserver(e => {
    if (e[0].isIntersecting) {
      if (!raf) raf = requestAnimationFrame(tick);
    } else {
      cancelAnimationFrame(raf);
      raf = 0;
    }
  }).observe(prog);
  draw();
  document.fonts?.ready.then(draw);
})();
