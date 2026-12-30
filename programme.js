// The research programme: the opening screen becomes the drawing while you scroll.
// Text and links live in index.html; this file only draws lines and drives motion.
(() => {
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const stage = $('#stage'), prog = $('#programme'), grid = $('.prog-grid'), core = $('.core'), svg = $('#wires');
  const tools = $$('.tool'), doms = $$('.dom'), nodes = $$('.t-node'), id = $('.hero-id'), cue = $('.scroll-cue');
  const wide = matchMedia('(min-width:1080px)'), calm = matchMedia('(prefers-reduced-motion: reduce)');
  const roomy = matchMedia('(min-width:1080px) and (min-height:620px)');
  const NS = 'http://www.w3.org/2000/svg';
  const ss = (a, b, x) => { x = Math.min(1, Math.max(0, (x - a) / (b - a))); return x * x * (3 - 2 * x); };
  const pinned = () => roomy.matches && !calm.matches;

  // ── one response across three scales: it oscillates, diffuses, then spikes ──
  const wave = u => {
    const w = u < .36 ? Math.sin(u * 45) * (.32 + .1 * Math.sin(u * 13)) * ss(0, .03, u) * (1 - ss(.3, .37, u)) : 0;
    const g = u > .33 ? .62 * ss(.33, .39, u) * Math.exp(-Math.max(0, u - .39) * 13) : 0;
    const s = u > .7 ? .88 * Math.exp(-(((u - .785) / .016) ** 2)) - .34 * Math.exp(-(((u - .835) / .024) ** 2)) : 0;
    return w + g + s;
  };

  let W = [], trace, comet, back, dots = [], P = 0;
  const el = (n, c, d) => { const e = document.createElementNS(NS, n); e.setAttribute('class', c); if (d) e.setAttribute('d', d); svg.appendChild(e); return e; };
  const pos = e => { let x = 0, y = 0, n = e; while (n && n !== grid) { x += n.offsetLeft; y += n.offsetTop; n = n.offsetParent; } return { x, y, w: e.offsetWidth, h: e.offsetHeight }; };

  function draw() {
    svg.textContent = ''; W = []; dots = []; back = null;
    const c = pos(core), s = pos($('.core-screen')), my = s.y + s.h * .56, amp = Math.min(s.h * .5, 150);
    let d = '';
    for (let i = 0; i <= 400; i++) d += (i ? 'L' : 'M') + (c.x + c.w * i / 400).toFixed(1) + ' ' + (my - amp * wave(i / 400)).toFixed(1);
    if (wide.matches) {
      const curve = (x0, y0, x1, y1) => { const m = (x0 + x1) / 2; return `M${x0} ${y0}C${m} ${y0} ${m} ${y1} ${x1} ${y1}`; };
      tools.forEach(t => { const r = pos(t); W.push({ e: el('path', 'wire', curve(r.x + r.w, r.y + r.h / 2, c.x, my)), k: t.dataset.k, side: 0 }); });
      doms.forEach(t => { const r = pos(t); W.push({ e: el('path', 'wire app', curve(c.x + c.w, my, r.x, r.y + r.h / 2)), k: t.dataset.k, side: 1 }); });
      const a = pos($('.doms')), b = pos($('.tools')), y = Math.max(a.y + a.h, b.y + b.h), x1 = a.x + a.w / 2, x0 = b.x + b.w / 2, yb = y + 35;
      back = el('path', 'w-back', `M${x1} ${y + 6}V${yb}H${x0}V${y + 12}`);
      el('path', 'w-head', `M${x0 - 5} ${y + 13}L${x0} ${y + 4}L${x0 + 5} ${y + 13}Z`);
    }
    const def = el('defs', ''); def.innerHTML = ['trace', 'comet'].map(k => `<linearGradient id="line-${k}" gradientUnits="userSpaceOnUse" x1="${c.x}" x2="${c.x + c.w}" y1="0" y2="0"><stop class="${k}-0" offset=".3"/><stop class="${k}-1" offset=".75"/></linearGradient>`).join('');
    trace = el('path', 'w-trace', d); trace.style.stroke = 'url(#line-trace)';
    if (!calm.matches) { comet = el('path', 'w-comet', d); comet.style.stroke = 'url(#line-comet)'; W.forEach(w => { w.dot = el('circle', w.side ? 'w-dot app' : 'w-dot'); w.dot.setAttribute('r', 2.6); }); if (back) { back.dot = el('circle', 'w-dot'); back.dot.setAttribute('r', 2.6); } }
    else comet = null;
    W.forEach(w => { w.len = w.e.getTotalLength(); }); trace.len = trace.getTotalLength(); if (back) back.len = back.getTotalLength();
  }

  // ── where each opening label has to travel ──
  const goal = ['t1', 't2', 't3', 't4'];
  let fly = [];
  function aim() {
    const g = grid.getBoundingClientRect(), h = $('#hero').getBoundingClientRect();
    fly = nodes.map((n, i) => {
      const card = $(`[data-k="${goal[i]}"]`, prog), name = $('.tool-name,.dom-name', card), r = pos(name), l = $('.t-node-label', n);
      n.style.transform = '';
      const b = l.getBoundingClientRect();
      return { x: g.left - h.left + r.x - (b.left - h.left), y: g.top - h.top + r.y - (b.top - h.top) };
    });
  }

  function pose(p) {
    P = p;
    id.style.opacity = 1 - ss(.02, .2, p); id.style.transform = `translate(-50%,-50%) scale(${1 - .08 * ss(0, .22, p)})`;
    cue.style.opacity = 1 - ss(0, .07, p);
    nodes.forEach((n, i) => {
      const t = ss(.05, .42, p); n.style.transform = `translate(${fly[i].x * t}px,${fly[i].y * t}px)`;
      n.style.opacity = 1 - ss(.38, .47, p); n.style.setProperty('--mini', 1 - ss(0, .12, p)); n.style.pointerEvents = p > .04 ? 'none' : '';
    });
    tools.forEach((t, i) => { t.parentNode.style.opacity = ss(.36 + .015 * i, .48 + .015 * i, p); });
    const o = ss(.14, .44, p); core.style.clipPath = o < 1 ? `inset(${(1 - o) * 50}% 0)` : ''; core.style.opacity = ss(.13, .17, p);
    $('.core-title').style.opacity = $('.core-read').style.opacity = ss(.4, .52, p);
    $('.prog-lab.th').style.opacity = ss(.4, .5, p); $('.prog-lab.ap').style.opacity = ss(.62, .72, p);
    W.forEach((w, i) => { const k = w.side ? ss(.62, .78, p) : ss(.44, .6, p); w.e.style.strokeDasharray = k < 1 ? `${w.len * k} ${w.len}` : ''; w.e.style.visibility = k ? '' : 'hidden'; });
    const t = ss(.34, .62, p); trace.style.strokeDasharray = t < 1 ? `${trace.len * t} ${trace.len}` : ''; trace.style.visibility = t ? '' : 'hidden';
    doms.forEach((t, i) => { const k = ss(.64 + .014 * i, .78 + .014 * i, p); t.parentNode.style.opacity = k; t.parentNode.style.transform = `translateX(${-14 * (1 - k)}px)`; });
    const f = ss(.8, .92, p); $$('.w-back,.w-head', svg).forEach(e => { e.style.opacity = f; }); $('.prog-back').style.opacity = f;
    prog.classList.toggle('live', p > .7);
    window.heroLines = 1 - ss(.25, .42, p);
  }
  const rest = () => {
    [id, cue, core, $('.core-title'), $('.core-read'), $('.prog-back'), ...$$('.prog-lab', prog), ...nodes, ...$$('li', prog)].forEach(e => { e.style.opacity = e.style.transform = e.style.clipPath = e.style.pointerEvents = ''; });
    P = 1; window.heroLines = 1;
  };

  // ── the loop: tools drive the line, the line drives the domains, problems come back ──
  const at = (p, dot, u) => { const v = u > 0 && u < 1; dot.style.display = v ? '' : 'none'; if (v) { const q = p.getPointAtLength(p.len * u); dot.setAttribute('cx', q.x); dot.setAttribute('cy', q.y); } };
  let raf = 0, cur = 0;
  const want = () => Math.min(1, Math.max(0, -stage.getBoundingClientRect().top / (stage.offsetHeight - innerHeight)));
  function tick(ms) {
    raf = requestAnimationFrame(tick);
    if (pinned()) { const w = want(); cur += (w - cur) * .16; if (Math.abs(w - cur) < .0004) cur = w; if (cur !== P) pose(cur); }
    if (!comet) return;
    const T = (ms / 7200) % 1, go = !pinned() || P > .93;
    W.forEach(w => { w.e.len = w.len; at(w.e, w.dot, go && !w.e.classList.contains('off') ? (w.side ? (T - .52) / .17 : T / .17) : -1); });
    const c = go ? (T - .15) / .4 : -1, on = c > 0 && c < 1.12, L = trace.len;
    comet.style.display = on ? '' : 'none';
    if (on) { const h = Math.min(L, c * L), t = Math.max(0, h - L * .1); comet.style.strokeDasharray = `0 ${t} ${Math.max(.01, h - t)} ${L}`; }
    if (back) at(back, back.dot, go ? (T - .7) / .29 : -1);
  }

  function setup() {
    stage.classList.toggle('pinned', pinned());
    draw();
    if (pinned()) { aim(); cur = want(); pose(cur); } else rest();
  }

  // ── pointing at a box: what it is, where it leads, its own animation in the middle ──
  const screen = $('.core-screen'), now = $('.core-now'), all = [...tools, ...doms];
  function show(b) {
    const tool = b.classList.contains('tool'), k = b.dataset.k;
    const kin = x => x === b || (tool ? (x.dataset.tools || '').split(' ').includes(k) : b.dataset.tools.split(' ').includes(x.dataset.k));
    all.forEach(x => { x.classList.toggle('on', kin(x)); x.classList.toggle('off', !kin(x)); });
    W.forEach(w => { const h = kin(all.find(x => x.dataset.k === w.k)); w.e.classList.toggle('on', h); w.e.classList.toggle('off', !h); });
    now.innerHTML = ''; const t = document.createElement('b'); t.textContent = b.dataset.tag; now.append(t, b.dataset.text); core.classList.add('reading');
    const g = b.dataset.drawing; screen.textContent = '';
    if (g) { const c = document.createElement('canvas'); if (!tool) c.className = 'app'; screen.append(c); Drawings.mount(c, g, { big: true }); }
    [core, grid].forEach(e => e.classList.toggle('showing', !!g));
  }
  function clear() { all.forEach(x => x.classList.remove('on', 'off')); W.forEach(w => w.e.classList.remove('on', 'off')); core.classList.remove('reading', 'showing'); grid.classList.remove('showing'); screen.textContent = ''; }
  all.forEach(b => {
    b.addEventListener('mouseenter', () => show(b)); b.addEventListener('mouseleave', clear);
    b.addEventListener('focus', () => { if (b.matches(':focus-visible')) { if (pinned() && want() < .95) toDrawing('instant'); show(b); } }); b.addEventListener('blur', clear);
  });

  function toDrawing(behavior) { scrollTo({ top: pinned() ? stage.offsetTop + stage.offsetHeight - innerHeight : prog.getBoundingClientRect().top + scrollY - 60, behavior }); }
  document.addEventListener('click', e => { if (e.target.closest('a[href="#programme"]')) { e.preventDefault(); history.replaceState(null, '', '#programme'); toDrawing(calm.matches ? 'instant' : 'smooth'); } });

  let rs; addEventListener('resize', () => { clearTimeout(rs); rs = setTimeout(setup, 120); });
  [roomy, calm, wide].forEach(m => m.addEventListener('change', setup));
  new IntersectionObserver(e => { if (e[0].isIntersecting) { if (!raf) raf = requestAnimationFrame(tick); } else { cancelAnimationFrame(raf); raf = 0; if (pinned()) { cur = want(); pose(cur); } } }).observe(stage);
  setup(); document.fonts?.ready.then(() => { setup(); if (location.hash === '#programme') toDrawing('instant'); });

  // ── the manifesto's black box: opaque at first, open once you read on ──
  const cv = $('#box'); if (!cv) return;
  const x = cv.getContext('2d'), sec = $('#manifesto');
  let bf = 0, open = 0;
  const bumps = (u, v, t) => .3 * Math.sin(3.1 * u + t) * Math.cos(2.6 * v - .7 * t) + .34 * Math.exp(-7 * ((u - .45 * Math.cos(t * .6)) ** 2 + (v - .45 * Math.sin(t * .6)) ** 2)) - .08;
  function box(ms) {
    if (!calm.matches) bf = requestAnimationFrame(box);
    const w = cv.clientWidth, h = cv.clientHeight, r = Math.min(2, devicePixelRatio || 1);
    if (cv.width !== Math.round(w * r)) { cv.width = Math.round(w * r); cv.height = Math.round(h * r); }
    x.setTransform(r, 0, 0, r, 0, 0); x.clearRect(0, 0, w, h);
    const b = cv.getBoundingClientRect(), seen = calm.matches ? 1 : ss(.26, .62, (innerHeight - b.top) / (innerHeight + b.height));
    open = calm.matches ? 1 : open + (seen - open) * .08;
    const T = ms / 1000, a = .62 + .18 * Math.sin(T * .22), S = Math.min(w, h) * .285, ca = Math.cos(a), sa = Math.sin(a), ce = Math.cos(.46), se = Math.sin(.46);
    // a point of the box seen from slightly above: position on screen and depth
    const pr = (X, Y, Z) => { const p = X * ca - Y * sa, q = X * sa + Y * ca, z = q * ce - Z * se, k = 6 / (6 + z); return [w / 2 + p * S * k, h / 2 - (Z * ce + q * se) * S * k, z]; };
    const V = [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]].map(v => pr(...v));
    const far = V.reduce((m, v, i) => v[2] > V[m][2] ? i : m, 0);
    const edge = (i, j) => { const hid = i === far || j === far; x.strokeStyle = `rgba(${theme.accent},${hid ? .3 * open : .3 + .35 * open})`; x.beginPath(); x.moveTo(V[i][0], V[i][1]); x.lineTo(V[j][0], V[j][1]); x.stroke(); };
    // the field inside, back to front
    if (open > .01) for (let j = 0; j <= 22; j++) {
      const v = 1 - j / 11; x.beginPath();
      for (let i = 0; i <= 44; i++) { const u = -1 + i / 22, q = pr(u, v, bumps(u, v, T) * 1.5); x[i ? 'lineTo' : 'moveTo'](q[0], q[1]); }
      x.strokeStyle = `rgba(${theme.accent},${open * (.22 + .68 * j / 22)})`; x.lineWidth = 1.2; x.stroke();
    }
    // the three walls that face the reader hide it until they turn clear
    [[0,1,2,3],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]].filter(f => !f.includes(far)).forEach((f, n) => {
      x.beginPath(); f.forEach((i, m) => x[m ? 'lineTo' : 'moveTo'](V[i][0], V[i][1])); x.closePath();
      x.fillStyle = `rgba(${['14,15,21', '4,5,8', '8,9,13'][n % 3]},${1 - open})`; x.fill();
    });
    x.lineWidth = 1; [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]].forEach(e => edge(...e));
  }
  addEventListener('themechange', () => { if (calm.matches) requestAnimationFrame(box); });
  new IntersectionObserver(e => { if (e[0].isIntersecting) { if (!bf) bf = requestAnimationFrame(box); } else { cancelAnimationFrame(bf); bf = 0; } }).observe(sec);
})();
