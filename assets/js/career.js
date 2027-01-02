// The career as one drawing: time runs across on a wide screen and downwards on a phone; each line is one theory.
// Its data come from _data/career.yml.
(() => {
  const box = document.querySelector('.car');
  if (!box) return;
  const D = words.list('career-data'),
    NS = 'http://www.w3.org/2000/svg',
    T0 = D.positions[0].from,
    T1 = D.end,
    RUN = 4.2;
  const X = {
    bands: D.positions.map(p => [p.from, p.to ?? T1, p.place, p.role]),
    lines: D.theories.map(t => {
      const a = document.querySelector(`#blocks a[href="#${t.block}"]`);
      return {
        id: t.block,
        n: a.textContent.trim(),
        icon: a.querySelector('svg').innerHTML,
        s: t.start,
        e: t.events.map(e => [e.year, e.title, e.detail]),
      };
    }),
  };
  const mk = (n, a, p, t) => {
    const e = document.createElementNS(NS, n);
    for (const k in a) e.setAttribute(k, a[k]);
    if (t != null) e.textContent = t;
    p.append(e);
    return e;
  };
  const at = t => `--at:${(0.3 + ((t - T0) / (T1 - T0)) * RUN).toFixed(2)}s`,
    period = ([a, b], i) => (i === X.bands.length - 1 ? `${words('Since', 'Sinds')} ${a}` : `${a} ${words('to', 'tot')} ${b}`);
  const name = (l, x, y, s, k = 1) => {
    const a = mk('a', { href: '#' + l.id, class: 'e', style: at(l.s), 'aria-label': l.n }, s),
      g = mk('g', { class: 'g', transform: `translate(${x} ${y}) scale(${k})` }, a);
    g.innerHTML = l.icon;
    return a;
  };
  let old = 0;
  function draw() {
    const w = box.clientWidth;
    if (!w || w === old) return;
    old = w;
    box.replaceChildren();
    const say = {
      role: 'group',
      'aria-label':
        words('Career from 2016 to today. Each of the four theories is a line that starts in the year in which the theory was started.', 'Loopbaan van 2016 tot vandaag. Elk van de vier theorieën is een lijn die begint in het jaar waarin aan de theorie is begonnen.'),
    };
    if (w >= 940) {
      const H = 500,
        top = 142,
        gap = 100,
        s = mk('svg', { viewBox: `0 0 ${w} ${H}`, ...say }, box),
        x = t => ((t - T0) / (T1 - T0)) * w;
      X.bands.forEach((b, i) => {
        const p = i ? 12 : 0;
        if (i) mk('path', { class: 'edge', d: `M${x(b[0])} 4V${H - 20}` }, s);
        mk('text', { class: 'b', x: x(b[0]) + p, y: 18 }, s, b[2]);
        mk('text', { class: 's', x: x(b[0]) + p, y: 38 }, s, period(b, i));
        const r = b[3].split(' ');
        if (b[1] - b[0] < 1.5) r.forEach((v, j) => mk('text', { class: 's', x: x(b[0]) + p, y: 55 + 16 * j }, s, v));
        else mk('text', { class: 's', x: x(b[0]) + p, y: 55 }, s, b[3]);
      });
      X.lines.forEach((l, i) => {
        const y = top + i * gap,
          x0 = x(l.s);
        mk(
          'path',
          {
            class: 'l',
            pathLength: 1,
            d: `M${x0} ${y}H${w}`,
            style: `${at(l.s)};--dur:${(((T1 - l.s) / (T1 - T0)) * RUN).toFixed(2)}s`,
          },
          s,
        );
        const a = name(l, x0, y - 37, s);
        mk('rect', { x: x0, y: y - 42, width: 40 + l.n.length * 8, height: 34, fill: 'transparent' }, a);
        mk('text', { class: 't', x: x0 + 33, y: y - 19 }, a, l.n);
        l.e.forEach(([t, n, d]) => {
          const end = x(t) + Math.max(n.length * 7.1, d.length * 6.6) > w,
            g = mk('g', { class: 'e', style: at(t) }, s),
            q = end ? w : x(t) - (t === l.s ? 0 : 5),
            A = end ? 'end' : 'start';
          mk('circle', { cx: x(t) + (t === l.s ? 6 : 0), cy: y, r: 6 }, g);
          mk('text', { x: q, y: y + 25, 'text-anchor': A }, g, n);
          mk('text', { class: 's', x: q, y: y + 43, 'text-anchor': A }, g, d);
        });
      });
    } else {
      // rows of different height: a long name takes two lines
      const R = [],
        c0 = 11,
        dc = w < 300 ? 20 : 24,
        cx = k => c0 + k * dc,
        TX = cx(3) + 24,
        max = Math.min(w, 620) - TX;
      const fit = (t, z) =>
        t.split(' ').reduce(
          (a, v) => {
            const q = a[a.length - 1] + ' ' + v;
            if (q === ' ' + v || q.length * z * 0.53 <= max) a[a.length - 1] = q.trim();
            else a.push(v);
            return a;
          },
          [''],
        );
      X.bands.forEach((b, i) => {
        R.push({ h: 1, t: -1, n: [b[2]], d: [period(b, i), b[3]], i });
        X.lines.forEach((l, k) => {
          if (l.s === b[0]) R.push({ k, t: l.s, th: fit(l.n, 14.2), n: [], d: [], i });
          l.e.forEach(([t, n, d]) => {
            if (t >= b[0] && t < b[1]) R.push({ k, t, th: t === l.s ? fit(l.n, 14.2) : [], n: fit(n, 13.5), d: fit(d, 12.5), i });
          });
        });
      });
      R.sort((a, b) => a.i - b.i || a.t - b.t);
      let Y0 = 36;
      R.forEach(r => {
        r.y = Y0;
        Y0 += r.h ? 78 : 26 + 18 * ((r.th || []).length + r.n.length + r.d.length - 1) + 16;
      });
      const H = Y0 - 20,
        s = mk('svg', { viewBox: `0 0 ${w} ${H}`, ...say }, box),
        P = i => `--at:${(0.3 + (i / R.length) * RUN).toFixed(2)}s`;
      R.forEach((r, i) => {
        if (r.h && i) mk('path', { class: 'edge', d: `M${TX} ${r.y - 26}H${w}` }, s);
      });
      X.lines.forEach((l, k) => {
        const f = R.findIndex(r => r.k === k),
          Y = R[f].y;
        mk(
          'path',
          {
            class: 'l',
            pathLength: 1,
            d: `M${cx(k)} ${Y}V${H}`,
            style: `${P(f)};--dur:${(((R.length - f) / R.length) * RUN).toFixed(2)}s`,
          },
          s,
        );
        const a = name(l, cx(k) - 10, Y - 30, s, 0.84);
        a.setAttribute('style', P(f));
        mk('rect', { x: cx(k) - 12, y: Y - 34, width: 24, height: 28, fill: 'transparent' }, a);
      });
      R.forEach((r, i) => {
        const g = mk('g', r.h ? {} : { class: 'e', style: P(i) }, s);
        if (!r.h) {
          mk('path', { class: 'edge', d: `M${cx(r.k) + 9} ${r.y}H${TX - 7}` }, g);
          if (r.n.length) mk('circle', { cx: cx(r.k), cy: r.y, r: 6 }, g);
        }
        let y = r.y + 4;
        (r.th || []).forEach(v => {
          mk('text', { class: 't', x: TX, y }, g, v);
          y += 18;
        });
        r.n.forEach(v => {
          mk('text', { class: r.h ? 'b' : '', x: TX, y }, g, v);
          y += 18;
        });
        r.d.forEach(v => {
          mk('text', { class: 's', x: TX, y }, g, v);
          y += 18;
        });
      });
    }
  }
  draw();
  document.fonts &&
    document.fonts.ready.then(() => {
      old = 0;
      draw();
    });
  let q;
  addEventListener('resize', () => {
    clearTimeout(q);
    q = setTimeout(draw, 150);
  });
})();
