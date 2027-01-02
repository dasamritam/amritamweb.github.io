// Publications (the papers come from _data/publications.yml): one network of coauthors beside one list. Every point is a person, every line a joint paper; a click selects.
// While a block is chosen, the section shows the people of that block close up, and its papers; the button "All" shows everyone. Without a chosen block it is the plain section.
(() => {
  const $ = s => document.querySelector(s),
    sec = $('#recent'),
    box = $('#recent .net-grid'),
    svg = $('#net'),
    list = $('#net-list'),
    who = $('#net-who'),
    rec = $('.rec'),
    head = $('.rec-top'),
    pick = $('.rec-pick'),
    line = $('.rec-say'),
    vh = $('.rec-vh');
  const DATA = JSON.parse($('#net-data').textContent),
    ME = DATA.me,
    NS = 'http://www.w3.org/2000/svg',
    calm = matchMedia('(prefers-reduced-motion: reduce)');
  const papers = [...list.children].map(li => ({
      li,
      a: li.dataset.people.split('|'),
      k: li.dataset.kind,
      b: (li.dataset.blocks || '').split(' '),
      only: li.hidden,
    })),
    people = {},
    pairs = {}; // only: a paper of a block that is not in the complete list
  // in the network stands who wrote a paper or a chapter; a thesis adds nobody
  const inside = new Set(papers.filter(p => !p.only && !/phd|msc/.test(p.k)).flatMap(p => p.a));
  papers.forEach(p => {
    p.a = p.a.filter(a => inside.has(a));
  });
  const key = (a, b) => (a < b ? a + '|' + b : b + '|' + a);
  const each = (L, f) => L.forEach((a, i) => L.slice(i + 1).forEach(b => f(key(a, b))));
  papers.forEach(p => {
    p.a.forEach(a => {
      people[a] = (people[a] || 0) + 1;
    });
    each(p.a, k => {
      pairs[k] = (pairs[k] || 0) + 1;
    });
  });

  // ── where the people stand: the places of _data/network.yml, on a wide and on a narrow network; a person without a place gets a free one beside the coauthors ──
  const SIDE = ['right', 'left', 'above', 'below'];
  const LAY = Object.fromEntries(
    ['wide', 'narrow'].map(n => {
      const { width: w, height: h, font: f } = DATA[n],
        p = {};
      for (const a in DATA.people) {
        const [x, y, side] = DATA.people[a][n];
        p[a] = [x, y, SIDE.indexOf(side)];
      }
      const box = (a, [x, y, s]) => {
        const t = a.length * f * 0.56,
          r = a === ME ? 14 : 7;
        return [
          x - [r, r + 3 + t, Math.max(r, t / 2), Math.max(r, t / 2)][s],
          y - (s === 2 ? r + f * 1.2 : r),
          x + [r + 3 + t, r, Math.max(r, t / 2), Math.max(r, t / 2)][s],
          y + (s === 3 ? r + f * 1.2 : r),
        ];
      };
      Object.keys(people)
        .filter(a => !p[a])
        .forEach(a => {
          const near = papers
              .filter(q => q.a.includes(a))
              .flatMap(q => q.a)
              .filter(b => p[b] && b !== a),
            own = near.filter(b => b !== ME),
            by = own.length ? own : near.length ? near : [ME],
            X = by.reduce((v, b) => v + p[b][0], 0) / by.length,
            Y = by.reduce((v, b) => v + p[b][1], 0) / by.length,
            taken = Object.entries(p).map(([b, q]) => box(b, q));
          let best = null,
            least = 1e9;
          for (let x = 8; x < w - 8; x += 6)
            for (let y = 8; y < h - 8; y += 6)
              for (let s = 0; s < 4; s++) {
                const b = box(a, [x, y, s]),
                  out = Math.max(0, -b[0]) + Math.max(0, b[2] - w) + Math.max(0, -b[1]) + Math.max(0, b[3] - h),
                  hit = taken.reduce(
                    (v, q) =>
                      v +
                      Math.max(0, Math.min(b[2], q[2]) - Math.max(b[0], q[0]) + 4) *
                        Math.max(0, Math.min(b[3], q[3]) - Math.max(b[1], q[1]) + 4),
                    0,
                  ),
                  cost = Math.hypot(x - X, y - Y) + 20 * out + 5 * hit;
                if (cost < least) {
                  least = cost;
                  best = [x, y, s];
                }
              }
          p[a] = best;
        });
      return [n, { w, h, f, p }];
    }),
  );

  // ── the lines and the points ──
  const el = (n, at, up) => {
    const e = document.createElementNS(NS, n);
    for (const k in at) e.setAttribute(k, at[k]);
    up.append(e);
    return e;
  };
  const gl = el('g', {}, svg),
    gp = el('g', {}, svg),
    lines = [],
    points = {};
  Object.keys(pairs).forEach(k => {
    const [a, b] = k.split('|');
    lines.push({ k, a, b, e: el('line', a === ME || b === ME ? { class: 'n-me' } : {}, gl) });
  });
  Object.keys(people).forEach(a => {
    const g = el(
      'g',
      {
        role: 'button',
        tabindex: a === ME ? 0 : -1,
        class: a === ME ? 'n-me' : '',
        'aria-label': a === ME ? words('Das, all papers', 'Das, alle publicaties') : a,
      },
      gp,
    );
    points[a] = { a, g, c: el('circle', {}, g), t: el('text', {}, g) };
    points[a].t.textContent = a;
  });
  const kinds = [...box.querySelectorAll('.net-kind button')],
    mix = (a, b, u) => a + (b - a) * u,
    clamp = (x, a, b) => Math.min(b, Math.max(a, x));
  let block = null,
    all = true,
    v = 1; // the chosen block; whether everyone is shown; the zoom, 0 = close up on the block, 1 = everyone
  let chosen = [],
    kind = '',
    now = [],
    W = 0,
    H = 0,
    F = 0,
    near0 = null;

  // the complete network on the present width
  const pen = document.createElement('canvas').getContext('2d');
  const lay = () => {
    W = svg.clientWidth;
    if (!W) return;
    const small = W < 540,
      L = small ? LAY.narrow : LAY.wide,
      k = W / L.w,
      ky = small ? Math.max(k, 0.94) : k;
    F = Math.min(L.f * Math.max(k, small ? 0.84 : 1), L.f + 1.5);
    H = L.h * ky;
    for (const a in points) {
      const q = points[a],
        [x, y, s] = L.p[a];
      pen.font = `${a === ME ? 700 : 500} ${F}px ${theme.font}`;
      Object.assign(q, {
        X: x * k,
        Y: y * ky,
        s,
        R: a === ME ? (small ? 11 : 15) : (small ? 2.6 : 3) + Math.sqrt(people[a]) * (small ? 2 : 2.7),
        T: pen.measureText(a).width,
      });
    }
  };
  // the close-up: as near as the people of the block and their names fit; where network and list stand below each other it is also lower, so that the papers are in sight
  const grow = s => s ** 0.35,
    stacked = () => getComputedStyle(box).gridTemplateColumns.split(' ').length < 2;
  const close = () => {
    near0 = null;
    if (!block || !W) return;
    const P = [...block.P].map(a => points[a]),
      g0 = svg.getBoundingClientRect(),
      up = g0.top - rec.getBoundingClientRect().top + parseFloat(getComputedStyle(sec).paddingTop),
      st = stacked(),
      below = list.getBoundingClientRect().top - g0.bottom,
      V = vh.offsetHeight;
    const span = (s, q) => {
      const g = grow(s),
        f = F * g;
      let x0 = 1e9,
        x1 = -1e9,
        y0 = 1e9,
        y1 = -1e9;
      for (const p of P) {
        const x = p.X * s,
          y = p.Y * s * q,
          r = p.R * g + 2,
          t = p.T * g;
        x0 = Math.min(x0, x - [r, r + 3 + t, t / 2, t / 2][p.s]);
        x1 = Math.max(x1, x + [r + 3 + t, r, t / 2, t / 2][p.s]);
        y0 = Math.min(y0, y - (p.s === 2 ? r + f * 1.3 : r));
        y1 = Math.max(y1, y + (p.s === 3 ? r + f * 1.3 : r));
      }
      return { x0, x1, y0, y1, w: x1 - x0, h: y1 - y0 };
    };
    const most = st ? Math.max(210, V - up - below - 236) : Math.min(H, V - up - 14);
    let s = 2.3,
      q = 1;
    while (s > 1 && (span(s, 1).w > W - 6 || span(s, 1).h > most - 10)) s -= 0.02;
    s = Math.max(1, s);
    if (st && span(s, 1).h > most - 10) {
      // a little flatter, as far as no two names meet
      const g = grow(s),
        f = F * g,
        name = (p, q) => {
          const x = p.X * s,
            y = p.Y * s * q,
            r = p.R * g,
            t = p.T * g;
          return [x + [r + 3, -r - 3 - t, -t / 2, -t / 2][p.s], y + [-f * 0.5, -f * 0.5, -r - f * 1.15, r + f * 0.1][p.s], t];
        },
        meet = q =>
          P.some((a, i) =>
            P.slice(i + 1).some(b => {
              const m = name(a, q),
                n = name(b, q);
              return m[0] < n[0] + n[2] && n[0] < m[0] + m[2] && Math.abs(m[1] - n[1]) < f * 0.95;
            }),
          );
      q = clamp((most - 10) / span(s, 1).h, 0.8, 1);
      while (q < 1 && meet(q)) q += 0.02;
      q = Math.min(1, q);
    }
    const b = span(s, q),
      h = st ? Math.min(H, b.h + 10) : H,
      hv = st ? h : most;
    near0 = { s, q, h, st, x: (b.x0 + b.x1) / 2 - W / 2, y: (b.y0 + b.y1) / 2 - hv / 2 };
  };
  const draw = () => {
    if (!W) return;
    const c = near0,
      e = v * v * (3 - 2 * v),
      s = c ? c.s ** (1 - e) : 1,
      f = !c ? 1 : c.s > 1.01 ? (1 / s - 1 / c.s) / (1 - 1 / c.s) : e,
      q = c ? mix(c.q, 1, f) : 1,
      ox = c ? (c.x / c.s) * (1 - f) * s : 0,
      oy = c ? (c.y / c.s) * (1 - f) * s : 0,
      g = grow(s),
      h = c ? mix(c.h, H, f) : H,
      fs = F * g;
    svg.setAttribute('viewBox', `0 0 ${W} ${h}`);
    svg.style.height = h + 'px';
    svg.style.fontSize = fs + 'px';
    for (const a in points) {
      const p = points[a],
        r = p.R * g;
      p.x = p.X * s - ox;
      p.y = p.Y * s * q - oy;
      p.r = r;
      p.c.setAttribute('cx', p.x);
      p.c.setAttribute('cy', p.y);
      p.c.setAttribute('r', r);
      p.t.setAttribute('x', p.x + [r + 3, -r - 3, 0, 0][p.s]);
      p.t.setAttribute('y', p.y + [fs * 0.35, fs * 0.35, -r - fs * 0.3, r + fs * 0.92][p.s]);
      p.t.setAttribute('text-anchor', ['start', 'end', 'middle', 'middle'][p.s]);
      if (c) {
        const t = p.T * g,
          x = p.x - [r, r + 3 + t, t / 2, t / 2][p.s],
          y = p.y - r - (p.s === 2 ? fs * 1.3 : 0);
        p.g.classList.toggle(
          'n-cut',
          x < 0 || y < 0 || x + (p.s < 2 ? r * 2 + 3 + t : t) > W || y + r * 2 + (p.s > 1 ? fs * 1.3 : 0) > h,
        );
      }
    }
    for (const l of lines) {
      const a = points[l.a],
        b = points[l.b];
      l.e.setAttribute('x1', a.x);
      l.e.setAttribute('y1', a.y);
      l.e.setAttribute('x2', b.x);
      l.e.setAttribute('y2', b.y);
    }
  };

  // the subnetwork of a set of papers: its people, and its joint papers as lines
  const mark = (ps, cls) => {
    const P = new Set(ps.flatMap(p => p.a)),
      E = {};
    ps.forEach(p =>
      each(p.a, k => {
        E[k] = (E[k] || 0) + 1;
      }),
    );
    for (const a in points) points[a].g.classList.toggle(cls, P.has(a) && (cls !== 'n-on' || a !== ME || !chosen.length));
    for (const { k, a, b, e } of lines) {
      e.classList.toggle(cls, !!E[k] && (cls !== 'n-on' || !chosen.length || (a !== ME && b !== ME)));
      if (cls === 'n-on') e.style.strokeWidth = E[k] ? 0.9 + Math.min(E[k], 6) * 0.55 : '';
    }
    return P;
  };
  // the edge of the list fades where more papers follow
  const edge = () => {
    list.classList.toggle('up', list.scrollTop > 2);
    list.classList.toggle('down', list.scrollTop + list.clientHeight < list.scrollHeight - 2);
  };
  list.addEventListener('scroll', edge, { passive: true });
  new ResizeObserver(edge).observe(list);
  const mine = () => papers.filter(p => (all ? !p.only : p.b.includes(block.id))); // the papers that are shown at all: of the block, or all
  let sub = new Set();
  const show = () => {
    const theirs = mine().filter(p => chosen.every(a => p.a.includes(a))),
      has = k => !k || theirs.some(p => p.k === k);
    if (!has(kind)) kind = '';
    now = theirs.filter(p => !kind || p.k === kind);
    kinds.forEach(b => {
      b.setAttribute('aria-pressed', b.dataset.kind === kind);
      b.disabled = !has(b.dataset.kind);
    });
    papers.forEach(p => {
      p.li.hidden = !now.includes(p);
    });
    svg.classList.toggle('n-all', !chosen.length);
    sub = mark(now, 'n-on');
    for (const a in points) {
      const s = chosen.length ? chosen.includes(a) : a === ME;
      points[a].g.classList.toggle('n-sel', s);
      points[a].g.setAttribute('aria-pressed', s);
    }
    who.replaceChildren(
      ...chosen.map(a => {
        const b = document.createElement('button');
        b.type = 'button';
        b.textContent = a;
        b.className = 'n-cur';
        b.setAttribute('aria-label', words('Remove ', 'Verwijder ') + a);
        b.append(Object.assign(document.createElement('span'), { textContent: ' ×', ariaHidden: 'true' }));
        b.addEventListener('click', () => {
          chosen = chosen.filter(n => n !== a);
          show();
        });
        return b;
      }),
    );
    list.scrollTop = 0;
    edge();
  };

  // ── the two buttons ──
  const turn = on => {
    // to the block or to everyone: buttons, network and list together
    if (on === all) return;
    all = on;
    chosen = [];
    kind = '';
    sec.classList.toggle('in-block', !all);
    [...pick.children].forEach((b, i) => b.setAttribute('aria-pressed', all === !!i));
    line.hidden = all || !line.textContent;
    show();
    if (block && !calm.matches) list.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 320, easing: 'ease-out' });
  };
  let raf = 0,
    t0 = 0;
  const step = t => {
    raf = 0;
    const to = +all,
      d = Math.min(60, t - t0 || 16);
    t0 = t;
    v += (to - v) * (1 - Math.exp(-d / 110));
    if (Math.abs(to - v) < 0.002) v = to;
    draw();
    if (v !== to) raf = requestAnimationFrame(step);
  };
  const at = open => {
    turn(open);
    if (calm.matches) {
      v = +open;
      draw();
    } else if (!raf) {
      t0 = performance.now();
      raf = requestAnimationFrame(step);
    }
  };
  const place = () => {
    lay();
    close();
    draw();
  };
  const wide = () => {
    const w = block && !stacked();
    (w ? head : box.querySelector('.net-papers'))[w ? 'append' : 'prepend'](who);
  };
  const choose = () => {
    const id = document.documentElement.dataset.block || '',
      b = id && $(`.prog a[href="#${id}"]`);
    if (id === (block?.id || '')) return;
    chosen = [];
    kind = '';
    const ps = papers.filter(p => p.b.includes(id));
    block = b ? { id, P: new Set(ps.flatMap(p => p.a)) } : null;
    sec.classList.toggle('has-block', !!block);
    pick.hidden = !block;
    pick.replaceChildren();
    if (block) {
      const mk = (c, h, f) => {
        const e = document.createElement('button');
        e.type = 'button';
        e.className = c;
        e.innerHTML = h;
        e.addEventListener('click', f);
        pick.append(e);
      };
      mk('rec-b', $(`#blocks a[href="#${id}"] svg`).outerHTML + '<span></span>', () => at(false));
      pick.querySelector('span').textContent = $(`#blocks a[href="#${id}"] span`).textContent;
      mk('rec-a', words('All', 'Alle'), () => at(true));
      line.textContent = b.dataset.papers || '';
    }
    for (const a in points) points[a].g.classList.toggle('n-in', !!block?.P.has(a));
    for (const l of lines)
      l.e.classList.toggle(
        'n-in',
        ps.some(p => p.a.includes(l.a) && p.a.includes(l.b)),
      );
    wide();
    cancelAnimationFrame(raf);
    raf = 0;
    v = +!block;
    all = !!block;
    turn(!block);
    place();
  };
  addEventListener('block', choose);

  kinds.forEach(b =>
    b.addEventListener('click', () => {
      kind = b.dataset.kind;
      show();
    }),
  );
  // a person inside the subnetwork narrows it, a person outside starts a new one
  const take = a => {
    chosen =
      a === ME ? [] : chosen.includes(a) ? chosen.filter(n => n !== a) : chosen.length && sub.has(a) ? [...chosen, a] : [a];
    show();
  };
  const seen = a => all || block.P.has(a);
  const near = e => {
    const b = svg.getBoundingClientRect(),
      x = e.clientX - b.left,
      y = e.clientY - b.top;
    let best = null,
      d = 24;
    for (const a in points) {
      if (!seen(a)) continue;
      const q = points[a],
        r = q.t.getBoundingClientRect(),
        u = Math.max(r.left - e.clientX, 0, e.clientX - r.right),
        v = Math.max(r.top - e.clientY, 0, e.clientY - r.bottom),
        m = Math.min(Math.hypot(u, v), Math.max(0, Math.hypot(x - q.x, y - q.y) - q.r));
      if (m < d) {
        d = m;
        best = a;
      }
    }
    return best;
  };
  svg.addEventListener('click', e => {
    const a = near(e);
    if (a) take(a);
  });
  svg.addEventListener('pointermove', e => {
    if (e.pointerType !== 'mouse') return;
    const a = near(e);
    svg.style.cursor = a ? 'pointer' : '';
    for (const n in points) points[n].g.classList.toggle('n-over', n === a);
  });
  svg.addEventListener('pointerleave', () => {
    for (const n in points) points[n].g.classList.remove('n-over');
  });
  svg.addEventListener('keydown', e => {
    const a = Object.keys(points).find(n => points[n].g === document.activeElement),
      D = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowDown: [0, 1], ArrowUp: [0, -1] }[e.key];
    if (!a) return;
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      take(a);
    }
    if (D) {
      e.preventDefault();
      const q = points[a];
      let b = null,
        m = 1e9;
      for (const n in points) {
        if (!seen(n)) continue;
        const u = points[n].x - q.x,
          v = points[n].y - q.y,
          f = u * D[0] + v * D[1],
          s = Math.abs(u * D[1]) + Math.abs(v * D[0]);
        if (f > 1 && f + 2.2 * s < m) {
          m = f + 2.2 * s;
          b = n;
        }
      }
      if (b) {
        q.g.setAttribute('tabindex', -1);
        points[b].g.setAttribute('tabindex', 0);
        points[b].g.focus({ preventScroll: true });
      }
    }
  });
  // a paper under the cursor lights its authors
  papers.forEach(p => {
    const lit = on => {
      svg.classList.toggle('n-one', on);
      mark(on ? [p] : [], 'n-at');
    };
    p.li.addEventListener('pointerenter', e => {
      if (e.pointerType === 'mouse') lit(true);
    });
    p.li.addEventListener('pointerleave', () => lit(false));
    p.li.addEventListener('focusin', e => {
      if (e.target.matches(':focus-visible')) lit(true);
    });
    p.li.addEventListener('focusout', () => lit(false));
  });
  show();
  choose();
  place();
  let V = vh.offsetHeight;
  new ResizeObserver(() => {
    if (svg.clientWidth !== W) {
      wide();
      place();
    }
  }).observe(svg);
  addEventListener('resize', () => {
    if (vh.offsetHeight !== V) {
      V = vh.offsetHeight;
      close();
      draw();
    }
  });
  document.fonts?.ready.then(place);
})();
