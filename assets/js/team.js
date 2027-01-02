// My team as a limit cycle of the Van der Pol oscillator: who is in the team stands on the cycle, graduates have left on a trajectory.
// The names come from _data/team.yml.
(() => {
  const box = document.getElementById('team-cycle'),
    { now, graduated: old } = words.list('team-data'),
    people = [...now, ...old];
  const icons = {
    postdoc:
      '<path d="M9.400 2.800H14.600M10.400 2.800V8.900L4.300 18.600C3.400 20 4.300 21.400 5.900 21.400H18.100C19.700 21.400 20.600 20 19.700 18.600L13.600 8.900V2.800"/><path d="M6.900 15.300C8.600 14.200 10.300 14.200 12 15.300S15.400 16.400 17.100 15.300"/>',
    phd: '<path d="M6.800 14.300C3.900 14.200 1.800 12.700 1.800 10.300C1.800 6.300 6.200 4 12 4S22.200 6.300 22.200 10.300C22.200 12.700 20.100 14.200 17.200 14.300" fill="currentColor" stroke="none"/><path d="M6.800 14.300C3.900 14.200 1.800 12.700 1.800 10.300C1.800 6.300 6.200 4 12 4S22.200 6.300 22.200 10.300C22.200 12.700 20.100 14.200 17.200 14.300"/><path d="M6.800 14.300C10 13.300 14 13.300 17.200 14.300V18.600C14 20 10 20 6.800 18.600Z"/><path d="M12 4C9 5.400 5.400 8 4.800 12.600" class="cut"/><path d="M4.800 12.600V17.400"/><circle cx="4.8" cy="18.8" r="1.3" fill="currentColor" stroke="none"/>',
    msc: '<path d="M12 4.200L22.300 9.200L12 14.200L1.700 9.200Z"/><path d="M6 11.500V16.600C7.600 18.300 9.700 19 12 19S16.400 18.300 18 16.600V11.500"/><path d="M22.300 9.200V15.600"/><circle cx="22.3" cy="16.9" r="1.25" fill="currentColor" stroke="none"/>',
    bsc: '<path d="M12 6.6C9.900 4.900 6.600 4.300 2.800 4.500V17.900C6.600 17.700 9.900 18.300 12 20C14.100 18.300 17.400 17.700 21.200 17.900V4.500C17.400 4.300 14.100 4.900 12 6.600ZM12 6.600V20"/><path d="M5.800 8.400C7.200 8.500 8.300 8.800 9.300 9.200M5.800 12C7.200 12.100 8.300 12.400 9.300 12.800M18.200 8.400C16.800 8.500 15.700 8.800 14.700 9.200M18.200 12C16.800 12.100 15.700 12.400 14.700 12.800"/>',
  };
  const PI = Math.PI,
    DEG = { postdoc: 'Postdoc', phd: 'PhD', msc: 'MSc', bsc: 'BSc' },
    esc = s => String(s).replace(/&/g, '&amp;').replace(/"/g, '&quot;');
  // radius of the cycle as a function of the angle, from the simulated oscillator
  const rho = (() => {
    let x = 2,
      v = 0;
    const L = Array(721).fill(0),
      f = (x, v) => [v, 1.1 * (1 - x * x) * v - x],
      h = 0.002;
    for (let i = 0; i < 24000; i++) {
      const [a, b] = f(x, v),
        [c, d] = f(x + (a * h) / 2, v + (b * h) / 2);
      x += c * h;
      v += d * h;
      if (i > 15000) {
        const X = x / 2,
          Y = v / 2.9;
        L[Math.round(((Math.atan2(Y, X) + PI) / (2 * PI)) * 720)] = Math.hypot(X, Y);
      }
    }
    for (let k = 0; k < 721; k++) if (!L[k]) L[k] = L[(k + 719) % 720] || L[(k + 2) % 720];
    return a => {
      const t = (((((a + PI) / (2 * PI)) % 1) + 1) % 1) * 720,
        i = Math.floor(t);
      return L[i] + (L[i + 1] - L[i]) * (t - i);
    };
  })();
  const line = (f, a, b, n) => {
    let d = '';
    for (let j = 0; j <= n; j++) {
      const [x, y] = f(a + ((b - a) * j) / n);
      d += (j ? 'L' : 'M') + x.toFixed(1) + ' ' + y.toFixed(1);
    }
    return d;
  };
  const icon = (d, x, y, z) =>
    `<svg class="dg" x="${(x - z / 2).toFixed(1)}" y="${(y - z / 2).toFixed(1)}" width="${z}" height="${z}" viewBox="0 0 24 24">${icons[d]}</svg>`;
  const disc = (x, y, r, gap = 4) =>
    `<circle class="tc-halo" cx="${x}" cy="${y}" r="${r + gap}"/><circle class="tc-disc" cx="${x}" cy="${y}" r="${r}"/>`;
  // the picture inside the disc, which stays visible as a ring; the degree stands at the outer side
  const photo = (p, x, y, R, B, cx, cy) => {
    const r = R - 2.5,
      i = people.indexOf(p),
      bx = x + Math.sign(x - cx) * R * 0.8,
      by = y + Math.sign(y - cy) * R * 0.8;
    return `${disc(x, y, R)}<clipPath id="tc-c${i}"><circle cx="${x}" cy="${y}" r="${r}"/></clipPath><circle class="tc-halo" cx="${x}" cy="${y}" r="${r}"/><image href="/assets/images/team/${p.photo}" x="${x - r}" y="${y - r}" width="${2 * r}" height="${2 * r}" preserveAspectRatio="xMidYMin slice" clip-path="url(#tc-c${i})"/>${disc(bx, by, B, 2)}${icon(p.degree, bx, by, B * 1.45)}`;
  };
  const wrap = (p, c, s) => {
    const l = `class="${c}" data-i="${people.indexOf(p)}" aria-label="${esc([p.name, DEG[p.degree], p.topic].filter(Boolean).join(', '))}"`;
    return p.link
      ? `<a href="${p.link}" target="_blank" rel="noopener" ${l}>${s}</a>`
      : `<g tabindex="0" role="img" ${l}>${s}</g>`;
  };
  box.innerHTML =
    '<div class="tc-plot"></div><div class="tc-say" aria-live="polite"></div><ul class="tc-key">' +
    Object.keys(DEG)
      .map(d => `<li><svg class="dg" viewBox="0 0 24 24" aria-hidden="true">${icons[d]}</svg>${DEG[d]}</li>`)
      .join('') +
    `<li class="in"><i></i>${words('In the team', 'In het team')}</li><li class="ex"><i></i>${words('Graduated', 'Alumni')}</li></ul>`;
  const plot = box.firstChild,
    say = plot.nextSibling;
  let w = 0,
    sel = -1;
  const draw = () => {
    const W = Math.round(plot.clientWidth);
    if (!W || W === w) return;
    w = W;
    box.classList.toggle('mid', W >= 1000);
    const s = W < 620,
      m = !s && W < 900,
      H = s ? 620 : 640,
      a = s ? Math.min(W * 0.2, 104) : m ? W * 0.25 : Math.min(262, W * 0.24),
      b = s ? 168 : 196,
      cx = W / 2,
      cy = H / 2,
      R = s ? 18 : 26,
      Ro = s ? 14 : 20,
      z = s ? 18 : 25,
      B = s ? 8.5 : 11,
      zo = s ? 18 : 23,
      E = s ? W / 2 - 84 : m ? W / 2 - 84 : Math.min(W / 2 - 96, 500);
    const P = (t, r) => [cx + Math.cos(t) * r * a, cy - Math.sin(t) * r * b];
    let o = '<g class="tc-flow">';
    for (let k = 0; k < 3; k++)
      o += `<path d="${line(
        t => {
          const q = (k * 2 * PI) / 3 - 7 * t;
          return P(q, rho(q) * (0.03 + 0.97 * t ** 0.8));
        },
        0,
        1,
        260,
      )}"/>`;
    o += '</g>';
    const half = Math.ceil(old.length / 2);
    old.forEach((p, j) => {
      const right = j < half,
        n = right ? half : old.length - half,
        i = right ? j : old.length - 1 - j,
        e = ((i + 0.5) / n) * 2 - 1,
        y = cy + e * (H / 2 - 8),
        x = cx + (right ? 1 : -1) * E * (s ? 1 : Math.sqrt(1 - (e * 0.82) ** 2)),
        X = (x - (right ? 1 : -1) * (zo / 2 + 5) - cx) / a,
        V = (cy - y) / b,
        q = Math.atan2(V, X),
        rT = Math.hypot(X, V);
      const f = t => {
        const g = q + 1.2 * (1 - t) ** 1.25;
        return P(g, rho(g) * (1 - t ** 2.1) + rT * t ** 2.1);
      };
      o += wrap(
        p,
        'tc-p out',
        `<path d="${line(f, 0, 1, 80)}"/><rect x="${right ? x - zo / 2 : x - zo / 2 - 70}" y="${y - 15}" width="${zo + 70}" height="30" fill="transparent"/>${icon(p.degree, x, y, zo)}<text x="${x + (right ? 1 : -1) * (zo / 2 + (s ? 5 : 8))}" y="${y + 5}" text-anchor="${right ? 'start' : 'end'}">${p.first}</text>`,
      );
    });
    o += `<path class="tc-loop" d="${line(t => P(t, rho(t)), 0, 2 * PI, 420)}Z"/>`;
    // equal distances along the cycle, clockwise; the first place moves along the cycle until no name touches another one or the text in the middle
    const N = 900,
      wide = p => p.first.length * (s ? 7.6 : 10.4),
      places = first => {
        const len = [0],
          at = k => P(first - (2 * PI * k) / N, rho(first - (2 * PI * k) / N));
        for (let k = 1; k <= N; k++) {
          const p = at(k - 1),
            q = at(k);
          len.push(len[k - 1] + Math.hypot(p[0] - q[0], p[1] - q[1]));
        }
        return now.map((p, j) => {
          const [x, y] = at(len.findIndex(l => l >= (len[N] * j) / now.length)),
            rp = p.photo ? R : Ro,
            dx = (x - cx) / a,
            dy = (y - cy) / b,
            side = Math.abs(dy) < 0.5 || (Math.abs(dx) > 0.62 && Math.abs(dy) < 0.8),
            t = side
              ? [x - Math.sign(dx) * (rp + 9), y + 6, dx > 0 ? 'end' : 'start']
              : [x - dx * 32, y - Math.sign(dy) * (rp + (dy > 0 ? 9 : 20)), 'middle'],
            l = t[0] - wide(p) * { start: 0, middle: 0.5, end: 1 }[t[2]];
          return { p, x, y, t, l, r: l + wide(p) };
        });
      },
      middle = W >= 1000 ? [{ l: cx - 124, r: cx + 100, t: [0, 332], h: 96 }] : [],
      // how far names reach into each other or into the text in the middle, in pixels
      touching = L =>
        [...L, ...middle].reduce(
          (sum, q, i, M) =>
            M.slice(i + 1).reduce(
              (sum, n) =>
                n.l < q.r + 6 && q.l < n.r + 6
                  ? sum + Math.max(0, (n.h || (s ? 21 : 26)) - Math.abs(n.t[1] - q.t[1]))
                  : sum,
              sum,
            ),
          0,
        ),
      sets = [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, -8].map(k => places(1.32 + 0.05 * k)),
      best = Math.min(...sets.map(touching));
    sets.find(L => touching(L) === best).forEach(({ p, x, y, t }) => {
      o += wrap(
        p,
        'tc-p in',
        `${p.photo ? photo(p, x, y, R, B, cx, cy) : disc(x, y, Ro) + icon(p.degree, x, y, z)}<text x="${t[0]}" y="${t[1]}" text-anchor="${t[2]}">${p.first}</text>`,
      );
    });
    plot.innerHTML = `<svg viewBox="0 0 ${W} ${H}" height="${H}" role="group" aria-label="${words('The team as a limit cycle', 'Het team als limietcyclus')}">${o}</svg>`;
    show(sel);
  };
  const show = i => {
    sel = i;
    const p = people[i];
    box.classList.toggle('on', !!p);
    plot.querySelectorAll('[data-i]').forEach(e => e.classList.toggle('hit', +e.dataset.i === i));
    say.innerHTML = p
      ? `<b>${p.name}</b>${p.topic ? `<span${p.topic.length > 70 ? ' class="long"' : ''}>${p.topic}</span>` : ''}<small>${p.role}</small>`
      : '';
  };
  const hit = e => {
    const n = e.target.closest?.('[data-i]');
    return n ? +n.dataset.i : -1;
  };
  plot.addEventListener('pointerover', e => {
    if (e.pointerType === 'mouse') show(hit(e));
  });
  plot.addEventListener('pointerleave', e => {
    if (e.pointerType === 'mouse') show(-1);
  });
  plot.addEventListener('focusin', e => {
    if (e.target.matches?.(':focus-visible')) show(hit(e));
  });
  let touch = false;
  plot.addEventListener('pointerdown', e => {
    touch = e.pointerType !== 'mouse';
  });
  plot.addEventListener('click', e => {
    if (!touch) return;
    const i = hit(e);
    if (i !== sel || i < 0) {
      e.preventDefault();
      show(i);
    }
  });
  draw();
  new ResizeObserver(draw).observe(plot);
})();
