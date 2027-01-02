// Moving through the page. The header lists all sections and highlights the present one; when a block is chosen, a second thin header shows its symbol and title. The logo opens the drawing. An item stands on the page only when it is chosen; it then opens directly below the drawing, and its block closes it again.
(() => {
  const $ = (s, e = document) => e.querySelector(s),
    $$ = (s, e = document) => [...e.querySelectorAll(s)],
    el = h => {
      const t = document.createElement('template');
      t.innerHTML = h.trim();
      return t.content.firstElementChild;
    };
  const root = document.documentElement,
    NS = 'http://www.w3.org/2000/svg',
    prog = $('#programme'),
    title = document.title,
    calm = matchMedia('(prefers-reduced-motion: reduce)'),
    wide = () => innerWidth >= 1000;
  const T = $$('#blocks a')
      .map(a => ({
        k: a.dataset.k,
        ap: a.classList.contains('ap'),
        to: a.dataset.to.split(' '),
        name: $('span', a).textContent,
        svg: $('svg', a).outerHTML,
        sec: $(a.getAttribute('href')),
        box: $(`[data-k="${a.dataset.k}"]`, prog),
      }))
      .map(t => ({ ...t, full: $('.tool-name, .dom-name', t.box).textContent })),
    cls = t => (t.ap ? 'ap' : 'th');
  const rest = $$('.nav-links a').map(a => ({ k: a.hash.slice(1), name: a.textContent, svg: '', to: [], sec: $(a.hash) })); // the sections, as the header lists them
  let view = null,
    now = rest[0];
  root.classList.add('one');

  // ── the bar and its drawing ──
  const item = t => `<a class="${cls(t)}" href="#${t.sec.id}" data-k="${t.k}">${t.svg}<span>${t.name}</span></a>`;
  const bar = el(
    `<button class="d-bar" type="button" aria-label="${words('The research programme as a menu', 'Het onderzoeksprogramma als menu')}" aria-expanded="false" aria-controls="d-sheet"><svg class="bulb" aria-hidden="true"><use href="#bulb"/></svg></button>`,
  );
  $('.nav-name').after(bar);
  const row = $('.nav-links'),
    links = $$('a', row),
    nav = $('#site-nav');
  // the second header: symbol and title of the chosen block, as they stand in the drawing
  const second = el(`<div class="b-bar" role="navigation" aria-label="${words('Chosen block', 'Gekozen blok')}" inert><a></a></div>`),
    chosen = $('a', second);
  nav.after(second);
  const sheet = el(
    `<div class="d-sheet" id="d-sheet" hidden><div class="d-in"><a class="d-core" href="#manifesto">${$('.core-title').textContent}</a><div class="d-map"><div class="d-col th"><p>${words('Theory', 'Theorie')}</p>${T.filter(
      t => !t.ap,
    )
      .map(item)
      .join('')}</div><div class="d-col ap"><p>${words('Applications', 'Toepassingen')}</p>${T.filter(t => t.ap)
      .map(item)
      .join('')}</div><svg aria-hidden="true"></svg></div><div class="d-more">${rest
      .slice(3)
      .map(t => `<a href="#${t.k}">${t.name}</a>`)
      .join('')}<a href="${$('a[href^=mailto]').getAttribute('href')}">${words('Email', 'E-mail')}</a></div></div></div>`,
  );
  document.body.append(sheet);
  const m = $('.d-map', sheet),
    lines = $('svg:not(.glyph)', m);
  const paint = () => {
    $$('[data-k]', m).forEach(a => {
      a.classList.toggle('me', a.dataset.k === now?.k);
      a.classList.toggle('tied', !!now && now.to.includes(a.dataset.k));
    });
    m.classList.toggle('any', !!now?.to.length);
    const b = m.getBoundingClientRect();
    lines.setAttribute('viewBox', `0 0 ${b.width} ${b.height}`);
    lines.textContent = '';
    T.filter(t => !t.ap).forEach(t =>
      t.to.forEach(k => {
        const p = $(`[data-k=${t.k}]`, m).getBoundingClientRect(),
          q = $(`[data-k=${k}]`, m).getBoundingClientRect(),
          x = p.right - b.left,
          X = q.left - b.left,
          y = p.top + p.height / 2 - b.top,
          Y = q.top + q.height / 2 - b.top,
          c = (X - x) * 0.5,
          e = document.createElementNS(NS, 'path');
        e.setAttribute('d', `M${x} ${y}C${x + c} ${y} ${X - c} ${Y} ${X} ${Y}`);
        if (now && (now.k === t.k || now.k === k)) e.setAttribute('class', 'hot');
        lines.append(e);
      }),
    );
  };
  const open = v => {
    sheet.hidden = !v;
    bar.setAttribute('aria-expanded', v);
    document.body.classList.toggle('d-open', v);
    if (v) {
      paint();
      requestAnimationFrame(() => sheet.classList.add('in'));
    } else sheet.classList.remove('in');
  };
  bar.addEventListener('click', () => open(sheet.hidden));
  addEventListener('keydown', e => {
    if (e.key === 'Escape') open(false);
  });
  sheet.addEventListener('click', e => {
    if (e.target === sheet || e.target.closest('a')) open(false);
  });

  // the header says where the visitor is; where its row is wider than the screen, the present place slides to the middle and the edges fade
  const here = () => {
    const y = innerHeight * 0.45,
      hit = t => {
        const r = t.sec.getBoundingClientRect();
        return r.height && r.top <= y && r.bottom > y;
      };
    if (scrollY && scrollY + innerHeight > root.scrollHeight - 3) return rest.at(-1);
    return (view && hit(view) ? view : rest.find(hit)) || now;
  };
  const fade = () => {
    const edge = innerWidth < 430 ? '14px' : '26px';
    row.style.setProperty('--l', row.scrollLeft > 2 ? edge : '0px');
    row.style.setProperty('--r', row.scrollLeft + row.clientWidth < row.scrollWidth - 2 ? edge : '0px');
  };
  const mid = (a, soft) => {
    if (a && row.scrollWidth > row.clientWidth + 1) {
      const p = row.getBoundingClientRect(),
        q = a.getBoundingClientRect();
      row.scrollTo({
        left: row.scrollLeft + q.left - p.left - (p.width - q.width) / 2,
        behavior: soft && !calm.matches ? 'smooth' : 'instant',
      });
    }
    fade();
  };
  const tell = soft => {
    const inside = now.k === 'programme' || T.includes(now),
      id = inside ? 'programme' : now.k;
    let c;
    links.forEach(a => {
      const on = a.getAttribute('href') === '#' + id;
      a.classList.toggle('cur', on);
      if (on) {
        c = a;
        a.setAttribute('aria-current', 'true');
      } else a.removeAttribute('aria-current');
    });
    mid(c, soft);
    if (view && chosen.dataset.k !== view.k) {
      chosen.dataset.k = view.k;
      chosen.className = cls(view);
      chosen.href = '#' + view.sec.id;
      chosen.innerHTML = `${view.svg}<span>${view.full}</span>`;
    }
    second.classList.toggle('in', !!view && inside);
    second.inert = !view || !inside;
  };
  row.addEventListener('scroll', fade, { passive: true });
  const say = () => {
    const t = here();
    if (t === now && bar.dataset.on) return;
    now = t;
    tell(!!bar.dataset.on);
    bar.dataset.on = 1;
    if (!sheet.hidden) paint();
  };
  let q = 0;
  addEventListener(
    'scroll',
    () => {
      q =
        q ||
        requestAnimationFrame(() => {
          q = 0;
          say();
        });
    },
    { passive: true },
  );
  addEventListener('resize', () => {
    say();
    tell();
    if (!sheet.hidden) paint();
  });
  document.fonts?.ready.then(() => tell());

  // ── one item at a time, below the drawing ──
  let ended = null; // the item that is just closing
  const show = t => {
    if (t === view) return;
    ended?.();
    view = t;
    document.title = t ? `${t.name.replaceAll('\u00ad', '')} | ${$('.hero-name').textContent}` : title;
    T.forEach(x => {
      const on = x === t;
      x.sec.classList.toggle('me', on);
      x.box.classList.toggle('me', on);
      if (on) x.box.classList.remove('off');
      on ? x.box.setAttribute('aria-current', 'true') : x.box.removeAttribute('aria-current');
    });
    root.dataset.block = t ? t.sec.id : '';
    dispatchEvent(new Event('block')); // Publications opens on the papers of the block
    tell(true);
    dispatchEvent(new Event('resize')); // the drawings of the new item take their size
  };
  // where a place begins: the drawing and the title of an item stand clear of the headers
  const top = e =>
    Math.max(
      0,
      Math.min(
        root.scrollHeight - innerHeight,
        e.getBoundingClientRect().top +
          scrollY -
          (e === prog ? (view ? (wide() ? 51 : 44) : 24) : e.classList.contains('blk') ? (wide() ? 40 : 76) : 0),
      ),
    );
  const jump = y => {
    trip++;
    scrollTo({ top: y, behavior: 'instant' });
  };
  let trip = 0;
  ['wheel', 'touchstart', 'keydown', 'pointerdown'].forEach(n =>
    addEventListener(
      n,
      () => {
        trip++;
      },
      { passive: true, capture: true },
    ),
  );
  const travel = (y, done) => {
    // the same calm movement in every browser; a wheel, a finger or a key stops it
    if (calm.matches) {
      jump(y());
      return done?.();
    }
    const id = ++trip,
      from = scrollY,
      far = Math.abs(y() - from),
      time = Math.min(1200, 420 + far * 0.34);
    if (far < 1) return done?.();
    let t0;
    const step = ms => {
      if (id !== trip) return done?.(true);
      t0 ??= ms;
      const u = Math.min(1, (ms - t0) / time),
        v = u < 0.5 ? 4 * u ** 3 : 1 - (2 - 2 * u) ** 3 / 2;
      scrollTo({ top: from + (y() - from) * v, behavior: 'instant' });
      u < 1 ? requestAnimationFrame(step) : done?.();
    };
    requestAnimationFrame(step);
  };
  const read = (t, n = 'h2') => {
    const h = $(n, t.sec);
    h.tabIndex = -1;
    h.style.outline = 'none';
    h.focus({ preventScroll: true });
  };
  const go = id => {
    const t = T.find(t => t.sec.id === id);
    if (t) {
      const same = t === view;
      show(t);
      const y = top(t.sec);
      if (same || y > scrollY)
        travel(
          () => top(t.sec),
          stopped => stopped || read(t),
        );
      else {
        jump(y);
        read(t);
      }
      return;
    } // from inside or after another item its place is taken at once
    const e = id === 'applications' ? prog : document.getElementById(id);
    if (e)
      travel(
        () => (e.id === 'hero' ? 0 : top(e)),
        stopped => {
          if (e.id === 'hero' && !stopped) read({ sec: e }, 'h1');
        },
      );
  };
  // the chosen block, chosen again, lets go of its item: what is seen of it folds up below the drawing, and the page is as it was
  const shut = () => {
    const t = view,
      s = t.sec,
      seen = innerHeight - s.getBoundingClientRect().top;
    trip++;
    show(null);
    t.box.classList.add('off');
    say();
    if (calm.matches || seen < 1) return;
    s.classList.add('out');
    s.inert = true;
    const pad = getComputedStyle(s).paddingTop,
      a = s.animate(
        [
          { height: `${seen}px`, paddingTop: pad, paddingBottom: 0, opacity: 1 },
          { height: 0, paddingTop: 0, paddingBottom: 0, opacity: 0 },
        ],
        { duration: 380, easing: 'cubic-bezier(0.65,0,0.35,1)' },
      );
    ended = () => {
      ended = null;
      a.onfinish = null;
      a.cancel();
      s.classList.remove('out');
      s.inert = false;
    };
    a.onfinish = ended;
  };
  T.forEach(t => {
    t.box.addEventListener('pointerleave', e => {
      if (e.pointerType === 'mouse') t.box.classList.remove('off');
    });
    t.box.addEventListener('blur', () => t.box.classList.remove('off'));
  });
  // the address names the item, so a shared link and the back button work; a frame without its own address goes without
  const note = (f, s, h) => {
    try {
      history[f](s, '', h);
    } catch {
      /* no address here */
    }
  };
  const visit = id => {
    clearTimeout(later);
    keep();
    if (location.hash !== '#' + id) note('pushState', { k: (T.find(t => t.sec.id === id) || view)?.k }, '#' + id);
    go(id);
  };
  document.addEventListener('click', e => {
    const a = e.target.closest('a[href^="#"]'),
      n = a || e.target.closest('[data-target]');
    if (!n || e.defaultPrevented || e.metaKey || e.ctrlKey || e.shiftKey) return;
    e.preventDefault();
    const box = n.closest('.tool, .dom'); // a double click counts as one
    if (box && e.detail > 1 && box.classList.contains('off')) return;
    if (box && e.detail < 2 && box === view?.box) {
      clearTimeout(later);
      keep();
      shut();
      return note('pushState', { k: null, y: scrollY }, '#programme');
    }
    visit((a ? a.getAttribute('href') : n.dataset.target).slice(1));
  });
  $$('[data-target]').forEach(n =>
    n.addEventListener('keydown', e => {
      if (e.key === 'Enter') n.click();
    }),
  );

  const named = () => T.find(t => '#' + t.sec.id === location.hash) || null,
    spot = () => {
      const e =
        location.hash === '#applications' ? prog : location.hash.length > 1 && document.getElementById(location.hash.slice(1));
      return view && named() === view ? top(view.sec) : e ? top(e) : 0;
    };
  const state = s => T.find(t => t.k === s?.k) || (s && 'k' in s ? null : named());
  addEventListener('popstate', e => {
    clearTimeout(later);
    const t = state(e.state),
      y = e.state?.y;
    if (t === view) travel(() => y ?? spot());
    else if (view && y != null && y < top(view.sec))
      travel(
        () => y,
        stopped => {
          if (!stopped || t) show(t);
          else keep();
        },
      ); // up to the drawing first, then the item changes unseen
    else {
      show(t);
      jump(y ?? spot());
    }
  });
  history.scrollRestoration = 'manual';
  let later;
  const keep = () => note('replaceState', { k: view?.k, y: scrollY });
  addEventListener(
    'scroll',
    () => {
      clearTimeout(later);
      later = setTimeout(keep, 150);
    },
    { passive: true },
  );
  // the switch between English and Dutch: the choice is kept, and the other page opens at the same place, with the same block
  $('#language').addEventListener('click', e => {
    const a = e.currentTarget,
      r = now.sec.getBoundingClientRect();
    a.href = a.getAttribute('href').split('#')[0] + location.hash;
    try {
      a.hreflang === 'nl' ? localStorage.setItem('language', 'nl') : localStorage.removeItem('language');
      if (!e.metaKey && !e.ctrlKey && !e.shiftKey)
        sessionStorage.setItem('place', JSON.stringify({ k: view?.k, id: now.sec.id, part: -r.top / r.height }));
    } catch {
      /* the browser keeps nothing */
    }
  });
  let place = null;
  try {
    place = JSON.parse(sessionStorage.getItem('place'));
    sessionStorage.removeItem('place');
  } catch {
    /* the page opens as usual */
  }
  show(state(place || history.state));
  const same = () => {
    const r = document.getElementById(place.id).getBoundingClientRect();
    return r.top + scrollY + place.part * r.height;
  };
  say();
  const first = history.state?.y,
    mine = trip,
    settle = () => {
      if (trip === mine) scrollTo({ top: place ? same() : (first ?? spot()), behavior: 'instant' });
    };
  if (place || first != null || location.hash) {
    settle();
    addEventListener('load', () => requestAnimationFrame(settle));
    document.fonts?.ready.then(settle);
  }
})();
