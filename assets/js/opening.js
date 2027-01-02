// The opening: a grid that tilts with the pointer, particles, and the cards of the four corners.
(() => {
  // ── the grid ──
  const tronGrid = document.getElementById('tron-grid');
  const heroEl = document.getElementById('hero');

  heroEl.addEventListener(
    'mousemove',
    e => {
      const r = heroEl.getBoundingClientRect();
      const mx = (e.clientX - r.left) / r.width - 0.5;
      const my = (e.clientY - r.top) / r.height - 0.5;
      tronGrid.style.transition = 'transform 0.12s ease-out';
      tronGrid.style.transform = `perspective(1100px) rotateX(${my * -9}deg) rotateY(${mx * 9}deg)`;
    },
    { passive: true },
  );

  heroEl.addEventListener('mouseleave', () => {
    tronGrid.style.transition = 'transform 1.1s ease-out';
    tronGrid.style.transform = 'perspective(1100px) rotateX(0deg) rotateY(0deg)';
  });

  // ── the particles ──
  const canvas = document.getElementById('bg-canvas');
  const ctx = canvas.getContext('2d');
  let particles = [],
    rafId = null,
    vw = 0,
    vh = 0;
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;

  function resize() {
    const r = Math.min(2, window.devicePixelRatio || 1);
    vw = canvas.clientWidth || window.innerWidth;
    vh = canvas.clientHeight || window.innerHeight;
    canvas.width = Math.round(vw * r);
    canvas.height = Math.round(vh * r);
    ctx.setTransform(r, 0, 0, r, 0, 0);
  }

  function initParticles() {
    particles = [];
    const n = Math.floor((vw * vh) / 10000);
    for (let i = 0; i < n; i++) {
      particles.push({
        x: Math.random() * vw,
        y: Math.random() * vh,
        vx: (Math.random() - 0.5) * 0.25,
        vy: (Math.random() - 0.5) * 0.25,
        r: Math.random() * 1.4 + 0.3,
        a: Math.random() * 0.45 + 0.08,
      });
    }
  }

  function tick() {
    ctx.clearRect(0, 0, vw, vh);

    for (let i = 0; i < particles.length; i++) {
      for (let j = i + 1; j < particles.length; j++) {
        const dx = particles[i].x - particles[j].x;
        const dy = particles[i].y - particles[j].y;
        const d = Math.sqrt(dx * dx + dy * dy);
        if (d < 110) {
          ctx.beginPath();
          ctx.strokeStyle = `rgba(${theme.accent},${(1 - d / 110) * 0.08})`;
          ctx.lineWidth = 0.4;
          ctx.moveTo(particles[i].x, particles[i].y);
          ctx.lineTo(particles[j].x, particles[j].y);
          ctx.stroke();
        }
      }
    }

    const nodes = document.querySelectorAll('.t-node');
    const o = canvas.getBoundingClientRect();
    const cx = vw / 2;
    const cy = vh / 2;
    nodes.forEach(node => {
      const r = (node.querySelector('.t-node-dot') || node).getBoundingClientRect();
      const nx = r.left - o.left + r.width / 2;
      const ny = r.top - o.top + r.height / 2;
      ctx.beginPath();
      ctx.strokeStyle = `rgba(${theme.accent},0.13)`;
      ctx.lineWidth = 0.6;
      ctx.setLineDash([4, 8]);
      ctx.moveTo(cx, cy);
      ctx.lineTo(nx, ny);
      ctx.stroke();
      ctx.setLineDash([]);
    });

    particles.forEach(p => {
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${theme.accent},${p.a})`;
      ctx.fill();
      p.x += p.vx;
      p.y += p.vy;
      if (p.x < 0) p.x = vw;
      if (p.x > vw) p.x = 0;
      if (p.y < 0) p.y = vh;
      if (p.y > vh) p.y = 0;
    });

    if (!still) rafId = requestAnimationFrame(tick);
  }

  resize();
  initParticles();
  tick();
  window.addEventListener('resize', () => {
    resize();
    initParticles();
    if (still) tick();
  });
  window.addEventListener('themechange', () => {
    if (still) tick();
  });

  new IntersectionObserver(entries => {
    if (entries[0].isIntersecting) {
      if (!rafId) tick();
    } else {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  }).observe(document.getElementById('hero'));

  // ── the corners ──
  // the corners of the opening: pointing at a title or its point opens the card and plays the animation; on a touch screen a tap on a title opens the card, a tap on the card leads to the item, a tap anywhere else closes it
  const corners = [...document.querySelectorAll('.t-node')],
    hero = document.querySelector('.hero-id');
  // the titles, and the name on a small screen, that the open card would cut
  const cover = n => {
    const c = n?.querySelector('.t-card'),
      o = n?.getBoundingClientRect(),
      x = c && o.left + c.offsetLeft,
      y = c && o.top + c.offsetTop;
    const cut = el => {
      const r = el.getBoundingClientRect();
      return r.left < x + c.offsetWidth && r.right > x && r.top < y + c.offsetHeight && r.bottom > y;
    };
    corners.forEach(m => m.classList.toggle('covered', !!n && m !== n && cut(m.querySelector('.t-node-inner'))));
    hero.classList.toggle('covered', !!n && [...hero.children].some(cut));
  };
  const show = new Map();
  corners.forEach(n => {
    const cv = n.querySelector('.t-card-img'),
      card = Drawings.mount(cv, cv.dataset.drawing, { playing: false });
    let was = true;
    const set = on => {
      if (n.classList.contains('up') === on) return;
      n.classList.toggle('up', on);
      card.play(on);
      cover(corners.find(m => m.classList.contains('up')));
    };
    show.set(n, set);
    n.addEventListener('pointerenter', e => {
      if (e.pointerType === 'mouse') set(true);
    });
    n.addEventListener('pointerleave', e => {
      if (e.pointerType === 'mouse' && !n.matches(':focus-visible')) set(false);
    });
    n.addEventListener('focus', () => {
      if (n.matches(':focus-visible')) set(true);
    });
    n.addEventListener('blur', () => set(false));
    n.addEventListener('pointerdown', e => {
      was = e.pointerType === 'mouse' || n.classList.contains('up');
    });
    n.addEventListener('keydown', () => {
      was = true;
    });
    n.addEventListener('click', e => {
      if (!was) {
        e.preventDefault();
        set(true);
      }
    });
  });

  // a touch outside the open card closes it and does nothing else, except on another title, a link or a button
  let quiet = 0; // no click counts before this time
  window.addEventListener(
    'pointerdown',
    e => {
      quiet = 0;
      const open = corners.find(m => m.classList.contains('up'));
      if (e.pointerType === 'mouse' || !open) return;
      const on = el => {
        const r = el.getBoundingClientRect();
        return e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom;
      };
      if (on(open.querySelector('.t-card'))) return;
      const other = corners.some(m => m !== open && !m.classList.contains('covered') && on(m.querySelector('.t-node-inner')));
      if (!other && !document.elementFromPoint(e.clientX, e.clientY)?.closest('a, button')) quiet = e.timeStamp + 1000;
      show.get(open)(false);
    },
    true,
  );
  window.addEventListener(
    'click',
    e => {
      if (e.timeStamp > quiet) return;
      quiet = 0;
      e.preventDefault();
      e.stopImmediatePropagation();
    },
    true,
  );
})();
