// News on a split-flap: the upper leaf falls over the hinge and shows the next news. By itself every few seconds while it is in view, and with a click.
(() => {
  const board = document.getElementById('news-flaps'),
    news = [...document.querySelectorAll('#news-list li')].map(li => [...li.children].map(s => s.innerHTML)),
    calm = matchMedia('(prefers-reduced-motion: reduce)'),
    mouse = matchMedia('(hover: hover)'),
    REST = 5000, // how long one news stays
    SLOW = 680, // one turn
    FAST = 240; // one turn when more are waiting
  if (!news.length) return;
  board.hidden = false;
  board.innerHTML = '<span class="flap"><i class="up"><b></b></i><i class="low"><b></b></i></span>'.repeat(2);
  const flaps = [...board.children],
    size = news.map(() => 1); // below 1 for a news that is too long for the flap
  const fill = (half, text, i) => {
    half.firstChild.innerHTML = text;
    half.firstChild.style.setProperty('--fit', size[i] ?? 1);
  };
  const put = (flap, text, i) => [...flap.children].forEach(half => fill(half, text, i));

  // one turn: the new words lie under the falling leaf, the leaf carries the old ones in front and the new ones at its back
  const turn = async (flap, text, i, ms) => {
    const [up, low] = flap.children,
      front = up.cloneNode(true),
      back = low.cloneNode(true),
      fall = (leaf, from, to, easing) =>
        leaf.animate([from, to], { duration: ms / 2, easing, fill: 'forwards' }).finished;
    fill(back, text, i);
    front.style.zIndex = back.style.zIndex = 2;
    back.style.transform = 'rotateX(90deg)';
    flap.append(front, back);
    fill(up, text, i);
    await fall(front, { transform: 'rotateX(0)', filter: 'brightness(1)' }, { transform: 'rotateX(-90deg)', filter: 'brightness(0.6)' }, 'ease-in');
    front.remove();
    await fall(back, { transform: 'rotateX(90deg)', filter: 'brightness(1.35)' }, { transform: 'rotateX(0)', filter: 'brightness(1)' }, 'ease-out');
    fill(low, text, i);
    back.remove();
  };

  let goal = 0, // the last news that was asked for
    waiting = [],
    turning = false,
    seen = false,
    started = false,
    timer;
  const rest = () => {
    clearTimeout(timer);
    if (calm.matches || news.length < 2) return;
    timer = setTimeout(() => {
      const held = (mouse.matches && board.matches(':hover')) || board.matches(':focus-visible');
      if (seen && !held && !document.hidden) next();
      else rest();
    }, REST);
  };
  const play = async () => {
    if (turning) return;
    turning = true;
    clearTimeout(timer);
    while (waiting.length) {
      const i = waiting.shift(),
        ms = waiting.length ? FAST : SLOW;
      if (calm.matches) flaps.forEach((f, j) => put(f, news[i][j], i));
      else
        await Promise.all(
          flaps.map(async (f, j) => {
            if (j) await new Promise(r => setTimeout(r, ms / 8));
            await turn(f, news[i][j], i, ms);
          }),
        );
    }
    turning = false;
    rest();
  };
  const next = () => {
    goal = (goal + 1) % news.length;
    waiting.push(goal);
    play();
  };
  board.addEventListener('click', next);

  // a news that is too long for its half gets smaller letters
  const fit = () => {
    const half = flaps[1].offsetHeight / 2,
      probe = flaps[1].cloneNode(true);
    probe.style.cssText = `position:absolute;visibility:hidden;width:${flaps[1].offsetWidth}px`;
    board.append(probe);
    news.forEach((n, i) => {
      const fits = () => [...probe.querySelector('b').children].every(s => s.offsetHeight <= half - 6 && s.scrollWidth <= s.clientWidth + 1);
      size[i] = 1;
      put(probe, n[1], i);
      while (!fits() && size[i] > 0.5) {
        size[i] = Math.round((size[i] - 0.05) * 100) / 100;
        put(probe, n[1], i);
      }
    });
    probe.remove();
    if (started && !turning) flaps.forEach((f, j) => put(f, news[goal][j], goal));
  };
  let width = 0;
  new ResizeObserver(() => {
    if (board.offsetWidth === width) return;
    width = board.offsetWidth;
    fit();
  }).observe(board);
  document.fonts.ready.then(fit);

  // when the board comes into view for the first time, it runs through all news and stops at the newest
  new IntersectionObserver(
    e => {
      seen = e.at(-1).isIntersecting;
      if (!seen || started) return;
      started = true;
      waiting = [...news.keys()].reverse();
      play();
    },
    { threshold: 0.5 },
  ).observe(board);
  if (calm.matches) {
    started = true;
    flaps.forEach((f, j) => put(f, news[0][j], 0));
  }
})();
