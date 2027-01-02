// Parts with the class "reveal" appear when they come into view; the header gets a ground as soon as the page is scrolled.
(() => {
  const nav = document.getElementById('site-nav');
  window.addEventListener(
    'scroll',
    () => {
      nav.classList.toggle('scrolled', window.scrollY > 60);
    },
    { passive: true },
  );
  const revealObs = new IntersectionObserver(
    entries => {
      entries.forEach(e => {
        if (e.isIntersecting) e.target.classList.add('in');
      });
    },
    { threshold: 0.08 },
  );
  document.querySelectorAll('.reveal').forEach(el => revealObs.observe(el));
})();
