// Light is the default on every device; dark is the visitor's own choice, with the switch in the menu bar.
// The choice is kept in the browser of the visitor. The colors themselves are in assets/css/colors.css.
(() => {
  const root = document.documentElement,
    button = document.getElementById('theme-switch');
  // for the drawings that are painted on a canvas
  window.theme = { accent: '', font: getComputedStyle(root).getPropertyValue('--sans').trim() };

  function show(name) {
    root.dataset.theme = name;
    const s = getComputedStyle(root);
    theme.accent = s.getPropertyValue('--accent-rgb').trim();
    document.querySelector('meta[name=theme-color]').content = s.getPropertyValue('--ground').trim();
    button.title = name === 'light' ? 'Dark colors' : 'Light colors';
    button.setAttribute('aria-label', 'Switch to ' + button.title.toLowerCase());
    dispatchEvent(new Event('themechange'));
  }
  const change = name =>
    document.startViewTransition && !matchMedia('(prefers-reduced-motion: reduce)').matches
      ? document.startViewTransition(() => show(name))
      : show(name);

  button.addEventListener('click', () => {
    const name = root.dataset.theme === 'light' ? 'dark' : 'light';
    try {
      name === 'dark' ? localStorage.setItem('theme', 'dark') : localStorage.removeItem('theme');
    } catch {
      /* the browser keeps nothing */
    }
    change(name);
  });
  show(root.dataset.theme);
})();
