// Light or dark. The page follows the visitor's device until they use the switch in the menu bar;
// switching back to what the device says makes it follow the device again. The colours themselves are in index.html.
(() => {
  const root = document.documentElement, button = document.getElementById('theme-switch'), device = matchMedia('(prefers-color-scheme: light)');
  const own = () => device.matches ? 'light' : 'dark';
  window.theme = { accent: '' };   // for the drawings that are painted on a canvas

  function show(name) {
    root.dataset.theme = name;
    const s = getComputedStyle(root); theme.accent = s.getPropertyValue('--accent-rgb').trim();
    document.querySelector('meta[name=theme-color]').content = s.getPropertyValue('--ground').trim();
    button.title = name === 'light' ? 'Dark colours' : 'Light colours'; button.setAttribute('aria-label', 'Switch to ' + button.title.toLowerCase());
    document.querySelectorAll('img[data-light]').forEach(i => { i.dataset.dark ||= i.getAttribute('src'); if (i.getAttribute('src') !== i.dataset[name]) i.src = i.dataset[name]; });
    dispatchEvent(new Event('themechange'));
  }
  const change = name => document.startViewTransition && !matchMedia('(prefers-reduced-motion: reduce)').matches ? document.startViewTransition(() => show(name)) : show(name);

  button.addEventListener('click', () => {
    const name = root.dataset.theme === 'light' ? 'dark' : 'light';
    try { name === own() ? localStorage.removeItem('theme') : localStorage.setItem('theme', name); } catch {}
    change(name);
  });
  device.addEventListener('change', () => { let kept; try { kept = localStorage.getItem('theme'); } catch {} if (!kept) change(own()); });
  show(root.dataset.theme);
})();
