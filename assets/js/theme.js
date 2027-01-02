// The language of the page: English, or Dutch on amritamdas.com/nl/. Words in a script stand as words('English', 'Nederlands').
window.words = (en, nl) => (document.documentElement.lang === 'nl' ? nl : en);
// A list of _data/ that the page hands to a script: on the Dutch page "title_nl" takes the place of "title", and the words of _data/dutch.yml are put into Dutch.
words.list = id => {
  const read = i => JSON.parse(document.getElementById(i).textContent),
    data = read(id);
  if (words(true, false)) return data;
  const dutch = Object.entries(read('dutch-data'));
  const put = e => {
    if (typeof e !== 'object' || !e) return;
    for (const k in e) {
      if (k + '_nl' in e) e[k] = e[k + '_nl'];
      else if (k === 'role') dutch.forEach(([en, nl]) => (e[k] = e[k].replace(en, nl)));
      else put(e[k]);
    }
  };
  put(data);
  return data;
};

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
    button.title = name === 'light' ? words('Dark colors', 'Donkere kleuren') : words('Light colors', 'Lichte kleuren');
    button.setAttribute('aria-label', words('Switch to ', 'Wissel naar ') + button.title.toLowerCase());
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
