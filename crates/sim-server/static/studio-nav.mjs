export const STUDIO_ROUTES = Object.freeze({ galaxy: '/', aero: '/lab/?module=aero', liquid: '/lab/?module=liquid', singularity: '/singularity/' });

export function labModuleFromUrl(value) {
  return new URL(value, 'http://studio.invalid').searchParams.get('module') === 'liquid' ? 'liquid' : 'aero';
}

export function createStudioNavigation({ onModule, windowImpl = window, documentImpl = document }) {
  const links = [...documentImpl.querySelectorAll('[data-studio-module]')];
  const apply = () => {
    const mode = labModuleFromUrl(windowImpl.location.href);
    for (const link of links) {
      if (link.dataset.studioModule === mode) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    }
    onModule(mode);
  };
  const click = event => {
    const mode = event.currentTarget.dataset.studioModule;
    if (!['aero', 'liquid'].includes(mode) || event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    const next = new URL(windowImpl.location.href);
    next.pathname = '/lab/'; next.searchParams.set('module', mode); next.hash = '';
    if (next.href !== windowImpl.location.href) windowImpl.history.pushState(windowImpl.history.state, '', next.href);
    apply();
  };
  links.forEach(link => link.addEventListener('click', click));
  windowImpl.addEventListener('popstate', apply); apply();
  return { dispose() { links.forEach(link => link.removeEventListener('click', click)); windowImpl.removeEventListener('popstate', apply); } };
}

// Both renderers release resources on pagehide. A BFCache return reloads the
// client and reattaches to existing server state, without stopping a solver.
if (typeof window !== 'undefined') window.addEventListener('pageshow', event => {
  if (event.persisted) window.location.reload();
});
