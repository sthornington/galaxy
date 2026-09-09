import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';
import { STUDIO_ROUTES, labModuleFromUrl, createStudioNavigation } from '../crates/sim-server/static/studio-nav.mjs';

test('studio routes are same-origin and direct lab URLs select only supported modules', () => {
  assert.deepEqual(STUDIO_ROUTES, { galaxy: '/', aero: '/lab/?module=aero', liquid: '/lab/?module=liquid', singularity: '/singularity/' });
  assert.equal(labModuleFromUrl('/lab/?module=liquid'), 'liquid');
  assert.equal(labModuleFromUrl('/lab/?module=aero'), 'aero');
  assert.equal(labModuleFromUrl('/lab/?module=unknown'), 'aero');
});

test('lab tabs and popstate change library selection without reloading or lifecycle work', () => {
  const listeners = new Map(), selected = [], pushed = [];
  const links = Object.keys(STUDIO_ROUTES).map(mode => ({ dataset: { studioModule: mode }, attributes: {},
    setAttribute(name, value) { this.attributes[name] = value; }, removeAttribute(name) { delete this.attributes[name]; },
    addEventListener(_name, listener) { this.click = listener; }, removeEventListener() { this.click = null; } }));
  const windowImpl = { location: { href: 'http://spark:8080/lab/?module=liquid' },
    history: { state: null, pushState(_state, _title, href) { pushed.push(href); windowImpl.location.href = href; } },
    addEventListener: (name, listener) => listeners.set(name, listener), removeEventListener: name => listeners.delete(name) };
  const nav = createStudioNavigation({ windowImpl, documentImpl: { querySelectorAll: () => links }, onModule: mode => selected.push(mode) });
  assert.deepEqual(selected, ['liquid']); assert.equal(links[2].attributes['aria-current'], 'page');
  let prevented = 0;
  links[1].click({ currentTarget: links[1], button: 0, preventDefault: () => prevented++ });
  assert.equal(prevented, 1); assert.equal(pushed.length, 1); assert.equal(selected.at(-1), 'aero');
  links[2].click({ currentTarget: links[2], button: 0, metaKey: true, preventDefault: () => prevented++ });
  links[0].click({ currentTarget: links[0], button: 0, preventDefault: () => prevented++ });
  links[3].click({ currentTarget: links[3], button: 0, preventDefault: () => prevented++ });
  assert.equal(prevented, 1, 'Modified clicks and cross-page Galaxy navigation retain browser behavior');
  windowImpl.location.href = 'http://spark:8080/lab/?module=liquid'; listeners.get('popstate')();
  assert.equal(selected.at(-1), 'liquid'); assert.equal(pushed.length, 1);
  nav.dispose(); assert.equal(listeners.size, 0); assert(links.every(link => link.click === null));
});

test('BFCache return reloads disposed clients without issuing solver lifecycle commands', async () => {
  const source = await readFile(new URL('../crates/sim-server/static/studio-nav.mjs', import.meta.url), 'utf8');
  let pageshow, reloads = 0;
  const context = { window: { addEventListener: (_name, listener) => { pageshow = listener; }, location: { reload: () => reloads++ } } };
  vm.runInNewContext(source.slice(source.indexOf("if (typeof window !== 'undefined')")), context);
  pageshow({ persisted: false }); assert.equal(reloads, 0);
  pageshow({ persisted: true }); assert.equal(reloads, 1);
});
