import test from 'node:test';
import assert from 'node:assert/strict';
import { createCamera, cameraMatrices, domainBounds } from '../crates/sim-server/static/lab/math.mjs';
import { pickLiquid } from '../crates/sim-server/static/lab/picking.mjs';

const bounds = domainBounds([1,1,1]);
const camera = createCamera([1,1,1]);
const matrices = cameraMatrices({ ...camera, yaw: 0, pitch: 0 }, 1);
const field = height => ({ dims: [8,8,8], distance: Uint8Array.from({length:512},
  (_,i) => 128 + 16 * ((i >> 6) + .5 - height * 8)) });

test('pick hits the interpolated visible interface, including at a wall, and reverses the pull', () => {
  const view = { matrices, alpha: .5, surface: field(.75), priorSurface: field(.5), obstacles: [] };
  const poke = pickLiquid(view, bounds, 0, 0, false), pull = pickLiquid(view, bounds, 0, 0, true);
  assert(Math.abs(poke.center_m[2] - .625) < .001);
  assert.deepEqual(poke.center_m, pull.center_m);
  assert.equal(poke.direction[2], -1); assert.equal(pull.direction[2], 1);
  assert.equal(pickLiquid(view, bounds, .99, -.99, false), null);
  const wall = pickLiquid({ ...view, surface: field(1), alpha: 1 }, bounds, 0, 0, false);
  assert.equal(wall.center_m[2], 1);
});

test('particle picking uses visible depth, rejects empty space and respects intervening baffles', () => {
  const previous = { records: [0.5,0.5,.25,0,0,0,1000,0, 0.5,0.5,.65,0,0,0,1000,0] };
  const current = { records: [...previous.records] }; current.records[10] = .85;
  const view = { matrices, current, previous, radius:.04, alpha:.5, obstacles:[] };
  assert(Math.abs(pickLiquid(view, bounds, 0, 0, false).center_m[2] - .79) < 1e-5);
  assert.equal(pickLiquid(view, bounds, .3, .3, true), null);
  view.obstacles = [{role:'baffle',center:[.5,.5,.95],size:[.4,.4,.03]}];
  assert.equal(pickLiquid(view, bounds, 0, 0, false), null);
});
