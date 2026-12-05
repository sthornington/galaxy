import test from 'node:test';
import assert from 'node:assert/strict';
import { createSurfacePlayback } from '../crates/sim-server/static/lab/playback.mjs';

const field = (step, receivedAt, generation = 0) => ({
  sequence: BigInt(step + 1), time: step * .001, dt: .001, module: 'liquid',
  count: 32768, generation, receivedAt, stepSeconds: .32,
});

test('a late solver field keeps moving past 250 ms, an early successor waits its turn', () => {
  const player = createSurfacePlayback(), first = field(0, 0), second = field(1, 340), third = field(2, 525);
  player.push(second);
  const segment = player.take(first, 340, 0);
  assert.equal(segment.frame, second);
  const end = segment.start + segment.duration;
  assert.ok(end > 640);
  player.push(third);
  assert.equal(player.take(second, 600, end), null);
  const next = player.take(second, end + 5, end);
  assert.equal(next.frame, third);
  assert.equal(next.start, end);
  assert.equal(player.take(third, 5000, 0), null);
});

test('a stalled renderer bounds memory, snaps across gaps and resets preview generation', () => {
  const player = createSurfacePlayback();
  for (let i = 1; i <= 10; i++) player.push(field(i, 300 * i));
  const segment = player.take(field(0, 0), 3100, 0);
  assert.equal(segment.frame.sequence, 8n);
  assert.equal(segment.duration, 0);
  assert.equal(player.latest.sequence, 11n);
  player.reset();
  assert.equal(player.latest, undefined);
  player.push(field(11, 5000, 1));
  assert.equal(player.take(field(10, 3000), 5000, 0).duration, 0);
});
