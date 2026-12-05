import test from 'node:test';
import assert from 'node:assert/strict';
import { decodeFrame, isNewFrame, canInterpolate, createFrameStream, MAX_RECORDS } from '../crates/sim-server/static/lab/protocol.mjs';

function packet(module = 2, sequence = 1n) {
  const buffer = new ArrayBuffer(128 + 32), view = new DataView(buffer);
  view.setUint32(0, 0x314d4c4e, true); view.setUint32(4, 1, true); view.setUint32(8, module, true); view.setUint32(12, 1, true);
  view.setBigUint64(16, sequence, true); view.setFloat64(24, 0.1, true); view.setFloat64(32, 0.001, true);
  [0, 0, 0, 1, 1, 1].forEach((value, i) => view.setFloat32(40 + i * 4, value, true));
  view.setUint32(64, 32, true);
  if (module === 1) { for (let i = 0; i < 3; i++) view.setUint32(72 + i * 4, 1, true); view.setUint32(84, 1, true); }
  view.setFloat32(88, module === 1 ? 10 : 1000, true); view.setFloat32(92, module === 1 ? 10 : 1000, true);
  view.setFloat32(96, module === 1 ? 0 : 10, true); view.setFloat32(100, module === 1 ? 0 : 10, true);
  new Float32Array(buffer, 128).set([0.5, 0.5, 0.5, 3, 4, 0, module === 1 ? 10 : 1000, module === 1 ? 0 : 10]);
  return buffer;
}

test('NLM1 decodes SI clocks, bigint identity and distinct aero/liquid field meanings', () => {
  const liquid = decodeFrame(packet(2, 9007199254740993n), 42);
  assert.equal(liquid.sequence, 9007199254740993n); assert.equal(liquid.receivedAt, 42);
  assert.equal(liquid.time, 0.1); assert.equal(liquid.dt, 0.001);
  assert.deepEqual(liquid.ranges, { speed: [0, 5], pressure: [10, 10], density: [1000, 1000] });
  const aero = decodeFrame(packet(1));
  assert.equal(aero.module, 'aero'); assert.deepEqual(aero.ranges.pressure, [10, 10]);
  assert.equal(aero.ranges.density, undefined); assert.equal(aero.cellSize, 1);
});

test('NLM1 rejects truncated, oversized, unsupported and non-finite data before rendering', () => {
  assert.throws(() => decodeFrame(new ArrayBuffer(127)), /Truncated/);
  assert.throws(() => decodeFrame(packet().slice(0, 159)), /count/);
  for (const [offset, value] of [[0, 0], [4, 2], [8, 3], [64, 16], [68, 1], [124, 1]]) {
    const buffer = packet(); new DataView(buffer).setUint32(offset, value, true); assert.throws(() => decodeFrame(buffer), /format/);
  }
  const huge = packet(); new DataView(huge).setUint32(12, MAX_RECORDS + 1, true); assert.throws(() => decodeFrame(huge), /count/);
  const nan = packet(); new Float32Array(nan, 128)[3] = NaN; assert.throws(() => decodeFrame(nan), /Non-finite/);
  const clock = packet(); new DataView(clock).setFloat64(24, -1, true); assert.throws(() => decodeFrame(clock), /clock/);
  const bounds = packet(); new DataView(bounds).setFloat32(52, 0, true); assert.throws(() => decodeFrame(bounds), /coordinates/);
});

test('NLM1 rejects wrong lattice metadata, reversed ranges and invalid fluid/mask values', () => {
  const aero = packet(1); new DataView(aero).setUint32(84, 0, true); assert.throws(() => decodeFrame(aero), /lattice/);
  const liquid = packet(); new DataView(liquid).setUint32(72, 2, true); assert.throws(() => decodeFrame(liquid), /lattice/);
  const range = packet(); new DataView(range).setFloat32(92, 0, true); assert.throws(() => decodeFrame(range), /range/);
  const mask = packet(1); new Float32Array(mask, 128)[7] = 1.5; assert.throws(() => decodeFrame(mask), /mask/);
  const density = packet(); new Float32Array(density, 128)[6] = 0; assert.throws(() => decodeFrame(density), /density/);
});

test('paused replacements advance sequence without interpolation across sampling changes', () => {
  const previous = decodeFrame(packet()), next = decodeFrame(packet(2, 2n));
  assert.equal(isNewFrame(previous, next), true); assert.equal(canInterpolate(previous, next), false);
  next.time += 0.1; assert.equal(canInterpolate(previous, next), true);
  next.generation++; assert.equal(canInterpolate(previous, next), false);
  assert.equal(isNewFrame(next, previous), false);
});

function streamHarness() {
  const sockets = [], timers = new Map(), listeners = new Map(), frames = [], errors = [];
  const documentImpl = { hidden: false, addEventListener(name, listener) { listeners.set(name, listener); }, removeEventListener(name) { listeners.delete(name); } };
  class FakeSocket {
    constructor(url) { this.url = url; this.readyState = 1; this.sent = []; sockets.push(this); }
    send(data) { this.sent.push(data); }
    close() { this.closed = true; }
  }
  const stream = createFrameStream({ id: 'owned-session', onFrame: frame => frames.push(frame), onError: error => errors.push(error),
    locationImpl: { protocol: 'https:', host: 'spark:8082' }, documentImpl, WebSocketImpl: FakeSocket,
    setTimeoutImpl(fn) { const key = {}; timers.set(key, fn); return key; }, clearTimeoutImpl(key) { timers.delete(key); }, now: () => 123 });
  return { stream, sockets, timers, listeners, frames, errors, documentImpl };
}

test('lab stream acknowledges malformed/discarded frames and reconnects after a successful first frame', () => {
  const h = streamHarness();
  assert.equal(h.sockets[0].url, 'wss://spark:8082/ws/lab/owned-session');
  h.sockets[0].onmessage({ data: packet() }); h.sockets[0].onmessage({ data: new ArrayBuffer(3) });
  assert.deepEqual(h.sockets[0].sent, ['ack', 'ack']); assert.equal(h.frames.length, 1); assert.equal(h.errors.length, 1);
  h.sockets[0].onclose(); assert.equal(h.timers.size, 1);
  [...h.timers.values()][0](); assert.equal(h.sockets.length, 2);
  h.stream.dispose(); assert.equal(h.sockets[1].closed, true);
});

test('lab hidden/disposed stream closes its socket and cannot resurrect through obsolete callbacks', () => {
  const h = streamHarness(), oldMessage = h.sockets[0].onmessage;
  h.documentImpl.hidden = true; h.listeners.get('visibilitychange')(); assert.equal(h.sockets[0].closed, true);
  oldMessage({ data: packet() }); assert.equal(h.frames.length, 0);
  h.documentImpl.hidden = false; h.listeners.get('visibilitychange')(); assert.equal(h.sockets.length, 2);
  h.stream.dispose(); assert.equal(h.listeners.size, 0); assert.equal(h.timers.size, 0);
});

test('LSV1 appends a bounded volume while preserving canonical particle records', () => {
  const source = packet(), bytes = new Uint8Array(source.byteLength + 16 + 8);
  bytes.set(new Uint8Array(source));
  const tail = new DataView(bytes.buffer, source.byteLength);
  tail.setUint32(0, 0x3156534c, true);
  for (const i of [4, 8, 12]) tail.setUint32(i, 2, true);
  bytes.set([64, 96, 128, 160, 192, 224, 240, 255], source.byteLength + 16);
  const frame = decodeFrame(bytes.buffer);
  assert.deepEqual(frame.records, decodeFrame(source).records);
  assert.deepEqual(frame.surface.dims, [2, 2, 2]);
  assert.equal(frame.surface.distance[2], 128);
  assert.throws(() => decodeFrame(bytes.buffer.slice(0, -1)), /dimensions/);
  tail.setUint32(4, 0xffffffff, true);
  assert.throws(() => decodeFrame(bytes.buffer), /dimensions/);
  tail.setUint32(0, 0, true);
  assert.throws(() => decodeFrame(bytes.buffer), /extension/);
});
