export const HEADER_BYTES = 96;
export const QUANT_BLOCK_BYTES = 56;
export const PARTICLE_STRIDE = 16;
export const META_BYTES = 88;
export const PACKET_MAGIC = 0x544b5047;
export const PACKET_VERSION = 3;
export const RING_SIZE = 6;
export const DEFAULT_PREVIEW_BUDGET = 524_288;
export const MAX_PREVIEW_BUDGET = 2_097_152;

export function frameIdentity(frame) {
  return { sequence: BigInt(frame.frame_sequence ?? 0), generation: frame.sampling_generation ?? 0 };
}

// Old recordings may omit sequence numbers. New streams always sequence
// publications, including replacements made while simulation time is paused.
export function isNewFrame(previous, next) {
  if (!previous) return true;
  const before = frameIdentity(previous);
  const after = frameIdentity(next);
  if (before.sequence !== 0n || after.sequence !== 0n) return after.sequence > before.sequence;
  return after.generation !== before.generation || next.sim_time_myr > previous.sim_time_myr;
}

export function updateQuality(state, intervalMs) {
  if (state.renderScaleLocked || intervalMs > 100 || intervalMs <= 0) return;
  state.refreshSamples ??= [];
  state.refreshSampleIndex = (state.refreshSampleIndex ?? -1) + 1;
  state.refreshSamples[state.refreshSampleIndex % 120] = intervalMs;
  if (state.refreshSampleIndex % 30 === 29) {
    const ordered = state.refreshSamples.slice().sort((a, b) => a - b);
    const fastInterval = ordered[Math.floor(ordered.length * 0.1)];
    // Preserve the fastest sustained refresh observed in this visible run:
    // persistent GPU overload must not redefine the display's deadline.
    state.displayIntervalMs = Math.min(state.displayIntervalMs ?? 1000 / 60, Math.max(1000 / 240, fastInterval));
  }
  const deadline = state.displayIntervalMs ?? 1000 / 60;
  state.frameCostEmaMs = state.frameCostEmaMs > 0
    ? state.frameCostEmaMs * 0.9 + intervalMs * 0.1 : intervalMs;
  if (state.qualityCooldown > 0) { state.qualityCooldown -= 1; return; }
  if (state.frameCostEmaMs > deadline * 1.28 && state.renderScale > 0.5) {
    state.renderScale = Math.max(0.5, state.renderScale * 0.85);
    state.qualityCooldown = 45;
  } else if (state.frameCostEmaMs < deadline * 1.07 && state.renderScale < 1) {
    // A 60 Hz display cannot report sub-12 ms rAF intervals. Probe higher
    // quality after a sustained period of meeting its refresh deadline.
    state.renderScale = Math.min(1, state.renderScale * 1.08);
    state.qualityCooldown = 180;
  }
}

export function bindViewerInteractions(canvas, handlers, invalidate, setView) {
  const pointers = new Map();
  let pinchDistance = 0;
  const run = (name, event) => { handlers[name]?.(event); invalidate(); };
  const down = event => {
    canvas.focus?.({ preventScroll: true });
    canvas.setPointerCapture?.(event.pointerId);
    pointers.set(event.pointerId, event);
    if (pointers.size === 1) run('mousedown', event);
    else { run('mouseup', event); pinchDistance = distance(); }
  };
  const distance = () => {
    const [a, b] = [...pointers.values()];
    return a && b ? Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY) : 0;
  };
  const move = event => {
    if (!pointers.has(event.pointerId)) return;
    pointers.set(event.pointerId, event);
    if (pointers.size === 1) run('mousemove', event);
    else {
      const next = distance();
      const [a, b] = [...pointers.values()];
      if (pinchDistance > 0 && next > 0) run('wheel', {
        clientX: (a.clientX + b.clientX) / 2, clientY: (a.clientY + b.clientY) / 2,
        deltaY: Math.log(pinchDistance / next) * 600, preventDefault() {},
      });
      pinchDistance = next;
    }
  };
  const up = event => {
    pointers.delete(event.pointerId);
    run('mouseup', event);
    if (pointers.size === 1) run('mousedown', [...pointers.values()][0]);
    pinchDistance = 0;
  };
  const wheel = event => run('wheel', event);
  const doubleClick = event => run('dblclick', event);
  const contextMenu = event => event.preventDefault();
  const key = event => {
    if (event.target !== canvas) return;
    const moves = { ArrowLeft: [-12, 0], ArrowRight: [12, 0], ArrowUp: [0, -12], ArrowDown: [0, 12] };
    if (moves[event.key]) {
      event.preventDefault();
      run('mousedown', { clientX: 0, clientY: 0, button: 0, shiftKey: event.shiftKey, preventDefault() {} });
      run('mousemove', { clientX: moves[event.key][0], clientY: moves[event.key][1] });
      run('mouseup', {});
    } else if (event.key === '+' || event.key === '=' || event.key === '-') {
      event.preventDefault();
      const rect = canvas.getBoundingClientRect();
      run('wheel', { clientX: rect.left + rect.width / 2, clientY: rect.top + rect.height / 2,
        deltaY: event.key === '-' ? 100 : -100, preventDefault() {} });
    } else if (event.key === 'Home' || event.key === '0') { event.preventDefault(); run('dblclick', event); }
  };
  const view = event => { setView?.(event.detail?.view); invalidate(); };
  const bindings = { pointerdown: down, pointermove: move, pointerup: up, pointercancel: up,
    wheel, dblclick: doubleClick, contextmenu: contextMenu, keydown: key };
  canvas.tabIndex = 0;
  canvas.setAttribute?.('aria-label', 'Galaxy simulation. Arrow keys orbit; Shift and arrows pan; plus and minus zoom; Home resets.');
  canvas.style.touchAction = 'none';
  for (const [name, handler] of Object.entries(bindings)) canvas.addEventListener(name, handler, name === 'wheel' ? { passive: false } : undefined);
  window.addEventListener('galaxy-camera', view);
  return () => {
    for (const [name, handler] of Object.entries(bindings)) canvas.removeEventListener(name, handler);
    window.removeEventListener('galaxy-camera', view);
  };
}

export function bindFrameCapture(canvas, invalidate) {
  const pending = [];
  const request = event => {
    if (typeof event.detail?.done !== 'function') return;
    pending.push(event.detail.done);
    invalidate();
  };
  window.addEventListener('galaxy-capture', request);
  return {
    flush() {
      for (const done of pending.splice(0)) canvas.toBlob(done, 'image/png');
    },
    dispose() {
      window.removeEventListener('galaxy-capture', request);
      for (const done of pending.splice(0)) done(null);
    },
  };
}

export function bindFieldControls(invalidate) {
  const state = { mask: 62, colorMode: 0 };
  const change = event => {
    state.mask = event.detail.mask;
    state.colorMode = event.detail.colorMode;
    invalidate();
  };
  window.addEventListener('galaxy-field', change);
  const controls = document.querySelectorAll('[data-component]');
  if (controls.length) {
    state.mask = 0;
    for (const node of controls) if (node.checked) state.mask |= { stars: 38, gas: 16, smbh: 8 }[node.dataset.component];
  }
  state.colorMode = document.getElementById('field-select')?.value === 'velocity' ? 1 : 0;
  return { state, dispose: () => window.removeEventListener('galaxy-field', change) };
}

export function createFrameStream({ sessionId, onFrame, onStatus = () => {},
  windowImpl = window, documentImpl = document, WorkerImpl = globalThis.Worker,
  WebSocketImpl = WebSocket, setTimeoutImpl = setTimeout, clearTimeoutImpl = clearTimeout,
}) {
  let worker = null, socket = null, timer = null, disposed = false, attempts = 0;
  let useWorker = typeof WorkerImpl === 'function';
  const scheme = windowImpl.location.protocol === 'https:' ? 'wss' : 'ws';
  const url = `${scheme}://${windowImpl.location.host}/ws/frames/${sessionId}`;
  function status(value) { onStatus(value); }
  function closeTransport() {
    if (timer !== null) { clearTimeoutImpl(timer); timer = null; }
    if (worker) { worker.onmessage = null; worker.onerror = null; worker.terminate(); worker = null; }
    if (socket) {
      socket.onmessage = socket.onclose = socket.onerror = null;
      socket.close(); socket = null;
    }
  }
  function reconnect() {
    closeTransport();
    if (disposed || documentImpl.hidden) return;
    status('reconnecting');
    const delay = Math.min(8000, 250 * 2 ** Math.min(attempts++, 5));
    timer = setTimeoutImpl(connect, delay);
  }
  function received(simTime, count, view, quantOffset, bytes, sequence, generation) {
    attempts = 0;
    onFrame(simTime, count, view, quantOffset, bytes, sequence, generation);
    status('connected');
  }
  function connect() {
    timer = null;
    if (disposed || documentImpl.hidden) return;
    status('connecting');
    if (useWorker) {
      try {
        const current = new WorkerImpl('/webgl-stream-worker.js?v=3');
        worker = current;
        current.onmessage = ({ data }) => {
          if (disposed || worker !== current) return;
          if (data instanceof ArrayBuffer) {
            try {
              const view = new DataView(data);
              const count = view.getUint32(8, true);
              received(view.getFloat64(0, true), count, view, 32,
                new Uint8Array(data, META_BYTES, count * PARTICLE_STRIDE),
                view.getBigUint64(16, true), view.getUint32(24, true));
            } finally { current.postMessage(data, [data]); }
          } else if (data?.kind === 'closed') reconnect();
          else if (data?.kind === 'error') status('resyncing');
        };
        current.onerror = () => { useWorker = false; reconnect(); };
        current.postMessage({ kind: 'connect', url: `${url}?delta=1` });
        return;
      } catch { useWorker = false; }
    }
    try {
      const current = new WebSocketImpl(url);
      socket = current;
      current.binaryType = 'arraybuffer';
      current.onmessage = ({ data }) => {
        if (disposed || socket !== current) return;
        if (!(data instanceof ArrayBuffer) || data.byteLength < HEADER_BYTES + QUANT_BLOCK_BYTES) { reconnect(); return; }
        const view = new DataView(data);
        const count = view.getUint32(16, true);
        if (view.getUint32(0, true) !== PACKET_MAGIC || view.getUint32(4, true) !== PACKET_VERSION ||
            data.byteLength !== HEADER_BYTES + QUANT_BLOCK_BYTES + count * PARTICLE_STRIDE) { reconnect(); return; }
        received(view.getFloat64(24, true), count, view, HEADER_BYTES,
          new Uint8Array(data, HEADER_BYTES + QUANT_BLOCK_BYTES),
          view.getBigUint64(80, true), view.getUint32(88, true));
      };
      current.onclose = reconnect;
      current.onerror = reconnect;
    } catch { reconnect(); }
  }
  function visibilityChanged() {
    closeTransport();
    if (!documentImpl.hidden) connect();
    else status('suspended');
  }
  documentImpl.addEventListener?.('visibilitychange', visibilityChanged);
  connect();
  return { dispose() {
    disposed = true; closeTransport();
    documentImpl.removeEventListener?.('visibilitychange', visibilityChanged);
  } };
}
