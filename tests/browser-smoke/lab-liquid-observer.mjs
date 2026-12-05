// Kept self-contained so Playwright can serialize the exact observer into a
// browser, and CPU tests can exercise it with deterministic socket packets.
export function observeBrowser({ config, belowY, bounds }) {
  const state = window.__liquidHorizon = { frame: null, errors: [], glErrors: [], draws: 0, sockets: [], socketEvents: [], graphicsChecks: [], contextEvents: [] };
  const now = () => typeof performance === 'undefined' ? Date.now() : performance.now();
  const record = (socket, kind, extra = {}) => {
    state.socketEvents.push({ at_ms: now(), socket, kind, ...extra });
    if (state.socketEvents.length > 128) state.socketEvents.shift();
  };
  let nextSocket = 0;
  let initial = null, initialGeneration = null, dropMask = null, initialDropMeanY = 0, peakDropAtPool = 0, peakRisingPool = 0;
  const OriginalSocket = WebSocket;
  window.WebSocket = class extends OriginalSocket {
    constructor(...args) {
      super(...args);
      const info = this.__horizonSocket = { id: ++nextSocket, state: 'connecting', messages: 0, acknowledgements: 0, lastSequence: null };
      state.sockets.push(info); if (state.sockets.length > 16) state.sockets.shift();
      record(info.id, 'created');
      this.addEventListener('open', () => { info.state = 'open'; record(info.id, 'open'); });
      this.addEventListener('close', event => { info.state = 'closed'; record(info.id, 'close', { code: event.code, clean: event.wasClean }); });
      this.addEventListener('error', () => { record(info.id, 'error'); });
      this.addEventListener('message', event => {
        info.messages++;
        if (!(event.data instanceof ArrayBuffer)) { record(info.id, 'non-binary-message', { type: typeof event.data }); return; }
        info.lastSequence = event.data.byteLength >= 24 ? new DataView(event.data).getBigUint64(16, true).toString() : null;
        record(info.id, 'message', { bytes: event.data.byteLength, sequence: info.lastSequence });
        try {
          const header = new DataView(event.data), count = header.getUint32(12, true);
          const end = 128 + count * 32;
          if (header.getUint32(0, true) !== 0x314d4c4e || header.getUint32(8, true) !== 2 || event.data.byteLength < end) throw new Error('Unexpected liquid packet');
          if (event.data.byteLength > end) {
            const dims = config.domain_size_m.map(value => Math.ceil(value / config.spacing_m - 0.5 - 1e-9));
            if (event.data.byteLength !== end + 16 + dims[0] * dims[1] * dims[2] || header.getUint32(end, true) !== 0x3156534c
              || dims.some((n, i) => header.getUint32(end + 4 + 4*i, true) !== n)) throw new Error('Unexpected liquid surface grid');
          }
          const generation = header.getUint32(120, true);
          const records = new Float32Array(event.data, 128, count * 8);
          if (!initial) {
            initial = records.slice(); initialGeneration = generation; dropMask = new Uint8Array(count);
            for (let i = 0; i < count; i++) dropMask[i] = config.droplet_radius_m > 0 && Math.hypot(...[0, 1, 2].map(axis => initial[i * 8 + axis] - config.droplet_center_m[axis])) <= config.droplet_radius_m + config.spacing_m * 1e-3;
          }
          if (generation !== initialGeneration) throw new Error('Selected marker sampling generation changed');
          if (initial.length !== records.length) throw new Error('Selected marker count changed');
          let minY = Infinity, maxDisplacementM = 0, belowLastBaffle = 0, dropCount = 0, dropY = 0, initialDropY = 0, atPool = 0, risingPool = 0;
          for (let i = 0; i < count; i++) {
            const at = i * 8, x = records[at], y = records[at + 1], z = records[at + 2];
            for (let field = 0; field < 8; field++) if (!Number.isFinite(records[at + field])) throw new Error('Non-finite streamed particle');
            minY = Math.min(minY, y);
            // Exterior overflow and below-floor particles have not traversed
            // the maze. Use the server's resolved bounds, not ideal config sizes.
            if (belowY !== null && y < belowY && y >= bounds[1]
                && x >= bounds[0] && x < bounds[3] && z >= bounds[2] && z < bounds[5]) belowLastBaffle++;
            maxDisplacementM = Math.max(maxDisplacementM, Math.hypot(x - initial[at], y - initial[at + 1], z - initial[at + 2]));
            if (dropMask[i]) { dropCount++; dropY += y; initialDropY += initial[at + 1]; if (y <= config.fluid_max_m[1] + config.spacing_m) atPool++; }
            else if (y > config.fluid_max_m[1] + 2 * config.spacing_m && records[at + 4] > 0) risingPool++;
          }
          initialDropMeanY = dropCount ? initialDropY / dropCount : null;
          peakDropAtPool = Math.max(peakDropAtPool, atPool); peakRisingPool = Math.max(peakRisingPool, risingPool);
          state.frame = { sequence: header.getBigUint64(16, true).toString(), time_s: header.getFloat64(24, true), count, sampling_generation: generation,
            minY, maxDisplacementM, belowLastBaffle, dropCount, initialDropMeanY, dropMeanY: dropCount ? dropY / dropCount : null, peakDropAtPool, peakRisingPool };
        } catch (error) { state.errors.push(error.message); record(info.id, 'observer-error', { message: error.message }); }
      });
    }
    send(data) {
      const result = super.send(data);
      if (data === 'ack') this.__horizonSocket.acknowledgements++;
      record(this.__horizonSocket.id, data === 'ack' ? 'ack' : 'send', { readyState: this.readyState });
      return result;
    }
  };
  const contexts = new Set();
  state.checkGraphics = () => {
    // WebGL errors are sticky. Drain them at explicit evidence/capture
    // barriers, not after every draw: the latter synchronizes every software
    // GPU pass and was measured blocking the main thread for 18 seconds.
    state.graphicsChecks.push({ at_ms: now(), contexts: contexts.size });
    if (state.graphicsChecks.length > 64) state.graphicsChecks.shift();
    if (!contexts.size) throw new Error('No drawn WebGL context available for validation');
    for (const context of contexts) {
      if (context.isContextLost()) { state.errors.push('WebGL context is lost at evidence barrier'); continue; }
      for (let count = 0; count < 16; count++) {
        const error = context.getError();
        if (error === context.NO_ERROR) break;
        state.glErrors.push(error);
        if (count === 15) state.errors.push('WebGL error drain did not terminate within 16 checks');
      }
    }
  };
  for (const name of ['drawArrays', 'drawArraysInstanced']) {
    const original = WebGL2RenderingContext.prototype[name];
    WebGL2RenderingContext.prototype[name] = function(...args) {
      if (!contexts.has(this)) {
        contexts.add(this);
        for (const kind of ['webglcontextlost', 'webglcontextrestored']) this.canvas.addEventListener(kind, () => {
          state.contextEvents.push({ at_ms: now(), kind });
          if (state.contextEvents.length > 64) state.contextEvents.shift();
          if (kind === 'webglcontextlost') state.errors.push('WebGL context lost during horizon validation');
        });
      }
      original.apply(this, args); state.draws++;
    };
  }
}

// Self-contained for Playwright serialization and CPU failure-path tests.
export function readBrowserEvidence() {
  const observer = window.__liquidHorizon;
  if (!observer || typeof observer.checkGraphics !== 'function') throw new Error('Browser graphics observer is unavailable');
  observer.checkGraphics();
  const text = id => document.getElementById(id)?.textContent ?? null;
  return {
    browser_now_ms: typeof performance === 'undefined' ? Date.now() : performance.now(),
    hidden: document.hidden, visibilityState: document.visibilityState,
    connection: text('connection'), status: text('status'), freshness: text('freshness'),
    observer: observer ? { frame: observer.frame, errors: [...observer.errors], glErrors: [...observer.glErrors],
      draws: observer.draws, sockets: observer.sockets.map(socket => ({ ...socket })),
      socketEvents: observer.socketEvents.map(event => ({ ...event })),
      graphicsChecks: observer.graphicsChecks.map(check => ({ ...check })),
      contextEvents: observer.contextEvents.map(event => ({ ...event })) } : null,
  };
}

export async function collectEvidenceWithin(page, timeoutMs = 5000) {
  let timer;
  try {
    return await Promise.race([page.evaluate(readBrowserEvidence), new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error('Browser evidence collection timed out')), timeoutMs);
    })]);
  } finally { clearTimeout(timer); }
}

export function recordBrowserEvidence(report, label, evidence, error = null) {
  const entry = error ? { label, collection_error: error.message } : { label, ...evidence };
  (report.browserEvidence ??= []).push(entry);
  if (error) report.failures.push(`Browser evidence ${label}: ${error.message}`);
  else if (!evidence?.observer) report.failures.push(`Browser evidence ${label}: observer is unavailable`);
  else report.failures.push(...evidence.observer.errors, ...evidence.observer.glErrors.map(code => `WebGL error ${code}`));
  if (report.failures.length) report.accepted = false;
}
