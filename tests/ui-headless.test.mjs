import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createUiApp } from "../crates/sim-server/static/ui-app.mjs";
import { createObservatoryTools } from '../crates/sim-server/static/observatory-tools.mjs';

class FakeElement {
  constructor(tagName, id = null) {
    this.tagName = tagName.toUpperCase();
    this.id = id;
    this.textContent = "";
    this.className = "";
    this.dataset = {};
    this.children = [];
    this.listeners = new Map();
    this.width = 0;
    this.height = 0;
    this._innerHTML = "";
  }

  appendChild(child) {
    this.children.push(child);
    child.parentNode = this;
    return child;
  }
  append(...children) { for (const child of children) this.appendChild(child); }
  replaceChildren(...children) { this.children = []; this.append(...children); }
  closest(tag) { let node = this; while (node && node.tagName !== tag.toUpperCase()) node = node.parentNode; return node; }
  showModal() { this.open = true; }
  close() { this.open = false; }

  addEventListener(type, handler) {
    this.listeners.set(type, handler);
  }

  click() {
    const handler = this.listeners.get("click");
    if (handler) {
      handler({ currentTarget: this });
    }
  }

  set innerHTML(value) {
    this._innerHTML = value;
    if (value === "") {
      this.children = [];
    }
  }

  get innerHTML() {
    return this._innerHTML;
  }
}

class FakeGradient {
  constructor() {
    this.stops = [];
  }

  addColorStop(offset, color) {
    this.stops.push({ offset, color });
  }
}

class FakeCanvasContext {
  constructor() {
    this.calls = [];
    this.fillStyle = null;
    this.strokeStyle = null;
    this.lineWidth = 1;
    this.font = "";
    this.textAlign = "start";
    this.textBaseline = "alphabetic";
  }

  clearRect(...args) {
    this.calls.push({ kind: "clearRect", args });
  }

  createLinearGradient(...args) {
    this.calls.push({ kind: "createLinearGradient", args });
    return new FakeGradient();
  }

  fillRect(...args) {
    this.calls.push({ kind: "fillRect", args, fillStyle: this.fillStyle });
  }

  beginPath() {
    this.calls.push({ kind: "beginPath" });
  }

  moveTo(...args) {
    this.calls.push({ kind: "moveTo", args });
  }

  lineTo(...args) {
    this.calls.push({ kind: "lineTo", args });
  }

  arc(...args) {
    this.calls.push({ kind: "arc", args, fillStyle: this.fillStyle });
  }

  fill() {
    this.calls.push({ kind: "fill", fillStyle: this.fillStyle });
  }

  stroke() {
    this.calls.push({
      kind: "stroke",
      strokeStyle: this.strokeStyle,
      lineWidth: this.lineWidth,
    });
  }

  fillText(...args) {
    this.calls.push({ kind: "fillText", args, fillStyle: this.fillStyle });
  }

  save() {
    this.calls.push({ kind: "save" });
  }

  restore() {
    this.calls.push({ kind: "restore" });
  }
}

class FakeCanvasElement extends FakeElement {
  constructor(id) {
    super("canvas", id);
    this.width = 1280;
    this.height = 720;
    this.context = new FakeCanvasContext();
  }

  getContext(kind) {
    assert.equal(kind, "2d");
    return this.context;
  }
}

class FakeDocument {
  constructor() {
    this.elements = new Map();
    this.register(new FakeElement("div", "preset-list"));
    this.register(new FakeElement("div", "session-id"));
    this.register(new FakeElement("div", "session-state"));
    this.register(new FakeElement("div", "sim-time"));
    this.register(new FakeElement("div", "particle-count"));
    this.register(new FakeElement("div", "preview-count"));
    this.register(new FakeElement("div", "viewer-status"));
    this.register(new FakeElement("p", "physics-notice"));
    this.register(new FakeCanvasElement("preview-canvas"));
    this.register(new FakeElement("button", "refresh-presets"));
    this.register(new FakeElement("button", "pause-btn"));
    this.register(new FakeElement("button", "resume-btn"));
    this.register(new FakeElement("button", "stop-btn"));
    this.register(new FakeElement("button", "snapshot-btn"));
    this.register(new FakeElement("button", "step-btn"));
  }

  register(element) {
    if (element.id) {
      this.elements.set(element.id, element);
    }
    return element;
  }

  getElementById(id) {
    return this.elements.get(id);
  }

  createElement(tagName) {
    return new FakeElement(tagName);
  }
}

class FakeWebSocket {
  static instances = [];

  constructor(url) {
    this.url = url;
    this.closed = false;
    this.sent = [];
    FakeWebSocket.instances.push(this);
  }

  send(data) {
    this.sent.push(data);
  }

  close() {
    this.closed = true;
    if (this.onclose) {
      this.onclose();
    }
  }

  emitOpen() {
    if (this.onopen) {
      this.onopen();
    }
  }

  emitMessage(data) {
    if (this.onmessage) {
      this.onmessage({ data });
    }
  }
}

function createHarness({ useRustViewer = false, existingSessions = [], fetchOverride, viewerBoot, auth = false } = {}) {
  FakeWebSocket.instances = [];
  const document = new FakeDocument();
  if (auth) for (const [tag, id] of [['dialog', 'access-dialog'], ['form', 'access-form'], ['input', 'access-token'], ['p', 'access-error']]) document.register(new FakeElement(tag, id));
  const fetchCalls = [];
  const intervals = new Map();
  let nextIntervalId = 1;
  const raf = new Map();
  let nextRaf = 1, now = 0;
  const window = {
    performance: { now: () => now },
    requestAnimationFrame(callback) { const id = nextRaf++; raf.set(id, callback); return id; },
    cancelAnimationFrame(id) { raf.delete(id); },
    location: {
      protocol: "http:",
      host: "127.0.0.1:8080",
    },
    setInterval(handler) {
      const id = nextIntervalId++;
      intervals.set(id, handler);
      return id;
    },
    clearInterval(id) {
      intervals.delete(id);
    },
  };

  async function fetchImpl(path, options = {}) {
    fetchCalls.push({ path, options });
    if (fetchOverride) {
      const custom = fetchOverride(path, options);
      if (custom !== undefined) return custom;
    }
    if (path === "/api/presets") {
      return okJson([
        {
          id: "minor-merger",
          title: "Minor Merger",
          summary: "A compact smoke test preset.",
          config: { galaxies: [{}, {}] },
        },
      ]);
    }
    if (path === "/api/session") {
      return okJson({
        id: "session-1",
        state: "paused",
        sim_time_myr: 0,
        particle_count: 208,
        preview_particle_budget: 524288,
        diagnostics: { preview_count: 0 },
      });
    }
    if (path === "/api/sessions") {
      return okJson(existingSessions);
    }
    if (path === "/api/session/session-1/step") {
      return okJson({
        id: "session-1",
        state: "paused",
        sim_time_myr: 0.05,
        particle_count: 208,
        diagnostics: { preview_count: 32 },
      });
    }
    if (path === "/api/session/session-1") {
      return okJson({
        id: "session-1",
        state: "running",
        sim_time_myr: 2.5,
        particle_count: 208,
        diagnostics: { preview_count: 64 },
      });
    }
    if (path === "/api/session/session-1/stop") {
      return okJson({
        id: "session-1",
        state: "paused",
        sim_time_myr: 2.5,
        particle_count: 208,
        diagnostics: { preview_count: 64 },
      });
    }
    throw new Error(`unexpected fetch path: ${path}`);
  }

  const app = createUiApp({
    document,
    window,
    fetchImpl,
    WebSocketImpl: FakeWebSocket,
    tryBootRustViewer: viewerBoot ?? (async () => useRustViewer),
    setIntervalImpl: window.setInterval.bind(window),
    clearIntervalImpl: window.clearInterval.bind(window),
  });

  function flushRaf(timestamp = 100) {
    now = timestamp;
    const callbacks = [...raf.values()];
    raf.clear();
    for (const callback of callbacks) callback(timestamp);
  }
  return { app, document, window, fetchCalls, intervals, raf, flushRaf };
}

function okJson(value) {
  return {
    ok: true,
    status: 200,
    async json() {
      return value;
    },
  };
}

const summary = (id, time = 0, state = 'paused') => ({ id, state, sim_time_myr: time,
  particle_count: 1, preview_particle_budget: 12288, diagnostics: { preview_count: 1 } });
const frame = (sequence, time, x = time, generation = 0) => JSON.stringify({
  frame_sequence: sequence, sampling_generation: generation, sim_time_myr: time,
  diagnostics: { preview_count: 1 }, particles: [{ position_kpc: [x, 0, 0], velocity_kms: [0, 0, 0], mass_msun: 10000, component: 1 }],
});

test('JSON keeps one animation callback and resets frame identity when switching sessions', async () => {
  const { app, raf, flushRaf } = createHarness();
  await app.attachToSession(summary('old', 100));
  for (let i = 1; i <= 1000; i++) app.getFrameSocket().emitMessage(frame(i, i));
  assert.equal(raf.size, 1, 'socket traffic must not create extra animation loops');
  flushRaf(100);
  await app.attachToSession(summary('new'));
  app.getFrameSocket().emitMessage(frame(1, 0, 42));
  assert.equal(app.getCamera().lastFrame.sim_time_myr, 0);
  assert.equal(app.getCamera().lastFrame.particles[0].position_kpc[0], 42);
  app.getFrameSocket().emitMessage(frame(2, 0, 99, 1));
  assert.equal(app.getCamera().lastFrame.particles[0].position_kpc[0], 99, 'paused replacements must render');
  app.getFrameSocket().emitMessage(frame(1, 123, 0));
  assert.equal(app.nodes.simTime.textContent, '0.00 Myr', 'rejected frames must not overwrite telemetry');
  assert.equal(raf.size, 1);
});

test('obsolete polling and control responses cannot change selected session', async () => {
  let resolvePoll, resolveControl;
  const { app } = createHarness({ fetchOverride(path) {
    if (path === '/api/session/old') return new Promise(resolve => { resolvePoll = resolve; });
    if (path === '/api/session/old/resume') return new Promise(resolve => { resolveControl = resolve; });
  } });
  await app.attachToSession(summary('old'));
  const poll = app.refreshSessionSummary();
  const command = app.control('resume');
  await app.attachToSession(summary('new'));
  resolvePoll(okJson(summary('old', 10)));
  resolveControl(okJson(summary('old', 11, 'running')));
  await Promise.all([poll, command]);
  assert.equal(app.getActiveSessionId(), 'new');
  assert.equal(app.nodes.sessionState.textContent, 'paused');
  assert.equal(app.nodes.simTime.textContent, '0.00 Myr');
});

test('switching sessions cancels late-opening preview-budget control sockets', async () => {
  const { app } = createHarness();
  await app.attachToSession({ ...summary('old'), preview_particle_budget: 524288 });
  const socket = FakeWebSocket.instances.find(socket => socket.url.includes('/ws/control/'));
  assert(socket);
  const lateOpen = socket.onopen;
  await app.attachToSession(summary('new'));
  assert(socket.closed);
  lateOpen();
  assert.deepEqual(socket.sent, []);
});

test('a newer attachment aborts pending viewer boot without losing its own session', async () => {
  const boots = [];
  const { app } = createHarness({ viewerBoot(id, options) {
    return new Promise(resolve => boots.push({ id, options, resolve }));
  } });
  const before = app.attachToSession(summary('old'));
  const after = app.attachToSession(summary('new'));
  assert(boots[0].options.signal.aborted);
  boots[1].resolve(false);
  await after;
  boots[0].resolve(false);
  await before;
  assert.equal(app.getActiveSessionId(), 'new');
  assert.match(app.getFrameSocket().url, /\/new\?/);
});

test('initializing sessions wait for publication before starting the renderer timeout', async () => {
  let boots = 0;
  const { app, intervals } = createHarness({ viewerBoot: async () => { boots++; return false; },
    fetchOverride(path) { if (path === '/api/session/pending') return okJson(summary('pending')); },
  });
  await app.attachToSession(summary('pending', 0, 'initializing'));
  assert.equal(boots, 0);
  assert.equal(app.nodes.resume.disabled, true);
  [...intervals.values()][0]();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(boots, 1);
  assert.equal(app.nodes.resume.disabled, false);
});

test('token gate authenticates without retaining the token in the input or storage', async () => {
  let authenticated = false;
  const { app, document } = createHarness({ auth: true, fetchOverride(path, options) {
    if (path === '/api/presets' && !authenticated) return { ok: false, status: 401, json: async () => ({ error: 'unauthorized' }) };
    if (path === '/api/auth') { assert.equal(JSON.parse(options.body).token, 'fixture-token'); authenticated = true; return { ok: true, status: 204 }; }
  } });
  await app.boot();
  assert(document.getElementById('access-dialog').open);
  document.getElementById('access-token').value = 'fixture-token';
  await document.getElementById('access-form').listeners.get('submit')({ preventDefault() {} });
  assert.equal(document.getElementById('access-token').value, '');
  assert.equal(document.getElementById('access-dialog').open, false);
  assert.equal(document.getElementById('preset-list').children.length, 1);
});

test('checkpoint history continues into a new session and supplies archive download links', async () => {
  const document = new FakeDocument(), calls = [];
  const history = document.register(new FakeElement('div', 'checkpoint-list'));
  const details = new FakeElement('details'); details.appendChild(history);
  const tools = createObservatoryTools({ document, window: {}, getTier: () => 'webgl', getSessionId: () => 'old',
    async fetchJson(path) {
      calls.push(path);
      return path === '/api/checkpoints' ? [{ id: 'save A', name: 'Merger', sim_time_myr: 30 }] : summary('resumed', 30);
    }, stopActiveSession: async () => calls.push('stop'), attachToSession: async session => calls.push(session.id),
  });
  await tools.refreshHistory();
  const card = history.children[0];
  assert.equal(card.children[2].href, '/api/checkpoints/save%20A/export');
  await card.children[1].listeners.get('click')();
  assert.deepEqual(calls, ['/api/checkpoints', 'stop', '/api/checkpoints/save%20A/resume', 'resumed']);
});

test('declining replacement preserves an advanced unsaved scene without a server mutation', async () => {
  const { app, window, fetchCalls } = createHarness();
  let confirmations = 0;
  window.confirm = message => { confirmations++; assert.match(message, /unsaved run/); return false; };
  await app.attachToSession(summary('valuable', 20));
  assert.equal(await app.createSession('minor-merger'), null);
  assert.equal(confirmations, 1);
  assert.equal(app.getActiveSessionId(), 'valuable');
  assert.equal(fetchCalls.length, 0);
});

test('checkpoint history ignores obsolete responses and cancelled replacement does not stop the session', async () => {
  const document = new FakeDocument(), requests = [], mutations = [];
  const history = document.register(new FakeElement('div', 'checkpoint-list'));
  const details = new FakeElement('details'); details.appendChild(history);
  const tools = createObservatoryTools({ document, window: {}, getTier: () => 'webgl', getSessionId: () => 'valuable',
    confirmReplacement: () => false,
    fetchJson: () => new Promise(resolve => requests.push(resolve)),
    stopActiveSession: async () => mutations.push('stop'), attachToSession: async () => mutations.push('attach'),
  });
  const old = tools.refreshHistory(), latest = tools.refreshHistory();
  requests[1]([{ id: 'new', name: 'Newest', sim_time_myr: 30 }]); await latest;
  requests[0]([{ id: 'old', name: 'Obsolete', sim_time_myr: 10 }]); await old;
  assert.match(history.children[0].children[0].textContent, /Newest/);
  await history.children[0].children[1].listeners.get('click')();
  assert.equal(requests.length, 2);
  assert.deepEqual(mutations, []);
});

test('recording error releases tracks and timeout even when the encoder is already inactive', () => {
  const document = new FakeDocument(), timers = new Map(), recorders = [];
  const button = document.register(new FakeElement('button', 'record-btn'));
  const status = document.register(new FakeElement('p', 'capture-status'));
  let stoppedTracks = 0;
  document.getElementById('preview-canvas').captureStream = () => ({ getTracks: () => [{ stop() { stoppedTracks++; } }] });
  class Recorder {
    static isTypeSupported() { return true; }
    constructor() { this.state = 'inactive'; recorders.push(this); }
    start() { this.state = 'recording'; }
    stop() { this.state = 'inactive'; this.onstop?.(); }
  }
  const window = { MediaRecorder: Recorder,
    setTimeout(callback) { const id = Symbol(); timers.set(id, callback); return id; },
    clearTimeout(id) { timers.delete(id); },
  };
  const tools = createObservatoryTools({ document, window, getTier: () => 'json', getSessionId: () => 'active' });
  button.click(); assert.equal(timers.size, 1);
  recorders[0].state = 'inactive'; recorders[0].onerror();
  assert.equal(stoppedTracks, 1); assert.equal(timers.size, 0);
  assert.equal(button.textContent, 'Record clip'); assert.equal(status.textContent, 'Video recording failed.');
  button.click(); assert.equal(recorders.length, 2, 'a failed recorder must not block a new recording');
  tools.stopRecording();
  assert.equal(stoppedTracks, 2); assert.equal(timers.size, 0);
});

test('REST timestep-cap warning survives stream frames and clears for a new unaffected session', async () => {
  const { app, document } = createHarness();
  const capped = summary('capped', 10);
  Object.assign(capped.diagnostics, { required_substeps: 64, selected_substeps: 16, timestep_limited_steps: 8 });
  await app.attachToSession(capped);
  const notice = document.getElementById('physics-notice');
  assert.equal(notice.hidden, false); assert.match(notice.textContent, /64 substeps required, 16 selected/);
  assert.match(notice.textContent, /base_timestep_myr.*max_substeps/);
  app.getFrameSocket().emitMessage(frame(1, 10));
  assert.equal(notice.hidden, false);
  await app.attachToSession(summary('uncapped'));
  assert.equal(notice.hidden, true); assert.equal(notice.textContent, '');
});

test('checkpoint import streams the raw file and cancellation restores upload controls', async () => {
  const document = new FakeDocument();
  const input = document.register(new FakeElement('input', 'checkpoint-file'));
  const cancel = document.register(new FakeElement('button', 'cancel-import'));
  const status = document.register(new FakeElement('p', 'capture-status'));
  const file = new Blob(['fixture']); file.name = 'backup.galaxy'; input.files = [file];
  let requests = 0;
  createObservatoryTools({ document, window: {}, getTier: () => 'json', getSessionId: () => 'active',
    fetchJson(path, options) {
      requests++; assert.equal(path, '/api/checkpoints/import');
      assert.equal(options.body, file); assert.equal(options.headers['content-type'], 'application/octet-stream');
      return new Promise((resolve, reject) => options.signal.addEventListener('abort', () => reject(new DOMException('cancelled', 'AbortError'))));
    },
  });
  const upload = input.listeners.get('change')();
  assert.equal(input.disabled, true); assert.equal(cancel.hidden, false);
  cancel.click(); await upload;
  assert.equal(requests, 1); assert.equal(input.disabled, false); assert.equal(cancel.hidden, true);
  assert.equal(input.value, ''); assert.equal(status.textContent, 'Import cancelled.');
});

test("headless UI renders presets and falls back to JSON websocket streaming", async () => {
  const { app, document, fetchCalls, flushRaf } = createHarness();
  await app.boot();

  const presetList = document.getElementById("preset-list");
  assert.equal(presetList.children.length, 1);
  const launchButton = presetList.children[0].children[3];
  launchButton.click();
  await new Promise((resolve) => setImmediate(resolve));

  assert.deepEqual(
    fetchCalls.map((call) => call.path),
    ["/api/presets", "/api/sessions", "/api/session"]
  );
  assert.deepEqual(JSON.parse(fetchCalls[2].options.body), {
    preset_id: "minor-merger",
    seed: 42,
    preview_particle_budget: 524288,
  });
  assert.equal(document.getElementById("session-id").textContent, "session-1");
  assert.equal(FakeWebSocket.instances.length, 2);
  const controlSocket = FakeWebSocket.instances.find((ws) =>
    ws.url.includes("/ws/control/")
  );
  assert.ok(controlSocket, "renegotiates the oversized budget down for JSON tier");
  controlSocket.emitOpen();
  assert.deepEqual(JSON.parse(controlSocket.sent[0]), {
    kind: "set_preview_budget",
    particle_budget: 12288,
  });
  const framesSocket = FakeWebSocket.instances.find((ws) =>
    ws.url.includes("/ws/frames/")
  );
  assert.equal(
    framesSocket.url,
    "ws://127.0.0.1:8080/ws/frames/session-1?format=json"
  );

  framesSocket.emitOpen();
  assert.equal(
    document.getElementById("viewer-status").textContent,
    "Streaming JSON preview frames."
  );

  framesSocket.emitMessage(
    JSON.stringify({
      sim_time_myr: 1.25,
      diagnostics: { preview_count: 1 },
      particles: [
        {
          position_kpc: [10, -5, 0],
          velocity_kms: [0, 0, 0],
          color_rgba: [1, 0.5, 0.25, 1],
          intensity: 0.7,
        },
      ],
    })
  );
  assert.equal(document.getElementById("sim-time").textContent, "1.25 Myr");
  assert.equal(document.getElementById("preview-count").textContent, "1");
  flushRaf();
  const canvasContext = document.getElementById("preview-canvas").context;
  assert.ok(canvasContext.calls.some((call) => call.kind === "arc"));
});

test("headless UI prefers the Rust viewer path when it is available", async () => {
  const { app, document, intervals, fetchCalls } = createHarness({
    useRustViewer: true,
  });
  await app.boot();
  const launchButton = document.getElementById("preset-list").children[0].children[3];
  launchButton.click();
  await new Promise((resolve) => setImmediate(resolve));

  assert.equal(FakeWebSocket.instances.length, 1);
  const controlSocket = FakeWebSocket.instances[0];
  assert.ok(controlSocket.url.includes("/ws/control/session-1"));
  controlSocket.emitOpen();
  assert.deepEqual(JSON.parse(controlSocket.sent[0]), {
    kind: "set_preview_budget",
    particle_budget: 16384,
  });
  assert.deepEqual(JSON.parse(fetchCalls[2].options.body), {
    preset_id: "minor-merger",
    seed: 42,
    preview_particle_budget: 524288,
  });
  assert.equal(intervals.size, 1);
  assert.equal(
    document.getElementById("viewer-status").textContent,
    "Canvas · WASM · Connected to Spark"
  );

  const poll = [...intervals.values()][0];
  poll();
  await new Promise((resolve) => setImmediate(resolve));

  assert.equal(document.getElementById("sim-time").textContent, "2.50 Myr");
  assert.equal(document.getElementById("preview-count").textContent, "64");
});

test("headless UI reattaches to an existing session and can stop it", async () => {
  const existingSession = {
    id: "session-1",
    state: "running",
    sim_time_myr: 1.75,
    particle_count: 208,
    preview_particle_budget: 12288,
    diagnostics: { preview_count: 32 },
  };
  const { app, document, fetchCalls } = createHarness({
    existingSessions: [existingSession],
  });

  await app.boot();

  assert.equal(document.getElementById("session-id").textContent, "session-1");
  assert.equal(FakeWebSocket.instances.length, 1);
  assert.deepEqual(
    fetchCalls.map((call) => call.path),
    ["/api/presets", "/api/sessions"]
  );

  document.getElementById("stop-btn").click();
  await new Promise((resolve) => setImmediate(resolve));

  assert.equal(
    fetchCalls.map((call) => call.path).at(-1),
    "/api/session/session-1/stop"
  );
  assert.equal(document.getElementById("session-state").textContent, "stopped");
  assert.equal(
    document.getElementById("viewer-status").textContent,
    "Session stopped. Choose a scene to begin again."
  );
});

test("index shell references the module entrypoint expected by the headless tests", async () => {
  const html = await readFile(
    new URL("../crates/sim-server/static/index.html", import.meta.url),
    "utf8"
  );
  assert.match(html, /<script type="module" src="\/fallback\.mjs"><\/script>/);
  assert.match(html, /id="preview-canvas"/);
  assert.match(html, /Drag to orbit/);
  assert.match(html, /Arrow keys orbit/);
});
