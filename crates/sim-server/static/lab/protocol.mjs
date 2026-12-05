export const HEADER_BYTES = 128;
export const RECORD_BYTES = 32;
export const MAX_RECORDS = 262144;
export const MODULES = { 1: 'aero', 2: 'liquid' };

export function decodeFrame(buffer, receivedAt = performance.now()) {
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < HEADER_BYTES) throw new Error('Truncated laboratory frame');
  const header = new DataView(buffer);
  const count = header.getUint32(12, true), module = MODULES[header.getUint32(8, true)];
  if (header.getUint32(0, true) !== 0x314d4c4e || header.getUint32(4, true) !== 1 || !module || header.getUint32(64, true) !== RECORD_BYTES || header.getUint32(68, true) !== 0 || header.getUint32(124, true) !== 0) throw new Error('Unsupported laboratory frame format');
  const end = HEADER_BYTES + count * RECORD_BYTES;
  if (count > MAX_RECORDS || buffer.byteLength < end) throw new Error('Invalid laboratory sample count');
  const sequence = header.getBigUint64(16, true), time = header.getFloat64(24, true), dt = header.getFloat64(32, true);
  const bounds = Array.from({ length: 6 }, (_, i) => header.getFloat32(40 + i * 4, true));
  if (![time, dt, ...bounds].every(Number.isFinite) || time < 0 || dt <= 0 || !bounds.slice(3).every((value, i) => value > bounds[i])) throw new Error('Invalid laboratory coordinates or clock');
  const grid = Array.from({ length: 3 }, (_, i) => header.getUint32(72 + i * 4, true));
  const stride = header.getUint32(84, true);
  if (module === 'aero' && (grid.some(value => value < 1 || value > 8192) || stride < 1 || stride > Math.max(...grid))) throw new Error('Invalid Eulerian sample lattice');
  if (module === 'liquid' && (stride !== 0 || grid.some(value => value !== 0))) throw new Error('Particle frame cannot declare an Eulerian lattice');
  const scalar = [header.getFloat32(88, true), header.getFloat32(92, true)];
  const auxiliary = [header.getFloat32(96, true), header.getFloat32(100, true)];
  const stepSeconds = header.getFloat64(104, true);
  if (![...scalar, ...auxiliary, stepSeconds].every(Number.isFinite) || scalar[1] < scalar[0] || auxiliary[1] < auxiliary[0] || stepSeconds < 0) throw new Error('Invalid laboratory field range');
  let surface;
  if (buffer.byteLength !== end) {
    if (module !== 'liquid' || buffer.byteLength < end + 16 || header.getUint32(end, true) !== 0x3156534c) throw new Error('Invalid liquid surface extension');
    const dims = [4, 8, 12].map(offset => header.getUint32(end + offset, true));
    const cells = dims[0] * dims[1] * dims[2];
    if (dims.some(n => n < 1) || cells > 2_000_000 || buffer.byteLength !== end + 16 + cells) throw new Error('Invalid liquid surface dimensions');
    surface = { dims, distance: new Uint8Array(buffer, end + 16) };
  }
  const records = new Float32Array(buffer, HEADER_BYTES, count * 8);
  let maxSpeed = 0;
  for (let i = 0; i < records.length; i += 8) {
    for (let field = 0; field < 8; field++) if (!Number.isFinite(records[i + field])) throw new Error('Non-finite laboratory field sample');
    if (module === 'aero' && (records[i + 7] < 0 || records[i + 7] > 3 || !Number.isInteger(records[i + 7]))) throw new Error('Invalid solid-cell mask');
    if (module === 'liquid' && records[i + 6] <= 0) throw new Error('Invalid liquid density');
    if (module === 'liquid' || records[i + 7] === 0) maxSpeed = Math.max(maxSpeed, Math.hypot(records[i + 3], records[i + 4], records[i + 5]));
  }
  return { module, sequence, time, dt, count, bounds, grid, stride, records, surface, receivedAt, stepSeconds,
    completedSteps: header.getBigUint64(112, true), generation: header.getUint32(120, true),
    cellSize: module === 'aero' ? (bounds[3] - bounds[0]) / grid[0] * stride : undefined,
    ranges: { speed: [0, maxSpeed || 1e-9], pressure: module === 'aero' ? scalar : auxiliary, density: module === 'liquid' ? scalar : undefined },
  };
}

export function isNewFrame(previous, next) {
  return !previous || next.sequence > previous.sequence;
}

export function canInterpolate(previous, next) {
  return !!previous && previous.module === next.module && previous.count === next.count && previous.generation === next.generation && previous.time < next.time;
}

export function createFrameStream({ id, surface = false, onFrame, onStatus = () => {}, onError = () => {},
  locationImpl = location, documentImpl = document, WebSocketImpl = WebSocket,
  setTimeoutImpl = setTimeout, clearTimeoutImpl = clearTimeout, now = () => performance.now(),
}) {
  let socket = null, timer = null, disposed = false, attempts = 0;
  const url = `${locationImpl.protocol === 'https:' ? 'wss' : 'ws'}://${locationImpl.host}/ws/lab/${encodeURIComponent(id)}${surface ? '?surface=true' : ''}`;
  const close = () => {
    if (timer !== null) clearTimeoutImpl(timer); timer = null;
    if (socket) { socket.onopen = socket.onmessage = socket.onclose = socket.onerror = null; socket.close(); socket = null; }
  };
  const reconnect = () => {
    close();
    if (disposed || documentImpl.hidden) return;
    onStatus('Reconnecting to Spark…');
    timer = setTimeoutImpl(connect, Math.min(8000, 250 * 2 ** Math.min(attempts++, 5)));
  };
  function connect() {
    timer = null;
    if (disposed || documentImpl.hidden) return;
    onStatus('Connecting to the laboratory stream…');
    try {
      const current = new WebSocketImpl(url); socket = current; current.binaryType = 'arraybuffer';
      current.onmessage = event => {
        if (disposed || current !== socket) return;
        try { const frame = decodeFrame(event.data, now()); onFrame(frame); attempts = 0; onStatus('Connected to Spark'); }
        catch (error) { onError(error); }
        finally {
          // The server permits one outstanding frame. Reordered, malformed,
          // and renderer-discarded packets must release that slot too.
          if (current === socket && current.readyState === 1) current.send('ack');
        }
      };
      current.onclose = current.onerror = () => { if (socket === current) reconnect(); };
    } catch (error) { onError(error); reconnect(); }
  }
  const visibility = () => { if (documentImpl.hidden) { close(); onStatus('Stream suspended while tab is hidden'); } else connect(); };
  documentImpl.addEventListener('visibilitychange', visibility); connect();
  return { dispose() { disposed = true; close(); documentImpl.removeEventListener('visibilitychange', visibility); } };
}
