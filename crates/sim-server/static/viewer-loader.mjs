const VERSION = '3';
let generation = 0;
let activeModule = null;
let cancelGate = null;

export function shutdownViewers() {
  generation += 1;
  cancelGate?.();
  cancelGate = null;
  activeModule?.shutdown?.();
  activeModule = null;
}

function firstFrame(signal) {
  let cancel;
  const promise = new Promise(resolve => {
    const finish = value => {
      window.clearTimeout(timer);
      window.removeEventListener('galaxy-viewer-frame', onFrame);
      window.removeEventListener('galaxy-viewer-error', onError);
      signal?.removeEventListener('abort', onError);
      resolve(value);
    };
    const onFrame = () => finish(true);
    const onError = () => finish(false);
    const timer = window.setTimeout(onError, 15000);
    cancel = onError;
    window.addEventListener('galaxy-viewer-frame', onFrame);
    window.addEventListener('galaxy-viewer-error', onError);
    signal?.addEventListener('abort', onError, { once: true });
    if (signal?.aborted) onError();
  });
  return { promise, cancel };
}

function report(tier, ok, error) {
  void fetch('/api/client-log', { method: 'POST', headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ v: VERSION, tier, ok, error: error ? String(error).slice(0, 400) : undefined }),
  }).catch(() => {});
}

export async function tryBootRustViewer(sessionId, { signal, skipTier } = {}) {
  shutdownViewers();
  const mine = generation;
  const pin = new URLSearchParams(window.location.search).get('renderer');
  if (pin === 'json') return false;
  const wantGpu = pin === 'webgpu' || (!pin && !!navigator.gpu && window.matchMedia?.('(dynamic-range: high)')?.matches);
  const tiers = pin === 'wasm' ? ['wasm'] : [ ...(wantGpu ? ['webgpu'] : []), 'webgl', ...(pin === 'webgl' ? [] : ['wasm']) ];
  for (const tier of tiers) {
    if (tier === skipTier) continue;
    if (mine !== generation || signal?.aborted) return false;
    let gate = null;
    try {
      const module = await import(tier === 'wasm' ? '/viewer/sim_viewer.js?v=' + VERSION : '/' + tier + '-viewer.mjs?v=' + VERSION);
      if (mine !== generation || signal?.aborted) return false;
      if (tier === 'wasm') await module.default({ module_or_path: '/viewer/sim_viewer_bg.wasm?v=' + VERSION });
      if (mine !== generation || signal?.aborted) return false;
      activeModule = module;
      gate = firstFrame(signal);
      cancelGate = gate.cancel;
      module.boot('preview-canvas', sessionId);
      const ok = await gate.promise;
      if (mine !== generation || signal?.aborted) return false;
      cancelGate = null;
      report(tier, ok);
      if (ok) return tier;
    } catch (error) {
      report(tier, false, error);
    } finally {
      gate?.cancel();
    }
    if (mine === generation) {
      activeModule?.shutdown?.();
      activeModule = null;
    }
  }
  return false;
}
