export function createApi(fetchImpl = fetch) {
  async function request(path, { body, signal } = {}) {
    const response = await fetchImpl(path, { method: body === undefined ? 'GET' : 'POST',
      headers: body === undefined ? undefined : { 'content-type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body), signal });
    if (!response.ok) {
      let message = `Request failed (${response.status})`;
      try { const error = await response.json(); message = error.error ?? error.message ?? message; } catch { /* Non-JSON proxy error. */ }
      const error = new Error(message); error.status = response.status; throw error;
    }
    return response.status === 204 ? null : response.json();
  }
  const sessionPath = id => '/api/lab/sessions/' + encodeURIComponent(id);
  return {
    catalog: signal => request('/api/lab/catalog', { signal }),
    sessions: signal => request('/api/lab/sessions', { signal }),
    summary: (id, signal) => request(sessionPath(id), { signal }),
    create: (body, signal) => request('/api/lab/sessions', { body, signal }),
    control: (id, action, body = {}, signal) => {
      if (!['play', 'pause', 'step', 'stop', 'preview', 'impulse'].includes(action)) throw new Error('Unsupported studio action');
      return request(sessionPath(id) + '/' + action, { body, signal });
    },
    authenticate: token => request('/api/auth', { body: { token } }),
  };
}

// Network replies may arrive after the selected session has changed. This
// coordinator keeps attachment identity independent of the physical clock.
export function createSessionCoordinator({ api, onSummary = () => {}, onDetach = () => {} }) {
  let active = null, generation = 0, revision = 0, pollPending = false, controller = null;
  const valid = (id, epoch) => active?.id === id && generation === epoch;
  return {
    get active() { return active; },
    attach(summary) {
      generation++; controller?.abort(); controller = new AbortController(); pollPending = false;
      onDetach(); active = summary; onSummary(summary); return generation;
    },
    clear() { generation++; controller?.abort(); controller = null; active = null; pollPending = false; onDetach(); },
    async poll() {
      if (!active || pollPending) return null;
      const id = active.id, epoch = generation, version = revision; pollPending = true;
      try { const summary = await api.summary(id, controller.signal); if (valid(id, epoch) && version === revision) { active = summary; onSummary(summary); } return summary; }
      catch (error) { if (valid(id, epoch) && error.name !== 'AbortError') throw error; return null; }
      finally { if (valid(id, epoch)) pollPending = false; }
    },
    async control(action, body = {}) {
      if (!active) return null;
      const id = active.id, epoch = generation, version = ++revision;
      try { const summary = await api.control(id, action, body, controller.signal); if (valid(id, epoch) && version === revision) { active = summary; onSummary(summary); } return summary; }
      catch (error) { if (valid(id, epoch) && error.name !== 'AbortError') throw error; return null; }
    },
  };
}
