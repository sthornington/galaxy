// Optional observatory controls kept separate from simulation and rendering.
export function createObservatoryTools({ document, window, fetchJson, attachToSession,
  stopActiveSession, getTier, getSessionId, confirmReplacement = () => true }) {
  const history = document.getElementById('checkpoint-list');
  const captureStatus = document.getElementById('capture-status');
  const recordButton = document.getElementById('record-btn');
  let recorder = null, recordingTimer = null, recordingStream = null;
  let resuming = false, uploadAbort = null;
  let historyGeneration = 0;
  const status = text => { if (captureStatus) captureStatus.textContent = text; };
  function download(blob, filename) {
    const url = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url; link.download = filename;
    document.body.appendChild(link); link.click(); link.remove();
    window.setTimeout(() => window.URL.revokeObjectURL(url), 60000);
  }
  async function refreshHistory() {
    if (!history) return;
    const generation = ++historyGeneration;
    try {
      const checkpoints = await fetchJson('/api/checkpoints');
      if (generation !== historyGeneration) return;
      history.replaceChildren();
      if (!checkpoints.length) {
        const empty = document.createElement('p'); empty.className = 'history-empty';
        empty.textContent = 'Save a checkpoint to return to this moment later.'; history.appendChild(empty);
      }
      for (const checkpoint of checkpoints) {
        const card = document.createElement('article'); card.className = 'checkpoint';
        const name = document.createElement('p');
        name.textContent = `${checkpoint.name} · ${checkpoint.sim_time_myr.toFixed(2)} Myr`;
        const resume = document.createElement('button'); resume.textContent = 'Continue';
        resume.title = 'Continue this checkpoint in a new session';
        resume.addEventListener('click', async () => {
          if (resuming) return;
          if (getSessionId() && !confirmReplacement('continue from this checkpoint')) return;
          resuming = true;
          resume.disabled = true;
          try {
            if (getSessionId()) await stopActiveSession();
            const session = await fetchJson(`/api/checkpoints/${encodeURIComponent(checkpoint.id)}/resume`, { method: 'POST', body: '{}' });
            await attachToSession(session);
          } catch (error) { status(error.message); }
          finally { resume.disabled = false; resuming = false; }
        });
        const link = document.createElement('a');
        link.href = `/api/checkpoints/${encodeURIComponent(checkpoint.id)}/export`;
        link.textContent = 'Download'; link.download = '';
        card.append(name, resume, link); history.appendChild(card);
      }
    } catch (error) {
      if (generation !== historyGeneration) return;
      history.textContent = error.status === 404 ? 'Checkpoint history is unavailable on this server.' : error.message;
    }
  }
  function activeCanvas() {
    return document.getElementById('webgpu-preview-canvas') ?? document.getElementById('webgl-preview-canvas') ?? document.getElementById('preview-canvas');
  }
  async function saveImage() {
    if (!getSessionId()) return;
    status('Capturing…');
    try {
      const blob = await new Promise((resolve, reject) => {
        const timer = window.setTimeout(() => reject(new Error('The preview is not ready to capture.')), 4000);
        const done = blob => { window.clearTimeout(timer); blob ? resolve(blob) : reject(new Error('Image capture is unavailable.')); };
        if (getTier() === 'webgl' || getTier() === 'webgpu') {
          window.dispatchEvent(new CustomEvent('galaxy-capture', { detail: { done } }));
        } else activeCanvas().toBlob(done, 'image/png');
      });
      download(blob, 'galaxy-' + new Date().toISOString().replaceAll(':', '-') + '.png');
      status('Image saved.');
    } catch (error) { status(error.message); }
  }
  function stopRecording() {
    if (recorder?.state === 'recording') recorder.stop();
  }
  function releaseRecording() {
    window.clearTimeout(recordingTimer);
    recordingTimer = null;
    recordingStream?.getTracks().forEach(track => track.stop());
    recordingStream = null;
    if (recordButton) recordButton.textContent = 'Record clip';
  }
  function recordClip() {
    // Keep the recorder owned until its final onstop callback completes.
    if (recorder) { stopRecording(); return; }
    const canvas = activeCanvas();
    if (!canvas?.captureStream || !window.MediaRecorder) { status('Video capture is unavailable in this browser.'); return; }
    const mime = ['video/mp4;codecs=avc1.42E01E', 'video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/mp4', 'video/webm']
      .find(type => window.MediaRecorder.isTypeSupported(type));
    if (!mime) { status('This browser has no supported video encoder.'); return; }
    const chunks = []; let bytes = 0;
    try {
      recordingStream = canvas.captureStream(30);
      recorder = new window.MediaRecorder(recordingStream, { mimeType: mime, videoBitsPerSecond: 8_000_000 });
      recorder.ondataavailable = event => {
        if (!event.data.size) return;
        chunks.push(event.data); bytes += event.data.size;
        if (bytes > 256 * 1024 * 1024) stopRecording();
      };
      recorder.onstop = () => {
        releaseRecording();
        const blob = new Blob(chunks, { type: mime });
        if (blob.size) download(blob, 'galaxy-clip.' + (mime.startsWith('video/mp4') ? 'mp4' : 'webm'));
        recordButton.textContent = 'Record clip'; recorder = null;
        status(blob.size ? 'Clip saved. Open the video to replay it.' : 'No video frames were captured.');
      };
      recorder.onerror = () => {
        const failed = recorder;
        failed.onstop = null; failed.ondataavailable = null;
        if (failed.state === 'recording') failed.stop();
        releaseRecording(); recorder = null; status('Video recording failed.');
      };
      recorder.start(1000);
      if (getTier() === 'webgl' || getTier() === 'webgpu') window.dispatchEvent(new CustomEvent('galaxy-capture', { detail: { done() {} } }));
      recordButton.textContent = 'Stop recording'; status('Recording · up to 2 minutes');
      recordingTimer = window.setTimeout(stopRecording, 120000);
    } catch (error) { releaseRecording(); recorder = null; status(error.message); }
  }
  document.getElementById('refresh-history')?.addEventListener('click', event => { event.preventDefault(); void refreshHistory(); });
  history?.closest('details')?.addEventListener('toggle', event => { if (event.target.open) void refreshHistory(); });
  document.getElementById('screenshot-btn')?.addEventListener('click', saveImage);
  recordButton?.addEventListener('click', recordClip);
  const uploadInput = document.getElementById('checkpoint-file');
  const cancelUpload = document.getElementById('cancel-import');
  document.getElementById('import-checkpoint')?.addEventListener('click', event => { event.preventDefault(); uploadInput.click(); });
  cancelUpload?.addEventListener('click', () => uploadAbort?.abort());
  uploadInput?.addEventListener('change', async () => {
    const file = uploadInput.files?.[0];
    if (!file || uploadAbort) return;
    uploadAbort = new AbortController(); uploadInput.disabled = true; cancelUpload.hidden = false;
    status('Uploading ' + file.name + '…');
    try {
      await fetchJson('/api/checkpoints/import', { method: 'POST', body: file,
        headers: { 'content-type': 'application/octet-stream' }, signal: uploadAbort.signal });
      await refreshHistory(); status('Checkpoint imported. Choose Continue to open it.');
      history.closest('details').open = true;
    } catch (error) { status(error.name === 'AbortError' ? 'Import cancelled.' : error.message); }
    finally { uploadAbort = null; uploadInput.value = ''; uploadInput.disabled = false; cancelUpload.hidden = true; }
  });
  window.addEventListener?.('galaxy-session-change', stopRecording);
  return { refreshHistory, stopRecording };
}
