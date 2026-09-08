import { createUiApp } from "./ui-app.mjs";
import { tryBootRustViewer, shutdownViewers } from "./viewer-loader.mjs";

const app = createUiApp({
  document,
  window,
  fetchImpl: fetch,
  WebSocketImpl: WebSocket,
  tryBootRustViewer,
  shutdownViewers,
});

app.boot().catch((error) => {
  app.nodes.viewerStatus.textContent = error.message;
});
