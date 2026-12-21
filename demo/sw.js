// Lightweight app-shell Service Worker for reader-core PWA.
// Strictly ignores cross-origin requests and HTTP Range requests so
// large remote PDF streaming (206 Partial Content) stays zero-overhead.
const CACHE_NAME = "reader-core-shell-v1";
const SHELL_ASSETS = [
  "./",
  "./index.html",
  "./manifest.webmanifest",
  "./controls-toast.js",
  "./worker.js",
  "./range-pdf.js",
  "./session-recorder.js",
  "./icons/icon-192.png",
  "./icons/icon-512.png",
  "./icons/apple-touch-icon-180.png",
  "./sfx/page-riffle.webm",
  "./sfx/page-riffle.m4a",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) =>
      Promise.allSettled(SHELL_ASSETS.map((url) => cache.add(url))),
    ),
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))),
      )
      .then(() => self.clients.claim()),
  );
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  // Never intercept Range requests or cross-origin assets (e.g. HF S3 / GitHub Releases PDFs)
  if (req.headers.has("range")) return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  // Network-first for same-origin app shell & WASM pkg so updates apply immediately,
  // with clean offline fallback from cache.
  event.respondWith(
    fetch(req)
      .then((resp) => {
        if (resp && resp.ok && resp.status === 200) {
          const copy = resp.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(req, copy)).catch(() => {});
        }
        return resp;
      })
      .catch(() =>
        caches.match(req).then((cached) => cached || (req.mode === "navigate" ? caches.match("./index.html") : undefined)),
      ),
  );
});
