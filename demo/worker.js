// Minimal Web Worker wrapper around `reader-core` WebAssembly (`--features wasm`).
// Features latest-generation render coalescing + zero-copy ImageBitmap transfer.
// Everything stays strictly inside the local browser tab.

let wasmReady = null;
let WasmDocCtor = null;
let doc = null;

// Coalesced render queue: latest generation cancels stale queued work immediately.
let latestGen = 0;
const queue = [];
let pumping = false;

async function ensureWasm() {
  if (wasmReady) return wasmReady;
  wasmReady = (async () => {
    const mod = await import("./pkg/reader_core.js");
    await mod.default();
    WasmDocCtor = mod.WasmDoc;
  })();
  return wasmReady;
}

async function pumpQueue() {
  if (pumping) return;
  pumping = true;
  try {
    await ensureWasm();
    while (queue.length > 0) {
      const msg = queue.shift();
      // Drop superseded generation jobs immediately without touching WASM!
      if (typeof msg.gen === "number" && msg.gen < latestGen) {
        self.postMessage({ id: msg.id, ok: false, canceled: true });
        continue;
      }
      if (!doc) {
        self.postMessage({ id: msg.id, ok: false, error: "No document open." });
        continue;
      }
      try {
        const t0 = performance.now();
        const rendered = doc.renderPage(msg.page, msg.maxEdge);
        const width = rendered.width;
        const height = rendered.height;
        const rgba = rendered.takeData();
        rendered.free();
        const elapsedMs = Math.round((performance.now() - t0) * 10) / 10;

        // Drop result if superseded while rasterizing.
        if (typeof msg.gen === "number" && msg.gen < latestGen) {
          self.postMessage({ id: msg.id, ok: false, canceled: true });
          continue;
        }

        // Zero-copy ImageBitmap transfer when available in Worker (with raw RGBA fallback).
        if (typeof createImageBitmap === "function" && typeof ImageData === "function") {
          const imgData = new ImageData(new Uint8ClampedArray(rgba.buffer), width, height);
          const bitmap = await createImageBitmap(imgData);
          if (typeof msg.gen === "number" && msg.gen < latestGen) {
            bitmap.close();
            self.postMessage({ id: msg.id, ok: false, canceled: true });
            continue;
          }
          self.postMessage(
            { id: msg.id, ok: true, width, height, bitmap, elapsedMs },
            [bitmap],
          );
        } else {
          self.postMessage(
            { id: msg.id, ok: true, width, height, buffer: rgba.buffer, elapsedMs },
            [rgba.buffer],
          );
        }
      } catch (err) {
        self.postMessage({
          id: msg.id,
          ok: false,
          error: err instanceof Error ? err.message : String(err),
        });
      }
    }
  } finally {
    pumping = false;
  }
}

self.onmessage = async (event) => {
  const msg = event.data;
  if (!msg) return;

  if (msg.op === "cancelBefore") {
    if (typeof msg.gen === "number" && msg.gen > latestGen) {
      latestGen = msg.gen;
    }
    // Drain stale entries from queue immediately.
    for (let i = queue.length - 1; i >= 0; i -= 1) {
      if (typeof queue[i].gen === "number" && queue[i].gen < latestGen) {
        const dropped = queue.splice(i, 1)[0];
        self.postMessage({ id: dropped.id, ok: false, canceled: true });
      }
    }
    return;
  }

  if (typeof msg.id !== "number") return;

  if (msg.op === "open") {
    try {
      await ensureWasm();
      // Cancel all prior queued renders on new document open.
      latestGen += 1;
      while (queue.length > 0) {
        const dropped = queue.shift();
        self.postMessage({ id: dropped.id, ok: false, canceled: true });
      }
      if (doc) {
        try {
          doc.free();
        } catch {
          // ignore
        }
        doc = null;
      }
      let bytes;
      if (msg.blob) {
        bytes = new Uint8Array(await msg.blob.arrayBuffer());
      } else {
        bytes = new Uint8Array(msg.buffer);
      }
      doc = new WasmDocCtor(bytes);
      bytes = null;
      const pageCount = doc.pageCount();
      const sizes = new Array(pageCount);
      for (let i = 0; i < pageCount; i += 1) {
        sizes[i] = [doc.pageWidth(i), doc.pageHeight(i)];
      }
      self.postMessage({ id: msg.id, ok: true, pageCount, sizes });
    } catch (err) {
      self.postMessage({
        id: msg.id,
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.op === "pageText") {
    try {
      await ensureWasm();
      if (!doc) throw new Error("No document open.");
      const json = doc.pageText(msg.page);
      self.postMessage({ id: msg.id, ok: true, json });
    } catch (err) {
      self.postMessage({
        id: msg.id,
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.op === "render") {
    if (typeof msg.gen === "number" && msg.gen > latestGen) {
      latestGen = msg.gen;
    }
    // Deduplicate queued render for the exact same page: replace older queued request.
    const existingIdx = queue.findIndex((q) => q.page === msg.page);
    if (existingIdx >= 0) {
      const old = queue.splice(existingIdx, 1)[0];
      self.postMessage({ id: old.id, ok: false, canceled: true });
    }
    queue.push(msg);
    void pumpQueue();
    return;
  }

  self.postMessage({ id: msg.id, ok: false, error: `Unknown op: ${msg.op}` });
};
