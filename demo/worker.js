// Minimal Web Worker wrapper around `reader-core` WebAssembly (`--features wasm`).
// Features latest-generation render coalescing + zero-copy ImageBitmap transfer.
// Everything stays strictly inside the local browser tab.

let wasmReady = null;
let WasmDocCtor = null;
let doc = null;
let pageSizes = [];

// Coalesced render queue: latest generation cancels stale queued work immediately.
let latestGen = 0;
const queue = [];
let pumping = false;

function computeFitDimensions(page, maxEdge) {
  const clamped = Math.max(32, Math.min(6400, Math.round(maxEdge)));
  const sz = pageSizes[page];
  if (!sz || !(sz[0] > 0) || !(sz[1] > 0)) return [clamped, clamped];
  const w = sz[0];
  const h = sz[1];
  const longest = Math.max(w, h);
  let targetW = Math.max(1, Math.round((w * clamped) / longest));
  let targetH = Math.max(1, Math.round((h * clamped) / longest));
  const area = targetW * targetH;
  if (area > 32_000_000) {
    const shrink = Math.sqrt(32_000_000 / area);
    targetW = Math.max(1, Math.floor(targetW * shrink));
    targetH = Math.max(1, Math.floor(targetH * shrink));
  }
  return [targetW, targetH];
}

async function tryDecodeEmbeddedThumb(page, maxEdge) {
  if (!doc || typeof doc.pageThumbBlob !== "function" || typeof createImageBitmap !== "function") {
    return null;
  }
  const [targetW, targetH] = computeFitDimensions(page, maxEdge);
  const jpeg = doc.pageThumbBlob(page, targetW, targetH);
  if (!jpeg || jpeg.byteLength === 0) return null;
  try {
    const bitmap = await createImageBitmap(new Blob([jpeg], { type: "image/jpeg" }), {
      resizeWidth: targetW,
      resizeHeight: targetH,
      resizeQuality: "high",
    });
    return { bitmap, width: bitmap.width, height: bitmap.height };
  } catch {
    return null;
  }
}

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
        // Fast path: decode ISO 32000-1 `/Thumb` JPEG off-thread via browser native decoder
        // when requested size fits within the embedded thumbnail (e.g. 160 px & 480 px buckets).
        const thumbHit = await tryDecodeEmbeddedThumb(msg.page, msg.maxEdge);
        if (thumbHit) {
          const elapsedMs = Math.round((performance.now() - t0) * 10) / 10;
          if (typeof msg.gen === "number" && msg.gen < latestGen) {
            thumbHit.bitmap.close();
            self.postMessage({ id: msg.id, ok: false, canceled: true });
            continue;
          }
          self.postMessage(
            {
              id: msg.id,
              ok: true,
              width: thumbHit.width,
              height: thumbHit.height,
              bitmap: thumbHit.bitmap,
              elapsedMs,
              fromThumb: true,
            },
            [thumbHit.bitmap],
          );
          continue;
        }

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
      pageSizes = sizes;
      let embeddedThumbEdge = 0;
      if (pageCount > 0 && typeof doc.pageThumbBlob === "function") {
        for (const edge of [256, 160]) {
          const [pw0, ph0] = computeFitDimensions(0, edge);
          const probe = doc.pageThumbBlob(0, pw0, ph0);
          if (probe && probe.byteLength > 0) {
            embeddedThumbEdge = edge;
            break;
          }
        }
      }
      self.postMessage({
        id: msg.id,
        ok: true,
        pageCount,
        sizes,
        hasEmbeddedThumbs: embeddedThumbEdge > 0,
        embeddedThumbEdge,
      });
    } catch (err) {
      self.postMessage({
        id: msg.id,
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.op === "thumbBatch") {
    try {
      await ensureWasm();
      if (!doc || typeof doc.pageThumbBlob !== "function" || typeof createImageBitmap !== "function") {
        self.postMessage({ id: msg.id, ok: true, items: [], elapsedMs: 0 });
        return;
      }
      const t0 = performance.now();
      const reqPages = Array.isArray(msg.pages) ? msg.pages : [];
      const maxEdge = typeof msg.maxEdge === "number" ? msg.maxEdge : 160;
      const rawJobs = [];
      for (let i = 0; i < reqPages.length; i += 1) {
        const p = reqPages[i];
        const [tw, th] = computeFitDimensions(p, maxEdge);
        const jpeg = doc.pageThumbBlob(p, tw, th);
        if (jpeg && jpeg.byteLength > 0) {
          rawJobs.push({ page: p, tw, th, jpeg });
        }
      }
      const decoded = await Promise.all(
        rawJobs.map(async (j) => {
          try {
            const bitmap = await createImageBitmap(new Blob([j.jpeg], { type: "image/jpeg" }), {
              resizeWidth: j.tw,
              resizeHeight: j.th,
              resizeQuality: "medium",
            });
            return { page: j.page, width: bitmap.width, height: bitmap.height, bitmap };
          } catch {
            return null;
          }
        }),
      );
      const items = [];
      const transfer = [];
      for (const item of decoded) {
        if (item) {
          items.push(item);
          transfer.push(item.bitmap);
        }
      }
      const elapsedMs = Math.round((performance.now() - t0) * 10) / 10;
      self.postMessage({ id: msg.id, ok: true, items, elapsedMs }, transfer);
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
      const json = msg.maxEdge && typeof doc.pageTextAtSize === "function"
        ? doc.pageTextAtSize(msg.page, msg.maxEdge)
        : doc.pageText(msg.page);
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
