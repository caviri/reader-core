/**
 * Session Flight-Recorder, Gzip Compressor & Deterministic Replayer for
 * `reader-core` static demo (`arena-engine/demo/session-recorder.js`).
 *
 * Captures zoom, 2D pan, page turns, mode/spread/theme/tilt changes, gesture
 * events, named checkpoints, and engine logs into a compact, delta-filtered,
 * gzip-compressed `.rtrace.json.gz` file using native `CompressionStream`.
 * Zero external dependencies.
 */

export const FRAME_SCHEMA = [
  "tMs",
  "zoom",
  "x",
  "y",
  "page",
  "visibleCount",
  "paintedPages",
  "inFlight",
  "hiResCount",
  "overviewCount",
  "frameDtMs",
];

function r1(v) {
  return Math.round(v * 10) / 10;
}

function r3(v) {
  return Math.round(v * 1000) / 1000;
}

function percentile(sorted, p) {
  if (!sorted.length) return 0;
  const idx = Math.min(sorted.length - 1, Math.floor((sorted.length - 1) * p));
  return r1(sorted[idx] ?? 0);
}

export function supportsGzipStreams() {
  return typeof CompressionStream === "function" && typeof DecompressionStream === "function";
}

export async function compressTraceGzip(trace) {
  const json = JSON.stringify(trace);
  const encoded = new TextEncoder().encode(json);
  if (!supportsGzipStreams()) {
    return { bytes: encoded, compressed: false, rawBytes: encoded.byteLength };
  }
  const stream = new Blob([encoded]).stream().pipeThrough(new CompressionStream("gzip"));
  const buf = await new Response(stream).arrayBuffer();
  return {
    bytes: new Uint8Array(buf),
    compressed: true,
    rawBytes: encoded.byteLength,
  };
}

export async function decompressTraceBytes(bytes) {
  let payload = bytes;
  if (bytes.byteLength >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
    if (typeof DecompressionStream !== "function") {
      throw new Error("DecompressionStream('gzip') is not supported in this browser.");
    }
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    const buf = await new Response(stream).arrayBuffer();
    payload = new Uint8Array(buf);
  }
  const parsed = JSON.parse(new TextDecoder().decode(payload));
  if (
    !parsed ||
    parsed.schema !== "reader-session-trace" ||
    parsed.version !== 1 ||
    !Array.isArray(parsed.frames)
  ) {
    throw new Error("Invalid session trace (expected reader-session-trace v1).");
  }
  return parsed;
}

export function traceFileName(trace, gzipped) {
  const rawDoc = trace.doc?.name || "session";
  const slug =
    rawDoc
      .replace(/\.[^.]+$/, "")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 32) || "session";
  const stamp = String(trace.recordedAt || new Date().toISOString())
    .replace(/[:.]/g, "-")
    .slice(0, 19);
  return `reader-core-trace-${slug}-${stamp}.rtrace.json${gzipped ? ".gz" : ""}`;
}

function waitTick(ms) {
  if (ms <= 0) {
    if (typeof requestAnimationFrame === "function") {
      return new Promise((resolve) => requestAnimationFrame(() => resolve()));
    }
    return Promise.resolve();
  }
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export class DemoSessionRecorder {
  /**
   * @param {{
   *   getSnapshot: () => any,
   *   applyState: (state: any) => void,
   *   applyPose: (pose: { mode: string, zoom: number, x: number, y: number, page: number }) => void,
   *   pushLog?: (tag: string, msg: string) => void,
   *   onStateChange?: () => void,
   * }} adapter
   */
  constructor(adapter) {
    this.adapter = adapter;
    this.recording = false;
    this.startedAtPerf = 0;
    this.startedAtIso = "";
    this.initial = null;
    this.doc = null;

    this.frames = [];
    this.events = [];
    this.engineLogs = [];
    this.pagesVisited = new Set();
    this.frameDts = [];

    this.minZoom = Infinity;
    this.maxZoom = 0;
    this.totalPanPx = 0;
    this.peakHiRes = 0;
    this.startWorkerRenders = 0;

    this.lastX = 0;
    this.lastY = 0;
    this.lastMode = "";
    this.lastPaired = false;
    this.lastTheme = "";
    this.lastTextMode = false;
    this.lastTilt = false;
    this.lastDocName = "";
    this.lastFrame = null;
    this.lastRafTs = 0;

    this.rafId = 0;
    this.domCleanup = null;
    this.lastTrace = null;

    this.maxFrames = 50_000;
    this.maxEvents = 10_000;
    this.maxLogs = 5_000;
  }

  isRecording() {
    return this.recording;
  }

  getLastTrace() {
    return this.lastTrace;
  }

  getLiveStats() {
    return {
      recording: this.recording,
      elapsedMs: this.recording
        ? Math.max(0, Math.round(performance.now() - this.startedAtPerf))
        : (this.lastTrace?.summary?.durationMs ?? 0),
      frames: this.recording ? this.frames.length : (this.lastTrace?.frames?.length ?? 0),
      events: this.recording ? this.events.length : (this.lastTrace?.events?.length ?? 0),
      logs: this.recording ? this.engineLogs.length : (this.lastTrace?.engineLogs?.length ?? 0),
      hasTrace: this.lastTrace !== null,
    };
  }

  /** Called by `pushLog(tag, text)` in index.html so every engine log is captured live. */
  captureLog(tag, text) {
    if (!this.recording || this.engineLogs.length >= this.maxLogs) return;
    this.engineLogs.push({
      tMs: Math.max(0, Math.round(performance.now() - this.startedAtPerf)),
      tag: String(tag),
      msg: String(text),
    });
  }

  start() {
    if (this.recording) return;
    const snap = this.adapter.getSnapshot();
    this.startedAtPerf = performance.now();
    this.startedAtIso = new Date().toISOString();
    this.lastRafTs = this.startedAtPerf;

    this.doc = {
      name: snap.docName || "",
      pageCount: snap.pageCount || 0,
      kind: "pdf",
    };
    this.initial = {
      mode: snap.mode,
      paired: Boolean(snap.paired),
      theme: snap.theme,
      textSelectMode: Boolean(snap.textSelectMode),
      tiltModeEnabled: Boolean(snap.tiltModeEnabled),
      zoom: r3(snap.zoom),
      x: r1(snap.x),
      y: r1(snap.y),
      page: snap.page || 0,
    };

    this.frames = [];
    this.events = [];
    this.engineLogs = [];
    this.pagesVisited = new Set([snap.page || 0]);
    this.frameDts = [];

    this.minZoom = snap.zoom || 1;
    this.maxZoom = snap.zoom || 1;
    this.totalPanPx = 0;
    this.peakHiRes = snap.hiResCount || 0;
    this.startWorkerRenders = snap.workerRenderCalls || 0;

    this.lastX = snap.x || 0;
    this.lastY = snap.y || 0;
    this.lastMode = snap.mode;
    this.lastPaired = Boolean(snap.paired);
    this.lastTheme = snap.theme;
    this.lastTextMode = Boolean(snap.textSelectMode);
    this.lastTilt = Boolean(snap.tiltModeEnabled);
    this.lastDocName = snap.docName || "";
    this.lastFrame = null;

    this.recording = true;
    this.sampleNow(true);
    this.domCleanup = this.attachDomHooks();

    if (typeof requestAnimationFrame === "function") {
      const tick = (now) => {
        if (!this.recording) return;
        const dt = Math.max(0, now - this.lastRafTs);
        this.lastRafTs = now;
        if (dt > 0 && dt < 1000) this.frameDts.push(dt);
        this.sampleNow(false, dt);
        this.rafId = requestAnimationFrame(tick);
      };
      this.rafId = requestAnimationFrame(tick);
    }

    this.adapter.pushLog?.("REC", "session recording started");
    this.adapter.onStateChange?.();
  }

  sampleNow(force = false, frameDtMs = 0) {
    if (!this.recording) return;
    const tMs = Math.max(0, Math.round(performance.now() - this.startedAtPerf));
    const snap = this.adapter.getSnapshot();

    if (snap.mode !== this.lastMode) {
      this.pushEvent("mode", `${this.lastMode} -> ${snap.mode}`, {
        from: this.lastMode,
        to: snap.mode,
      });
      this.lastMode = snap.mode;
      this.lastX = snap.x;
      this.lastY = snap.y;
      force = true;
    }
    if (Boolean(snap.paired) !== this.lastPaired) {
      this.pushEvent("paired", snap.paired ? "paired" : "single", {
        paired: Boolean(snap.paired),
      });
      this.lastPaired = Boolean(snap.paired);
      force = true;
    }
    if (snap.theme !== this.lastTheme) {
      this.pushEvent("theme", `${this.lastTheme} -> ${snap.theme}`, {
        from: this.lastTheme,
        to: snap.theme,
      });
      this.lastTheme = snap.theme;
      force = true;
    }
    if (Boolean(snap.textSelectMode) !== this.lastTextMode) {
      this.pushEvent("text-mode", snap.textSelectMode ? "on" : "off", {
        enabled: Boolean(snap.textSelectMode),
      });
      this.lastTextMode = Boolean(snap.textSelectMode);
      force = true;
    }
    if (Boolean(snap.tiltModeEnabled) !== this.lastTilt) {
      this.pushEvent("tilt", snap.tiltModeEnabled ? "on" : "off", {
        enabled: Boolean(snap.tiltModeEnabled),
      });
      this.lastTilt = Boolean(snap.tiltModeEnabled);
      force = true;
    }
    if ((snap.docName || "") && snap.docName !== this.lastDocName) {
      this.doc = { name: snap.docName, pageCount: snap.pageCount || 0, kind: "pdf" };
      this.pushEvent("document", snap.docName, {
        name: snap.docName,
        pages: snap.pageCount || 0,
      });
      this.lastDocName = snap.docName;
      force = true;
    }

    const dx = (snap.x || 0) - this.lastX;
    const dy = (snap.y || 0) - this.lastY;
    const dist = Math.hypot(dx, dy);
    if (dist > 0.5) {
      this.totalPanPx += dist;
      this.lastX = snap.x || 0;
      this.lastY = snap.y || 0;
    }
    if (snap.zoom > 0) {
      if (snap.zoom < this.minZoom) this.minZoom = snap.zoom;
      if (snap.zoom > this.maxZoom) this.maxZoom = snap.zoom;
    }
    if ((snap.hiResCount || 0) > this.peakHiRes) this.peakHiRes = snap.hiResCount || 0;
    this.pagesVisited.add(snap.page || 0);

    const tuple = [
      tMs,
      r3(snap.zoom || 1),
      r1(snap.x || 0),
      r1(snap.y || 0),
      snap.page || 0,
      snap.visibleCount || 0,
      snap.paintedPages || 0,
      snap.inFlight || 0,
      snap.hiResCount || 0,
      snap.overviewCount || 0,
      r1(frameDtMs),
    ];

    const prev = this.lastFrame;
    const changed =
      force ||
      prev === null ||
      Math.abs(tuple[1] - prev[1]) > 0.002 ||
      Math.abs(tuple[2] - prev[2]) > 1.5 ||
      Math.abs(tuple[3] - prev[3]) > 1.5 ||
      tuple[4] !== prev[4] ||
      tuple[5] !== prev[5] ||
      tuple[6] !== prev[6] ||
      tuple[7] !== prev[7] ||
      tuple[8] !== prev[8] ||
      tuple[9] !== prev[9];

    if (changed && this.frames.length < this.maxFrames) {
      this.frames.push(tuple);
      this.lastFrame = tuple;
    }
  }

  addCheckpoint(label) {
    if (!this.recording) return null;
    this.sampleNow(true);
    const snap = this.adapter.getSnapshot();
    const num = this.events.filter((e) => e.kind === "mark").length + 1;
    const name = (label && String(label).trim()) || `Checkpoint #${num}`;
    const ev = this.pushEvent("mark", name, {
      mode: snap.mode,
      page: snap.page || 0,
      zoom: r3(snap.zoom || 1),
      x: r1(snap.x || 0),
      y: r1(snap.y || 0),
      visibleCount: snap.visibleCount || 0,
      paintedPages: snap.paintedPages || 0,
      overviews: snap.overviewCount || 0,
    });
    this.adapter.pushLog?.(
      "MARK",
      `${name} (${snap.mode} p${(snap.page || 0) + 1} @ ${Math.round((snap.zoom || 1) * 100)}%)`,
    );
    this.adapter.onStateChange?.();
    return ev;
  }

  stop() {
    if (!this.recording) return this.lastTrace;
    this.sampleNow(true);
    this.recording = false;

    if (this.rafId && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
    if (this.domCleanup) {
      this.domCleanup();
      this.domCleanup = null;
    }

    const endSnap = this.adapter.getSnapshot();
    const durationMs = Math.max(0, Math.round(performance.now() - this.startedAtPerf));
    const sortedDt = [...this.frameDts].sort((a, b) => a - b);

    const trace = {
      schema: "reader-session-trace",
      version: 1,
      app: "reader-core-static",
      recordedAt: this.startedAtIso,
      url: typeof location !== "undefined" ? location.href : "",
      userAgent: typeof navigator !== "undefined" ? navigator.userAgent : "",
      dpr: typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1,
      viewport: {
        width: typeof window !== "undefined" ? window.innerWidth : 0,
        height: typeof window !== "undefined" ? window.innerHeight : 0,
      },
      doc: this.doc || { name: endSnap.docName || "", pageCount: endSnap.pageCount || 0, kind: "pdf" },
      initial: this.initial,
      frameSchema: FRAME_SCHEMA,
      frames: this.frames,
      events: this.events,
      engineLogs: this.engineLogs,
      summary: {
        durationMs,
        frameSamples: this.frames.length,
        eventCount: this.events.length,
        logCount: this.engineLogs.length,
        minZoom: r3(Number.isFinite(this.minZoom) ? this.minZoom : endSnap.zoom || 1),
        maxZoom: r3(this.maxZoom > 0 ? this.maxZoom : endSnap.zoom || 1),
        totalPanPx: Math.round(this.totalPanPx),
        pagesVisited: Array.from(this.pagesVisited).sort((a, b) => a - b),
        frameP50Ms: percentile(sortedDt, 0.5),
        frameP95Ms: percentile(sortedDt, 0.95),
        frameMaxMs: sortedDt.length ? r1(sortedDt[sortedDt.length - 1]) : 0,
        droppedFrames33ms: this.frameDts.filter((d) => d > 33.4).length,
        workerRenders: Math.max(0, (endSnap.workerRenderCalls || 0) - this.startWorkerRenders),
        peakHiRes: this.peakHiRes,
        overviewsEnd: endSnap.overviewCount || 0,
      },
    };

    this.lastTrace = trace;
    this.adapter.pushLog?.(
      "REC",
      `stopped (${(durationMs / 1000).toFixed(1)}s · ${trace.frames.length}f · ${trace.events.length}ev · p95 ${trace.summary.frameP95Ms}ms)`,
    );
    this.adapter.onStateChange?.();
    return trace;
  }

  async replay(trace, opts = {}) {
    const speed = opts.speed ?? 1.5;
    const wallT0 = performance.now();
    const initial = trace.initial || {};
    this.adapter.applyState({
      mode: initial.mode,
      paired: initial.paired,
      theme: initial.theme,
      textSelectMode: initial.textSelectMode,
      page: initial.page,
    });
    let activeMode = initial.mode || this.adapter.getSnapshot().mode;
    this.adapter.applyPose({
      mode: activeMode,
      zoom: initial.zoom ?? 1,
      x: initial.x ?? 0,
      y: initial.y ?? 0,
      page: initial.page ?? 0,
    });

    const stateEvents = (trace.events || []).filter(
      (e) => e.kind === "mode" || e.kind === "paired" || e.kind === "theme" || e.kind === "text-mode",
    );
    let evIdx = 0;
    const frames = trace.frames || [];
    let prevT = frames[0]?.[0] ?? 0;
    const dts = [];
    let lastTick = performance.now();

    for (let i = 0; i < frames.length; i += 1) {
      if (opts.signal?.aborted) break;
      const f = frames[i];
      const tMs = f[0];

      while (evIdx < stateEvents.length && stateEvents[evIdx].tMs <= tMs) {
        const ev = stateEvents[evIdx++];
        if (ev.kind === "mode" && ev.data?.to) {
          activeMode = ev.data.to;
          this.adapter.applyState({ mode: activeMode });
        } else if (ev.kind === "paired" && typeof ev.data?.paired === "boolean") {
          this.adapter.applyState({ paired: ev.data.paired });
        } else if (ev.kind === "theme" && ev.data?.to) {
          this.adapter.applyState({ theme: ev.data.to });
        } else if (ev.kind === "text-mode" && typeof ev.data?.enabled === "boolean") {
          this.adapter.applyState({ textSelectMode: ev.data.enabled });
        }
      }

      const dt = Math.max(0, tMs - prevT);
      prevT = tMs;
      await waitTick(speed > 0 && dt > 0 ? Math.min(120, dt / speed) : 0);

      const now = performance.now();
      dts.push(now - lastTick);
      lastTick = now;

      this.adapter.applyPose({
        mode: activeMode,
        zoom: f[1],
        x: f[2],
        y: f[3],
        page: f[4],
      });
      opts.onProgress?.(i + 1, frames.length);
    }

    dts.sort((a, b) => a - b);
    const frameP95Ms = percentile(dts, 0.95);
    return {
      framesApplied: frames.length,
      replayWallMs: Math.round(performance.now() - wallT0),
      frameP50Ms: percentile(dts, 0.5),
      frameP95Ms,
      droppedFrames33ms: dts.filter((d) => d > 33.4).length,
    };
  }

  pushEvent(kind, detail, data) {
    const ev = {
      tMs: Math.max(0, Math.round(performance.now() - this.startedAtPerf)),
      kind,
      detail,
      ...(data ? { data } : {}),
    };
    if (this.events.length < this.maxEvents) {
      this.events.push(ev);
    }
    return ev;
  }

  attachDomHooks() {
    if (typeof window === "undefined") return null;
    let lastWheel = 0;
    const onWheel = (ev) => {
      if (!this.recording) return;
      const now = performance.now();
      if (now - lastWheel < 110) return;
      lastWheel = now;
      this.pushEvent("wheel", `dy=${Math.round(ev.deltaY)} ctrl=${ev.ctrlKey}`, {
        dx: Math.round(ev.deltaX),
        dy: Math.round(ev.deltaY),
        ctrl: ev.ctrlKey,
        x: Math.round(ev.clientX),
        y: Math.round(ev.clientY),
      });
    };

    let dragStart = null;
    const onPointerDown = (ev) => {
      if (!this.recording) return;
      dragStart = { x: ev.clientX, y: ev.clientY, t: performance.now(), button: ev.button };
    };
    const onPointerUp = (ev) => {
      if (!this.recording || !dragStart) return;
      const dx = Math.round(ev.clientX - dragStart.x);
      const dy = Math.round(ev.clientY - dragStart.y);
      if (Math.hypot(dx, dy) >= 8) {
        this.pushEvent("pointer", `drag (${dx},${dy})`, {
          button: dragStart.button,
          dx,
          dy,
          durMs: Math.round(performance.now() - dragStart.t),
        });
      }
      dragStart = null;
    };

    const onKeyDown = (ev) => {
      if (!this.recording) return;
      const tag = ev.target?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA") return;
      this.pushEvent("key", ev.key, { key: ev.key, ctrl: ev.ctrlKey, shift: ev.shiftKey });
    };

    const onResize = () => {
      if (!this.recording) return;
      this.pushEvent("resize", `${window.innerWidth}x${window.innerHeight}`, {
        width: window.innerWidth,
        height: window.innerHeight,
      });
    };

    const onError = (ev) => {
      if (!this.recording) return;
      this.pushEvent("error", ev.message || "runtime error");
    };

    window.addEventListener("wheel", onWheel, { passive: true, capture: true });
    window.addEventListener("pointerdown", onPointerDown, { passive: true, capture: true });
    window.addEventListener("pointerup", onPointerUp, { passive: true, capture: true });
    window.addEventListener("keydown", onKeyDown, { capture: true });
    window.addEventListener("resize", onResize);
    window.addEventListener("error", onError);

    return () => {
      window.removeEventListener("wheel", onWheel, { capture: true });
      window.removeEventListener("pointerdown", onPointerDown, { capture: true });
      window.removeEventListener("pointerup", onPointerUp, { capture: true });
      window.removeEventListener("keydown", onKeyDown, { capture: true });
      window.removeEventListener("resize", onResize);
      window.removeEventListener("error", onError);
    };
  }
}
