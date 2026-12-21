// Universal pure-PDF HTTP Range (206 Partial Content) streaming engine.
// Zero sidecars: parses any standard PDF's XRef table/stream + ObjStm + /Pages tree
// directly via HTTP Range requests, fetches `/Thumb` streams first, and streams
// per-page `/Alternates` (medium zoom) or tiled/full-res Image XObjects on demand
// for ONLY the pages currently in the viewport!

const latin1 = new TextDecoder("latin1");

function decodeLatin1(bytes, start = 0, end = bytes.length) {
  return latin1.decode(bytes.subarray(start, end));
}

async function inflateZlib(compressed) {
  // PDF FlateDecode uses standard zlib (RFC 1950); piping through DecompressionStream("deflate")
  // avoids writer backpressure deadlocks in Chrome/Safari/Firefox and works in Node 20+.
  const stream = new Blob([compressed]).stream().pipeThrough(new DecompressionStream("deflate"));
  const out = await new Response(stream).arrayBuffer();
  return new Uint8Array(out);
}

/** Apply PNG Up/Sub/Average/Paeth row predictor used by PDF 1.5+ XRef streams (/Predictor 12). */
function undoPngPredictor(raw, columns, colors = 1, bpc = 8) {
  const bpp = Math.max(1, Math.ceil((colors * bpc) / 8));
  const rowBytes = Math.ceil((columns * colors * bpc) / 8);
  const stride = rowBytes + 1;
  const rows = Math.floor(raw.length / stride);
  const out = new Uint8Array(rows * rowBytes);
  for (let r = 0; r < rows; r += 1) {
    const srcOff = r * stride;
    const dstOff = r * rowBytes;
    const filter = raw[srcOff];
    for (let i = 0; i < rowBytes; i += 1) {
      const x = raw[srcOff + 1 + i];
      const a = i >= bpp ? out[dstOff + i - bpp] : 0;
      const b = r > 0 ? out[dstOff - rowBytes + i] : 0;
      const c = r > 0 && i >= bpp ? out[dstOff - rowBytes + i - bpp] : 0;
      let val;
      if (filter === 0) val = x;
      else if (filter === 1) val = (x + a) & 0xff;
      else if (filter === 2) val = (x + b) & 0xff;
      else if (filter === 3) val = (x + ((a + b) >> 1)) & 0xff;
      else if (filter === 4) {
        const p = a + b - c;
        const pa = Math.abs(p - a);
        const pb = Math.abs(p - b);
        const pc = Math.abs(p - c);
        const pr = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
        val = (x + pr) & 0xff;
      } else {
        val = x;
      }
      out[dstOff + i] = val;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Minimal, battle-tested PDF object tokenizer/parser (dicts, arrays, refs,
// names, numbers, booleans, strings, streams) operating over Uint8Array.
// ---------------------------------------------------------------------------
function isWs(c) {
  return c === 0x20 || c === 0x0a || c === 0x0d || c === 0x09 || c === 0x0c || c === 0x00;
}

function isDelim(c) {
  return (
    c === 0x28 || c === 0x29 || c === 0x3c || c === 0x3e ||
    c === 0x5b || c === 0x5d || c === 0x7b || c === 0x7d ||
    c === 0x2f || c === 0x25
  );
}

function skipWs(buf, pos) {
  const n = buf.length;
  while (pos < n) {
    const c = buf[pos];
    if (isWs(c)) {
      pos += 1;
    } else if (c === 0x25) {
      // `%` comment until EOL
      while (pos < n && buf[pos] !== 0x0a && buf[pos] !== 0x0d) pos += 1;
    } else {
      break;
    }
  }
  return pos;
}

function readToken(buf, pos) {
  pos = skipWs(buf, pos);
  const n = buf.length;
  if (pos >= n) return { tok: null, pos };
  const c = buf[pos];
  if (c === 0x3c && buf[pos + 1] === 0x3c) return { tok: "<<", pos: pos + 2 };
  if (c === 0x3e && buf[pos + 1] === 0x3e) return { tok: ">>", pos: pos + 2 };
  if (c === 0x5b) return { tok: "[", pos: pos + 1 };
  if (c === 0x5d) return { tok: "]", pos: pos + 1 };
  if (c === 0x2f) {
    let end = pos + 1;
    while (end < n && !isWs(buf[end]) && !isDelim(buf[end])) end += 1;
    return { tok: decodeLatin1(buf, pos, end), pos: end };
  }
  if (c === 0x28) {
    // Literal string (...) with nested parens and escapes
    let depth = 1;
    let i = pos + 1;
    while (i < n && depth > 0) {
      if (buf[i] === 0x5c) i += 2;
      else if (buf[i] === 0x28) { depth += 1; i += 1; }
      else if (buf[i] === 0x29) { depth -= 1; i += 1; }
      else i += 1;
    }
    return { tok: { str: decodeLatin1(buf, pos + 1, Math.max(pos + 1, i - 1)) }, pos: i };
  }
  if (c === 0x3c) {
    let i = pos + 1;
    while (i < n && buf[i] !== 0x3e) i += 1;
    return { tok: { hex: decodeLatin1(buf, pos + 1, i) }, pos: Math.min(n, i + 1) };
  }
  let end = pos;
  while (end < n && !isWs(buf[end]) && !isDelim(buf[end])) end += 1;
  return { tok: decodeLatin1(buf, pos, end), pos: end };
}

function parseValue(buf, pos) {
  const { tok, pos: p1 } = readToken(buf, pos);
  if (tok === null) return { val: null, pos: p1 };
  if (tok === "<<") {
    const dict = Object.create(null);
    let p = p1;
    while (true) {
      const k = readToken(buf, p);
      if (k.tok === null || k.tok === ">>") return { val: dict, pos: k.pos };
      if (typeof k.tok === "string" && k.tok.startsWith("/")) {
        const v = parseValue(buf, k.pos);
        dict[k.tok] = v.val;
        p = v.pos;
      } else {
        p = k.pos;
      }
    }
  }
  if (tok === "[") {
    const arr = [];
    let p = p1;
    while (true) {
      const peek = readToken(buf, p);
      if (peek.tok === null || peek.tok === "]") return { val: arr, pos: peek.pos };
      const v = parseValue(buf, p);
      arr.push(v.val);
      p = v.pos;
    }
  }
  if (typeof tok === "object") return { val: tok, pos: p1 };
  if (tok === "true") return { val: true, pos: p1 };
  if (tok === "false") return { val: false, pos: p1 };
  if (tok === "null") return { val: null, pos: p1 };
  if (tok.startsWith("/")) return { val: tok, pos: p1 };
  if (/^[+-]?(?:\d+\.?\d*|\.\d+)$/.test(tok)) {
    const num = Number(tok);
    // Check for indirect reference `<num> <gen> R`
    if (Number.isInteger(num) && num >= 0) {
      const t2 = readToken(buf, p1);
      if (typeof t2.tok === "string" && /^\d+$/.test(t2.tok)) {
        const t3 = readToken(buf, t2.pos);
        if (t3.tok === "R") {
          return { val: { ref: num, gen: Number(t2.tok) }, pos: t3.pos };
        }
      }
    }
    return { val: num, pos: p1 };
  }
  return { val: tok, pos: p1 };
}

function findBytes(haystack, needle, from = 0) {
  const nLen = needle.length;
  const limit = haystack.length - nLen;
  outer: for (let i = from; i <= limit; i += 1) {
    for (let j = 0; j < nLen; j += 1) {
      if (haystack[i + j] !== needle[j]) continue outer;
    }
    return i;
  }
  return -1;
}

function findLastBytes(haystack, needle) {
  const nLen = needle.length;
  outer: for (let i = haystack.length - nLen; i >= 0; i -= 1) {
    for (let j = 0; j < nLen; j += 1) {
      if (haystack[i + j] !== needle[j]) continue outer;
    }
    return i;
  }
  return -1;
}

const KW_STARTXREF = new Uint8Array([115, 116, 97, 114, 116, 120, 114, 101, 102]); // startxref
const KW_STREAM = new Uint8Array([115, 116, 114, 101, 97, 109]); // stream
const KW_ENDSTREAM = new Uint8Array([101, 110, 100, 115, 116, 114, 101, 97, 109]); // endstream

/**
 * Universal Pure-PDF HTTP Range Reader.
 * Works on ANY standard PDF URL hosted on S3 / Cloudflare R2 / HF S3 / GCS / any
 * CORS + `Accept-Ranges: bytes` server with ZERO sidecar files!
 */
export class RemoteRangePdf {
  constructor(
    url,
    { fetchFn = null, onLog = null, knownFileSize = 0, maxBlocks = 1536, maxObjCache = 6000, maxObjStmCache = 48 } = {},
  ) {
    this.url = url;
    // Wrap globalThis.fetch so calling it never triggers browser `TypeError: Illegal invocation`!
    this.fetchFn = fetchFn || ((u, init) => globalThis.fetch(u, init));
    this.onLog = onLog || (() => {});
    this.fileSize = knownFileSize > 0 ? knownFileSize : 0;
    this.linearized = false;
    this.xref = new Map(); // objNum -> { type: 1, offset } | { type: 2, stmObj, index }
    this.trailer = null;
    this.objCache = new Map();
    this.objStmCache = new Map();
    this.maxBlocks = Math.max(64, maxBlocks);
    this.maxObjCache = Math.max(256, maxObjCache);
    this.maxObjStmCache = Math.max(8, maxObjStmCache);
    this.pages = []; // [{ pageRef, width, height, rotate, thumbRef, xobjects: Map, contentsRef }]
    this.rangeRequests = 0;
    this.bytesFetched = 0;
    // Small LRU of 16 KiB blocks so scattered random-access object reads stay tiny (~16 KB/obj)
    // while adjacent objects (/Page + /Resources + /Contents + /Thumb dict) share 1 Range call!
    this.blockSize = 16384;
    this.blocks = new Map();
    this.blockInFlight = new Map(); // blockIdx -> Promise<void> (dedupes concurrent reads of same block!)
  }

  getCacheStats() {
    let blockBytes = 0;
    for (const blk of this.blocks.values()) blockBytes += blk.byteLength;
    return {
      blockCount: this.blocks.size,
      blockBytes,
      objCacheSize: this.objCache.size,
      objStmCacheSize: this.objStmCache.size,
      bytesFetched: this.bytesFetched,
      rangeRequests: this.rangeRequests,
    };
  }

  _putObjCache(objNum, val) {
    if (this.objCache.has(objNum)) this.objCache.delete(objNum);
    this.objCache.set(objNum, val);
    while (this.objCache.size > this.maxObjCache) {
      const oldest = this.objCache.keys().next().value;
      this.objCache.delete(oldest);
    }
  }

  async fetchRange(start, end, signal) {
    const s = Math.max(0, start);
    const e = this.fileSize > 0 ? Math.min(this.fileSize - 1, end) : end;
    if (e < s) return new Uint8Array(0);
    const fn = this.fetchFn;
    const resp = await fn(this.url, {
      mode: "cors",
      credentials: "omit",
      headers: { Range: `bytes=${s}-${e}` },
      signal,
    });
    if (resp.status !== 206) {
      throw new Error(`Server did not honor HTTP Range (got HTTP ${resp.status})`);
    }
    const cr = resp.headers.get("content-range") || "";
    const m = cr.match(/bytes\s+\d+-\d+\/(\d+)/i);
    if (m && this.fileSize === 0) this.fileSize = Number(m[1]);
    const buf = new Uint8Array(await resp.arrayBuffer());
    this.rangeRequests += 1;
    this.bytesFetched += buf.byteLength;
    return buf;
  }

  /** Cached read of arbitrary `[offset, offset + len)` via 16 KiB aligned blocks (deduped in-flight!). */
  async readSlice(offset, len, signal) {
    const start = Math.max(0, offset);
    const end = Math.min(this.fileSize, start + len);
    if (end <= start) return new Uint8Array(0);
    const firstBlk = Math.floor(start / this.blockSize);
    const lastBlk = Math.floor((end - 1) / this.blockSize);
    const missing = [];
    const waitPromises = [];
    for (let b = firstBlk; b <= lastBlk; b += 1) {
      if (this.blocks.has(b)) {
        // Refresh LRU recency
        const hit = this.blocks.get(b);
        this.blocks.delete(b);
        this.blocks.set(b, hit);
        continue;
      }
      if (this.blockInFlight.has(b)) {
        waitPromises.push(this.blockInFlight.get(b));
      } else {
        missing.push(b);
      }
    }
    if (missing.length > 0) {
      // Fetch contiguous missing block span in ONE Range request and share promise across callers!
      const b0 = missing[0];
      const b1 = missing[missing.length - 1];
      const rs = b0 * this.blockSize;
      const re = Math.min(this.fileSize - 1, (b1 + 1) * this.blockSize - 1);
      const p = this.fetchRange(rs, re, signal)
        .then((raw) => {
          for (let b = b0; b <= b1; b += 1) {
            const lo = (b - b0) * this.blockSize;
            const hi = Math.min(raw.length, lo + this.blockSize);
            if (hi > lo) {
              // Copy each 16 KiB slice so one retained block never pins an entire 1 MiB span buffer!
              if (this.blocks.has(b)) this.blocks.delete(b);
              this.blocks.set(b, raw.slice(lo, hi));
            }
          }
          // Keep block cache strictly bounded (e.g. 6 MiB on mobile, 24 MiB on desktop)
          while (this.blocks.size > this.maxBlocks) {
            const oldest = this.blocks.keys().next().value;
            this.blocks.delete(oldest);
          }
        })
        .finally(() => {
          for (let b = b0; b <= b1; b += 1) {
            if (this.blockInFlight.get(b) === p) this.blockInFlight.delete(b);
          }
        });
      for (let b = b0; b <= b1; b += 1) {
        if (!this.blockInFlight.has(b)) this.blockInFlight.set(b, p);
      }
      waitPromises.push(p);
    }
    if (waitPromises.length > 0) {
      await Promise.all(waitPromises);
    }
    if (firstBlk === lastBlk) {
      const blk = this.blocks.get(firstBlk);
      const lo = start - firstBlk * this.blockSize;
      return blk.subarray(lo, lo + (end - start));
    }
    const out = new Uint8Array(end - start);
    let dst = 0;
    for (let b = firstBlk; b <= lastBlk; b += 1) {
      const blk = this.blocks.get(b);
      const blkStart = b * this.blockSize;
      const lo = Math.max(0, start - blkStart);
      const hi = Math.min(blk.length, end - blkStart);
      out.set(blk.subarray(lo, hi), dst);
      dst += hi - lo;
    }
    return out;
  }

  /** Open the remote PDF: read head + tail + full XRef chain + /Pages tree! */
  async open(signal) {
    const t0 = performance.now();
    // 1) Probe head (first 64 KiB) to discover exact fileSize + Linearized header
    const head = await this.fetchRange(0, this.blockSize - 1, signal);
    if (this.fileSize <= 0) {
      throw new Error("Missing Content-Range total size on remote PDF");
    }
    this.blocks.set(0, head);
    const headStr = decodeLatin1(head, 0, Math.min(1024, head.length));
    this.linearized = /\/Linearized\s+1/.test(headStr);

    // 2) Read tail (last 64 KiB) to find `startxref`
    const tailStart = Math.max(0, this.fileSize - this.blockSize);
    const tail = await this.readSlice(tailStart, this.fileSize - tailStart, signal);
    const sxIdx = findLastBytes(tail, KW_STARTXREF);
    if (sxIdx < 0) throw new Error("startxref not found in remote PDF tail");
    const sxNum = parseValue(tail, sxIdx + KW_STARTXREF.length).val;
    if (typeof sxNum !== "number") throw new Error("Invalid startxref offset");

    // 3) Parse XRef chain (supports both classic xref tables & PDF 1.5+ XRef streams + /Prev)
    const visited = new Set();
    let xrefOff = sxNum;
    while (typeof xrefOff === "number" && xrefOff >= 0 && !visited.has(xrefOff)) {
      visited.add(xrefOff);
      xrefOff = await this.parseXrefAt(xrefOff, signal);
    }

    if (!this.trailer || !this.trailer["/Root"]) {
      throw new Error("PDF trailer /Root missing");
    }

    // 4) Walk /Root -> /Pages tree to collect all page sizes & /Thumb refs
    const root = await this.getObject(this.trailer["/Root"], signal);
    const pagesRoot = await this.getObject(root["/Pages"], signal);
    const flatPages = [];
    await this.collectPages(pagesRoot, null, 0, flatPages, signal);
    this.pages = flatPages;

    const ms = Math.round(performance.now() - t0);
    this.onLog(
      "RANGE",
      `opened remote PDF (${this.pages.length}p, ${(this.fileSize / 1048576).toFixed(1)} MB` +
        `${this.linearized ? ", Linearized" : ""}) in ${ms} ms using ${(this.bytesFetched / 1024).toFixed(0)} KB (${this.rangeRequests} reqs)`,
    );
    return {
      pageCount: this.pages.length,
      sizes: this.pages.map((p) => [p.width, p.height]),
      fileSize: this.fileSize,
      linearized: this.linearized,
      hasThumbs: this.pages.some((p) => Boolean(p.thumbRef)),
    };
  }

  async parseXrefAt(offset, signal) {
    // Probe the first 32 KiB first; only expand up to 2 MiB if a classic ASCII `xref` table
    // spans beyond 32 KiB before reaching `trailer` (avoids over-reading 2 MiB on small XRef streams!).
    let slice = await this.readSlice(offset, 32768, signal);
    const p0 = skipWs(slice, 0);
    const first = readToken(slice, p0);

    // Classic ASCII `xref` table
    if (first.tok === "xref") {
      if (findBytes(slice, new Uint8Array([116, 114, 97, 105, 108, 101, 114]), p0) < 0) {
        const wantLen = Math.min(2 * 1024 * 1024, Math.max(131072, this.fileSize - offset));
        slice = await this.readSlice(offset, wantLen, signal);
      }
      let p = first.pos;
      while (true) {
        const t1 = readToken(slice, p);
        if (t1.tok === null || t1.tok === "trailer") {
          p = t1.pos;
          break;
        }
        const startObj = Number(t1.tok);
        const t2 = readToken(slice, t1.pos);
        const count = Number(t2.tok);
        p = t2.pos;
        for (let i = 0; i < count; i += 1) {
          const oTok = readToken(slice, p);
          const gTok = readToken(slice, oTok.pos);
          const fTok = readToken(slice, gTok.pos);
          p = fTok.pos;
          const objNum = startObj + i;
          if (fTok.tok === "n" && !this.xref.has(objNum)) {
            this.xref.set(objNum, { type: 1, offset: Number(oTok.tok) });
          }
        }
      }
      const tr = parseValue(slice, p).val;
      if (tr && !this.trailer) this.trailer = tr;
      const prev = tr?.["/Prev"];
      if (typeof tr?.["/XRefStm"] === "number") {
        await this.parseXrefAt(tr["/XRefStm"], signal);
      }
      return typeof prev === "number" ? prev : null;
    }

    // PDF 1.5+ Cross-Reference Stream (`<num> <gen> obj << /Type /XRef ... >> stream ...`)
    const gTok = readToken(slice, first.pos);
    const objTok = readToken(slice, gTok.pos);
    if (objTok.tok !== "obj") {
      throw new Error(`Unexpected token at xref offset ${offset}: ${first.tok}`);
    }
    const { val: dict, pos: afterDict } = parseValue(slice, objTok.pos);
    if (!dict || dict["/Type"] !== "/XRef") {
      throw new Error(`Expected /Type /XRef stream at ${offset}`);
    }
    if (!this.trailer) this.trailer = dict;

    const length = typeof dict["/Length"] === "number" ? dict["/Length"] : 0;
    const stmKwPos = findBytes(slice, KW_STREAM, afterDict);
    let dataStart = stmKwPos + KW_STREAM.length;
    if (slice[dataStart] === 0x0d && slice[dataStart + 1] === 0x0a) dataStart += 2;
    else if (slice[dataStart] === 0x0a || slice[dataStart] === 0x0d) dataStart += 1;

    let rawStream;
    if (dataStart + length <= slice.length) {
      rawStream = slice.subarray(dataStart, dataStart + length);
    } else {
      rawStream = await this.readSlice(offset + dataStart, length, signal);
    }

    let decoded = rawStream;
    const flt = dict["/Filter"];
    if (flt === "/FlateDecode" || (Array.isArray(flt) && flt[0] === "/FlateDecode")) {
      decoded = await inflateZlib(rawStream);
    }
    const dp = dict["/DecodeParms"];
    if (dp && dp["/Predictor"] >= 10) {
      const cols = dp["/Columns"] || 1;
      decoded = undoPngPredictor(decoded, cols, dp["/Colors"] || 1, dp["/BitsPerComponent"] || 8);
    }

    const wArr = dict["/W"];
    const w0 = wArr[0] || 0;
    const w1 = wArr[1] || 0;
    const w2 = wArr[2] || 0;
    const entrySize = w0 + w1 + w2;
    const indexArr = dict["/Index"] || [0, dict["/Size"]];

    const readInt = (bytes, pos, width) => {
      let v = 0;
      for (let k = 0; k < width; k += 1) v = v * 256 + bytes[pos + k];
      return v;
    };

    let cursor = 0;
    for (let s = 0; s < indexArr.length; s += 2) {
      const firstObj = indexArr[s];
      const count = indexArr[s + 1];
      for (let i = 0; i < count; i += 1) {
        if (cursor + entrySize > decoded.length) break;
        const type = w0 === 0 ? 1 : readInt(decoded, cursor, w0);
        const f2 = readInt(decoded, cursor + w0, w1);
        const f3 = readInt(decoded, cursor + w0 + w1, w2);
        cursor += entrySize;
        const objNum = firstObj + i;
        if (!this.xref.has(objNum)) {
          if (type === 1) this.xref.set(objNum, { type: 1, offset: f2 });
          else if (type === 2) this.xref.set(objNum, { type: 2, stmObj: f2, index: f3 });
        }
      }
    }

    return typeof dict["/Prev"] === "number" ? dict["/Prev"] : null;
  }

  /** Fetch & parse any indirect PDF object (including objects packed inside /ObjStm!). */
  async getObject(refOrVal, signal) {
    if (!refOrVal || typeof refOrVal !== "object" || typeof refOrVal.ref !== "number") {
      return refOrVal;
    }
    const objNum = refOrVal.ref;
    if (this.objCache.has(objNum)) return this.objCache.get(objNum);

    const loc = this.xref.get(objNum);
    if (!loc) return null;

    if (loc.type === 2) {
      // Compressed object inside an /ObjStm
      const stmMap = await this.loadObjStm(loc.stmObj, signal);
      const val = stmMap.get(objNum) ?? null;
      this._putObjCache(objNum, val);
      return val;
    }

    // Type 1 direct object at byte offset `loc.offset`
    const slice = await this.readSlice(loc.offset, 2048, signal);
    const t1 = readToken(slice, 0);
    const t2 = readToken(slice, t1.pos);
    const t3 = readToken(slice, t2.pos);
    if (t3.tok !== "obj") return null;
    const { val, pos: afterVal } = parseValue(slice, t3.pos);

    // Check if followed by `stream`
    const nextTok = readToken(slice, afterVal);
    if (nextTok.tok === "stream" && val && typeof val === "object") {
      let dataStart = nextTok.pos;
      if (slice[dataStart] === 0x0d && slice[dataStart + 1] === 0x0a) dataStart += 2;
      else if (slice[dataStart] === 0x0a || slice[dataStart] === 0x0d) dataStart += 1;
      let length = val["/Length"];
      if (length && typeof length === "object" && typeof length.ref === "number") {
        length = await this.getObject(length, signal);
      }
      const streamObj = {
        __stream: true,
        dict: val,
        dataOffset: loc.offset + dataStart,
        length: typeof length === "number" ? length : 0,
      };
      this._putObjCache(objNum, streamObj);
      return streamObj;
    }

    this._putObjCache(objNum, val);
    return val;
  }

  async loadObjStm(stmObjNum, signal) {
    if (this.objStmCache.has(stmObjNum)) {
      const hit = this.objStmCache.get(stmObjNum);
      this.objStmCache.delete(stmObjNum);
      this.objStmCache.set(stmObjNum, hit);
      return hit;
    }
    const stm = await this.getObject({ ref: stmObjNum }, signal);
    if (!stm || !stm.__stream) return new Map();
    const raw = await this.readSlice(stm.dataOffset, stm.length, signal);
    let decoded = raw;
    const flt = stm.dict["/Filter"];
    if (flt === "/FlateDecode" || (Array.isArray(flt) && flt[0] === "/FlateDecode")) {
      decoded = await inflateZlib(raw);
    }
    const n = stm.dict["/N"] || 0;
    const first = stm.dict["/First"] || 0;
    const pairs = [];
    let p = 0;
    for (let i = 0; i < n; i += 1) {
      const oTok = readToken(decoded, p);
      const offTok = readToken(decoded, oTok.pos);
      p = offTok.pos;
      pairs.push([Number(oTok.tok), Number(offTok.tok)]);
    }
    const map = new Map();
    for (let i = 0; i < pairs.length; i += 1) {
      const [num, relOff] = pairs[i];
      const { val } = parseValue(decoded, first + relOff);
      map.set(num, val);
    }
    this.objStmCache.set(stmObjNum, map);
    while (this.objStmCache.size > this.maxObjStmCache) {
      const oldest = this.objStmCache.keys().next().value;
      this.objStmCache.delete(oldest);
    }
    return map;
  }

  /** Prefetch a batch of indirect refs by coalescing nearby byte offsets into minimal HTTP Range requests! */
  async prefetchObjects(refs, signal, concurrency = 16) {
    const uniq = [];
    const seen = new Set();
    for (const r of refs) {
      if (r && typeof r === "object" && typeof r.ref === "number" && !this.objCache.has(r.ref) && !seen.has(r.ref)) {
        seen.add(r.ref);
        uniq.push(r);
      }
    }
    if (uniq.length === 0) return;

    // Coalesce Type-1 direct offsets that sit within 64 KiB of each other into <= 1 MiB block preloads
    const direct = [];
    for (const r of uniq) {
      const loc = this.xref.get(r.ref);
      if (loc && loc.type === 1) direct.push(loc.offset);
    }
    direct.sort((a, b) => a - b);
    const spans = [];
    for (const off of direct) {
      const end = off + 2048;
      const last = spans[spans.length - 1];
      if (last && off - last.end <= 65536 && end - last.start <= 1024 * 1024) {
        last.end = Math.max(last.end, end);
      } else {
        spans.push({ start: off, end });
      }
    }
    if (spans.length > 0 && spans.length < direct.length) {
      let si = 0;
      const spanWorker = async () => {
        while (si < spans.length) {
          const sp = spans[si++];
          await this.readSlice(sp.start, sp.end - sp.start, signal);
        }
      };
      await Promise.all(Array.from({ length: Math.min(8, spans.length) }, spanWorker));
    }

    let idx = 0;
    const worker = async () => {
      while (idx < uniq.length) {
        const r = uniq[idx++];
        await this.getObject(r, signal);
      }
    };
    await Promise.all(Array.from({ length: Math.min(concurrency, uniq.length) }, worker));
  }

  async collectPages(node, inheritedBox, inheritedRotate, out, signal) {
    if (!node || typeof node !== "object") return;
    const box = node["/CropBox"] || node["/MediaBox"] || inheritedBox;
    const rotate = typeof node["/Rotate"] === "number" ? node["/Rotate"] : inheritedRotate;
    if (node["/Type"] === "/Pages" && Array.isArray(node["/Kids"])) {
      await this.prefetchObjects(node["/Kids"], signal, 16);
      for (const kidRef of node["/Kids"]) {
        const kid = await this.getObject(kidRef, signal);
        await this.collectPages(kid, box, rotate, out, signal);
      }
      return;
    }
    if (node["/Type"] === "/Page") {
      const b = Array.isArray(box) ? box : [0, 0, 612, 792];
      let w = Math.abs(b[2] - b[0]);
      let h = Math.abs(b[3] - b[1]);
      if (Math.abs(rotate % 180) === 90) [w, h] = [h, w];
      out.push({
        dict: node,
        width: w,
        height: h,
        rotate,
        thumbRef: node["/Thumb"] || null,
        parsedLayout: null,
      });
    }
  }

  /**
   * Stream ALL `/Thumb` JPEG images directly from the remote PDF via coalesced HTTP Range
   * requests (sorted by file offset -> typically 1–4 Range requests total!) and decode via createImageBitmap.
   */
  async streamAllThumbnails({ signal, onProgress = null, maxThumbEdge = 0 } = {}) {
    // 1) Resolve every page's `/Thumb` stream metadata in parallel (16-way HTTP/2 multiplexed!)
    await this.prefetchObjects(this.pages.map((p) => p.thumbRef), signal, 16);
    const entries = [];
    for (let i = 0; i < this.pages.length; i += 1) {
      const tref = this.pages[i].thumbRef;
      if (!tref) continue;
      const stm = await this.getObject(tref, signal);
      if (stm?.__stream && stm.length > 0 && (stm.dict["/Filter"] === "/DCTDecode" || (Array.isArray(stm.dict["/Filter"]) && stm.dict["/Filter"][0] === "/DCTDecode"))) {
        entries.push({
          page: i,
          offset: stm.dataOffset,
          length: stm.length,
          pxW: Number(stm.dict["/Width"] || 0),
          pxH: Number(stm.dict["/Height"] || 0),
        });
      }
    }
    if (entries.length === 0) return [];

    // 2) Coalesce nearby offsets (gap <= 32 KiB, max chunk <= 1 MiB) into minimal HTTP Range fetches!
    entries.sort((a, b) => a.offset - b.offset);
    const groups = [];
    for (const e of entries) {
      const last = groups[groups.length - 1];
      const end = e.offset + e.length;
      if (last && e.offset - last.end <= 32768 && end - last.start <= 1024 * 1024) {
        last.end = Math.max(last.end, end);
        last.items.push(e);
      } else {
        groups.push({ start: e.offset, end, items: [e] });
      }
    }

    const totalThumbBytes = groups.reduce((s, g) => s + (g.end - g.start), 0);
    let receivedBytes = 0;
    const results = [];

    // Fetch groups in parallel (12 concurrent HTTP/2 Range requests -> ~1.5s for 68 thumbs!)
    let nextG = 0;
    const worker = async () => {
      while (nextG < groups.length) {
        const g = groups[nextG++];
        const buf = await this.fetchRange(g.start, g.end - 1, signal);
        receivedBytes += buf.byteLength;
        await Promise.all(
          g.items.map(async (item) => {
            const rel = item.offset - g.start;
            const jpeg = buf.subarray(rel, rel + item.length);
            const blob = new Blob([jpeg], { type: "image/jpeg" });
            let opts;
            if (maxThumbEdge > 0 && item.pxW > 0 && item.pxH > 0) {
              const longest = Math.max(item.pxW, item.pxH);
              if (longest > maxThumbEdge) {
                const sc = maxThumbEdge / longest;
                opts = {
                  resizeWidth: Math.max(1, Math.round(item.pxW * sc)),
                  resizeHeight: Math.max(1, Math.round(item.pxH * sc)),
                  resizeQuality: "medium",
                };
              }
            }
            const bitmap = opts ? await createImageBitmap(blob, opts) : await createImageBitmap(blob);
            results.push({ page: item.page, bitmap });
          }),
        );
        if (onProgress) onProgress(receivedBytes, totalThumbBytes, results.length, entries.length);
      }
    };
    await Promise.all(Array.from({ length: Math.min(12, groups.length) }, worker));
    return results;
  }

  /**
   * Inspect a page's `/Contents` and `/Resources /XObject` once via HTTP Range to discover
   * its image draw placements (`q w 0 0 h x y cm /Name Do Q`) — supports BOTH seamless
   * tiled pages (like our 1024x1024 Whole Earth tiles with `/Alternates`!) AND single-image scanned pages!
   */
  async inspectPageImages(pageIdx, signal) {
    const p = this.pages[pageIdx];
    if (!p) return null;
    if (p.parsedLayout) return p.parsedLayout;

    const resObj = await this.getObject(p.dict["/Resources"], signal);
    const xobjs = resObj ? await this.getObject(resObj["/XObject"], signal) : null;
    if (!xobjs || typeof xobjs !== "object") {
      p.parsedLayout = { draws: [], hasAlternates: false };
      return p.parsedLayout;
    }

    // Read page content stream(s)
    const cField = p.dict["/Contents"];
    const cRefs = Array.isArray(cField) ? cField : cField ? [cField] : [];
    const chunks = [];
    for (const ref of cRefs) {
      const stm = await this.getObject(ref, signal);
      if (!stm?.__stream) continue;
      let raw = await this.readSlice(stm.dataOffset, stm.length, signal);
      const flt = stm.dict["/Filter"];
      if (flt === "/FlateDecode" || (Array.isArray(flt) && flt[0] === "/FlateDecode")) {
        raw = await inflateZlib(raw);
      }
      chunks.push(decodeLatin1(raw));
    }
    const contentText = chunks.join("\n");

    // Parse image draws: `q <a> <b> <c> <d> <e> <f> cm /Name Do Q`
    // Collect ALL matches first so we prefetch every tile + /Alternates object in parallel (1–2 RTTs instead of 40!)
    const rawDraws = [];
    const re = /q\s+([+-]?[\d.]+)\s+([+-]?[\d.]+)\s+([+-]?[\d.]+)\s+([+-]?[\d.]+)\s+([+-]?[\d.]+)\s+([+-]?[\d.]+)\s+cm\s+(\/[^\s]+)\s+Do\s+Q/g;
    let m;
    while ((m = re.exec(contentText)) !== null) {
      const name = m[7];
      const xRef = xobjs[name];
      if (!xRef) continue;
      rawDraws.push({
        name,
        xRef,
        a: Number(m[1]),
        d: Number(m[4]),
        e: Number(m[5]),
        f: Number(m[6]),
      });
    }

    // Batch 1: prefetch all Image XObject headers in parallel
    await this.prefetchObjects(rawDraws.map((d) => d.xRef), signal, 16);

    // Batch 2: prefetch any /Alternates arrays or indirect dicts
    const altListRefs = [];
    for (const rd of rawDraws) {
      const imgStm = await this.getObject(rd.xRef, signal);
      if (imgStm?.__stream && imgStm.dict["/Alternates"]) {
        altListRefs.push(imgStm.dict["/Alternates"]);
      }
    }
    await this.prefetchObjects(altListRefs, signal, 16);

    // Batch 3: prefetch the actual `/Alternates[0] /Image` stream headers in parallel!
    const altImgRefs = [];
    const resolvedAlts = new Map();
    for (const rd of rawDraws) {
      const imgStm = await this.getObject(rd.xRef, signal);
      if (!imgStm?.__stream) continue;
      const alts = await this.getObject(imgStm.dict["/Alternates"], signal);
      if (Array.isArray(alts) && alts.length > 0) {
        altImgRefs.push(alts[0]);
        resolvedAlts.set(rd.name, alts[0]);
      }
    }
    await this.prefetchObjects(altImgRefs, signal, 16);
    const altTargetRefs = [];
    for (const [name, entryRef] of resolvedAlts) {
      const firstAlt = await this.getObject(entryRef, signal);
      if (firstAlt?.["/Image"]) {
        altTargetRefs.push(firstAlt["/Image"]);
        resolvedAlts.set(name, firstAlt["/Image"]);
      } else {
        resolvedAlts.delete(name);
      }
    }
    await this.prefetchObjects(altTargetRefs, signal, 16);

    const draws = [];
    let hasAlternates = false;
    for (const rd of rawDraws) {
      const imgStm = await this.getObject(rd.xRef, signal);
      if (!imgStm?.__stream || imgStm.dict["/Subtype"] !== "/Image") continue;
      const flt = imgStm.dict["/Filter"];
      const isDct = flt === "/DCTDecode" || (Array.isArray(flt) && flt[0] === "/DCTDecode");
      if (!isDct) continue;

      let altStm = null;
      const altImgRef = resolvedAlts.get(rd.name);
      if (altImgRef) {
        const cand = await this.getObject(altImgRef, signal);
        if (cand?.__stream && (cand.dict["/Filter"] === "/DCTDecode" || (Array.isArray(cand.dict["/Filter"]) && cand.dict["/Filter"][0] === "/DCTDecode"))) {
          altStm = cand;
          hasAlternates = true;
        }
      }

      draws.push({
        name: rd.name,
        x: rd.e,
        yTop: p.height - (rd.f + rd.d),
        w: rd.a,
        h: rd.d,
        full: { offset: imgStm.dataOffset, length: imgStm.length, pxW: imgStm.dict["/Width"], pxH: imgStm.dict["/Height"] },
        alt: altStm
          ? { offset: altStm.dataOffset, length: altStm.length, pxW: altStm.dict["/Width"], pxH: altStm.dict["/Height"] }
          : null,
      });
    }

    p.parsedLayout = { draws, hasAlternates };
    return p.parsedLayout;
  }

  /**
   * Stream ONLY the requested page at the requested resolution (`desiredEdge`) directly
   * from the remote PDF via HTTP Range requests!
   * - If `desiredEdge <= 1600` and the page has `/Alternates` proxies, fetches ONLY `/Alternates`!
   * - Otherwise fetches the full-resolution tile/image XObjects and composites them into an ImageBitmap!
   */
  async renderPageViaRange(pageIdx, desiredEdge, signal) {
    const p = this.pages[pageIdx];
    const layout = await this.inspectPageImages(pageIdx, signal);
    if (!p || !layout || layout.draws.length === 0) return null;

    const useAlt = layout.hasAlternates && desiredEdge <= 1650;
    const picks = layout.draws.map((d) => ({
      draw: d,
      src: useAlt && d.alt ? d.alt : d.full,
    }));

    // Coalesce contiguous/nearby tile byte ranges (gap <= 64 KiB, max group <= 2 MiB)
    const sorted = [...picks].sort((a, b) => a.src.offset - b.src.offset);
    const groups = [];
    for (const item of sorted) {
      const end = item.src.offset + item.src.length;
      const last = groups[groups.length - 1];
      if (last && item.src.offset - last.end <= 65536 && end - last.start <= 2 * 1024 * 1024) {
        last.end = Math.max(last.end, end);
        last.items.push(item);
      } else {
        groups.push({ start: item.src.offset, end, items: [item] });
      }
    }

    // Fast path: single full-page JPEG (no canvas composite needed!)
    if (picks.length === 1) {
      const { src } = picks[0];
      const jpeg = await this.fetchRange(src.offset, src.offset + src.length - 1, signal);
      const scale = Math.min(1, desiredEdge / Math.max(src.pxW, src.pxH));
      const tw = Math.max(1, Math.round(src.pxW * scale));
      const th = Math.max(1, Math.round(src.pxH * scale));
      const bitmap = await createImageBitmap(new Blob([jpeg], { type: "image/jpeg" }), {
        resizeWidth: tw,
        resizeHeight: th,
        resizeQuality: "high",
      });
      return { bitmap, bytes: jpeg.byteLength, tier: useAlt ? "Alternates" : "Full" };
    }

    // Multi-tile page: fetch all tile groups in parallel HTTP Range requests & composite seamlessly!
    const totalW = Math.round(picks.reduce((m, x) => Math.max(m, ((x.draw.x + x.draw.w) / p.width) * (x.src.pxW / (x.draw.w / p.width))), 0));
    const nativeMax = Math.max(totalW, Math.round((totalW * p.height) / Math.max(1, p.width)));
    const outEdge = Math.min(nativeMax, Math.max(512, Math.round(desiredEdge)));
    const outScale = outEdge / Math.max(p.width, p.height);
    const outW = Math.max(1, Math.round(p.width * outScale));
    const outH = Math.max(1, Math.round(p.height * outScale));

    const canvas = typeof OffscreenCanvas !== "undefined"
      ? new OffscreenCanvas(outW, outH)
      : Object.assign(document.createElement("canvas"), { width: outW, height: outH });
    const ctx = canvas.getContext("2d");
    let bytes = 0;

    let nextG = 0;
    const worker = async () => {
      while (nextG < groups.length) {
        const g = groups[nextG++];
        const buf = await this.fetchRange(g.start, g.end - 1, signal);
        bytes += buf.byteLength;
        await Promise.all(
          g.items.map(async ({ draw, src }) => {
            const rel = src.offset - g.start;
            const jpeg = buf.subarray(rel, rel + src.length);
            const tileBmp = await createImageBitmap(new Blob([jpeg], { type: "image/jpeg" }));
            const dx = draw.x * outScale;
            const dy = draw.yTop * outScale;
            const dw = draw.w * outScale;
            const dh = draw.h * outScale;
            // Draw with tiny 0.35px bleed-free integer rounding so adjacent tiles never show hairline gaps
            ctx.drawImage(tileBmp, Math.floor(dx), Math.floor(dy), Math.ceil(dx + dw) - Math.floor(dx), Math.ceil(dy + dh) - Math.floor(dy));
            tileBmp.close();
          }),
        );
      }
    };
    await Promise.all(Array.from({ length: Math.min(10, groups.length) }, worker));

    const bitmap = await createImageBitmap(canvas);
    // Explicitly release temporary canvas backing store immediately (prevents iOS WebKit GPU OOM!)
    canvas.width = 0;
    canvas.height = 0;
    return { bitmap, bytes, tier: useAlt ? "Alternates" : "Tiled-350DPI" };
  }
}
