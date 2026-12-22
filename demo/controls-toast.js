// arena-engine/demo/controls-toast.js
// Release-ready 1-bit dithered Controls Manual Overlay for desktop & phones.
// Zero dependencies, zero straight <rect>/<line>/solid borders, safe-area & 360px ready.

const CONTROLS_COMBOS_FULL = [
  { id: "rmb-zoom", keys: "HOLD RMB / CTRL + WHEEL", action: "LENS ZOOM", accent: true },
  { id: "smooth-zoom", keys: "DBL-RMB · HOLD MID", action: "SMOOTH / PEEK ZOOM", accent: true },
  { id: "page-open", keys: "CLICK / DBL-CLICK", action: "OPEN · RETURN TO GRID" },
  { id: "hold-hint", keys: "HOLD CLICK", action: "NAV HINT" },
  { id: "left-pan", keys: "LEFT DRAG", action: "2D PAN" },
  { id: "ctrl-zoom", keys: "CTRL + + − 0", action: "STEP ZOOM / RESET" },
  { id: "slide-nav", keys: "← · → · SPACE", action: "NEXT SLIDE" },
  { id: "mode-keys", keys: "G · L · S", action: "GRID · LASER · SIDEBAR" }
];

const CONTROLS_COMBOS_STATIC = [
  { id: "rmb-zoom", keys: "HOLD RMB / CTRL + WHEEL", action: "LENS ZOOM", accent: true },
  { id: "smooth-zoom", keys: "DBL-RMB · HOLD MID", action: "SMOOTH / PEEK ZOOM", accent: true },
  { id: "page-open", keys: "CLICK / DBL-CLICK", action: "OPEN · RETURN TO GRID" },
  { id: "hold-hint", keys: "HOLD CLICK", action: "NAV HINT" },
  { id: "left-pan", keys: "LEFT DRAG", action: "2D PAN" },
  { id: "ctrl-zoom", keys: "CTRL + + − 0", action: "STEP ZOOM / RESET" },
  { id: "slide-nav", keys: "← · → · SPACE", action: "NEXT SLIDE" },
  { id: "mode-keys", keys: "G · P · T · N", action: "GRID · PAIRED · TEXT · THEME" }
];

const TOUCH_GESTURES = [
  { id: "pinch", keys: "PINCH", action: "ZOOM", accent: true },
  { id: "swipe-page", keys: "SWIPE \u2190/\u2192", action: "PREV / NEXT PAGE", accent: true },
  { id: "drag", keys: "DRAG", action: "PAN" },
  { id: "tap-open", keys: "TAP / DOUBLE-TAP", action: "OPEN \xB7 GRID" },
  { id: "hold-hint", keys: "HOLD", action: "HINT" }
];

const DEFAULT_STORAGE_KEY = "reader.controlsToastDismissed.v1";
const TOAST_STYLE_ID = "reader-controls-toast-style";

function getKeyboardKeycaps(mode = "static") {
  const row1 = [
    { label: "ESC", x: 500, y: 122, w: 62, h: 44 },
    { label: "+", x: 624, y: 122, w: 48, h: 44 },
    { label: "\u2212", x: 682, y: 122, w: 48, h: 44 },
    { label: "0", x: 740, y: 122, w: 48, h: 44 },
    { label: "?", x: 806, y: 122, w: 54, h: 44 }
  ];
  const row2 = mode === "full"
    ? [
        { label: "G", x: 518, y: 180, w: 52, h: 44 },
        { label: "L", x: 584, y: 180, w: 52, h: 44 },
        { label: "S", x: 650, y: 180, w: 52, h: 44 }
      ]
    : [
        { label: "G", x: 506, y: 180, w: 50, h: 44 },
        { label: "P", x: 568, y: 180, w: 50, h: 44 },
        { label: "T", x: 630, y: 180, w: 50, h: 44 },
        { label: "N", x: 692, y: 180, w: 50, h: 44 }
      ];
  const row3 = [
    { label: "CTRL", x: 500, y: 238, w: 82, h: 46, emphasized: true },
    { label: "SPACE", x: 594, y: 238, w: 136, h: 46 },
    { label: "\u2190", x: 742, y: 238, w: 54, h: 46 },
    { label: "\u2192", x: 806, y: 238, w: 54, h: 46 }
  ];
  return [...row1, ...row2, ...row3];
}

// --- Organic Hand-Drawn SVG Path Helpers (ZERO Straight Lines) ---

function seededRand(seed) {
  let s = (Math.imul(seed | 0, 1664525) + 1013904223) >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function sketchCurve(x1, y1, cx, cy, x2, y2, seed, wobble = 2.2) {
  const rand = seededRand(seed);
  const j = () => (rand() - 0.5) * 2 * wobble;
  const mx = 0.25 * x1 + 0.5 * cx + 0.25 * x2 + j();
  const my = 0.25 * y1 + 0.5 * cy + 0.25 * y2 + j();
  const c1x = 0.5 * (x1 + cx) + j();
  const c1y = 0.5 * (y1 + cy) + j();
  const c2x = 0.5 * (cx + x2) + j();
  const c2y = 0.5 * (cy + y2) + j();
  return `M ${(x1 + j() * 0.3).toFixed(1)} ${(y1 + j() * 0.3).toFixed(1)} Q ${c1x.toFixed(1)} ${c1y.toFixed(1)}, ${mx.toFixed(1)} ${my.toFixed(1)} Q ${c2x.toFixed(1)} ${c2y.toFixed(1)}, ${(x2 + j() * 0.3).toFixed(1)} ${(y2 + j() * 0.3).toFixed(1)}`;
}

function sketchRing(cx, cy, rx, ry, seed, wobble = 1.4) {
  const rand = seededRand(seed);
  const steps = 12;
  const pts = [];
  for (let i = 0; i <= steps + 1; i += 1) {
    const a = (i / steps) * Math.PI * 2 + 0.2;
    pts.push([
      cx + Math.cos(a) * (rx + (rand() - 0.5) * 2 * wobble),
      cy + Math.sin(a) * (ry + (rand() - 0.5) * 2 * wobble)
    ]);
  }
  let d = `M ${pts[0][0].toFixed(1)} ${pts[0][1].toFixed(1)}`;
  for (let i = 1; i < pts.length; i += 1) {
    const p0 = pts[i - 1];
    const p1 = pts[i];
    d += ` Q ${p0[0].toFixed(1)} ${p0[1].toFixed(1)}, ${((p0[0] + p1[0]) * 0.5).toFixed(1)} ${((p0[1] + p1[1]) * 0.5).toFixed(1)}`;
  }
  return d;
}

function sketchKeycapOutline(x, y, w, h, seed, wobble = 1.15) {
  const rand = seededRand(seed);
  const j = () => (rand() - 0.5) * 2 * wobble;
  const r = Math.min(8, w * 0.16, h * 0.2);
  const x0 = x;
  const y0 = y;
  const x1 = x + w;
  const y1 = y + h;
  return (
    `M ${(x0 + r).toFixed(1)} ${(y0 + j() * 0.5).toFixed(1)}` +
    ` Q ${((x0 + x1) * 0.5).toFixed(1)} ${(y0 + j()).toFixed(1)}, ${(x1 - r).toFixed(1)} ${(y0 + j() * 0.5).toFixed(1)}` +
    ` Q ${(x1 + j() * 0.4).toFixed(1)} ${(y0 + j() * 0.4).toFixed(1)}, ${(x1 + j() * 0.5).toFixed(1)} ${(y0 + r).toFixed(1)}` +
    ` Q ${(x1 + j()).toFixed(1)} ${((y0 + y1) * 0.5).toFixed(1)}, ${(x1 + j() * 0.5).toFixed(1)} ${(y1 - r).toFixed(1)}` +
    ` Q ${(x1 + j() * 0.4).toFixed(1)} ${(y1 + j() * 0.4).toFixed(1)}, ${(x1 - r).toFixed(1)} ${(y1 + j() * 0.5).toFixed(1)}` +
    ` Q ${((x0 + x1) * 0.5).toFixed(1)} ${(y1 + j()).toFixed(1)}, ${(x0 + r).toFixed(1)} ${(y1 + j() * 0.5).toFixed(1)}` +
    ` Q ${(x0 + j() * 0.4).toFixed(1)} ${(y1 + j() * 0.4).toFixed(1)}, ${(x0 + j() * 0.5).toFixed(1)} ${(y1 - r).toFixed(1)}` +
    ` Q ${(x0 + j()).toFixed(1)} ${((y0 + y1) * 0.5).toFixed(1)}, ${(x0 + j() * 0.5).toFixed(1)} ${(y0 + r).toFixed(1)}` +
    ` Q ${(x0 + j() * 0.4).toFixed(1)} ${(y0 + j() * 0.4).toFixed(1)}, ${(x0 + r).toFixed(1)} ${(y0 + j() * 0.5).toFixed(1)} Z`
  );
}

function sketchOrganicFrame(w, h, pad, seed) {
  const rand = seededRand(seed);
  const j = (s) => (rand() - 0.5) * 2 * s;
  const x0 = pad;
  const y0 = pad;
  const x1 = w - pad;
  const y1 = h - pad;
  const seg = (ax, ay, bx, by, steps) => {
    const dx = bx - ax;
    const dy = by - ay;
    const len = Math.max(1, Math.hypot(dx, dy));
    const nx = -dy / len;
    const ny = dx / len;
    let out = "";
    for (let i = 1; i <= steps; i += 1) {
      const t0 = (i - 0.5) / steps;
      const t1 = i / steps;
      const bow = j(2.6);
      const end = i === steps ? j(0.8) : j(1.2);
      out += ` Q ${(ax + dx * t0 + nx * bow).toFixed(1)} ${(ay + dy * t0 + ny * bow).toFixed(1)}, ${(ax + dx * t1 + nx * end).toFixed(1)} ${(ay + dy * t1 + ny * end).toFixed(1)}`;
    }
    return out;
  };
  return (
    `M ${(x0 + j(1)).toFixed(1)} ${(y0 + j(1)).toFixed(1)}` +
    seg(x0, y0, x1, y0, 9) +
    seg(x1, y0, x1, y1, 5) +
    seg(x1, y1, x0, y1, 9) +
    seg(x0, y1, x0, y0, 5) +
    " Z"
  );
}

function sketchWave(x1, y, x2, amp, seed) {
  const rand = seededRand(seed);
  const segs = 6;
  const step = (x2 - x1) / segs;
  let d = `M ${x1.toFixed(1)} ${y.toFixed(1)}`;
  for (let i = 0; i < segs; i += 1) {
    const cx = x1 + (i + 0.5) * step;
    const cy = y + (i % 2 === 0 ? -amp : amp) * (0.7 + rand() * 0.5);
    const ex = x1 + (i + 1) * step;
    const ey = y + (rand() - 0.5) * amp * 0.5;
    d += ` Q ${cx.toFixed(1)} ${cy.toFixed(1)}, ${ex.toFixed(1)} ${ey.toFixed(1)}`;
  }
  return d;
}

// --- 1-Bit Atkinson + Bayer 4x4 Dithering Engine ---

const BAYER_4X4 = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];

function bayer4(x, y) {
  return (BAYER_4X4[((y & 3) << 2) | (x & 3)] + 0.5) / 16;
}

function hash2d(x, y) {
  let n = Math.imul(x, 374761393) + Math.imul(y, 668265263);
  n = (n ^ (n >>> 13)) * 1274126177;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function renderDitheredControlsBitmap(w = 480, h = 195, mode = "static") {
  const lum = new Float32Array(w * h);
  const sx = 960 / w;
  const sy = 390 / h;
  const keycaps = getKeyboardKeycaps(mode);

  for (let y = 0; y < h; y += 1) {
    const py = y * sy;
    const row = y * w;
    for (let x = 0; x < w; x += 1) {
      const px = x * sx;

      const dMouseBg = Math.hypot((px - 246) / 138, (py - 208) / 136);
      const dKbBg = Math.hypot((px - 679) / 228, (py - 204) / 128);
      let val =
        Math.exp(-dMouseBg * dMouseBg * 1.1) * 0.14 +
        Math.exp(-dKbBg * dKbBg * 1.05) * 0.12;

      // 1. Organic Curling Mouse Cord
      if (py >= 22 && py <= 108) {
        const t = (108 - py) / 86;
        const cordX = 246 - Math.sin(t * 2.5) * 34 - t * t * 18;
        const dc = Math.abs(px - cordX);
        if (dc < 4.4) val = 0.76 - (dc / 4.4) * 0.58;
      }

      // 2. Sculpted Top-Down Ergonomic Mouse (cx=246, cy=208)
      const mx = (px - 246) / 63;
      const my = (py - 208) / 102;
      const taper = 1 + my * 0.14;
      const rMouse = Math.hypot(mx / taper, my);
      if (rMouse <= 1) {
        const domeZ = Math.sqrt(Math.max(0.02, 1 - rMouse * rMouse));
        const nx = (mx / taper) * 0.85;
        const ny = my * 0.7;
        const ndl = Math.max(0, -nx * 0.48 - ny * 0.42 + domeZ * 0.78);
        let mShade = 0.16 + ndl * 0.74;
        if (rMouse > 0.915) {
          mShade = 0.95;
        } else {
          const seamY = 192 + Math.cos(mx * 1.35) * 7.5;
          if (Math.abs(py - seamY) < 2.6) mShade = 0.04;
          if (py < seamY) {
            const splitX = 246 + Math.sin(py * 0.032) * 1.1;
            if (Math.abs(px - splitX) < 2.2) mShade = 0.04;
            if (px > splitX + 2.5 && rMouse < 0.89) mShade = Math.min(0.95, mShade + 0.13);
          }
          const wx = (px - 246) / 10.2;
          const wy = (py - 150) / 23.5;
          const wr = Math.hypot(wx, wy);
          if (wr < 1.24) {
            if (wr > 0.96) mShade = 0.04;
            else mShade = (Math.sin(py * 1.1) > 0 ? 0.92 : 0.22) * (1 - Math.abs(wx) * 0.35);
          }
        }
        val = mShade;
      }

      // 3. Sculpted Mechanical Keyboard Chassis
      const kbx = (px - 679) / 201;
      const kby = (py - 204) / 100;
      const trayD = Math.pow(Math.abs(kbx), 8) + Math.pow(Math.abs(kby), 8);
      if (trayD <= 1) {
        val = trayD > 0.88 ? 0.82 : trayD > 0.78 ? 0.16 : 0.24 + (1 - kby) * 0.1 - kbx * 0.05;
        for (let k = 0; k < keycaps.length; k += 1) {
          const kc = keycaps[k];
          if (px >= kc.x - 3 && px <= kc.x + kc.w + 3 && py >= kc.y - 3 && py <= kc.y + kc.h + 4) {
            if (px < kc.x || px > kc.x + kc.w || py < kc.y || py > kc.y + kc.h) {
              val = 0.03;
            } else {
              const u = (px - kc.x) / kc.w;
              const v = (py - kc.y) / kc.h;
              const edgeDist = Math.min(u, 1 - u, v, 1 - v);
              if (edgeDist < 0.07) val = 0.08;
              else if (edgeDist < 0.18) val = u < 0.5 || v < 0.5 ? 0.92 : 0.32;
              else {
                const dish = Math.hypot(u - 0.5, v - 0.5) * 0.2;
                val = (kc.emphasized ? 0.86 : 0.74) - dish + (1 - v) * 0.12;
              }
            }
            break;
          }
        }
      }

      const grain = (hash2d(x, y) - 0.5) * 0.038;
      lum[row + x] = Math.max(0, Math.min(1, val + grain));
    }
  }

  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y += 1) {
    const row = y * w;
    for (let x = 0; x < w; x += 1) {
      const idx = row + x;
      const oldVal = lum[idx];
      const thresh = 0.5 * 0.72 + bayer4(x, y) * 0.28;
      const bit = oldVal >= thresh ? 1 : 0;
      out[idx] = bit;
      const err = (oldVal - bit) / 8;
      if (x + 1 < w) lum[idx + 1] += err;
      if (x + 2 < w) lum[idx + 2] += err;
      if (y + 1 < h) {
        const r1 = row + w;
        if (x > 0) lum[r1 + x - 1] += err;
        lum[r1 + x] += err;
        if (x + 1 < w) lum[r1 + x + 1] += err;
      }
      if (y + 2 < h) lum[row + w * 2 + x] += err;
    }
  }
  return out;
}

function renderDitheredTouchBitmap(w = 220, h = 76) {
  const lum = new Float32Array(w * h);
  const asp = w / Math.max(1, h);
  for (let y = 0; y < h; y += 1) {
    const v = y / Math.max(1, h - 1);
    const row = y * w;
    for (let x = 0; x < w; x += 1) {
      const u = x / Math.max(1, w - 1);
      // Two expanding pinch touch ripples + subtle tap pulse
      const d1 = Math.hypot((u - 0.34) * asp, v - 0.58);
      const d2 = Math.hypot((u - 0.66) * asp, v - 0.42);
      let val = 0.07;
      for (const d of [d1, d2]) {
        if (d < 0.16) val = Math.max(val, 0.88 - d * 2.2);
        else if (d < 0.54) {
          const ring = Math.sin(d * 34);
          if (ring > 0.52) val = Math.max(val, 0.74 * (1 - d * 1.35));
        }
      }
      lum[row + x] = Math.max(0, Math.min(1, val + (hash2d(x, y) - 0.5) * 0.045));
    }
  }
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y += 1) {
    const row = y * w;
    for (let x = 0; x < w; x += 1) {
      const idx = row + x;
      const oldVal = lum[idx];
      const bit = oldVal >= 0.5 * 0.7 + bayer4(x, y) * 0.3 ? 1 : 0;
      out[idx] = bit;
      const err = (oldVal - bit) / 8;
      if (x + 1 < w) lum[idx + 1] += err;
      if (x + 2 < w) lum[idx + 2] += err;
      if (y + 1 < h) {
        const r1 = row + w;
        if (x > 0) lum[r1 + x - 1] += err;
        lum[r1 + x] += err;
        if (x + 1 < w) lum[r1 + x + 1] += err;
      }
    }
  }
  return out;
}

function buildControlsCalloutSvg(mode = "static") {
  const keycaps = getKeyboardKeycaps(mode);
  const midAction = mode === "full" ? "GRID \xB7 LASER \xB7 SIDEBAR" : "GRID \xB7 PAIRED \xB7 TEXT \xB7 THEME";
  const midLabel = mode === "full" ? "G \xB7 L \xB7 S" : "G \xB7 P \xB7 T \xB7 N";
  const midSourceX = mode === "full" ? 570 : 592;

  const kbChassis = sketchKeycapOutline(478, 104, 402, 200, 307, 2.2);
  const drawnKeycapsSvg = keycaps
    .map((kc, idx) => {
      const outer = sketchKeycapOutline(kc.x, kc.y, kc.w, kc.h, 500 + idx * 29, 1.15);
      const inner = sketchKeycapOutline(kc.x + 4, kc.y + 3, kc.w - 8, kc.h - 9, 700 + idx * 31, 0.75);
      const cx = kc.x + kc.w * 0.5;
      const cy = kc.y + kc.h * 0.5 + 4;
      const fs = kc.label.length >= 4 ? 11.5 : kc.label.length === 3 ? 12 : 15;
      return `
        <g class="ct-keycap" data-key="${kc.label}">
          <path d="${outer}" fill="var(--_bg)" fill-opacity="0.34" stroke="var(--_ink)" stroke-width="${kc.emphasized ? 2.2 : 1.7}"/>
          <path d="${inner}" fill="var(--_ink)" fill-opacity="0.9" stroke="var(--_bg)" stroke-width="1"/>
          <text x="${cx.toFixed(1)}" y="${cy.toFixed(1)}" text-anchor="middle" font-size="${fs}" class="ct-key-legend">${kc.label}</text>
        </g>`;
    })
    .join("");

  // Converging combo traces: Right Button + Scroll Wheel -> LENS ZOOM (ZERO red dots on mouse!)
  const rmbToZoom = sketchCurve(286, 144, 344, 94, 412, 62, 11, 2.4);
  const wheelToZoom = sketchCurve(250, 130, 312, 68, 412, 62, 23, 2.4);
  const zoomNode = sketchRing(412, 62, 6.4, 6.0, 31, 1.1);

  // Converging keyboard zoom traces: CTRL + (+ / - / 0) -> STEP ZOOM / RESET
  const ctrlToStep = sketchCurve(534, 238, 456, 108, 708, 62, 41, 2.8);
  const plusToStep = sketchCurve(648, 122, 668, 84, 708, 62, 53, 2.0);
  const zeroToStep = sketchCurve(764, 122, 744, 84, 708, 62, 67, 2.0);
  const stepNode = sketchRing(708, 62, 6.0, 5.8, 79, 1.1);

  // Left-side organic curved traces from Left Button & Scroll Wheel
  const openPageTrace = sketchCurve(208, 118, 174, 64, 148, 54, 83, 2.2);
  const holdHintTrace = sketchCurve(194, 152, 162, 136, 148, 136, 87, 2.0);
  const lmbToPan = sketchCurve(192, 178, 162, 206, 148, 212, 89, 2.0);
  const wheelToGlide = sketchCurve(242, 174, 184, 266, 148, 294, 101, 2.3);

  // Converging slide-advance traces: SPACE + arrows -> NEXT SLIDE
  const spaceToSlide = sketchCurve(662, 284, 692, 332, 754, 338, 113, 2.1);
  const arrowsToSlide = sketchCurve(800, 284, 794, 330, 754, 338, 127, 2.1);
  const slideNode = sketchRing(754, 338, 5.6, 5.4, 139, 1.0);

  // Mode keys trace (G/P/T/N or G/L/S)
  const modeToLabel = sketchCurve(midSourceX, 224, 514, 310, 474, 338, 151, 2.3);

  // Help / Close key trace
  const helpTrace = sketchCurve(833, 122, 858, 86, 884, 74, 173, 1.6);

  // Sculpted SVG highlight shapes matching the dithered mouse (cx=246, cy=208, rx=63, ry=102, seam~192, wheel cx=246 cy=150)
  const lmbPath = "M 244 108 C 216 108, 190 132, 185 186 C 204 191, 224 196, 244 197 L 244 176 C 236 173, 234 162, 234 150 C 234 138, 236 127, 244 124 Z";
  const rmbPath = "M 248 108 C 276 108, 302 132, 307 186 C 288 191, 268 196, 248 197 L 248 176 C 256 173, 258 162, 258 150 C 258 138, 256 127, 248 124 Z";
  const mmbPath = "M 246 127 C 252.5 127, 256 136, 256 150 C 256 164, 252.5 173, 246 173 C 239.5 173, 236 164, 236 150 C 236 136, 239.5 127, 246 127 Z";
  const wheelUpPath = "M 239 122 Q 246 113, 253 122";
  const wheelDownPath = "M 239 178 Q 246 187, 253 178";
  // Hidden-in-plain-sight secret tilt corner tucked on the lower-right rim of the mouse silhouette
  const secretCornerArc = sketchCurve(282, 294, 302, 286, 308, 264, 913, 0.9);
  const secretCornerTick = sketchCurve(290, 282, 297, 279, 300, 270, 919, 0.6);

  return `
    <svg class="ct-svg-overlay" viewBox="0 0 960 390" role="img" aria-label="Mouse and Keyboard Controls Diagram">
      <defs>
        <filter id="ct-ink-wobble" x="-6%" y="-6%" width="112%" height="112%">
          <feTurbulence type="fractalNoise" baseFrequency="0.032" numOctaves="2" seed="19" result="n"/>
          <feDisplacementMap in="SourceGraphic" in2="n" scale="1.4" xChannelSelector="R" yChannelSelector="G"/>
        </filter>
      </defs>

      <g filter="url(#ct-ink-wobble)" stroke-linecap="round" stroke-linejoin="round" fill="none">
        <!-- Live Mouse Button / Wheel Red Highlight Overlays -->
        <g class="ct-mouse-highlights">
          <path class="ct-mouse-part" data-mouse="lmb" d="${lmbPath}"/>
          <path class="ct-mouse-part" data-mouse="rmb" d="${rmbPath}"/>
          <path class="ct-mouse-part" data-mouse="mmb" d="${mmbPath}"/>
          <path class="ct-mouse-part ct-mouse-wheel-dir" data-mouse="wheel-up" d="${wheelUpPath}"/>
          <path class="ct-mouse-part ct-mouse-wheel-dir" data-mouse="wheel-down" d="${wheelDownPath}"/>
        </g>

        <!-- Hidden Corner Tilt-Mode Trigger on the Mouse Drawing -->
        <g class="ct-tilt-secret" data-action="toggle-tilt" role="button" tabindex="0" aria-label="Toggle Phone Tilt Mode">
          <circle cx="297" cy="281" r="20" fill="transparent" stroke="none"/>
          <path class="ct-tilt-mark" d="${secretCornerArc}" stroke-width="1.6"/>
          <path class="ct-tilt-mark" d="${secretCornerTick}" stroke-width="1.3"/>
          <circle class="ct-tilt-dot" cx="297" cy="281" r="2.2"/>
        </g>

        <path d="${kbChassis}" fill="none" stroke="var(--_ink)" stroke-width="1.8" opacity="0.72"/>
        ${drawnKeycapsSvg}

        <!-- COMBO 1: HOLD RMB / CTRL + WHEEL -> LENS ZOOM & DBL-RMB · HOLD MID -> SMOOTH / PEEK ZOOM -->
        <g class="ct-combo" data-combo="rmb-zoom">
          <path d="${rmbToZoom}" stroke="var(--_ink)" stroke-width="2.2"/>
          <path d="${wheelToZoom}" stroke="var(--_ink)" stroke-width="2.1" stroke-dasharray="6 3"/>
          <path d="${zoomNode}" fill="var(--_bg)" stroke="var(--_accent)" stroke-width="2.4"/>
          <text x="412" y="18" text-anchor="middle" class="ct-lbl-accent">SMOOTH / PEEK ZOOM</text>
          <text x="412" y="34" text-anchor="middle" class="ct-sub">HOLD RMB / CTRL + WHEEL</text>
          <text x="412" y="48" text-anchor="middle" class="ct-sub">DBL-RMB \xB7 HOLD MID</text>
        </g>

        <!-- COMBO 2: CTRL + + - 0 -> STEP ZOOM / RESET -->
        <g class="ct-combo" data-combo="ctrl-zoom">
          <path d="${ctrlToStep}" stroke="var(--_ink)" stroke-width="1.9" opacity="0.9"/>
          <path d="${plusToStep}" stroke="var(--_ink)" stroke-width="1.8" opacity="0.86"/>
          <path d="${zeroToStep}" stroke="var(--_ink)" stroke-width="1.8" opacity="0.86"/>
          <path d="${stepNode}" fill="var(--_bg)" stroke="var(--_ink)" stroke-width="2.1"/>
          <text x="708" y="25" text-anchor="middle" class="ct-lbl">STEP ZOOM / RESET</text>
          <text x="708" y="43" text-anchor="middle" class="ct-sub">CTRL + + \u2212 0</text>
        </g>

        <!-- CALLOUT 3: CLICK / DBL-CLICK -> OPEN · RETURN TO GRID -->
        <g class="ct-combo" data-combo="page-open">
          <path d="${openPageTrace}" stroke="var(--_ink)" stroke-width="2.0"/>
          <text x="10" y="38" text-anchor="start" class="ct-lbl">OPEN \xB7 GRID</text>
          <text x="10" y="54" text-anchor="start" class="ct-sub">CLICK / DBL-CLICK</text>
          <text x="10" y="68" text-anchor="start" class="ct-sub">RETURN TO GRID</text>
        </g>

        <!-- CALLOUT 4: HOLD CLICK -> NAV HINT -->
        <g class="ct-combo" data-combo="hold-hint">
          <path d="${holdHintTrace}" stroke="var(--_ink)" stroke-width="1.7" stroke-dasharray="4 3"/>
          <text x="10" y="130" text-anchor="start" class="ct-lbl">NAV HINT</text>
          <text x="10" y="146" text-anchor="start" class="ct-sub">HOLD CLICK</text>
        </g>

        <!-- CALLOUT 5: LEFT DRAG -> 2D PAN -->
        <g class="ct-combo" data-combo="left-pan">
          <path d="${lmbToPan}" stroke="var(--_ink)" stroke-width="2.0"/>
          <text x="10" y="206" text-anchor="start" class="ct-lbl">2D PAN</text>
          <text x="10" y="222" text-anchor="start" class="ct-sub">LEFT DRAG</text>
        </g>

        <!-- CALLOUT 6: WHEEL -> GLIDE / SCROLL -->
        <g class="ct-combo" data-combo="wheel-glide">
          <path d="${wheelToGlide}" stroke="var(--_ink)" stroke-width="1.9" stroke-dasharray="5 3"/>
          <text x="10" y="286" text-anchor="start" class="ct-lbl">GLIDE / SCROLL</text>
          <text x="10" y="302" text-anchor="start" class="ct-sub">WHEEL</text>
        </g>

        <!-- COMBO 7: <- / -> / SPACE -> NEXT SLIDE -->
        <g class="ct-combo" data-combo="slide-nav">
          <path d="${spaceToSlide}" stroke="var(--_ink)" stroke-width="1.9"/>
          <path d="${arrowsToSlide}" stroke="var(--_ink)" stroke-width="1.9"/>
          <path d="${slideNode}" fill="var(--_bg)" stroke="var(--_ink)" stroke-width="2.1"/>
          <text x="754" y="364" text-anchor="middle" class="ct-lbl">NEXT SLIDE</text>
          <text x="754" y="381" text-anchor="middle" class="ct-sub">\u2190 \xB7 \u2192 \xB7 SPACE</text>
        </g>

        <!-- CALLOUT 8: MODE KEYS -->
        <g class="ct-combo" data-combo="mode-keys">
          <path d="${modeToLabel}" stroke="var(--_ink)" stroke-width="1.8" opacity="0.9"/>
          <path d="${sketchRing(474, 338, 5.0, 5.0, 241, 0.9)}" fill="var(--_bg)" stroke="var(--_ink)" stroke-width="1.9"/>
          <text x="474" y="364" text-anchor="middle" class="ct-lbl">${midAction}</text>
          <text x="474" y="381" text-anchor="middle" class="ct-sub">${midLabel}</text>
        </g>

        <!-- CALLOUT 9: ? / ESC -->
        <g class="ct-combo" data-combo="help-key">
          <path d="${helpTrace}" stroke="var(--_ink)" stroke-width="1.5" opacity="0.72" stroke-dasharray="4 3"/>
          <text x="944" y="64" text-anchor="end" class="ct-sub">? MANUAL</text>
          <text x="944" y="79" text-anchor="end" class="ct-sub">ESC CLOSE</text>
        </g>
      </g>
    </svg>`;
}

function ensureToastStyles() {
  if (typeof document === "undefined" || document.getElementById(TOAST_STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = TOAST_STYLE_ID;
  style.textContent = `
.ct-toast {
  --_bg: var(--bg, var(--brut-bg, #0D0D0C));
  --_surface: var(--paper, var(--brut-surface, #161513));
  --_ink: var(--ink, var(--brut-ink, #EAE5D8));
  --_muted: var(--muted, var(--brut-muted, #9C968A));
  --_accent: var(--accent, var(--brut-accent, #D63B2F));
  position: fixed;
  inset: 0;
  z-index: 900;
  display: flex;
  align-items: center;
  justify-content: center;
  padding:
    max(12px, env(safe-area-inset-top))
    max(12px, env(safe-area-inset-right))
    max(12px, env(safe-area-inset-bottom))
    max(12px, env(safe-area-inset-left));
  background: rgba(8, 8, 8, 0.74);
  backdrop-filter: blur(2px);
  opacity: 0;
  pointer-events: none;
  transition: opacity 220ms ease;
  font-family: "Courier New", Courier, ui-monospace, "SFMono-Regular", Menlo, monospace;
  color: var(--_ink);
  box-sizing: border-box;
}
.ct-toast.is-open {
  opacity: 1;
  pointer-events: auto;
}
body:not(.on-cover) .ct-toast {
  background: rgba(8, 8, 8, 0.22);
  backdrop-filter: none;
}
.ct-toast *, .ct-toast *::before, .ct-toast *::after { box-sizing: border-box; }

.ct-card {
  position: relative;
  width: min(94vw, 1080px);
  max-width: 100%;
  max-height: 88vh;
  max-height: 88dvh;
  overflow-y: auto;
  overflow-x: hidden;
  -webkit-overflow-scrolling: touch;
  touch-action: manipulation;
  scrollbar-width: thin;
  scrollbar-color: var(--_muted) transparent;
  background: var(--_bg);
  padding: 26px 32px 22px;
  transform: scale(0.96);
  transition: transform 260ms cubic-bezier(0.22, 1, 0.36, 1);
  clip-path: polygon(
    0.4% 1.2%, 24% 0.3%, 53% 0.9%, 81% 0.4%, 99.5% 1.3%,
    99.8% 36%, 99.3% 72%, 99.7% 98.6%,
    76% 99.5%, 45% 98.8%, 18% 99.6%, 0.4% 98.6%,
    0.1% 63%, 0.6% 28%
  );
  box-shadow: 0 18px 48px rgba(0, 0, 0, 0.68);
}
.ct-card::-webkit-scrollbar { width: 6px; }
.ct-card::-webkit-scrollbar-track { background: transparent; }
.ct-card::-webkit-scrollbar-thumb { background: var(--_muted); border-radius: 99px; }
.ct-toast.is-open .ct-card { transform: scale(1); }

.ct-frame-svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
  z-index: 3;
}

.ct-head {
  position: relative;
  z-index: 4;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 12px;
}
.ct-title-group {
  display: flex;
  align-items: baseline;
  flex-wrap: wrap;
  gap: 12px;
  min-width: 0;
}
.ct-kicker {
  font-size: 13px;
  font-weight: 900;
  letter-spacing: 0.15em;
  text-transform: uppercase;
  color: var(--_accent);
}
.ct-hint {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: var(--_muted);
  text-transform: uppercase;
}

.ct-dismiss {
  min-height: 44px;
  min-width: 44px;
  padding: 8px 18px;
  border: none;
  background: var(--_accent);
  color: #F2EEE4;
  font-family: inherit;
  font-size: 12px;
  font-weight: 900;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  cursor: pointer;
  border-radius: 56% 44% 52% 48% / 44% 56% 44% 56%;
  transform: rotate(-1deg);
  transition: transform 90ms ease, filter 90ms ease;
  flex-shrink: 0;
}
.ct-dismiss:hover { transform: rotate(0.6deg) scale(1.04); filter: brightness(1.08); }

.ct-stage {
  position: relative;
  z-index: 2;
  width: 100%;
  aspect-ratio: 960 / 390;
  overflow: hidden;
}
.ct-canvas {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  display: block;
  image-rendering: pixelated;
}
.ct-svg-overlay {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  display: block;
  overflow: visible;
}
.ct-key-legend {
  fill: var(--_bg);
  stroke: none;
  font-weight: 900;
  letter-spacing: 0.04em;
}
.ct-lbl {
  fill: var(--_ink);
  stroke: none;
  font-size: 14px;
  font-weight: 900;
  letter-spacing: 0.08em;
}
.ct-lbl-accent {
  fill: var(--_accent);
  stroke: none;
  font-size: 15px;
  font-weight: 900;
  letter-spacing: 0.09em;
}
.ct-sub {
  fill: var(--_muted);
  stroke: none;
  font-size: 11px;
  font-weight: 800;
  letter-spacing: 0.06em;
}

/* Live Red Active States for Pressed Keys, Mouse Buttons & Combos */
.ct-keycap {
  transition: transform 70ms ease;
  transform-box: fill-box;
  transform-origin: center;
}
.ct-keycap.is-active {
  transform: translateY(2px) scale(0.96);
}
.ct-keycap.is-active path:first-of-type {
  stroke: var(--_accent);
  stroke-width: 2.8;
  fill: var(--_accent);
  fill-opacity: 0.28;
}
.ct-keycap.is-active path:last-of-type {
  fill: var(--_accent);
  fill-opacity: 1;
  stroke: #F5F1E6;
}
.ct-keycap.is-active .ct-key-legend {
  fill: #F5F1E6;
}
.ct-mouse-part {
  fill: var(--_accent);
  fill-opacity: 0;
  stroke: var(--_accent);
  stroke-width: 2.2;
  opacity: 0;
  transition: opacity 75ms ease, fill-opacity 75ms ease;
  pointer-events: none;
}
.ct-mouse-part.is-active {
  opacity: 1;
  fill-opacity: 0.78;
}
.ct-mouse-wheel-dir {
  fill: none;
  stroke-width: 2.8;
}
.ct-mouse-wheel-dir.is-active {
  fill: none;
  opacity: 1;
}
.ct-combo.is-active path {
  stroke: var(--_accent);
  stroke-width: 2.8;
  opacity: 1;
}
.ct-combo.is-active .ct-lbl,
.ct-combo.is-active .ct-sub {
  fill: var(--_accent);
}

/* Hidden Corner Tilt-Mode Trigger inside Mouse Diagram & Mobile Touch Diagram */
.ct-tilt-secret {
  cursor: pointer;
  outline: none;
}
.ct-tilt-secret .ct-tilt-mark {
  stroke: var(--_ink);
  opacity: 0.24;
  transition: opacity 160ms ease, stroke 160ms ease;
}
.ct-tilt-secret .ct-tilt-dot {
  fill: var(--_ink);
  opacity: 0.28;
  transition: opacity 160ms ease, fill 160ms ease, r 160ms ease;
}
.ct-tilt-secret:hover .ct-tilt-mark,
.ct-tilt-secret:focus-visible .ct-tilt-mark {
  opacity: 0.72;
  stroke: var(--_accent);
}
.ct-tilt-secret:hover .ct-tilt-dot,
.ct-tilt-secret:focus-visible .ct-tilt-dot {
  opacity: 0.85;
  fill: var(--_accent);
}
.ct-tilt-secret.is-on .ct-tilt-mark {
  opacity: 1;
  stroke: var(--_accent);
}
.ct-tilt-secret.is-on .ct-tilt-dot {
  opacity: 1;
  fill: var(--_accent);
}

.ct-tilt-whisper {
  font-size: 10px;
  font-weight: 900;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--_accent);
  opacity: 0;
  transition: opacity 180ms ease;
  white-space: nowrap;
}
.ct-tilt-whisper.is-visible {
  opacity: 1;
}

.ct-tilt-secret-btn {
  position: absolute;
  right: 4px;
  bottom: 4px;
  z-index: 5;
  width: 34px;
  height: 34px;
  padding: 0;
  border: none;
  background: transparent;
  color: var(--_ink);
  opacity: 0.34;
  cursor: pointer;
  display: inline-flex;
  align-items: flex-end;
  justify-content: flex-end;
  transition: opacity 160ms ease, color 160ms ease, transform 140ms ease;
}
.ct-tilt-secret-btn:hover,
.ct-tilt-secret-btn:focus-visible {
  opacity: 0.82;
  color: var(--_accent);
}
.ct-tilt-secret-btn.is-on {
  opacity: 1;
  color: var(--_accent);
}
.ct-tilt-secret-btn.is-beat,
.ct-tilt-secret.is-beat .ct-tilt-dot {
  opacity: 0.92;
  transform: scale(1.14);
}
.ct-tilt-secret-btn svg {
  width: 22px;
  height: 22px;
  display: block;
}

/* Compact Touch / Phone Strip visible on desktop below mouse+keyboard diagram */
.ct-desktop-touch-strip {
  position: relative;
  z-index: 4;
  margin-top: 10px;
  padding-top: 8px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: center;
  gap: 8px 18px;
  font-size: 11px;
  font-weight: 800;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--_muted);
}
.ct-desktop-touch-strip strong {
  color: var(--_accent);
  margin-right: 4px;
}
.ct-touch-chip {
  white-space: nowrap;
}
.ct-touch-chip b { color: var(--_ink); }

.ct-wave-sep {
  display: block;
  width: 100%;
  height: 10px;
  margin: 2px 0;
}

/* Mobile Single-Column Touch / Phone Manual (<= 720px) with Animated White-Gloved Hands */
.ct-mobile-body {
  display: none;
  position: relative;
  z-index: 4;
  flex-direction: column;
  gap: 10px;
  width: 100%;
}
.ct-mobile-canvas-wrap {
  position: relative;
  width: 100%;
  height: 152px;
  overflow: hidden;
  border-radius: 14px 22px 12px 24px / 18px 12px 20px 14px;
  background: color-mix(in srgb, var(--_surface) 92%, var(--_bg));
}
.ct-mobile-canvas {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  display: block;
  opacity: 0.28;
  image-rendering: pixelated;
  pointer-events: none;
}
.ct-mobile-anim-stage {
  position: relative;
  z-index: 2;
  width: 100%;
  height: 100%;
}
.ct-hand-scene {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  opacity: 0;
  transform: scale(0.96);
  transition: opacity 260ms ease, transform 260ms cubic-bezier(0.22, 1, 0.36, 1);
  pointer-events: none;
}
.ct-hand-scene.is-active {
  opacity: 1;
  transform: scale(1);
}
.ct-mobile-anim-caption {
  position: absolute;
  left: 10px;
  bottom: 8px;
  z-index: 3;
  font-size: 10px;
  font-weight: 900;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--_accent);
  pointer-events: none;
}
.ct-mobile-anim-dots {
  position: absolute;
  left: 10px;
  top: 8px;
  z-index: 3;
  display: flex;
  gap: 5px;
  pointer-events: none;
}
.ct-mobile-anim-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--_muted);
  opacity: 0.4;
  transition: opacity 180ms ease, background 180ms ease, transform 180ms ease;
}
.ct-mobile-anim-dot.is-active {
  background: var(--_accent);
  opacity: 1;
  transform: scale(1.28);
}

/* Hand Gesture Keyframe Animations */
.ct-hand-scene.is-active .ct-anim-pinch-l { animation: ct-pinch-l 2.2s ease-in-out infinite; }
.ct-hand-scene.is-active .ct-anim-pinch-r { animation: ct-pinch-r 2.2s ease-in-out infinite; }
.ct-hand-scene.is-active .ct-anim-pinch-page { animation: ct-pinch-page 2.2s ease-in-out infinite; transform-box: fill-box; transform-origin: center; }
@keyframes ct-pinch-l {
  0%, 100% { transform: translate(8px, 6px) rotate(-14deg); }
  50% { transform: translate(-22px, -12px) rotate(-22deg); }
}
@keyframes ct-pinch-r {
  0%, 100% { transform: translate(-8px, -6px) rotate(14deg); }
  50% { transform: translate(22px, 12px) rotate(22deg); }
}
@keyframes ct-pinch-page {
  0%, 100% { transform: scale(0.84); }
  50% { transform: scale(1.16); }
}

.ct-hand-scene.is-active .ct-anim-swipe-hand { animation: ct-swipe-hand 2.1s cubic-bezier(0.35, 0, 0.25, 1) infinite; }
.ct-hand-scene.is-active .ct-anim-swipe-page { animation: ct-swipe-page 2.1s cubic-bezier(0.35, 0, 0.25, 1) infinite; }
@keyframes ct-swipe-hand {
  0% { transform: translate(38px, 6px) rotate(-8deg); opacity: 0.2; }
  18% { transform: translate(34px, 0px) rotate(-4deg); opacity: 1; }
  72% { transform: translate(-44px, -2px) rotate(-16deg); opacity: 1; }
  100% { transform: translate(-52px, 8px) rotate(-18deg); opacity: 0; }
}
@keyframes ct-swipe-page {
  0%, 18% { transform: translateX(0px) rotate(0deg); opacity: 1; }
  74% { transform: translateX(-56px) rotate(-4deg); opacity: 0.25; }
  75% { transform: translateX(46px) rotate(3deg); opacity: 0; }
  100% { transform: translateX(0px) rotate(0deg); opacity: 1; }
}

.ct-hand-scene.is-active .ct-anim-drag-hand { animation: ct-drag-hand 2.4s ease-in-out infinite; }
.ct-hand-scene.is-active .ct-anim-drag-grid { animation: ct-drag-grid 2.4s ease-in-out infinite; }
@keyframes ct-drag-hand {
  0%, 100% { transform: translate(-18px, -8px); }
  35% { transform: translate(20px, -10px); }
  70% { transform: translate(12px, 12px); }
}
@keyframes ct-drag-grid {
  0%, 100% { transform: translate(-10px, -5px); }
  35% { transform: translate(12px, -6px); }
  70% { transform: translate(7px, 7px); }
}

.ct-hand-scene.is-active .ct-anim-tap-hand { animation: ct-tap-hand 2.2s ease-in-out infinite; }
.ct-hand-scene.is-active .ct-anim-tap-ring { animation: ct-tap-ring 2.2s ease-out infinite; transform-box: fill-box; transform-origin: center; }
.ct-hand-scene.is-active .ct-anim-tap-sheet { animation: ct-tap-sheet 2.2s ease-in-out infinite; transform-box: fill-box; transform-origin: center; }
@keyframes ct-tap-hand {
  0%, 100% { transform: translate(0, 0) scale(1); }
  22% { transform: translate(-2px, 8px) scale(0.94); }
  36% { transform: translate(0, 0) scale(1); }
  52% { transform: translate(-2px, 8px) scale(0.94); }
  68% { transform: translate(0, 0) scale(1); }
}
@keyframes ct-tap-ring {
  0%, 16% { opacity: 0; transform: scale(0.4); }
  24% { opacity: 1; transform: scale(0.8); }
  44% { opacity: 0; transform: scale(1.65); }
  48% { opacity: 0; transform: scale(0.4); }
  54% { opacity: 1; transform: scale(0.85); }
  78%, 100% { opacity: 0; transform: scale(1.85); }
}
@keyframes ct-tap-sheet {
  0%, 24% { transform: scale(0.88); }
  45%, 64% { transform: scale(1.12); }
  85%, 100% { transform: scale(0.88); }
}

.ct-hand-scene.is-active .ct-anim-hold-hand { animation: ct-hold-hand 2.4s ease-in-out infinite; }
.ct-hand-scene.is-active .ct-anim-hold-ring { animation: ct-hold-ring 2.4s ease-out infinite; }
.ct-hand-scene.is-active .ct-anim-hold-tip { animation: ct-hold-tip 2.4s ease-in-out infinite; }
@keyframes ct-hold-hand {
  0%, 100% { transform: translate(0, -6px); }
  18%, 78% { transform: translate(0, 4px) scale(0.95); }
}
@keyframes ct-hold-ring {
  0%, 14% { stroke-dashoffset: 88; opacity: 0.2; }
  72% { stroke-dashoffset: 0; opacity: 1; }
  90%, 100% { stroke-dashoffset: 0; opacity: 0; }
}
@keyframes ct-hold-tip {
  0%, 48% { opacity: 0; transform: translateY(6px); }
  62%, 86% { opacity: 1; transform: translateY(0); }
  100% { opacity: 0; transform: translateY(-2px); }
}

.ct-mobile-section-lbl {
  font-size: 10.5px;
  font-weight: 900;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--_accent);
}
.ct-mobile-list {
  display: flex;
  flex-direction: column;
  gap: 4px;
  width: 100%;
}
.ct-mobile-row {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 10px;
  padding: 6px 6px;
  width: 100%;
  min-width: 0;
  border-radius: 6px;
  cursor: pointer;
  transition: background 180ms ease, color 180ms ease;
}
.ct-mobile-row.is-live-demo {
  background: color-mix(in srgb, var(--_accent) 16%, transparent);
}
.ct-mobile-row.is-live-demo .ct-mobile-keys,
.ct-mobile-row.is-live-demo .ct-mobile-act {
  color: var(--_accent);
}
.ct-mobile-keys {
  font-size: 12px;
  font-weight: 900;
  letter-spacing: 0.08em;
  color: var(--_ink);
  flex-shrink: 0;
}
.ct-mobile-row.is-accent .ct-mobile-keys { color: var(--_accent); }
.ct-mobile-act {
  font-size: 11.5px;
  font-weight: 800;
  letter-spacing: 0.06em;
  color: var(--_muted);
  text-align: right;
  overflow-wrap: anywhere;
}
.ct-mobile-kb-note {
  font-size: 10.5px;
  font-weight: 700;
  line-height: 1.5;
  letter-spacing: 0.05em;
  color: var(--_muted);
  padding-top: 2px;
}

@media (max-width: 720px) {
  .ct-card {
    width: min(94vw, 520px);
    padding: 16px 16px 18px;
  }
  .ct-stage,
  .ct-desktop-touch-strip,
  .ct-hint {
    display: none;
  }
  .ct-mobile-body { display: flex; }
  .ct-kicker { font-size: 12px; letter-spacing: 0.12em; }
  .ct-dismiss { padding: 8px 14px; font-size: 11px; }
}
@media (max-width: 400px) {
  .ct-card { width: 94vw; padding: 14px 12px 16px; }
  .ct-dismiss-esc { display: none; }
}

/* Subtle floating '?' trigger button when overlay is closed */
.ct-fab {
  --_bg: var(--bg, var(--brut-bg, #0D0D0C));
  --_ink: var(--ink, var(--brut-ink, #EAE5D8));
  --_accent: var(--accent, var(--brut-accent, #D63B2F));
  position: fixed;
  bottom: var(--dock-b, max(14px, env(safe-area-inset-bottom)));
  right: max(14px, env(safe-area-inset-right));
  z-index: 890;
  width: 42px;
  height: 42px;
  border: none;
  background: var(--_bg);
  color: var(--_ink);
  font-family: "Courier New", Courier, ui-monospace, monospace;
  font-size: 15px;
  font-weight: 900;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border-radius: 53% 47% 58% 42% / 46% 55% 45% 54%;
  filter: drop-shadow(2px 3px 0 rgba(0, 0, 0, 0.45));
  opacity: 0.78;
  touch-action: manipulation;
  user-select: none;
  -webkit-user-select: none;
  -webkit-touch-callout: none;
  transition: opacity 140ms ease, transform 120ms ease, background 160ms ease, color 160ms ease, width 160ms ease;
}
.ct-fab:hover { opacity: 1; transform: rotate(-4deg) scale(1.06); color: var(--_accent); }
.ct-fab.is-hidden { opacity: 0; pointer-events: none; transform: scale(0.8); }
body.on-cover .ct-fab { display: none !important; }
.ct-fab.is-recenter {
  width: auto;
  min-width: 44px;
  height: 44px;
  padding: 0 14px;
  gap: 7px;
  border-radius: 220px 18px 230px 20px / 20px 225px 18px 215px;
  border: 2px solid var(--_accent);
  background: var(--_bg);
  color: var(--_ink);
  font-size: 11px;
  font-weight: 900;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  opacity: 0.96;
}
.ct-fab.is-recenter:hover {
  transform: scale(1.03);
  color: var(--_accent);
}
.ct-fab.is-recenter.is-recentered {
  background: var(--_accent);
  color: #F5F1E6;
  transform: scale(0.95);
}
.ct-fab.is-recenter.is-holding {
  background: color-mix(in srgb, var(--_accent) 72%, var(--_bg));
  color: #F5F1E6;
  transform: scale(0.92);
  transition: transform 520ms cubic-bezier(0.22, 1, 0.36, 1), background 520ms linear;
}
@media (max-width: 768px), (max-height: 500px) and (pointer: coarse) {
  .ct-fab {
    right: max(12px, env(safe-area-inset-right));
    width: 44px;
    height: 44px;
    opacity: 0.94;
  }
}
@media (max-width: 720px), (pointer: coarse) {
  .ct-fab.is-recenter {
    width: 44px;
    height: 44px;
    padding: 0;
    border-radius: 53% 47% 58% 42% / 46% 55% 45% 54%;
  }
  .ct-fab.is-recenter .ct-fab-label {
    display: none;
  }
  .ct-fab.is-recenter .ct-fab-icon {
    width: 20px;
    height: 20px;
  }
}
.ct-fab-ring {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
}
.ct-fab-icon {
  width: 15px;
  height: 15px;
  flex: 0 0 auto;
  display: block;
}
`;
  document.head.appendChild(style);
}

function parseCssColor(raw, fallback) {
  const s = raw.trim();
  if (s.startsWith("#")) {
    const hex = s.slice(1);
    if (hex.length === 3) {
      return [
        parseInt(hex[0] + hex[0], 16),
        parseInt(hex[1] + hex[1], 16),
        parseInt(hex[2] + hex[2], 16)
      ];
    }
    if (hex.length === 6) {
      return [
        parseInt(hex.slice(0, 2), 16),
        parseInt(hex.slice(2, 4), 16),
        parseInt(hex.slice(4, 6), 16)
      ];
    }
  }
  const m = s.match(/rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/i);
  if (m) return [Number(m[1]), Number(m[2]), Number(m[3])];
  return fallback;
}

function paintBitmapToCanvas(canvas, bitmap, w, h) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const cs = typeof window !== "undefined" ? window.getComputedStyle(document.body) : null;
  const isLight =
    typeof document !== "undefined" &&
    (document.body.classList.contains("paper-mode") ||
      document.body.classList.contains("brut-paper") ||
      document.body.classList.contains("brut-light"));
  const bg = parseCssColor(
    cs?.getPropertyValue("--bg") || cs?.getPropertyValue("--brut-bg") || "",
    isLight ? [232, 227, 214] : [13, 13, 12]
  );
  const fg = parseCssColor(
    cs?.getPropertyValue("--ink") || cs?.getPropertyValue("--brut-ink") || "",
    isLight ? [18, 18, 16] : [234, 229, 216]
  );
  const bgLuma = (bg[0] * 0.2126 + bg[1] * 0.7152 + bg[2] * 0.0722) / 255;
  const isDarkBg = bgLuma < 0.5;
  const img = ctx.createImageData(w, h);
  const d = img.data;
  for (let i = 0; i < bitmap.length; i += 1) {
    const bit = bitmap[i];
    const rgb = isDarkBg ? (bit === 1 ? fg : bg) : bit === 1 ? bg : fg;
    const o = i * 4;
    d[o] = rgb[0];
    d[o + 1] = rgb[1];
    d[o + 2] = rgb[2];
    d[o + 3] = 255;
  }
  ctx.imageSmoothingEnabled = false;
  ctx.putImageData(img, 0, 0);
}

function isEditableTarget(target) {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target.isContentEditable;
}

function mountControlsTutorialToast(opts = {}) {
  ensureToastStyles();
  const storageKey = opts.storageKey ?? DEFAULT_STORAGE_KEY;
  const mode = opts.mode ?? "static";
  const autoShow = opts.autoShow === true;
  const delayMs = opts.delayMs ?? 700;
  const showFab = opts.showFloatingTrigger !== false && !opts.triggerButton;
  let isOpen = false;
  let destroyed = false;
  let autoTimer = 0;

  const desktopBitmap = renderDitheredControlsBitmap(480, 195, mode);
  const touchBitmap = renderDitheredTouchBitmap(220, 76);

  const root = document.createElement("aside");
  root.className = "ct-toast";
  root.setAttribute("role", "dialog");
  root.setAttribute("aria-modal", "true");
  root.setAttribute("aria-label", "Controls Manual");
  root.setAttribute("aria-hidden", "true");

  const outerFrame = sketchOrganicFrame(1080, 520, 5, 401);
  const outerFrameGhost = sketchOrganicFrame(1080, 520, 8, 457);
  const waveDivider = sketchWave(4, 5, 356, 2.2, 811);
  const kbLegend =
    mode === "full"
      ? "KEYS: CTRL + / \u2212 / 0 \xB7 \u2190 / \u2192 / SPACE \xB7 G GRID \xB7 L LASER \xB7 S SIDEBAR"
      : "KEYS: CTRL + / \u2212 / 0 \xB7 \u2190 / \u2192 / SPACE \xB7 G GRID \xB7 P PAIRED \xB7 T TEXT \xB7 N THEME";

  const mobileGlovePath = "M 12 24 L 7 19 C 5.8 17.8 6 16.2 7.2 15.6 C 8.3 15 9.6 15.5 10.6 16.7 L 12 18.4 L 11.6 5.4 C 11.5 3.8 12.6 2.8 13.9 2.8 C 15.2 2.8 16.2 3.8 16.3 5.4 L 16.7 14 C 17.4 13.2 18.5 13 19.5 13.3 C 20.5 13.6 21.1 14.2 21.4 15 C 22.1 14.4 23.1 14.3 24 14.7 C 24.9 15 25.5 15.7 25.7 16.6 C 26.6 16.3 27.6 16.5 28.2 17.2 C 29 18 29.2 19.3 28.8 20.8 L 27.2 26.4 C 26.7 28 26 29.3 25.4 30.6 L 26 34.4 L 12.4 34.4 L 12.9 29.8 C 12.4 28 12.2 26 12 24 Z";
  const mobileGrabPath = "M 11 24.5 L 7.4 21 C 6.2 19.8 6.3 18.1 7.6 17.3 C 8.7 16.6 10.1 17 11.1 18.1 L 11 14.4 C 11 13 12.1 12 13.4 12 C 14.6 12 15.5 12.8 15.8 13.8 C 16.2 12.6 17.3 11.8 18.5 11.8 C 19.8 11.8 20.8 12.7 21.1 13.9 C 21.6 12.9 22.7 12.2 23.9 12.4 C 25.1 12.6 26 13.6 26.2 14.8 C 26.9 14.3 27.9 14.2 28.7 14.7 C 29.7 15.3 30 16.5 29.7 18 L 28 26 C 27.5 27.8 26.7 29.2 25.9 30.6 L 26.4 34.4 L 12.2 34.4 L 12.7 29.8 C 12 28.2 11.4 26.4 11 24.5 Z";

  const mobileAnimScenesSvg = `
    <!-- 1. PINCH -> ZOOM -->
    <svg class="ct-hand-scene is-active" data-scene="pinch" viewBox="0 0 280 144" aria-hidden="true">
      <g class="ct-anim-pinch-page">
        <path d="${sketchKeycapOutline(104, 30, 72, 82, 101, 1.3)}" fill="var(--_bg)" stroke="var(--_ink)" stroke-width="1.8"/>
        <path d="${sketchWave(114, 50, 164, 1.5, 102)}" fill="none" stroke="var(--_muted)" stroke-width="1.4"/>
        <path d="${sketchWave(114, 65, 160, 1.5, 103)}" fill="none" stroke="var(--_muted)" stroke-width="1.4"/>
        <path d="${sketchWave(114, 80, 154, 1.5, 104)}" fill="none" stroke="var(--_muted)" stroke-width="1.4"/>
      </g>
      <path d="M 96 64 Q 76 48, 66 36 M 184 78 Q 204 94, 214 106" fill="none" stroke="var(--_accent)" stroke-width="1.8" stroke-dasharray="4 3" stroke-linecap="round"/>
      <g class="ct-anim-pinch-l">
        <g transform="translate(86, 52) scale(0.95)">
          <path d="${mobileGlovePath}" fill="#F5F1E6" stroke="#111110" stroke-width="1.8" stroke-linejoin="round"/>
        </g>
      </g>
      <g class="ct-anim-pinch-r">
        <g transform="translate(158, 64) scale(0.95)">
          <path d="${mobileGlovePath}" fill="#F5F1E6" stroke="#111110" stroke-width="1.8" stroke-linejoin="round"/>
        </g>
      </g>
    </svg>

    <!-- 2. SWIPE <-/-> -> PREV / NEXT PAGE -->
    <svg class="ct-hand-scene" data-scene="swipe-page" viewBox="0 0 280 144" aria-hidden="true">
      <path d="${sketchKeycapOutline(106, 26, 68, 86, 201, 1.2)}" fill="none" stroke="var(--_muted)" stroke-width="1.3" stroke-dasharray="5 3" opacity="0.55"/>
      <g class="ct-anim-swipe-page">
        <path d="${sketchKeycapOutline(104, 24, 68, 86, 202, 1.3)}" fill="var(--_bg)" stroke="var(--_ink)" stroke-width="1.9"/>
        <path d="${sketchWave(114, 46, 160, 1.4, 203)}" fill="none" stroke="var(--_ink)" stroke-width="1.3" opacity="0.65"/>
        <path d="${sketchWave(114, 60, 156, 1.4, 204)}" fill="none" stroke="var(--_muted)" stroke-width="1.3"/>
        <path d="${sketchWave(114, 74, 150, 1.4, 205)}" fill="none" stroke="var(--_muted)" stroke-width="1.3"/>
      </g>
      <path d="M 196 76 Q 140 66, 84 76" fill="none" stroke="var(--_accent)" stroke-width="2" stroke-dasharray="5 3" stroke-linecap="round"/>
      <path d="M 94 69 L 82 76 L 94 83" fill="none" stroke="var(--_accent)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
      <g class="ct-anim-swipe-hand">
        <g transform="translate(128, 62) scale(1.05)">
          <path d="${mobileGlovePath}" fill="#F5F1E6" stroke="#111110" stroke-width="1.8" stroke-linejoin="round"/>
        </g>
      </g>
    </svg>

    <!-- 3. DRAG -> PAN -->
    <svg class="ct-hand-scene" data-scene="drag" viewBox="0 0 280 144" aria-hidden="true">
      <g class="ct-anim-drag-grid">
        <path d="${sketchKeycapOutline(64, 24, 42, 46, 301, 1.1)}" fill="var(--_bg)" stroke="var(--_ink)" stroke-width="1.5" opacity="0.78"/>
        <path d="${sketchKeycapOutline(118, 22, 42, 46, 302, 1.1)}" fill="var(--_bg)" stroke="var(--_ink)" stroke-width="1.7"/>
        <path d="${sketchKeycapOutline(172, 24, 42, 46, 303, 1.1)}" fill="var(--_bg)" stroke="var(--_ink)" stroke-width="1.5" opacity="0.78"/>
        <path d="${sketchKeycapOutline(64, 78, 42, 46, 304, 1.1)}" fill="var(--_bg)" stroke="var(--_ink)" stroke-width="1.5" opacity="0.72"/>
        <path d="${sketchKeycapOutline(118, 76, 42, 46, 305, 1.1)}" fill="var(--_bg)" stroke="var(--_ink)" stroke-width="1.7"/>
        <path d="${sketchKeycapOutline(172, 78, 42, 46, 306, 1.1)}" fill="var(--_bg)" stroke="var(--_ink)" stroke-width="1.5" opacity="0.72"/>
      </g>
      <path d="M 118 68 Q 146 52, 168 68 Q 152 94, 126 84" fill="none" stroke="var(--_accent)" stroke-width="1.8" stroke-dasharray="4 3" stroke-linecap="round"/>
      <g class="ct-anim-drag-hand">
        <g transform="translate(124, 54) scale(1.08)">
          <path d="${mobileGrabPath}" fill="#F5F1E6" stroke="#111110" stroke-width="1.8" stroke-linejoin="round"/>
        </g>
      </g>
    </svg>

    <!-- 4. TAP / DOUBLE-TAP -> OPEN · GRID -->
    <svg class="ct-hand-scene" data-scene="tap-open" viewBox="0 0 280 144" aria-hidden="true">
      <g class="ct-anim-tap-sheet">
        <path d="${sketchKeycapOutline(102, 26, 76, 86, 401, 1.3)}" fill="var(--_bg)" stroke="var(--_ink)" stroke-width="1.9"/>
        <path d="${sketchWave(114, 48, 166, 1.5, 402)}" fill="none" stroke="var(--_muted)" stroke-width="1.3"/>
        <path d="${sketchWave(114, 62, 162, 1.5, 403)}" fill="none" stroke="var(--_muted)" stroke-width="1.3"/>
        <path d="${sketchWave(114, 76, 152, 1.5, 404)}" fill="none" stroke="var(--_muted)" stroke-width="1.3"/>
      </g>
      <circle class="ct-anim-tap-ring" cx="140" cy="66" r="16" fill="none" stroke="var(--_accent)" stroke-width="2.2"/>
      <g class="ct-anim-tap-hand">
        <g transform="translate(126, 62) scale(1.05)">
          <path d="${mobileGlovePath}" fill="#F5F1E6" stroke="#111110" stroke-width="1.8" stroke-linejoin="round"/>
        </g>
      </g>
    </svg>

    <!-- 5. HOLD -> HINT -->
    <svg class="ct-hand-scene" data-scene="hold-hint" viewBox="0 0 280 144" aria-hidden="true">
      <path d="${sketchKeycapOutline(104, 34, 72, 80, 501, 1.2)}" fill="var(--_bg)" stroke="var(--_ink)" stroke-width="1.6" opacity="0.82"/>
      <g class="ct-anim-hold-tip">
        <path d="${sketchKeycapOutline(86, 10, 108, 22, 502, 0.9)}" fill="var(--_accent)" stroke="var(--_bg)" stroke-width="1.2"/>
        <text x="140" y="25" text-anchor="middle" fill="#F5F1E6" font-size="9" font-weight="900" letter-spacing="0.08em">NAV HINT</text>
      </g>
      <circle class="ct-anim-hold-ring" cx="140" cy="68" r="14" fill="none" stroke="var(--_accent)" stroke-width="2.4" stroke-dasharray="88" stroke-dashoffset="88" stroke-linecap="round"/>
      <g class="ct-anim-hold-hand">
        <g transform="translate(126, 64) scale(1.05)">
          <path d="${mobileGlovePath}" fill="#F5F1E6" stroke="#111110" stroke-width="1.8" stroke-linejoin="round"/>
        </g>
      </g>
    </svg>
  `;

  root.innerHTML = `
    <div class="ct-card">
      <svg class="ct-frame-svg" viewBox="0 0 1080 520" preserveAspectRatio="none" aria-hidden="true">
        <path d="${outerFrame}" fill="none" stroke="var(--_ink)" stroke-width="2.2" stroke-linecap="round"/>
        <path d="${outerFrameGhost}" fill="none" stroke="var(--_accent)" stroke-width="1" opacity="0.4" stroke-linecap="round"/>
      </svg>

      <div class="ct-head">
        <div class="ct-title-group">
          <span class="ct-kicker">CONTROLS MANUAL</span>
          <span class="ct-hint">TRY INPUTS LIVE &middot; PRESS ? ANYTIME</span>
          <span class="ct-tilt-whisper" aria-live="polite"></span>
        </div>
        <button type="button" class="ct-dismiss" data-action="dismiss">GOT IT<span class="ct-dismiss-esc"> [ESC]</span></button>
      </div>

      <div class="ct-stage">
        <canvas class="ct-canvas" width="480" height="195" aria-hidden="true"></canvas>
        ${buildControlsCalloutSvg(mode)}
      </div>

      <div class="ct-desktop-touch-strip">
        <strong>TOUCH / PHONE:</strong>
        ${TOUCH_GESTURES.map(
          (g) => `<span class="ct-touch-chip"><b>${g.keys}</b> = ${g.action}</span>`
        ).join("")}
      </div>

      <div class="ct-mobile-body">
        <div class="ct-mobile-canvas-wrap">
          <canvas class="ct-mobile-canvas" width="220" height="76" aria-hidden="true"></canvas>
          <div class="ct-mobile-anim-stage">
            <div class="ct-mobile-anim-dots" aria-hidden="true">
              ${TOUCH_GESTURES.map((g, i) => `<span class="ct-mobile-anim-dot${i === 0 ? " is-active" : ""}" data-dot="${g.id}"></span>`).join("")}
            </div>
            ${mobileAnimScenesSvg}
            <div class="ct-mobile-anim-caption" data-mobile-caption>${TOUCH_GESTURES[0].keys} &rarr; ${TOUCH_GESTURES[0].action}</div>
          </div>
          <button type="button" class="ct-tilt-secret-btn" data-action="toggle-tilt" aria-label="Toggle Phone Tilt Mode" title="Tilt Mode">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d="M5,20 C13,20 19,14 20,5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
              <path d="M11,18 C15,16 17,13 18,9" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/>
              <circle cx="17" cy="17" r="2.1" fill="currentColor"/>
            </svg>
          </button>
        </div>
        <div class="ct-mobile-section-lbl">TOUCH / PHONE GESTURES</div>
        <div class="ct-mobile-list">
          ${TOUCH_GESTURES.map(
            (g, idx) => `
            <div class="ct-mobile-row${g.accent ? " is-accent" : ""}${idx === 0 ? " is-live-demo" : ""}" data-gesture-idx="${idx}">
              <span class="ct-mobile-keys">${g.keys}</span>
              <span class="ct-mobile-act">\u2192 ${g.action}</span>
            </div>
            ${idx < TOUCH_GESTURES.length - 1 ? `<svg class="ct-wave-sep" viewBox="0 0 360 10" preserveAspectRatio="none" aria-hidden="true"><path d="${sketchWave(4, 5, 356, 1.8, 900 + idx * 23)}" fill="none" stroke="var(--_ink)" stroke-width="1" opacity="0.28"/></svg>` : ""}`
          ).join("")}
        </div>
        <svg class="ct-wave-sep" viewBox="0 0 360 10" preserveAspectRatio="none" aria-hidden="true">
          <path d="${waveDivider}" fill="none" stroke="var(--_accent)" stroke-width="1.2" opacity="0.55"/>
        </svg>
        <div class="ct-mobile-kb-note">${kbLegend}</div>
      </div>
    </div>
  `;

  const cardEl = root.querySelector(".ct-card");
  const desktopCanvas = root.querySelector("canvas.ct-canvas");
  const mobileCanvas = root.querySelector("canvas.ct-mobile-canvas");
  const dismissBtn = root.querySelector('button[data-action="dismiss"]');
  const tiltWhisper = root.querySelector(".ct-tilt-whisper");
  const tiltTriggers = Array.from(root.querySelectorAll('[data-action="toggle-tilt"]'));
  const mobileScenes = Array.from(root.querySelectorAll(".ct-hand-scene[data-scene]"));
  const mobileDots = Array.from(root.querySelectorAll(".ct-mobile-anim-dot[data-dot]"));
  const mobileRows = Array.from(root.querySelectorAll(".ct-mobile-row[data-gesture-idx]"));
  const mobileCaption = root.querySelector("[data-mobile-caption]");
  let mobileSceneIdx = 0;
  let mobileCycleTimer = 0;

  const setMobileScene = (idx) => {
    mobileSceneIdx = ((idx % TOUCH_GESTURES.length) + TOUCH_GESTURES.length) % TOUCH_GESTURES.length;
    const g = TOUCH_GESTURES[mobileSceneIdx];
    for (const s of mobileScenes) {
      s.classList.toggle("is-active", s.getAttribute("data-scene") === g.id);
    }
    for (const d of mobileDots) {
      d.classList.toggle("is-active", d.getAttribute("data-dot") === g.id);
    }
    for (const r of mobileRows) {
      r.classList.toggle("is-live-demo", Number(r.getAttribute("data-gesture-idx")) === mobileSceneIdx);
    }
    if (mobileCaption) {
      mobileCaption.textContent = `${g.keys} \u2192 ${g.action}`;
    }
  };
  const startMobileCycle = () => {
    clearInterval(mobileCycleTimer);
    setMobileScene(mobileSceneIdx);
    mobileCycleTimer = window.setInterval(() => {
      if (!isOpen || destroyed) return;
      setMobileScene(mobileSceneIdx + 1);
    }, 2600);
  };
  const stopMobileCycle = () => {
    clearInterval(mobileCycleTimer);
    mobileCycleTimer = 0;
  };

  const keycapEls = new Map();
  root.querySelectorAll(".ct-keycap[data-key]").forEach((el) => {
    keycapEls.set(el.getAttribute("data-key"), el);
  });
  const mousePartEls = new Map();
  root.querySelectorAll(".ct-mouse-part[data-mouse]").forEach((el) => {
    mousePartEls.set(el.getAttribute("data-mouse"), el);
  });
  const comboEls = new Map();
  root.querySelectorAll(".ct-combo[data-combo]").forEach((el) => {
    comboEls.set(el.getAttribute("data-combo"), el);
  });

  const activeKeys = new Set();
  const activeMouse = new Set();
  const pulseTimers = new Map();
  let livePreviewTimer = 0;
  let tiltWhisperTimer = 0;
  let backdropDown = null;
  let rhythmTaps = [];
  let rhythmBeatTimer = 0;
  let lastCardPointerType = "";
  let fabHoldTimer = 0;
  let fabRecenterPulseTimer = 0;
  let fabLongPressFired = false;
  let fabDownOrigin = null;

  const FAB_HELP_HTML = `
      <svg class="ct-fab-ring" viewBox="0 0 40 40" aria-hidden="true">
        <path d="${sketchRing(20, 20, 17, 17, 509, 1.3)}" fill="none" stroke="currentColor" stroke-width="1.8"/>
      </svg>
      <span>?</span>
    `;
  const FAB_RECENTER_HTML = `
      <svg class="ct-fab-icon" viewBox="0 0 24 24" aria-hidden="true">
        <circle cx="12" cy="12" r="6.5" fill="none" stroke="currentColor" stroke-width="1.9" stroke-dasharray="10 3"/>
        <circle cx="12" cy="12" r="2" fill="currentColor"/>
        <path d="M12,2.5 L12,6 M12,18 L12,21.5 M2.5,12 L6,12 M18,12 L21.5,12" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/>
      </svg>
      <span class="ct-fab-label">RECENTER</span>
    `;

  const syncFabMode = (tiltOn) => {
    if (!fab) return;
    const isRecenter = Boolean(tiltOn);
    if (fab.classList.contains("is-recenter") === isRecenter && fab.innerHTML.trim()) return;
    fab.classList.toggle("is-recenter", isRecenter);
    fab.classList.remove("is-holding", "is-recentered");
    if (isRecenter) {
      fab.title = "Tap to recenter · Long press to disable Tilt Mode";
      fab.setAttribute("aria-label", "Recenter tilt mode (long press to disable)");
      fab.innerHTML = FAB_RECENTER_HTML;
    } else {
      fab.title = "Controls Manual (?)";
      fab.setAttribute("aria-label", "Toggle Controls Manual");
      fab.innerHTML = FAB_HELP_HTML;
    }
  };

  const syncTiltIndicators = (enabled, msg = "") => {
    for (const el of tiltTriggers) {
      el.classList.toggle("is-on", Boolean(enabled));
      el.setAttribute("aria-pressed", enabled ? "true" : "false");
    }
    syncFabMode(enabled);
    if (!tiltWhisper) return;
    clearTimeout(tiltWhisperTimer);
    if (msg) {
      tiltWhisper.textContent = msg;
      tiltWhisper.classList.add("is-visible");
      tiltWhisperTimer = window.setTimeout(() => {
        if (opts.getTiltEnabled?.()) {
          tiltWhisper.textContent = "TILT: ON";
          tiltWhisper.classList.add("is-visible");
        } else {
          tiltWhisper.classList.remove("is-visible");
        }
      }, 2200);
    } else if (enabled) {
      tiltWhisper.textContent = "TILT: ON";
      tiltWhisper.classList.add("is-visible");
    } else {
      tiltWhisper.classList.remove("is-visible");
    }
  };

  /**
   * Secret touch rhythm detector inside '?' Controls Manual:
   *   "pam .... pam pam pam ... pam pam"
   *   6 taps -> 5 intervals: [LONG, SHORT, SHORT, LONG, SHORT]
   */
  const matchesSecretRhythm = (taps) => {
    if (taps.length < 6) return false;
    const base = taps.length - 6;
    const d0 = taps[base + 1] - taps[base];
    const d1 = taps[base + 2] - taps[base + 1];
    const d2 = taps[base + 3] - taps[base + 2];
    const d3 = taps[base + 4] - taps[base + 3];
    const d4 = taps[base + 5] - taps[base + 4];
    const shorts = [d1, d2, d4];
    const longs = [d0, d3];
    const minShort = Math.min(...shorts);
    const maxShort = Math.max(...shorts);
    const avgShort = (d1 + d2 + d4) / 3;
    const minLong = Math.min(...longs);
    const maxLong = Math.max(...longs);
    if (minShort < 65 || maxShort > 650) return false;
    if (maxLong > 1850) return false;
    if (minLong < Math.max(290, avgShort * 1.4)) return false;
    if (maxShort > Math.max(minShort * 2.9, minShort + 240)) return false;
    return true;
  };

  const syncActiveVisuals = () => {
    for (const [k, el] of keycapEls) {
      el.classList.toggle("is-active", activeKeys.has(k));
    }
    for (const [m, el] of mousePartEls) {
      el.classList.toggle("is-active", activeMouse.has(m));
    }
    const rmb = activeMouse.has("rmb");
    const lmb = activeMouse.has("lmb");
    const mmb = activeMouse.has("mmb");
    const wheel = activeMouse.has("wheel-up") || activeMouse.has("wheel-down");
    const ctrl = activeKeys.has("CTRL");
    const stepKey = activeKeys.has("+") || activeKeys.has("\u2212") || activeKeys.has("0");
    const slideKey = activeKeys.has("SPACE") || activeKeys.has("\u2190") || activeKeys.has("\u2192");
    const modeKey = activeKeys.has("G") || activeKeys.has("P") || activeKeys.has("T") || activeKeys.has("N") || activeKeys.has("L") || activeKeys.has("S");
    const helpKey = activeKeys.has("?") || activeKeys.has("ESC");

    comboEls.get("rmb-zoom")?.classList.toggle("is-active", mmb || rmb || (ctrl && wheel));
    comboEls.get("ctrl-zoom")?.classList.toggle("is-active", stepKey || (ctrl && !wheel));
    comboEls.get("page-open")?.classList.toggle("is-active", lmb);
    comboEls.get("left-pan")?.classList.toggle("is-active", lmb);
    comboEls.get("wheel-glide")?.classList.toggle("is-active", wheel && !rmb && !ctrl);
    comboEls.get("slide-nav")?.classList.toggle("is-active", slideKey);
    comboEls.get("mode-keys")?.classList.toggle("is-active", modeKey);
    comboEls.get("help-key")?.classList.toggle("is-active", helpKey);

    const anyInput = activeKeys.size > 0 || activeMouse.size > 0;
    if (anyInput) {
      clearTimeout(livePreviewTimer);
      root.classList.add("is-live-preview");
    } else {
      clearTimeout(livePreviewTimer);
      livePreviewTimer = window.setTimeout(() => {
        root.classList.remove("is-live-preview");
      }, 420);
    }
  };

  const clearAllLiveHighlights = () => {
    activeKeys.clear();
    activeMouse.clear();
    for (const t of pulseTimers.values()) clearTimeout(t);
    pulseTimers.clear();
    clearTimeout(livePreviewTimer);
    root.classList.remove("is-live-preview");
    for (const el of keycapEls.values()) el.classList.remove("is-active");
    for (const el of mousePartEls.values()) el.classList.remove("is-active");
    for (const el of comboEls.values()) el.classList.remove("is-active");
  };

  const pulseInput = (set, token, ms = 260) => {
    set.add(token);
    syncActiveVisuals();
    const prev = pulseTimers.get(token);
    if (prev) clearTimeout(prev);
    pulseTimers.set(
      token,
      window.setTimeout(() => {
        pulseTimers.delete(token);
        set.delete(token);
        syncActiveVisuals();
      }, ms)
    );
  };

  const mapKeyToCap = (ev) => {
    const k = ev.key;
    if (k === "Escape") return "ESC";
    if (k === "+" || k === "=" || ev.code === "NumpadAdd") return "+";
    if (k === "-" || k === "_" || ev.code === "NumpadSubtract") return "\u2212";
    if (k === "0" || ev.code === "Numpad0") return "0";
    if (k === "?") return "?";
    if (k === "Control" || k === "Meta") return "CTRL";
    if (k === " ") return "SPACE";
    if (k === "ArrowLeft" || k === "PageUp") return "\u2190";
    if (k === "ArrowRight" || k === "PageDown") return "\u2192";
    const up = k.length === 1 ? k.toUpperCase() : "";
    if (keycapEls.has(up)) return up;
    return null;
  };

  const paintAll = () => {
    if (desktopCanvas) paintBitmapToCanvas(desktopCanvas, desktopBitmap, 480, 195);
    if (mobileCanvas) paintBitmapToCanvas(mobileCanvas, touchBitmap, 220, 76);
  };

  let fab = null;
  if (showFab) {
    fab = document.createElement("button");
    fab.type = "button";
    fab.className = "ct-fab";
    syncFabMode(Boolean(opts.getTiltEnabled?.()));
  }

  const persistDismissed = () => {
    try {
      window.localStorage.setItem(storageKey, "1");
    } catch {
      // Storage may be unavailable in private browsing.
    }
  };
  const wasDismissed = () => {
    try {
      return window.localStorage.getItem(storageKey) === "1";
    } catch {
      return false;
    }
  };

  const show = () => {
    if (destroyed) return;
    isOpen = true;
    paintAll();
    clearAllLiveHighlights();
    syncTiltIndicators(Boolean(opts.getTiltEnabled?.()));
    startMobileCycle();
    root.classList.add("is-open");
    root.setAttribute("aria-hidden", "false");
    fab?.classList.add("is-hidden");
  };
  const showOnce = () => {
    if (destroyed || isOpen || wasDismissed()) return;
    show();
  };
  const hide = () => {
    if (destroyed) return;
    isOpen = false;
    rhythmTaps = [];
    stopMobileCycle();
    persistDismissed();
    clearAllLiveHighlights();
    root.classList.remove("is-open");
    root.setAttribute("aria-hidden", "true");
    syncFabMode(Boolean(opts.getTiltEnabled?.()));
    fab?.classList.remove("is-hidden");
  };
  const toggle = () => {
    if (isOpen) hide();
    else show();
  };

  const invokeTiltToggle = async (forceState) => {
    if (typeof opts.onToggleTilt !== "function") return;
    try {
      const res = await opts.onToggleTilt(forceState);
      if (typeof res === "object" && res !== null) {
        syncTiltIndicators(Boolean(res.enabled), res.message || (res.enabled ? "TILT MODE: ON" : "TILT MODE: OFF"));
      } else {
        const enabled = Boolean(res);
        syncTiltIndicators(enabled, enabled ? "TILT MODE: ON" : "TILT MODE: OFF");
      }
    } catch {
      syncTiltIndicators(false, "TILT: DENIED");
    }
  };

  const onDismissClick = () => hide();
  const onRootPointerDown = (ev) => {
    if (!isOpen) return;
    if (ev.button === 0 && ev.target === root) {
      backdropDown = { x: ev.clientX, y: ev.clientY, moved: false };
    } else {
      backdropDown = null;
    }
  };
  const onRootPointerMove = (ev) => {
    if (backdropDown && Math.hypot(ev.clientX - backdropDown.x, ev.clientY - backdropDown.y) >= 6) {
      backdropDown.moved = true;
    }
  };
  const onBackdropClick = (ev) => {
    if (ev.target === root && isOpen) {
      const wasDrag = backdropDown?.moved;
      backdropDown = null;
      if (!wasDrag) hide();
    }
  };
  const onCardPointerDown = (ev) => {
    lastCardPointerType = ev.pointerType || "";
  };
  const onCardRhythmClick = (ev) => {
    if (!isOpen) return;
    if (ev.target instanceof Element && ev.target.closest('[data-action="dismiss"], [data-action="toggle-tilt"]')) {
      return;
    }
    const isTouchEnv =
      lastCardPointerType === "touch" ||
      lastCardPointerType === "pen" ||
      Boolean(window.matchMedia?.("(pointer: coarse)")?.matches) ||
      (typeof navigator !== "undefined" && (navigator.maxTouchPoints || 0) > 0);
    if (!isTouchEnv) return;

    const now = performance.now();
    const prev = rhythmTaps.length ? rhythmTaps[rhythmTaps.length - 1] : 0;
    if (prev && now - prev < 55) return;
    if (prev && now - prev > 1900) rhythmTaps = [];
    rhythmTaps.push(now);
    if (rhythmTaps.length > 6) rhythmTaps.shift();

    for (const el of tiltTriggers) el.classList.add("is-beat");
    clearTimeout(rhythmBeatTimer);
    rhythmBeatTimer = window.setTimeout(() => {
      for (const el of tiltTriggers) el.classList.remove("is-beat");
    }, 110);

    if (matchesSecretRhythm(rhythmTaps)) {
      rhythmTaps = [];
      opts.onHelpTap?.(true, !opts.getTiltEnabled?.());
      try { navigator.vibrate?.([22, 42, 22]); } catch {}
      void invokeTiltToggle();
    } else {
      opts.onHelpTap?.(false);
    }
  };

  const cancelFabHold = () => {
    if (fabHoldTimer) {
      clearTimeout(fabHoldTimer);
      fabHoldTimer = 0;
    }
    fabDownOrigin = null;
    fab?.classList.remove("is-holding");
  };
  const onFabPointerDown = (ev) => {
    if (!fab || !opts.getTiltEnabled?.()) return;
    if (ev.button !== 0 && ev.pointerType === "mouse") return;
    fabLongPressFired = false;
    fabDownOrigin = { x: ev.clientX, y: ev.clientY };
    fab.classList.add("is-holding");
    clearTimeout(fabHoldTimer);
    fabHoldTimer = window.setTimeout(() => {
      fabHoldTimer = 0;
      fabLongPressFired = true;
      fab.classList.remove("is-holding");
      try { navigator.vibrate?.(35); } catch {}
      void invokeTiltToggle(false);
    }, 550);
  };
  const onFabPointerMove = (ev) => {
    if (!fabDownOrigin || !fabHoldTimer) return;
    if (Math.hypot(ev.clientX - fabDownOrigin.x, ev.clientY - fabDownOrigin.y) > 18) {
      cancelFabHold();
    }
  };
  const onFabContextMenu = (ev) => {
    ev.preventDefault();
  };
  const onTriggerClick = (ev) => {
    if (ev.currentTarget === fab && fabLongPressFired) {
      fabLongPressFired = false;
      return;
    }
    if (ev.currentTarget === fab && opts.getTiltEnabled?.()) {
      opts.onRecenterTilt?.();
      try { navigator.vibrate?.(14); } catch {}
      fab.classList.add("is-recentered");
      clearTimeout(fabRecenterPulseTimer);
      fabRecenterPulseTimer = window.setTimeout(() => fab.classList.remove("is-recentered"), 220);
      return;
    }
    toggle();
  };
  const onTiltTrigger = async (ev) => {
    ev.stopPropagation();
    ev.preventDefault();
    await invokeTiltToggle();
  };
  const onTiltKeyDown = (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      void onTiltTrigger(ev);
    }
  };
  const onKeyDown = (ev) => {
    if (destroyed) return;
    if (ev.key === "Escape" && isOpen) {
      ev.preventDefault();
      hide();
      return;
    }
    if (ev.key === "?" && !ev.ctrlKey && !ev.metaKey && !ev.altKey && !isEditableTarget(ev.target)) {
      ev.preventDefault();
      toggle();
      return;
    }
    if (!isOpen || isEditableTarget(ev.target)) return;
    const cap = mapKeyToCap(ev);
    if (ev.ctrlKey || ev.metaKey) activeKeys.add("CTRL");
    if (cap) activeKeys.add(cap);
    if (cap || ev.ctrlKey || ev.metaKey) syncActiveVisuals();
  };
  const onKeyUp = (ev) => {
    if (destroyed || !isOpen) return;
    const cap = mapKeyToCap(ev);
    if (cap) activeKeys.delete(cap);
    if (!ev.ctrlKey && !ev.metaKey) activeKeys.delete("CTRL");
    syncActiveVisuals();
  };
  const onLivePointerDown = (ev) => {
    if (destroyed || !isOpen) return;
    if (ev.target instanceof Element && ev.target.closest('[data-action="dismiss"], [data-action="toggle-tilt"]')) {
      return;
    }
    if (ev.button === 0) activeMouse.add("lmb");
    else if (ev.button === 1) activeMouse.add("mmb");
    else if (ev.button === 2) activeMouse.add("rmb");
    syncActiveVisuals();
  };
  const onLivePointerUp = (ev) => {
    if (destroyed || !isOpen) return;
    if (ev.button === 0) activeMouse.delete("lmb");
    else if (ev.button === 1) activeMouse.delete("mmb");
    else if (ev.button === 2) activeMouse.delete("rmb");
    if (typeof ev.buttons === "number") {
      if ((ev.buttons & 1) === 0) activeMouse.delete("lmb");
      if ((ev.buttons & 4) === 0) activeMouse.delete("mmb");
      if ((ev.buttons & 2) === 0) activeMouse.delete("rmb");
    }
    syncActiveVisuals();
  };
  const onLiveWheel = (ev) => {
    if (destroyed || !isOpen) return;
    if (ev.ctrlKey || ev.metaKey) activeKeys.add("CTRL");
    if (ev.deltaY < 0 || (ev.deltaY === 0 && ev.deltaX < 0)) {
      pulseInput(activeMouse, "wheel-up", 280);
    } else if (ev.deltaY > 0 || ev.deltaX > 0) {
      pulseInput(activeMouse, "wheel-down", 280);
    }
  };
  const onWindowBlur = () => {
    if (isOpen) clearAllLiveHighlights();
  };

  dismissBtn?.addEventListener("click", onDismissClick);
  root.addEventListener("pointerdown", onRootPointerDown);
  root.addEventListener("pointermove", onRootPointerMove, { passive: true });
  root.addEventListener("click", onBackdropClick);
  cardEl?.addEventListener("pointerdown", onCardPointerDown, { passive: true });
  cardEl?.addEventListener("click", onCardRhythmClick);
  const onMobileRowClick = (ev) => {
    const row = ev.currentTarget;
    const idx = Number(row.getAttribute("data-gesture-idx"));
    if (Number.isFinite(idx)) {
      setMobileScene(idx);
      if (isOpen) startMobileCycle();
    }
  };
  for (const row of mobileRows) {
    row.addEventListener("click", onMobileRowClick);
  }
  for (const el of tiltTriggers) {
    el.addEventListener("click", onTiltTrigger);
    el.addEventListener("keydown", onTiltKeyDown);
  }
  fab?.addEventListener("pointerdown", onFabPointerDown);
  fab?.addEventListener("pointermove", onFabPointerMove, { passive: true });
  fab?.addEventListener("pointerup", cancelFabHold);
  fab?.addEventListener("pointercancel", cancelFabHold);
  fab?.addEventListener("pointerleave", cancelFabHold);
  fab?.addEventListener("contextmenu", onFabContextMenu);
  fab?.addEventListener("click", onTriggerClick);
  opts.triggerButton?.addEventListener("click", onTriggerClick);
  if (typeof window !== "undefined") {
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("pointerdown", onLivePointerDown);
    window.addEventListener("pointerup", onLivePointerUp);
    window.addEventListener("mouseup", onLivePointerUp);
    window.addEventListener("wheel", onLiveWheel, { passive: true });
    window.addEventListener("blur", onWindowBlur);
  }

  let themeObs = null;
  if (typeof MutationObserver !== "undefined" && typeof document !== "undefined") {
    themeObs = new MutationObserver(() => {
      if (isOpen) paintAll();
    });
    themeObs.observe(document.body, { attributes: true, attributeFilter: ["class"] });
  }

  if (typeof document !== "undefined") {
    document.body.appendChild(root);
    if (fab) document.body.appendChild(fab);
    paintAll();
  }

  if (autoShow && !wasDismissed() && typeof window !== "undefined") {
    autoTimer = window.setTimeout(() => {
      if (!destroyed) show();
    }, delayMs);
  }

  return {
    show,
    showOnce,
    hide,
    toggle,
    isOpen: () => isOpen,
    syncTiltIndicators,
    destroy: () => {
      if (destroyed) return;
      destroyed = true;
      clearAllLiveHighlights();
      stopMobileCycle();
      clearTimeout(tiltWhisperTimer);
      clearTimeout(rhythmBeatTimer);
      clearTimeout(fabRecenterPulseTimer);
      cancelFabHold();
      if (autoTimer && typeof window !== "undefined") window.clearTimeout(autoTimer);
      dismissBtn?.removeEventListener("click", onDismissClick);
      root.removeEventListener("pointerdown", onRootPointerDown);
      root.removeEventListener("pointermove", onRootPointerMove);
      root.removeEventListener("click", onBackdropClick);
      cardEl?.removeEventListener("pointerdown", onCardPointerDown);
      cardEl?.removeEventListener("click", onCardRhythmClick);
      for (const row of mobileRows) {
        row.removeEventListener("click", onMobileRowClick);
      }
      for (const el of tiltTriggers) {
        el.removeEventListener("click", onTiltTrigger);
        el.removeEventListener("keydown", onTiltKeyDown);
      }
      fab?.removeEventListener("pointerdown", onFabPointerDown);
      fab?.removeEventListener("pointermove", onFabPointerMove);
      fab?.removeEventListener("pointerup", cancelFabHold);
      fab?.removeEventListener("pointercancel", cancelFabHold);
      fab?.removeEventListener("pointerleave", cancelFabHold);
      fab?.removeEventListener("contextmenu", onFabContextMenu);
      fab?.removeEventListener("click", onTriggerClick);
      opts.triggerButton?.removeEventListener("click", onTriggerClick);
      if (typeof window !== "undefined") {
        window.removeEventListener("keydown", onKeyDown);
        window.removeEventListener("keyup", onKeyUp);
        window.removeEventListener("pointerdown", onLivePointerDown);
        window.removeEventListener("pointerup", onLivePointerUp);
        window.removeEventListener("mouseup", onLivePointerUp);
        window.removeEventListener("wheel", onLiveWheel);
        window.removeEventListener("blur", onWindowBlur);
      }
      themeObs?.disconnect();
      root.remove();
      fab?.remove();
    }
  };
}

export {
  CONTROLS_COMBOS_FULL,
  CONTROLS_COMBOS_STATIC,
  TOUCH_GESTURES,
  buildControlsCalloutSvg,
  getKeyboardKeycaps,
  mountControlsTutorialToast,
  renderDitheredControlsBitmap
};
