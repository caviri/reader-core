//! Bounded multi-core parallel Flate inflate, parallel PDF content-stream
//! chunking/parsing, exact scanline giant-path fill rasterizer, and lock-free
//! 4x4 supersampled dot-cloud canvas for very large Flate content streams
//! (`>= 8 MiB` compressed) on native multi-core targets.
//!
//! Strictly gated on `#[cfg(not(target_arch = "wasm32"))]` and
//! `rayon::current_num_threads() >= 2` so single-threaded callers
//! (`RAYON_NUM_THREADS=1`) and WebAssembly targets route cleanly through the
//! sequential streaming reader (`input::Input::read` + `graphics::render`)
//! without ever deadlocking.

use std::collections::HashMap;
use std::rc::Rc;

use hayro::hayro_interpret::font::Glyph;
use hayro::hayro_interpret::{
    BlendMode, CacheKey, ClipPath, Context as InterpretContext, Device, FillRule, GlyphDrawMode,
    Image as InterpretImage, InterpreterCache, InterpreterSettings, Paint, PathDrawMode, SoftMask,
};
use hayro::hayro_syntax::content::TypedIter;
use hayro::hayro_syntax::object::dict::keys;
use hayro::hayro_syntax::object::{Dict, Name, Object, Stream};
use hayro::hayro_syntax::page::Page;
use hayro::vello_cpu::color::AlphaColor;
use hayro::vello_cpu::kurbo::{Affine, BezPath, Cap, PathEl, Point, Rect, Shape, Stroke};
use hayro::vello_cpu::peniko::Fill as VelloFill;
use hayro::vello_cpu::{PaintType, RenderMode, RenderSettings as VelloSettings};
use rayon::prelude::*;

use super::{
    effective_flate_stream_limit, for_each_chunk_mut, max_scale_factor, scan_parse_f64,
    GIANT_PATH_SEGMENTS, SUBPIXEL_DASH_PX,
};
use crate::settled::SettledContext;
use crate::{Raster, ReaderError, Result};

/// Maximum cumulative inflated bytes accepted across a page's `/Contents`
/// streams in the parallel Flate pipeline (1.5 GiB ceiling, additionally
/// bounded per stream by `effective_flate_stream_limit`).
const MAX_PARALLEL_FLATE_BYTES: u64 = 1536 * 1024 * 1024;


#[derive(Clone, Copy)]
struct ScanEdge {
    x0: f32,
    dx: f32,
    y0_sub: u32,
    /// Bits `0..31`: exclusive end sub-row `y1_sub`; bit 31: `1` if downward (`dir = +1`).
    y1_and_dir: u32,
}

#[derive(Clone, Copy)]
struct ActiveScanEdge {
    x: f32,
    dx: f32,
    /// Bits `0..31`: exclusive end sub-row `y1_sub`; bit 31: `1` if downward (`dir = +1`).
    y1_and_dir: u32,
}

#[allow(clippy::too_many_arguments)]
fn rasterise_giant_path_scanline(
    segments: &[(f32, f32, f32, f32)],
    rgb: [f32; 3],
    alpha: f32,
    even_odd: bool,
    clip_rect: Option<Rect>,
    width: u32,
    height: u32,
    rgba: &mut [u8],
) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || segments.is_empty() || alpha <= 0.0 || w > 65535 {
        return;
    }

    let sub_y: usize = if segments.len() > 250_000 { 2 } else { 4 };
    let sub_y_f = sub_y as f32;
    let inv_sub_y = 1.0f32 / sub_y_f;
    let total_sub_rows = h * sub_y;

    let (clip_x0, clip_y0, clip_x1, clip_y1) = match clip_rect {
        Some(r) => (
            (r.x0.max(0.0) as f32).min(w as f32),
            (r.y0.max(0.0) as f32).min(h as f32),
            (r.x1.min(w as f64) as f32).max(0.0),
            (r.y1.min(h as f64) as f32).max(0.0),
        ),
        None => (0.0f32, 0.0f32, w as f32, h as f32),
    };
    if clip_x1 <= clip_x0 || clip_y1 <= clip_y0 {
        return;
    }

    let min_sub_row = ((clip_y0 * sub_y_f - 0.5).ceil() as i32).clamp(0, total_sub_rows as i32) as u32;
    let max_sub_row = ((clip_y1 * sub_y_f - 0.5).ceil() as i32).clamp(0, total_sub_rows as i32) as u32;
    if min_sub_row >= max_sub_row {
        return;
    }

    let mut edges: Vec<ScanEdge> = Vec::with_capacity(segments.len());
    for &(ax, ay, bx, by) in segments {
        if ay == by {
            continue;
        }
        // Canonical ordering ensures exact opposite edges (A->B and B->A)
        // produce bit-for-bit identical x intersections on every sub-scanline.
        let (x0, y0, x1, y1, dir_bit) = if ay < by {
            (ax, ay, bx, by, 0x8000_0000u32)
        } else {
            (bx, by, ax, ay, 0u32)
        };
        let s0 = (y0 * sub_y_f - 0.5).ceil() as i32;
        let s1 = (y1 * sub_y_f - 0.5).ceil() as i32;
        let cs0 = s0.max(min_sub_row as i32);
        let cs1 = s1.min(max_sub_row as i32);
        if cs0 >= cs1 {
            continue;
        }
        let inv_slope = (x1 - x0) / (y1 - y0);
        let y_first = (cs0 as f32 + 0.5) * inv_sub_y;
        let edge_x0 = x0 + (y_first - y0) * inv_slope;
        let edge_dx = inv_slope * inv_sub_y;
        edges.push(ScanEdge {
            x0: edge_x0,
            dx: edge_dx,
            y0_sub: cs0 as u32,
            y1_and_dir: (cs1 as u32) | dir_bit,
        });
    }
    if edges.is_empty() {
        return;
    }

    let [sr, sg, sb] = rgb;
    let sr255 = sr * 255.0;
    let sg255 = sg * 255.0;
    let sb255 = sb * 255.0;
    let w_f = w as f32;
    let has_x_clip = clip_rect.is_some();
    let strip_h = 16usize;

    #[inline(always)]
    fn is_inside(winding: i32, even_odd: bool) -> bool {
        if even_odd {
            (winding & 1) != 0
        } else {
            winding != 0
        }
    }

    for_each_chunk_mut(rgba, strip_h * w * 4, |strip_idx, strip_rgba| {
        let y_start = strip_idx * strip_h;
        let rows = (strip_rgba.len() / (w * 4)).min(h - y_start);
        if rows == 0 {
            return;
        }
        let sub_start = (y_start * sub_y) as u32;
        let sub_end = ((y_start + rows) * sub_y) as u32;
        if sub_end <= min_sub_row || sub_start >= max_sub_row {
            return;
        }
        let n_sub = (sub_end - sub_start) as usize;

        let mut active: Vec<ActiveScanEdge> = Vec::new();
        let mut enters: Vec<Vec<ActiveScanEdge>> = vec![Vec::new(); n_sub];

        for e in &edges {
            let y1 = e.y1_and_dir & 0x7FFF_FFFF;
            if y1 <= sub_start || e.y0_sub >= sub_end {
                continue;
            }
            if e.y0_sub <= sub_start {
                let x = e.x0 + e.dx * (sub_start - e.y0_sub) as f32;
                active.push(ActiveScanEdge {
                    x,
                    dx: e.dx,
                    y1_and_dir: e.y1_and_dir,
                });
            } else {
                enters[(e.y0_sub - sub_start) as usize].push(ActiveScanEdge {
                    x: e.x0,
                    dx: e.dx,
                    y1_and_dir: e.y1_and_dir,
                });
            }
        }

        let mut counts = vec![0u32; w];
        let mut offsets = vec![0u32; w];
        let mut events: Vec<u32> = Vec::with_capacity(active.len().max(256));
        let mut crossings: Vec<u16> = Vec::new();
        let mut row_cov = vec![0.0f32; w];

        for r in 0..rows {
            row_cov.fill(0.0);
            let mut row_any = false;
            for sr_idx in 0..sub_y {
                let local_s = r * sub_y + sr_idx;
                let s = sub_start + local_s as u32;
                if !enters[local_s].is_empty() {
                    active.extend_from_slice(&enters[local_s]);
                }
                if active.is_empty() {
                    continue;
                }
                counts.fill(0);
                events.clear();
                let mut init_w = 0i32;

                let mut write = 0usize;
                for read in 0..active.len() {
                    let mut e = active[read];
                    let y1 = e.y1_and_dir & 0x7FFF_FFFF;
                    if y1 <= s {
                        continue;
                    }
                    let x = e.x;
                    e.x = x + e.dx;
                    let keep = y1 > s + 1;
                    if keep {
                        active[write] = e;
                        write += 1;
                    }

                    let dir_bit = e.y1_and_dir >> 31;
                    if x <= 0.0 {
                        init_w += if dir_bit != 0 { 1 } else { -1 };
                    } else if x < w_f {
                        let px = x as usize;
                        let frac = ((x - px as f32) * 32768.0) as u32;
                        let frac_clamped = frac.min(32767);
                        let packed = (frac_clamped << 1) | dir_bit;
                        counts[px] += 1;
                        events.push(((px as u32) << 16) | packed);
                    }
                }
                active.truncate(write);

                if events.is_empty() && !is_inside(init_w, even_odd) {
                    continue;
                }
                row_any = true;

                let mut acc = 0u32;
                for px in 0..w {
                    offsets[px] = acc;
                    acc += counts[px];
                }
                crossings.resize(events.len(), 0);
                for &ev in &events {
                    let px = (ev >> 16) as usize;
                    let dst = offsets[px] as usize;
                    crossings[dst] = ev as u16;
                    offsets[px] = (dst + 1) as u32;
                }

                let mut w_cur = init_w;
                let mut cur_start = 0usize;
                for px in 0..w {
                    let k = counts[px] as usize;
                    let cur_end = cur_start + k;
                    if k == 0 {
                        if is_inside(w_cur, even_odd) {
                            row_cov[px] += 1.0;
                        }
                    } else {
                        let slice = &mut crossings[cur_start..cur_end];
                        if k == 2 {
                            if slice[0] > slice[1] {
                                slice.swap(0, 1);
                            }
                        } else if k > 2 {
                            slice.sort_unstable();
                        }
                        let mut prev_fx = 0u32;
                        let mut cov_fp = 0u32;
                        for &val in slice.iter() {
                            let fx = u32::from(val >> 1);
                            if is_inside(w_cur, even_odd) {
                                cov_fp += fx - prev_fx;
                            }
                            w_cur += if (val & 1) != 0 { 1 } else { -1 };
                            prev_fx = fx;
                        }
                        if is_inside(w_cur, even_odd) {
                            cov_fp += 32768 - prev_fx;
                        }
                        row_cov[px] += cov_fp as f32 * (1.0 / 32768.0);
                    }
                    cur_start = cur_end;
                }
            }

            if !row_any {
                continue;
            }
            let pix_off = r * w * 4;
            for (px, &rcov) in row_cov.iter().enumerate() {
                if rcov <= 0.0 {
                    continue;
                }
                let mut cov = (rcov * inv_sub_y).min(1.0);
                if has_x_clip {
                    let px0 = px as f32;
                    let px1 = px0 + 1.0;
                    let ox = (px1.min(clip_x1) - px0.max(clip_x0)).clamp(0.0, 1.0);
                    cov *= ox;
                }
                let a = cov * alpha;
                if a > 1e-4 {
                    let i = pix_off + px * 4;
                    let inv = 1.0 - a;
                    strip_rgba[i] = (strip_rgba[i] as f32 * inv + sr255 * a + 0.5).min(255.0) as u8;
                    strip_rgba[i + 1] =
                        (strip_rgba[i + 1] as f32 * inv + sg255 * a + 0.5).min(255.0) as u8;
                    strip_rgba[i + 2] =
                        (strip_rgba[i + 2] as f32 * inv + sb255 * a + 0.5).min(255.0) as u8;
                }
            }
        }
    });
}

/// Flatten a slice of [`FastPathOp`]s transformed by `ctm` directly into device-space
/// line segments `(x0, y0, x1, y1)` for [`rasterise_giant_path_scanline`].
/// Straight cubic Béziers (`c`/`v`/`y`) emit a single segment in O(1); curved
/// Béziers are adaptively flattened via `kurbo`.
fn flatten_fast_ops_to_segments(
    ops: &[FastPathOp],
    ctm: Affine,
    out: &mut Vec<(f32, f32, f32, f32)>,
) {
    flatten_fast_ops_slices_to_segments(&[ops], ctm, out);
}

/// Flatten multiple contiguous slices of [`FastPathOp`]s (e.g. stitched across
/// parallel chunks) directly into `out` without allocating an intermediate copy.
fn flatten_fast_ops_slices_to_segments(
    slices: &[&[FastPathOp]],
    ctm: Affine,
    out: &mut Vec<(f32, f32, f32, f32)>,
) {
    let c = ctm.as_coeffs();
    let mut cur = (0.0f64, 0.0f64);
    let mut start = (0.0f64, 0.0f64);
    let mut has_open = false;
    for &sl in slices {
        flatten_fast_ops_slice_state(sl, &c, &mut cur, &mut start, &mut has_open, out);
    }
    if has_open && (start.1 - cur.1).abs() > 1e-7 {
        out.push((cur.0 as f32, cur.1 as f32, start.0 as f32, start.1 as f32));
    }
}

fn flatten_fast_ops_slice_state(
    ops: &[FastPathOp],
    c: &[f64; 6],
    cur: &mut (f64, f64),
    start: &mut (f64, f64),
    has_open: &mut bool,
    out: &mut Vec<(f32, f32, f32, f32)>,
) {
    #[inline(always)]
    fn xform(c: &[f64; 6], x: f64, y: f64) -> (f64, f64) {
        (c[0] * x + c[2] * y + c[4], c[1] * x + c[3] * y + c[5])
    }
    #[inline(always)]
    fn push_seg(out: &mut Vec<(f32, f32, f32, f32)>, a: (f64, f64), b: (f64, f64)) {
        if (b.1 - a.1).abs() > 1e-7 {
            out.push((a.0 as f32, a.1 as f32, b.0 as f32, b.1 as f32));
        }
    }
    #[inline(always)]
    fn push_cubic(
        out: &mut Vec<(f32, f32, f32, f32)>,
        p0: (f64, f64),
        p1: (f64, f64),
        p2: (f64, f64),
        p3: (f64, f64),
    ) {
        let dx = p3.0 - p0.0;
        let dy = p3.1 - p0.1;
        let len2 = dx * dx + dy * dy;
        let tol2 = 0.05 * 0.05;
        let d1x = p1.0 - p0.0;
        let d1y = p1.1 - p0.1;
        let d2x = p2.0 - p0.0;
        let d2y = p2.1 - p0.1;
        let c1 = d1x * dy - d1y * dx;
        let c2 = d2x * dy - d2y * dx;
        let dot1 = d1x * dx + d1y * dy;
        let dot2 = d2x * dx + d2y * dy;
        if (len2 <= 1e-12 && d1x * d1x + d1y * d1y <= tol2 && d2x * d2x + d2y * d2y <= tol2)
            || (c1 * c1 <= tol2 * len2
                && c2 * c2 <= tol2 * len2
                && dot1 >= -tol2
                && dot1 <= len2 + tol2
                && dot2 >= -tol2
                && dot2 <= len2 + tol2)
        {
            push_seg(out, p0, p3);
            return;
        }
        let mut prev = p0;
        let mut bp = BezPath::new();
        bp.move_to(p0);
        bp.curve_to(p1, p2, p3);
        hayro::vello_cpu::kurbo::flatten(bp.elements().iter().copied(), 0.15, |el| {
            if let PathEl::LineTo(pt) = el {
                push_seg(out, prev, (pt.x, pt.y));
                prev = (pt.x, pt.y);
            }
        });
    }

    for &op in ops {
        match op {
            FastPathOp::MoveTo(x, y) => {
                if *has_open {
                    push_seg(out, *cur, *start);
                }
                let p = xform(c, x, y);
                *cur = p;
                *start = p;
                *has_open = true;
            }
            FastPathOp::LineTo(x, y) => {
                let p = xform(c, x, y);
                push_seg(out, *cur, p);
                *cur = p;
            }
            FastPathOp::CurveTo(x1, y1, x2, y2, x3, y3) => {
                let p1 = xform(c, x1, y1);
                let p2 = xform(c, x2, y2);
                let p3 = xform(c, x3, y3);
                push_cubic(out, *cur, p1, p2, p3);
                *cur = p3;
            }
            FastPathOp::CurveToV(x2, y2, x3, y3) => {
                let p2 = xform(c, x2, y2);
                let p3 = xform(c, x3, y3);
                push_cubic(out, *cur, *cur, p2, p3);
                *cur = p3;
            }
            FastPathOp::Rect(x, y, rw, rh) => {
                if *has_open {
                    push_seg(out, *cur, *start);
                }
                let p0 = xform(c, x, y);
                let p1 = xform(c, x + rw, y);
                let p2 = xform(c, x + rw, y + rh);
                let p3 = xform(c, x, y + rh);
                push_seg(out, p0, p1);
                push_seg(out, p1, p2);
                push_seg(out, p2, p3);
                push_seg(out, p3, p0);
                *cur = p0;
                *start = p0;
                *has_open = false;
            }
            FastPathOp::Close => {
                if *has_open {
                    push_seg(out, *cur, *start);
                    *cur = *start;
                    *has_open = false;
                }
            }
        }
    }
}

/// Extract a single axis-aligned device-space [`Rect`] from `ops` under `ctm`
/// (supporting both `re` and 4-vertex closed axis-aligned polygons written with
/// `m`/`l`/`c`/`v`/`y`/`h`), returning `None` for any non-rectangular or rotated
/// clip path.
fn extract_axis_aligned_clip_rect(ops: &[FastPathOp], ctm: Affine) -> Option<Rect> {
    if ops.is_empty() {
        return None;
    }
    let c = ctm.as_coeffs();
    let xform = |x: f64, y: f64| -> (f64, f64) {
        (c[0] * x + c[2] * y + c[4], c[1] * x + c[3] * y + c[5])
    };
    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(6);
    let mut subpaths = 0usize;
    let mut cur = (0.0, 0.0);
    for &op in ops {
        match op {
            FastPathOp::Rect(x, y, w, h) => {
                subpaths += 1;
                if subpaths > 1 {
                    return None;
                }
                pts.push(xform(x, y));
                pts.push(xform(x + w, y));
                pts.push(xform(x + w, y + h));
                pts.push(xform(x, y + h));
                cur = pts[0];
            }
            FastPathOp::MoveTo(x, y) => {
                subpaths += 1;
                if subpaths > 1 {
                    return None;
                }
                cur = xform(x, y);
                pts.push(cur);
            }
            FastPathOp::LineTo(x, y) => {
                cur = xform(x, y);
                pts.push(cur);
            }
            FastPathOp::CurveTo(x1, y1, x2, y2, x3, y3) => {
                let p1 = xform(x1, y1);
                let p2 = xform(x2, y2);
                let p3 = xform(x3, y3);
                // Only accept straight-line Béziers.
                let dx = p3.0 - cur.0;
                let dy = p3.1 - cur.1;
                let len2 = dx * dx + dy * dy;
                let c1 = (p1.0 - cur.0) * dy - (p1.1 - cur.1) * dx;
                let c2 = (p2.0 - cur.0) * dy - (p2.1 - cur.1) * dx;
                if c1 * c1 > 1e-4 * len2 + 1e-8 || c2 * c2 > 1e-4 * len2 + 1e-8 {
                    return None;
                }
                cur = p3;
                pts.push(cur);
            }
            FastPathOp::CurveToV(x2, y2, x3, y3) => {
                let p2 = xform(x2, y2);
                let p3 = xform(x3, y3);
                let dx = p3.0 - cur.0;
                let dy = p3.1 - cur.1;
                let len2 = dx * dx + dy * dy;
                let c2 = (p2.0 - cur.0) * dy - (p2.1 - cur.1) * dx;
                if c2 * c2 > 1e-4 * len2 + 1e-8 {
                    return None;
                }
                cur = p3;
                pts.push(cur);
            }
            FastPathOp::Close => {}
        }
        if pts.len() > 8 {
            return None;
        }
    }
    // Deduplicate consecutive identical points & closing duplicate.
    let mut clean: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    for p in pts {
        if clean
            .last()
            .is_none_or(|&(lx, ly)| (p.0 - lx).abs() > 1e-4 || (p.1 - ly).abs() > 1e-4)
        {
            clean.push(p);
        }
    }
    if clean.len() > 1 {
        let first = clean[0];
        let last = *clean.last().unwrap();
        if (first.0 - last.0).abs() <= 1e-4 && (first.1 - last.1).abs() <= 1e-4 {
            clean.pop();
        }
    }
    if clean.len() != 4 {
        return None;
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(x, y) in &clean {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    // Verify all 4 edges are axis-aligned and all 4 corners lie on the bbox corners.
    for i in 0..4 {
        let a = clean[i];
        let b = clean[(i + 1) % 4];
        let horiz = (a.1 - b.1).abs() <= 1e-3;
        let vert = (a.0 - b.0).abs() <= 1e-3;
        if !(horiz ^ vert) {
            return None;
        }
        let on_x = (a.0 - min_x).abs() <= 1e-3 || (a.0 - max_x).abs() <= 1e-3;
        let on_y = (a.1 - min_y).abs() <= 1e-3 || (a.1 - max_y).abs() <= 1e-3;
        if !(on_x && on_y) {
            return None;
        }
    }
    Some(Rect::new(min_x, min_y, max_x, max_y))
}

/// Check whether `ctm` is isotropic (uniform scale + rotation/reflection + translation)
/// so a circle in user space maps to an exact circle in device space, returning its
/// scalar scale factor if so.
#[inline]
fn isotropic_scale(ctm: Affine) -> Option<f64> {
    let [a, b, c, d, _, _] = ctm.as_coeffs();
    let s1 = a * a + b * b;
    let s2 = c * c + d * d;
    if s1 <= 0.0 || s2 <= 0.0 {
        return None;
    }
    let dot = a * c + b * d;
    let tol = 1e-4 * s1.max(s2);
    if (s1 - s2).abs() <= tol && dot.abs() <= tol {
        Some(s1.sqrt())
    } else {
        None
    }
}

/// Rasterise batches of same-color zero-length round-cap strokes (`x y m x y l S`
/// with `1 J`) into a 4×4 supersampled subpixel bitmask (`2 bytes/pixel`) in
/// parallel across CPU cores, then composite onto `rgba`.
fn rasterise_zero_len_dots(
    batches: &[(&[(f32, f32)], Affine, Option<Rect>, f64)],
    rgb: [u8; 3],
    width: u32,
    height: u32,
    rgba: &mut [u8],
) {
    use std::sync::atomic::{AtomicU16, Ordering};

    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || batches.is_empty() {
        return;
    }

    let mask: Vec<AtomicU16> = (0..w * h).map(|_| AtomicU16::new(0)).collect();
    let gw_max = (w as i32) * 4 - 1;
    let gh_max = (h as i32) * 4 - 1;

    let splat_slice = |dots: &[(f32, f32)], ctm: Affine, clip: Option<Rect>, r_px: f64| {
        let [a, b, c, d, e, f] = ctm.as_coeffs();
        let a = a as f32;
        let b = b as f32;
        let c = c as f32;
        let d = d as f32;
        let e = e as f32;
        let f = f as f32;

        let r4 = (r_px * 4.0) as f32;
        let r4_sq = r4 * r4;
        let (gx_lo, gy_lo, gx_hi, gy_hi) = match clip {
            Some(cr) => (
                ((cr.x0 * 4.0 - 0.5).ceil() as i32).clamp(0, gw_max + 1),
                ((cr.y0 * 4.0 - 0.5).ceil() as i32).clamp(0, gh_max + 1),
                ((cr.x1 * 4.0 - 0.5).floor() as i32).clamp(-1, gw_max),
                ((cr.y1 * 4.0 - 0.5).floor() as i32).clamp(-1, gh_max),
            ),
            None => (0, 0, gw_max, gh_max),
        };
        if gx_lo > gx_hi || gy_lo > gy_hi {
            return;
        }
        let cx_min = (gx_lo as f32 + 0.5) - r4;
        let cx_max = (gx_hi as f32 + 0.5) + r4;
        let cy_min = (gy_lo as f32 + 0.5) - r4;
        let cy_max = (gy_hi as f32 + 0.5) + r4;

        for &(ux, uy) in dots {
            let cx4 = (a * ux + c * uy + e) * 4.0;
            let cy4 = (b * ux + d * uy + f) * 4.0;
            if cx4 < cx_min || cx4 > cx_max || cy4 < cy_min || cy4 > cy_max {
                continue;
            }
            let x0 = ((cx4 - r4 - 0.5).ceil() as i32).max(gx_lo);
            let x1 = ((cx4 + r4 - 0.5).floor() as i32).min(gx_hi);
            if x0 > x1 {
                continue;
            }
            let y0 = ((cy4 - r4 - 0.5).ceil() as i32).max(gy_lo);
            let y1 = ((cy4 + r4 - 0.5).floor() as i32).min(gy_hi);
            if y0 > y1 {
                continue;
            }
            if x0 == x1 && y0 == y1 {
                // Fast common path for sub-pixel disks (r < 0.25 px): single subpixel test.
                let dx = (x0 as f32 + 0.5) - cx4;
                let dy = (y0 as f32 + 0.5) - cy4;
                if dx * dx + dy * dy <= r4_sq {
                    let px = (x0 >> 2) as usize;
                    let py = (y0 >> 2) as usize;
                    let bit = 1u16 << (((y0 & 3) << 2) | (x0 & 3));
                    let slot = &mask[py * w + px];
                    if (slot.load(Ordering::Relaxed) & bit) == 0 {
                        slot.fetch_or(bit, Ordering::Relaxed);
                    }
                }
                continue;
            }
            for gy in y0..=y1 {
                let dy = (gy as f32 + 0.5) - cy4;
                let dy2 = dy * dy;
                if dy2 > r4_sq {
                    continue;
                }
                let py = (gy >> 2) as usize;
                let sy_shift = (gy & 3) << 2;
                let row_base = py * w;
                for gx in x0..=x1 {
                    let dx = (gx as f32 + 0.5) - cx4;
                    if dx * dx + dy2 <= r4_sq {
                        let px = (gx >> 2) as usize;
                        let bit = 1u16 << (sy_shift | (gx & 3));
                        let slot = &mask[row_base + px];
                        if (slot.load(Ordering::Relaxed) & bit) == 0 {
                            slot.fetch_or(bit, Ordering::Relaxed);
                        }
                    }
                }
            }
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        // Flatten batches into ~16k-dot parallel work units for balanced multi-core scaling.
        const DOT_CHUNK: usize = 16_384;
        let mut work: Vec<(&[(f32, f32)], Affine, Option<Rect>, f64)> = Vec::new();
        for &(dots, ctm, clip, r_px) in batches {
            for chunk in dots.chunks(DOT_CHUNK) {
                work.push((chunk, ctm, clip, r_px));
            }
        }
        work.par_iter().for_each(|&(chunk, ctm, clip, r_px)| {
            splat_slice(chunk, ctm, clip, r_px);
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        for &(dots, ctm, clip, r_px) in batches {
            splat_slice(dots, ctm, clip, r_px);
        }
    }

    let sr = f32::from(rgb[0]);
    let sg = f32::from(rgb[1]);
    let sb = f32::from(rgb[2]);
    let row_bytes = w * 4;
    for_each_chunk_mut(rgba, row_bytes, |y, row| {
        let mrow = &mask[y * w..(y + 1) * w];
        for (x, cell) in mrow.iter().enumerate() {
            let bits = cell.load(Ordering::Relaxed);
            if bits == 0 {
                continue;
            }
            let off = x * 4;
            if bits == 0xFFFF {
                row[off] = rgb[0];
                row[off + 1] = rgb[1];
                row[off + 2] = rgb[2];
                row[off + 3] = 255;
            } else {
                let a = bits.count_ones() as f32 * (1.0 / 16.0);
                let inv = 1.0 - a;
                row[off] = (row[off] as f32 * inv + sr * a + 0.5).clamp(0.0, 255.0) as u8;
                row[off + 1] = (row[off + 1] as f32 * inv + sg * a + 0.5).clamp(0.0, 255.0) as u8;
                row[off + 2] = (row[off + 2] as f32 * inv + sb * a + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
    });
}

/// Persistent 4×4 supersampled subpixel palette canvas for consecutive layers
/// of zero-length round-cap strokes (`<= 4 MP` canvases).
///
/// Each of the 16 subpixels per pixel stores an `AtomicU8` palette index (`0` =
/// untouched background, `1..=255` = painted dot layer color). Overlapping dot
/// layers overwrite the exact covered subpixels in PDF painter's order using
/// lock-free `store(Relaxed)` writes and resolve once at the end by averaging
/// the 16 subpixels per pixel.
#[cfg(not(target_arch = "wasm32"))]
struct DotSubpixelCanvas {
    width: usize,
    height: usize,
    /// `width * height * 16` subpixels stored pixel-major (`(py * w + px) * 16 + sy * 4 + sx`).
    sub_buf: Vec<std::sync::atomic::AtomicU8>,
    palette: Vec<[u8; 3]>,
}

#[cfg(not(target_arch = "wasm32"))]
impl DotSubpixelCanvas {
    fn new(width: usize, height: usize) -> Self {
        use std::sync::atomic::AtomicU8;
        Self {
            width,
            height,
            sub_buf: (0..width * height * 16).map(|_| AtomicU8::new(0)).collect(),
            palette: vec![[0, 0, 0]],
        }
    }

    fn is_empty(&self) -> bool {
        self.palette.len() <= 1
    }

    fn clear(&mut self) {
        use std::sync::atomic::Ordering;
        for slot in &self.sub_buf {
            slot.store(0, Ordering::Relaxed);
        }
        self.palette.truncate(1);
    }

    /// Paint batches of same-color dots into the 4×4 subpixel grid in parallel.
    /// Returns `false` if the 255-color palette is full (caller should resolve & clear first).
    fn splat_batches(
        &mut self,
        batches: &[(&[(f32, f32)], Affine, Option<Rect>, f64)],
        rgb: [u8; 3],
    ) -> bool {
        use std::sync::atomic::Ordering;
        if batches.is_empty() {
            return true;
        }
        let color_id: u8 = if self.palette.len() > 1 && *self.palette.last().unwrap() == rgb {
            (self.palette.len() - 1) as u8
        } else if self.palette.len() < 256 {
            let id = self.palette.len() as u8;
            self.palette.push(rgb);
            id
        } else {
            return false;
        };

        let w = self.width;
        let h = self.height;
        let gw_max = (w as i32) * 4 - 1;
        let gh_max = (h as i32) * 4 - 1;
        let sub_buf = &self.sub_buf;

        const DOT_CHUNK: usize = 16_384;
        let mut work: Vec<(&[(f32, f32)], Affine, Option<Rect>, f64)> = Vec::new();
        for &(dots, ctm, clip, r_px) in batches {
            for chunk in dots.chunks(DOT_CHUNK) {
                work.push((chunk, ctm, clip, r_px));
            }
        }

        work.par_iter().for_each(|&(dots, ctm, clip, r_px)| {
            let [a, b, c, d, e, f] = ctm.as_coeffs();
            let a = a as f32;
            let b = b as f32;
            let c = c as f32;
            let d = d as f32;
            let e = e as f32;
            let f = f as f32;

            let r4 = (r_px * 4.0) as f32;
            let r4_sq = r4 * r4;
            let (gx_lo, gy_lo, gx_hi, gy_hi) = match clip {
                Some(cr) => (
                    ((cr.x0 * 4.0 - 0.5).ceil() as i32).clamp(0, gw_max + 1),
                    ((cr.y0 * 4.0 - 0.5).ceil() as i32).clamp(0, gh_max + 1),
                    ((cr.x1 * 4.0 - 0.5).floor() as i32).clamp(-1, gw_max),
                    ((cr.y1 * 4.0 - 0.5).floor() as i32).clamp(-1, gh_max),
                ),
                None => (0, 0, gw_max, gh_max),
            };
            if gx_lo > gx_hi || gy_lo > gy_hi {
                return;
            }
            let cx_min = (gx_lo as f32 + 0.5) - r4;
            let cx_max = (gx_hi as f32 + 0.5) + r4;
            let cy_min = (gy_lo as f32 + 0.5) - r4;
            let cy_max = (gy_hi as f32 + 0.5) + r4;

            for &(ux, uy) in dots {
                let cx4 = (a * ux + c * uy + e) * 4.0;
                let cy4 = (b * ux + d * uy + f) * 4.0;
                if cx4 < cx_min || cx4 > cx_max || cy4 < cy_min || cy4 > cy_max {
                    continue;
                }
                let x0 = ((cx4 - r4 - 0.5).ceil() as i32).max(gx_lo);
                let x1 = ((cx4 + r4 - 0.5).floor() as i32).min(gx_hi);
                if x0 > x1 {
                    continue;
                }
                let y0 = ((cy4 - r4 - 0.5).ceil() as i32).max(gy_lo);
                let y1 = ((cy4 + r4 - 0.5).floor() as i32).min(gy_hi);
                if y0 > y1 {
                    continue;
                }
                if x0 == x1 && y0 == y1 {
                    let dx = (x0 as f32 + 0.5) - cx4;
                    let dy = (y0 as f32 + 0.5) - cy4;
                    if dx * dx + dy * dy <= r4_sq {
                        let px = (x0 >> 2) as usize;
                        let py = (y0 >> 2) as usize;
                        let sub = (((y0 & 3) << 2) | (x0 & 3)) as usize;
                        let slot = &sub_buf[(py * w + px) * 16 + sub];
                        if slot.load(Ordering::Relaxed) != color_id {
                            slot.store(color_id, Ordering::Relaxed);
                        }
                    }
                    continue;
                }
                for gy in y0..=y1 {
                    let dy = (gy as f32 + 0.5) - cy4;
                    let dy2 = dy * dy;
                    if dy2 > r4_sq {
                        continue;
                    }
                    let py = (gy >> 2) as usize;
                    let sy_shift = ((gy & 3) << 2) as usize;
                    let row_base = py * w;
                    for gx in x0..=x1 {
                        let dx = (gx as f32 + 0.5) - cx4;
                        if dx * dx + dy2 <= r4_sq {
                            let px = (gx >> 2) as usize;
                            let sub = sy_shift | (gx & 3) as usize;
                            let slot = &sub_buf[(row_base + px) * 16 + sub];
                            if slot.load(Ordering::Relaxed) != color_id {
                                slot.store(color_id, Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
        });
        true
    }

    fn resolve_onto(&self, rgba: &mut [u8]) {
        use std::sync::atomic::Ordering;
        if self.is_empty() {
            return;
        }
        let w = self.width;
        let palette = &self.palette;
        let sub_buf = &self.sub_buf;
        let row_bytes = w * 4;
        for_each_chunk_mut(rgba, row_bytes, |y, row| {
            let row_sub_base = y * w * 16;
            for x in 0..w {
                let base = row_sub_base + x * 16;
                let s0 = sub_buf[base].load(Ordering::Relaxed);
                let mut all_same = true;
                for k in 1..16 {
                    if sub_buf[base + k].load(Ordering::Relaxed) != s0 {
                        all_same = false;
                        break;
                    }
                }
                if all_same {
                    if s0 != 0 {
                        let c = palette[s0 as usize];
                        let off = x * 4;
                        row[off] = c[0];
                        row[off + 1] = c[1];
                        row[off + 2] = c[2];
                        row[off + 3] = 255;
                    }
                    continue;
                }
                let off = x * 4;
                let bg = [u32::from(row[off]), u32::from(row[off + 1]), u32::from(row[off + 2])];
                let (mut r_sum, mut g_sum, mut b_sum) = (0u32, 0u32, 0u32);
                for k in 0..16 {
                    let idx = sub_buf[base + k].load(Ordering::Relaxed);
                    if idx == 0 {
                        r_sum += bg[0];
                        g_sum += bg[1];
                        b_sum += bg[2];
                    } else {
                        let c = palette[idx as usize];
                        r_sum += u32::from(c[0]);
                        g_sum += u32::from(c[1]);
                        b_sum += u32::from(c[2]);
                    }
                }
                row[off] = ((r_sum + 8) >> 4) as u8;
                row[off + 1] = ((g_sum + 8) >> 4) as u8;
                row[off + 2] = ((b_sum + 8) >> 4) as u8;
                row[off + 3] = 255;
            }
        });
    }
}

enum ChunkDrawOp {
    SaveState,
    RestoreState,
    ConcatMatrix(Affine),
    SetFillRgb([u8; 3]),
    SetStrokeRgb([u8; 3]),
    SetLineWidth(f64),
    SetLineCap(hayro::vello_cpu::kurbo::Cap),
    SetLineJoin(hayro::vello_cpu::kurbo::Join),
    SetMiterLimit(f64),
    SetDash(Vec<f64>, f64),
    ClipRect {
        op_start: u32,
        op_len: u32,
        continues_prev: bool,
    },
    Fill {
        op_start: u32,
        op_len: u32,
        even_odd: bool,
        continues_prev: bool,
    },
    Stroke {
        op_start: u32,
        op_len: u32,
        continues_prev: bool,
    },
    ZeroLenDots {
        start: u32,
        len: u32,
    },
    EndPath {
        continues_prev: bool,
    },
}

#[cfg(not(target_arch = "wasm32"))]
struct MassiveChunkOut {
    ok: bool,
    /// True if this chunk encountered `cm`, `W`, or `W*`.
    has_xform_or_clip: bool,
    /// True if this chunk culled or sub-pixel-splatted any non-zero-length path
    /// assuming `ctm == base_transform` and no clip.
    did_cull_or_splat: bool,
    /// `(pixel_idx, cov)` for sub-pixel splats painted before the chunk set its
    /// own `fill_rgb` (resolved sequentially using previous chunk's exit color).
    inherited_splats: Vec<(u32, f32)>,
    /// Sparse `(pixel_idx, [r*cov, g*cov, b*cov, cov])` splats with known color.
    splats: Vec<(u32, [f32; 4])>,
    /// Flat arena holding all `FastPathOp`s referenced by `draws` (one Vec per
    /// chunk instead of thousands of small per-path Vec heap allocations).
    ops_arena: Vec<FastPathOp>,
    /// Flat arena holding user-space `(x, y)` coordinates of zero-length strokes.
    zero_dots: Vec<(f32, f32)>,
    draws: Vec<ChunkDrawOp>,
    /// Any unpainted path ops left open at the end of this chunk (e.g. a giant
    /// multi-chunk path) to be stitched onto the next chunk's first paint op!
    tail_path_ops: Vec<FastPathOp>,
    /// True if a `W`/`W*` clip was seen at the end of this chunk before its `n`.
    tail_pending_clip: bool,
    visible_text: Vec<u8>,
    exit_fill_rgb: Option<[u8; 3]>,
}

/// Find a safe PDF statement split index near the end of `buf` right after a
/// complete operator token (`ET`, `Q`, `f`, `F`, `f*`, `S`, `s`, `n`, `h`,
/// `re`, `m`, `l`, `c`, `v`, `y`, `rg`, `RG`, `w`, `scn`, `SCN`) followed by
/// whitespace, verified to be outside literal strings `(...)`, arrays `[...]`,
/// and `BT..ET` text blocks.
#[cfg(not(target_arch = "wasm32"))]
fn find_safe_pdf_op_split(buf: &[u8]) -> Option<usize> {
    let scan_start = buf.len().saturating_sub(16 * 1024);
    let tail = &buf[scan_start..];
    // Forward-scan the last 16 KiB so paren depth & BT..ET nesting are exact!
    let mut i = 0usize;
    let n = tail.len();
    // Skip partial first line of `tail` if scan_start > 0.
    if scan_start > 0 {
        while i < n && tail[i] != b'\n' {
            i += 1;
        }
        if i < n {
            i += 1;
        }
    }
    let mut in_text = false;
    let mut best_paint: Option<usize> = None;
    let mut best_op: Option<usize> = None;

    while i < n {
        let b = tail[i];
        if b <= b' ' {
            i += 1;
            continue;
        }
        if b == b'%' {
            while i < n && tail[i] != b'\n' && tail[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        if b == b'(' {
            i += 1;
            let mut pd = 1usize;
            while i < n && pd > 0 {
                match tail[i] {
                    b'\\' => i += 2,
                    b'(' => {
                        pd += 1;
                        i += 1;
                    }
                    b')' => {
                        pd -= 1;
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            continue;
        }
        if b == b'[' {
            i += 1;
            let mut d = 1usize;
            while i < n && d > 0 {
                match tail[i] {
                    b'(' => {
                        i += 1;
                        let mut pd = 1usize;
                        while i < n && pd > 0 {
                            match tail[i] {
                                b'\\' => i += 2,
                                b'(' => {
                                    pd += 1;
                                    i += 1;
                                }
                                b')' => {
                                    pd -= 1;
                                    i += 1;
                                }
                                _ => i += 1,
                            }
                        }
                    }
                    b'[' => {
                        d += 1;
                        i += 1;
                    }
                    b']' => {
                        d -= 1;
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            continue;
        }
        if b == b']' || b == b'>' || b == b')' {
            i += 1;
            continue;
        }
        if b == b'<' || b == b'/' || b.is_ascii_digit() || b == b'-' || b == b'+' || b == b'.' {
            i += 1;
            while i < n && tail[i] > b' ' && !matches!(tail[i], b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'/' | b'%') {
                i += 1;
            }
            continue;
        }
        let s = i;
        i += 1;
        while i < n && tail[i] > b' ' && !matches!(tail[i], b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'/' | b'%') {
            i += 1;
        }
        // Only accept split points where the operator is followed by a delimiter
        // or whitespace (not truncated at EOF); never abort the loop on
        // tightly-packed delimiters like `BT/F1` or `Td(...)`!
        let op = &tail[s..i];
        if op == b"BT" {
            in_text = true;
        } else if op == b"ET" {
            if !in_text {
                // `scan_start` landed inside a `BT..ET` block; discard any
                // earlier tentative split points before this closing `ET`.
                best_paint = None;
                best_op = None;
            }
            in_text = false;
            if i < n && tail[i] <= b' ' {
                best_paint = Some(scan_start + i + 1);
            } else if i < n {
                best_paint = Some(scan_start + i);
            }
        } else if !in_text && i < n {
            let split_pos = if tail[i] <= b' ' {
                scan_start + i + 1
            } else {
                scan_start + i
            };
            match op {
                b"f" | b"F" | b"f*" | b"S" | b"s" | b"n" | b"Q" => {
                    best_paint = Some(split_pos);
                }
                b"h" | b"re" | b"m" | b"l" | b"c" | b"v" | b"y" | b"rg" | b"RG" | b"g"
                | b"G" | b"w" | b"scn" | b"SCN" => {
                    best_op = Some(split_pos);
                }
                _ => {}
            }
        }
    }
    best_paint.or(best_op)
}

/// Parse one operator-aligned chunk of a massive vector/text stream in parallel
/// on a `rayon` worker. Supports `v`/`y` cubic Béziers, `[arr] phase d` dashes,
/// `q`/`Q`/`cm`, axis-aligned rect `W n`/`W* n`, and zero-length dot compaction;
/// returns `ok = false` on any unmodelled operator so the caller declines cleanly.
#[cfg(not(target_arch = "wasm32"))]
fn parse_massive_chunk_parallel(
    chunk: &[u8],
    base_transform: Affine,
    width: u16,
    height: u16,
) -> MassiveChunkOut {
    let w_f = f64::from(width);
    let h_f = f64::from(height);
    let w_i = i32::from(width);
    let h_i = i32::from(height);
    let scale = max_scale_factor(base_transform).max(1e-12);
    let c = base_transform.as_coeffs();

    let mut out = MassiveChunkOut {
        ok: true,
        has_xform_or_clip: false,
        did_cull_or_splat: false,
        inherited_splats: Vec::new(),
        splats: Vec::new(),
        ops_arena: Vec::new(),
        zero_dots: Vec::new(),
        draws: Vec::new(),
        tail_path_ops: Vec::new(),
        tail_pending_clip: false,
        visible_text: Vec::new(),
        exit_fill_rgb: None,
    };
    let mut first_paint_seen = false;
    let mut allow_cull_splat = true;

    let mut fill_rgb = [0u8; 3];
    let mut has_fill_rgb = false;
    let mut dirty_fill_rgb = false;
    let mut stroke_rgb = [0u8; 3];
    let mut has_stroke_rgb = false;
    let mut dirty_stroke_rgb = false;
    let mut line_width = 1.0f64;
    let mut has_line_width = false;
    let mut dirty_lw = false;
    let mut line_cap = hayro::vello_cpu::kurbo::Cap::Butt;
    let mut known_non_round_cap = false;
    let mut dirty_cap = false;
    let mut line_join = hayro::vello_cpu::kurbo::Join::Miter;
    let mut dirty_join = false;
    let mut miter_limit = 10.0f64;
    let mut dirty_miter = false;
    let mut dash_array: Vec<f64> = Vec::new();
    let mut dash_phase = 0.0f64;
    let mut has_dash = false;
    let mut dirty_dash = false;
    let mut fill_cs_comps = 3u8;
    let mut stroke_cs_comps = 3u8;

    let mut nums = [0.0f64; 8];
    let mut num_spans = [(0usize, 0usize); 8];
    let mut n_nums = 0usize;
    let mut last_name: &[u8] = b"";
    let mut last_array: [f64; 16] = [0.0; 16];
    let mut last_array_len: usize = 0;
    let mut last_array_valid = false;

    let mut path_ops: Vec<FastPathOp> = Vec::with_capacity(64);
    let mut p_min_x = f64::INFINITY;
    let mut p_min_y = f64::INFINITY;
    let mut p_max_x = f64::NEG_INFINITY;
    let mut p_max_y = f64::NEG_INFINITY;
    let mut cur_x = 0.0f64;
    let mut cur_y = 0.0f64;
    let mut sub_x = 0.0f64;
    let mut sub_y = 0.0f64;
    let mut has_cur_pt = false;
    let mut has_sub_pt = false;
    let mut pending_clip = false;

    let mut in_text = false;
    let mut bt_start = 0usize;
    let mut bt_font_size = 0.0f64;
    let mut bt_tm_scale = 1.0f64;
    let mut last_text_rgb: Option<[u8; 3]> = None;

    macro_rules! flush_fill_state {
        () => {
            if dirty_fill_rgb {
                out.draws.push(ChunkDrawOp::SetFillRgb(fill_rgb));
                dirty_fill_rgb = false;
            }
        };
    }
    macro_rules! flush_stroke_state {
        () => {
            if dirty_stroke_rgb {
                out.draws.push(ChunkDrawOp::SetStrokeRgb(stroke_rgb));
                dirty_stroke_rgb = false;
            }
            if dirty_lw {
                out.draws.push(ChunkDrawOp::SetLineWidth(line_width));
                dirty_lw = false;
            }
            if dirty_cap {
                out.draws.push(ChunkDrawOp::SetLineCap(line_cap));
                dirty_cap = false;
            }
            if dirty_join {
                out.draws.push(ChunkDrawOp::SetLineJoin(line_join));
                dirty_join = false;
            }
            if dirty_miter {
                out.draws.push(ChunkDrawOp::SetMiterLimit(miter_limit));
                dirty_miter = false;
            }
            if dirty_dash {
                out.draws
                    .push(ChunkDrawOp::SetDash(dash_array.clone(), dash_phase));
                dirty_dash = false;
            }
        };
    }
    macro_rules! flush_all_state {
        () => {
            flush_fill_state!();
            flush_stroke_state!();
        };
    }

    #[inline(always)]
    fn push_pt(
        c: &[f64; 6],
        x: f64,
        y: f64,
        min_x: &mut f64,
        min_y: &mut f64,
        max_x: &mut f64,
        max_y: &mut f64,
    ) {
        let tx = c[0] * x + c[2] * y + c[4];
        let ty = c[1] * x + c[3] * y + c[5];
        if tx < *min_x {
            *min_x = tx;
        }
        if ty < *min_y {
            *min_y = ty;
        }
        if tx > *max_x {
            *max_x = tx;
        }
        if ty > *max_y {
            *max_y = ty;
        }
    }

    let len = chunk.len();
    let mut i = 0usize;
    while i < len {
        let b = chunk[i];
        if b <= b' ' {
            i += 1;
            continue;
        }
        if b == b'%' {
            i += 1;
            while i < len && chunk[i] != b'\n' && chunk[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        if b == b'(' {
            i += 1;
            let mut pdepth = 1usize;
            while i < len && pdepth > 0 {
                match chunk[i] {
                    b'\\' => i += 2,
                    b'(' => {
                        pdepth += 1;
                        i += 1;
                    }
                    b')' => {
                        pdepth -= 1;
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            if pdepth > 0 {
                out.ok = false;
                return out;
            }
            continue;
        }
        if b == b'<' {
            if i + 1 < len && chunk[i + 1] == b'<' {
                i += 2;
                let mut d = 1usize;
                while i + 1 < len && d > 0 {
                    if chunk[i] == b'<' && chunk[i + 1] == b'<' {
                        d += 1;
                        i += 2;
                    } else if chunk[i] == b'>' && chunk[i + 1] == b'>' {
                        d -= 1;
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
            } else {
                i += 1;
                while i < len && chunk[i] != b'>' {
                    i += 1;
                }
                i = (i + 1).min(len);
            }
            continue;
        }
        if b == b'[' {
            i += 1;
            if in_text {
                let mut d = 1usize;
                while i < len && d > 0 {
                    match chunk[i] {
                        b'(' => {
                            i += 1;
                            let mut pd = 1usize;
                            while i < len && pd > 0 {
                                match chunk[i] {
                                    b'\\' => i += 2,
                                    b'(' => {
                                        pd += 1;
                                        i += 1;
                                    }
                                    b')' => {
                                        pd -= 1;
                                        i += 1;
                                    }
                                    _ => i += 1,
                                }
                            }
                        }
                        b'[' => {
                            d += 1;
                            i += 1;
                        }
                        b']' => {
                            d -= 1;
                            i += 1;
                        }
                        _ => i += 1,
                    }
                }
            } else if let Some(cnt) = parse_pdf_num_array(chunk, &mut i, &mut last_array) {
                last_array_len = cnt;
                last_array_valid = true;
            } else {
                last_array_len = 0;
                last_array_valid = false;
            }
            continue;
        }
        if b == b'/' {
            let start = i + 1;
            i += 1;
            while i < len
                && chunk[i] > b' '
                && !matches!(
                    chunk[i],
                    b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'/' | b'%'
                )
            {
                i += 1;
            }
            last_name = &chunk[start..i];
            continue;
        }
        if b.is_ascii_digit() || b == b'-' || b == b'+' || b == b'.' {
            if in_text {
                let start = i;
                i += 1;
                while i < len
                    && chunk[i] > b' '
                    && !matches!(
                        chunk[i],
                        b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'/' | b'%'
                    )
                {
                    i += 1;
                }
                if n_nums < 8 {
                    num_spans[n_nums] = (start, i);
                    n_nums += 1;
                }
            } else if let Some(v) = scan_parse_f64(chunk, &mut i) {
                if n_nums < 8 {
                    nums[n_nums] = v;
                    n_nums += 1;
                }
            }
            continue;
        }

        let op_start = i;
        i += 1;
        while i < len
            && chunk[i] > b' '
            && !matches!(
                chunk[i],
                b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'/' | b'%'
            )
        {
            i += 1;
        }
        let op = &chunk[op_start..i];

        if in_text {
            match op {
                b"Tf" if n_nums >= 1 => {
                    let (a, b) = num_spans[n_nums - 1];
                    if let Some(v) = fast_parse_f64(&chunk[a..b]) {
                        bt_font_size = v.abs();
                    }
                }
                b"Tm" if n_nums >= 4 => {
                    let p = |idx: usize| -> f64 {
                        let (a, b) = num_spans[idx];
                        fast_parse_f64(&chunk[a..b]).unwrap_or(0.0)
                    };
                    let a = p(n_nums - 6.min(n_nums));
                    let b_ = p(n_nums - 5.min(n_nums));
                    let cc = p(n_nums - 4.min(n_nums));
                    let d = p(n_nums - 3.min(n_nums));
                    bt_tm_scale = (a.hypot(b_)).max(cc.hypot(d));
                }
                b"ET" => {
                    in_text = false;
                    let eff_px = bt_font_size * bt_tm_scale * scale;
                    if eff_px >= 0.7 {
                        if !has_fill_rgb {
                            out.ok = false;
                            return out;
                        }
                        if last_text_rgb != Some(fill_rgb) {
                            let [r, g, bl] = fill_rgb;
                            out.visible_text.extend_from_slice(
                                format!(
                                    "{:.4} {:.4} {:.4} rg ",
                                    f64::from(r) / 255.0,
                                    f64::from(g) / 255.0,
                                    f64::from(bl) / 255.0
                                )
                                .as_bytes(),
                            );
                            last_text_rgb = Some(fill_rgb);
                        }
                        out.visible_text.extend_from_slice(&chunk[bt_start..i]);
                        out.visible_text.push(b'\n');
                    }
                }
                _ => {}
            }
            n_nums = 0;
            continue;
        }

        match op {
            b"BT" => {
                in_text = true;
                bt_start = op_start;
                bt_font_size = 0.0;
                bt_tm_scale = 1.0;
            }
            b"ET" => {
                out.ok = false;
                return out;
            }
            b"m" if n_nums >= 2 => {
                let x = nums[n_nums - 2];
                let y = nums[n_nums - 1];
                cur_x = x;
                cur_y = y;
                sub_x = x;
                sub_y = y;
                has_cur_pt = true;
                has_sub_pt = true;
                if allow_cull_splat {
                    push_pt(&c, x, y, &mut p_min_x, &mut p_min_y, &mut p_max_x, &mut p_max_y);
                }
                path_ops.push(FastPathOp::MoveTo(x, y));
            }
            b"l" if n_nums >= 2 => {
                let x = nums[n_nums - 2];
                let y = nums[n_nums - 1];
                cur_x = x;
                cur_y = y;
                has_cur_pt = true;
                if allow_cull_splat {
                    push_pt(&c, x, y, &mut p_min_x, &mut p_min_y, &mut p_max_x, &mut p_max_y);
                }
                path_ops.push(FastPathOp::LineTo(x, y));
            }
            b"c" if n_nums >= 6 => {
                let (x1, y1, x2, y2, x3, y3) = (
                    nums[n_nums - 6],
                    nums[n_nums - 5],
                    nums[n_nums - 4],
                    nums[n_nums - 3],
                    nums[n_nums - 2],
                    nums[n_nums - 1],
                );
                cur_x = x3;
                cur_y = y3;
                has_cur_pt = true;
                if allow_cull_splat {
                    push_pt(&c, x1, y1, &mut p_min_x, &mut p_min_y, &mut p_max_x, &mut p_max_y);
                    push_pt(&c, x2, y2, &mut p_min_x, &mut p_min_y, &mut p_max_x, &mut p_max_y);
                    push_pt(&c, x3, y3, &mut p_min_x, &mut p_min_y, &mut p_max_x, &mut p_max_y);
                }
                path_ops.push(FastPathOp::CurveTo(x1, y1, x2, y2, x3, y3));
            }
            b"v" if n_nums >= 4 => {
                let (x2, y2, x3, y3) = (
                    nums[n_nums - 4],
                    nums[n_nums - 3],
                    nums[n_nums - 2],
                    nums[n_nums - 1],
                );
                if allow_cull_splat {
                    push_pt(&c, x2, y2, &mut p_min_x, &mut p_min_y, &mut p_max_x, &mut p_max_y);
                    push_pt(&c, x3, y3, &mut p_min_x, &mut p_min_y, &mut p_max_x, &mut p_max_y);
                }
                if has_cur_pt {
                    path_ops.push(FastPathOp::CurveTo(cur_x, cur_y, x2, y2, x3, y3));
                } else {
                    path_ops.push(FastPathOp::CurveToV(x2, y2, x3, y3));
                }
                cur_x = x3;
                cur_y = y3;
                has_cur_pt = true;
            }
            b"y" if n_nums >= 4 => {
                let (x1, y1, x3, y3) = (
                    nums[n_nums - 4],
                    nums[n_nums - 3],
                    nums[n_nums - 2],
                    nums[n_nums - 1],
                );
                if allow_cull_splat {
                    push_pt(&c, x1, y1, &mut p_min_x, &mut p_min_y, &mut p_max_x, &mut p_max_y);
                    push_pt(&c, x3, y3, &mut p_min_x, &mut p_min_y, &mut p_max_x, &mut p_max_y);
                }
                cur_x = x3;
                cur_y = y3;
                has_cur_pt = true;
                path_ops.push(FastPathOp::CurveTo(x1, y1, x3, y3, x3, y3));
            }
            b"re" if n_nums >= 4 => {
                let (x, y, rw, rh) = (
                    nums[n_nums - 4],
                    nums[n_nums - 3],
                    nums[n_nums - 2],
                    nums[n_nums - 1],
                );
                cur_x = x;
                cur_y = y;
                sub_x = x;
                sub_y = y;
                has_cur_pt = true;
                has_sub_pt = true;
                if allow_cull_splat {
                    push_pt(&c, x, y, &mut p_min_x, &mut p_min_y, &mut p_max_x, &mut p_max_y);
                    push_pt(
                        &c,
                        x + rw,
                        y + rh,
                        &mut p_min_x,
                        &mut p_min_y,
                        &mut p_max_x,
                        &mut p_max_y,
                    );
                }
                path_ops.push(FastPathOp::Rect(x, y, rw, rh));
            }
            b"h" => {
                if has_sub_pt {
                    cur_x = sub_x;
                    cur_y = sub_y;
                } else {
                    has_cur_pt = false;
                }
                path_ops.push(FastPathOp::Close);
            }
            b"W" | b"W*" => {
                out.has_xform_or_clip = true;
                allow_cull_splat = false;
                pending_clip = true;
            }
            b"f" | b"F" | b"f*" => {
                if pending_clip {
                    out.ok = false;
                    return out;
                }
                let continues_prev = !first_paint_seen;
                first_paint_seen = true;
                if continues_prev || !allow_cull_splat {
                    flush_fill_state!();
                    let op_start = out.ops_arena.len() as u32;
                    let op_len = path_ops.len() as u32;
                    out.ops_arena.extend_from_slice(&path_ops);
                    out.draws.push(ChunkDrawOp::Fill {
                        op_start,
                        op_len,
                        even_odd: op == b"f*",
                        continues_prev,
                    });
                } else if !path_ops.is_empty() {
                    if p_max_x < 0.0 || p_max_y < 0.0 || p_min_x > w_f || p_min_y > h_f {
                        out.did_cull_or_splat = true;
                    } else {
                        let bw = p_max_x - p_min_x;
                        let bh = p_max_y - p_min_y;
                        if bw < 0.85 && bh < 0.85 {
                            out.did_cull_or_splat = true;
                            let cx = (0.5 * (p_min_x + p_max_x)).floor() as i32;
                            let cy = (0.5 * (p_min_y + p_max_y)).floor() as i32;
                            if cx >= 0 && cy >= 0 && cx < w_i && cy < h_i {
                                let cov = ((bw * bh) * 0.78) as f32;
                                if cov > 1e-4 {
                                    let idx = (cy as u32) * u32::from(width) + (cx as u32);
                                    if has_fill_rgb {
                                        out.splats.push((
                                            idx,
                                            [
                                                f32::from(fill_rgb[0]) * cov,
                                                f32::from(fill_rgb[1]) * cov,
                                                f32::from(fill_rgb[2]) * cov,
                                                cov,
                                            ],
                                        ));
                                    } else {
                                        out.inherited_splats.push((idx, cov));
                                    }
                                }
                            }
                        } else {
                            flush_fill_state!();
                            let op_start = out.ops_arena.len() as u32;
                            let op_len = path_ops.len() as u32;
                            out.ops_arena.extend_from_slice(&path_ops);
                            out.draws.push(ChunkDrawOp::Fill {
                                op_start,
                                op_len,
                                even_odd: op == b"f*",
                                continues_prev: false,
                            });
                        }
                    }
                }
                path_ops.clear();
                has_cur_pt = false;
                p_min_x = f64::INFINITY;
                p_min_y = f64::INFINITY;
                p_max_x = f64::NEG_INFINITY;
                p_max_y = f64::NEG_INFINITY;
            }
            b"S" | b"s" => {
                if pending_clip {
                    out.ok = false;
                    return out;
                }
                if op == b"s" && !path_ops.is_empty() {
                    path_ops.push(FastPathOp::Close);
                }
                let continues_prev = !first_paint_seen;
                first_paint_seen = true;

                // Fast zero-length stroke compaction (`x y m x y l S`):
                // independent of CTM/clip (stores raw user-space `(x, y)`),
                // and skips Butt/Square caps in O(0) bytes when known locally.
                if !continues_prev {
                    if let Some((zx, zy)) = is_zero_len_stroke(&path_ops) {
                        if !known_non_round_cap {
                            flush_stroke_state!();
                            let dot_idx = out.zero_dots.len() as u32;
                            out.zero_dots.push((zx as f32, zy as f32));
                            if let Some(ChunkDrawOp::ZeroLenDots { len, .. }) = out.draws.last_mut()
                            {
                                *len += 1;
                            } else {
                                out.draws.push(ChunkDrawOp::ZeroLenDots {
                                    start: dot_idx,
                                    len: 1,
                                });
                            }
                        }
                        path_ops.clear();
                        has_cur_pt = false;
                        p_min_x = f64::INFINITY;
                        p_min_y = f64::INFINITY;
                        p_max_x = f64::NEG_INFINITY;
                        p_max_y = f64::NEG_INFINITY;
                        n_nums = 0;
                        continue;
                    }
                }

                let dev_w = line_width * scale;
                if continues_prev || !allow_cull_splat {
                    flush_stroke_state!();
                    let op_start = out.ops_arena.len() as u32;
                    let op_len = path_ops.len() as u32;
                    out.ops_arena.extend_from_slice(&path_ops);
                    out.draws.push(ChunkDrawOp::Stroke {
                        op_start,
                        op_len,
                        continues_prev,
                    });
                } else if !path_ops.is_empty() {
                    if (has_line_width && dev_w < 0.015)
                        || p_max_x < -dev_w.max(2.0)
                        || p_max_y < -dev_w.max(2.0)
                        || p_min_x > w_f + dev_w.max(2.0)
                        || p_min_y > h_f + dev_w.max(2.0)
                    {
                        out.did_cull_or_splat = true;
                    } else {
                        let bw = p_max_x - p_min_x;
                        let bh = p_max_y - p_min_y;
                        let can_splat_stroke = has_line_width
                            && has_stroke_rgb
                            && has_dash
                            && dash_array.is_empty()
                            && bw < 0.85
                            && bh < 0.85
                            && dev_w < 1.0;
                        if can_splat_stroke {
                            out.did_cull_or_splat = true;
                            let cx = (0.5 * (p_min_x + p_max_x)).floor() as i32;
                            let cy = (0.5 * (p_min_y + p_max_y)).floor() as i32;
                            if cx >= 0 && cy >= 0 && cx < w_i && cy < h_i {
                                let cov = ((2.0 * (bw + bh) * dev_w).min(1.0)) as f32;
                                if cov > 1e-4 {
                                    let idx = (cy as u32) * u32::from(width) + (cx as u32);
                                    out.splats.push((
                                        idx,
                                        [
                                            f32::from(stroke_rgb[0]) * cov,
                                            f32::from(stroke_rgb[1]) * cov,
                                            f32::from(stroke_rgb[2]) * cov,
                                            cov,
                                        ],
                                    ));
                                }
                            }
                        } else {
                            flush_stroke_state!();
                            let op_start = out.ops_arena.len() as u32;
                            let op_len = path_ops.len() as u32;
                            out.ops_arena.extend_from_slice(&path_ops);
                            out.draws.push(ChunkDrawOp::Stroke {
                                op_start,
                                op_len,
                                continues_prev: false,
                            });
                        }
                    }
                }
                path_ops.clear();
                has_cur_pt = false;
                p_min_x = f64::INFINITY;
                p_min_y = f64::INFINITY;
                p_max_x = f64::NEG_INFINITY;
                p_max_y = f64::NEG_INFINITY;
            }
            b"n" => {
                let continues_prev = !first_paint_seen;
                first_paint_seen = true;
                if pending_clip {
                    pending_clip = false;
                    let op_start = out.ops_arena.len() as u32;
                    let op_len = path_ops.len() as u32;
                    out.ops_arena.extend_from_slice(&path_ops);
                    out.draws.push(ChunkDrawOp::ClipRect {
                        op_start,
                        op_len,
                        continues_prev,
                    });
                } else if continues_prev {
                    out.draws.push(ChunkDrawOp::EndPath {
                        continues_prev: true,
                    });
                }
                path_ops.clear();
                has_cur_pt = false;
                p_min_x = f64::INFINITY;
                p_min_y = f64::INFINITY;
                p_max_x = f64::NEG_INFINITY;
                p_max_y = f64::NEG_INFINITY;
            }
            b"q" => {
                flush_all_state!();
                out.draws.push(ChunkDrawOp::SaveState);
            }
            b"Q" => {
                flush_all_state!();
                out.draws.push(ChunkDrawOp::RestoreState);
                // Restored state may come from an earlier chunk; clear local assumptions.
                has_fill_rgb = false;
                has_stroke_rgb = false;
                has_line_width = false;
                has_dash = false;
                known_non_round_cap = false;
                allow_cull_splat = false;
            }
            b"cm" if n_nums >= 6 => {
                out.has_xform_or_clip = true;
                allow_cull_splat = false;
                let m = Affine::new([
                    nums[n_nums - 6],
                    nums[n_nums - 5],
                    nums[n_nums - 4],
                    nums[n_nums - 3],
                    nums[n_nums - 2],
                    nums[n_nums - 1],
                ]);
                out.draws.push(ChunkDrawOp::ConcatMatrix(m));
            }
            b"rg" if n_nums >= 3 => {
                fill_rgb = [
                    (nums[n_nums - 3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (nums[n_nums - 2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                ];
                has_fill_rgb = true;
                dirty_fill_rgb = true;
                fill_cs_comps = 3;
                out.exit_fill_rgb = Some(fill_rgb);
            }
            b"RG" if n_nums >= 3 => {
                stroke_rgb = [
                    (nums[n_nums - 3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (nums[n_nums - 2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                ];
                has_stroke_rgb = true;
                dirty_stroke_rgb = true;
                stroke_cs_comps = 3;
            }
            b"g" if n_nums >= 1 => {
                let v = (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                fill_rgb = [v, v, v];
                has_fill_rgb = true;
                dirty_fill_rgb = true;
                fill_cs_comps = 1;
                out.exit_fill_rgb = Some(fill_rgb);
            }
            b"G" if n_nums >= 1 => {
                let v = (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                stroke_rgb = [v, v, v];
                has_stroke_rgb = true;
                dirty_stroke_rgb = true;
                stroke_cs_comps = 1;
            }
            b"k" if n_nums >= 4 => {
                let (cc, m, y, k) = (
                    nums[n_nums - 4],
                    nums[n_nums - 3],
                    nums[n_nums - 2],
                    nums[n_nums - 1],
                );
                fill_rgb = [
                    (((1.0 - cc) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (((1.0 - m) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (((1.0 - y) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                ];
                has_fill_rgb = true;
                dirty_fill_rgb = true;
                fill_cs_comps = 4;
                out.exit_fill_rgb = Some(fill_rgb);
            }
            b"K" if n_nums >= 4 => {
                let (cc, m, y, k) = (
                    nums[n_nums - 4],
                    nums[n_nums - 3],
                    nums[n_nums - 2],
                    nums[n_nums - 1],
                );
                stroke_rgb = [
                    (((1.0 - cc) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (((1.0 - m) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (((1.0 - y) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                ];
                has_stroke_rgb = true;
                dirty_stroke_rgb = true;
                stroke_cs_comps = 4;
            }
            b"cs" => {
                fill_cs_comps = match last_name {
                    b"DeviceGray" | b"G" => 1,
                    b"DeviceRGB" | b"RGB" => 3,
                    b"DeviceCMYK" | b"CMYK" => 4,
                    _ => {
                        out.ok = false;
                        return out;
                    }
                };
            }
            b"CS" => {
                stroke_cs_comps = match last_name {
                    b"DeviceGray" | b"G" => 1,
                    b"DeviceRGB" | b"RGB" => 3,
                    b"DeviceCMYK" | b"CMYK" => 4,
                    _ => {
                        out.ok = false;
                        return out;
                    }
                };
            }
            b"sc" | b"scn" => {
                if fill_cs_comps == 1 && n_nums >= 1 {
                    let v = (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    fill_rgb = [v, v, v];
                    has_fill_rgb = true;
                    dirty_fill_rgb = true;
                    out.exit_fill_rgb = Some(fill_rgb);
                } else if fill_cs_comps == 3 && n_nums >= 3 {
                    fill_rgb = [
                        (nums[n_nums - 3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (nums[n_nums - 2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    ];
                    has_fill_rgb = true;
                    dirty_fill_rgb = true;
                    out.exit_fill_rgb = Some(fill_rgb);
                } else if fill_cs_comps == 4 && n_nums >= 4 {
                    let (cc, m, y, k) = (
                        nums[n_nums - 4],
                        nums[n_nums - 3],
                        nums[n_nums - 2],
                        nums[n_nums - 1],
                    );
                    fill_rgb = [
                        (((1.0 - cc) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (((1.0 - m) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (((1.0 - y) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    ];
                    has_fill_rgb = true;
                    dirty_fill_rgb = true;
                    out.exit_fill_rgb = Some(fill_rgb);
                }
            }
            b"SC" | b"SCN" => {
                if stroke_cs_comps == 1 && n_nums >= 1 {
                    let v = (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    stroke_rgb = [v, v, v];
                    has_stroke_rgb = true;
                    dirty_stroke_rgb = true;
                } else if stroke_cs_comps == 3 && n_nums >= 3 {
                    stroke_rgb = [
                        (nums[n_nums - 3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (nums[n_nums - 2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    ];
                    has_stroke_rgb = true;
                    dirty_stroke_rgb = true;
                } else if stroke_cs_comps == 4 && n_nums >= 4 {
                    let (cc, m, y, k) = (
                        nums[n_nums - 4],
                        nums[n_nums - 3],
                        nums[n_nums - 2],
                        nums[n_nums - 1],
                    );
                    stroke_rgb = [
                        (((1.0 - cc) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (((1.0 - m) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (((1.0 - y) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    ];
                    has_stroke_rgb = true;
                    dirty_stroke_rgb = true;
                }
            }
            b"w" if n_nums >= 1 => {
                line_width = nums[n_nums - 1].abs();
                has_line_width = true;
                dirty_lw = true;
            }
            b"J" if n_nums >= 1 => {
                line_cap = match nums[n_nums - 1] as i32 {
                    1 => hayro::vello_cpu::kurbo::Cap::Round,
                    2 => hayro::vello_cpu::kurbo::Cap::Square,
                    _ => hayro::vello_cpu::kurbo::Cap::Butt,
                };
                known_non_round_cap = line_cap != hayro::vello_cpu::kurbo::Cap::Round;
                dirty_cap = true;
            }
            b"j" if n_nums >= 1 => {
                line_join = match nums[n_nums - 1] as i32 {
                    1 => hayro::vello_cpu::kurbo::Join::Round,
                    2 => hayro::vello_cpu::kurbo::Join::Bevel,
                    _ => hayro::vello_cpu::kurbo::Join::Miter,
                };
                dirty_join = true;
            }
            b"M" if n_nums >= 1 => {
                miter_limit = nums[n_nums - 1].max(1.0);
                dirty_miter = true;
            }
            b"d" if n_nums >= 1 && last_array_valid => {
                let Some((pat, phase)) =
                    normalize_dash_pattern(&last_array[..last_array_len], nums[n_nums - 1])
                else {
                    out.ok = false;
                    return out;
                };
                dash_array = pat;
                dash_phase = phase;
                has_dash = true;
                dirty_dash = true;
            }
            b"i" | b"ri" | b"BMC" | b"BDC" | b"EMC" | b"MP" | b"DP" | b"BX" | b"EX" => {}
            _ => {
                // Any unmodelled operator declines cleanly.
                out.ok = false;
                return out;
            }
        }
        n_nums = 0;
    }

    if dirty_fill_rgb {
        out.draws.push(ChunkDrawOp::SetFillRgb(fill_rgb));
    }
    if dirty_stroke_rgb {
        out.draws.push(ChunkDrawOp::SetStrokeRgb(stroke_rgb));
    }
    if dirty_lw {
        out.draws.push(ChunkDrawOp::SetLineWidth(line_width));
    }
    if dirty_cap {
        out.draws.push(ChunkDrawOp::SetLineCap(line_cap));
    }
    if dirty_join {
        out.draws.push(ChunkDrawOp::SetLineJoin(line_join));
    }
    if dirty_miter {
        out.draws.push(ChunkDrawOp::SetMiterLimit(miter_limit));
    }
    if dirty_dash {
        out.draws.push(ChunkDrawOp::SetDash(dash_array, dash_phase));
    }
    if in_text {
        out.ok = false;
    } else {
        if !path_ops.is_empty() {
            out.tail_path_ops = path_ops;
        }
        out.tail_pending_clip = pending_clip;
    }
    out
}

/// Pipelined streaming decompression (`parallel_deflate` / `zlib-rs`) +
/// parallel `rayon` chunk parsing for massive Flate vector/text pages
/// (`>= 8 MiB` total compressed, single `/Contents` stream or `/Contents [s1 s2 ...]`,
/// pure vector/text with no XObjects/Shadings/Patterns).
///
/// Supports `v`/`y` cubic Béziers, `[arr] phase d` dashes, `q`/`Q`/`cm`,
/// axis-aligned rect `W n`/`W* n`, giant filled paths (exact analytical scanline
/// rasteriser), and zero-length round-cap dot clouds (4×4 supersampled bitmask),
/// enforcing `MAX_PARALLEL_FLATE_BYTES` and the compression-ratio bomb
/// guard atomically on the fly.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn try_render_massive_flate_pipelined(
    page: &Page<'_>,
    xref: &hayro::hayro_syntax::xref::XRef,
    base_transform: Affine,
    width: u32,
    height: u32,
) -> Result<Option<Raster>> {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    // Parallel inflate + chunk parsing requires at least 2 Rayon workers;
    // single-threaded callers (`RAYON_NUM_THREADS=1`) fall back cleanly to the
    // sequential streaming reader (`input::Input::read` + `graphics::render`).
    if rayon::current_num_threads() < 2 || width == 0 || height == 0 {
        return Ok(None);
    }

    // Decline pages with unmodelled page-level features (annotations,
    // transparency groups, default color space overrides, or sub-viewport crop
    // boxes) so the general/streaming renderers handle them exactly.
    if page.raw().get::<Object<'_>>(b"Annots").is_some()
        || page.raw().get::<Object<'_>>(b"Group").is_some()
        || [b"DefaultGray".as_slice(), b"DefaultRGB"]
            .iter()
            .any(|name| {
                Name::new(name).is_some_and(|n| page.resources().get_color_space(&n).is_some())
            })
    {
        return Ok(None);
    }
    {
        let crop = page.intersected_crop_box();
        let corners = [
            base_transform * Point::new(crop.x0, crop.y0),
            base_transform * Point::new(crop.x1, crop.y0),
            base_transform * Point::new(crop.x1, crop.y1),
            base_transform * Point::new(crop.x0, crop.y1),
        ];
        let min_x = corners.iter().map(|p| p.x).fold(f64::INFINITY, f64::min);
        let max_x = corners
            .iter()
            .map(|p| p.x)
            .fold(f64::NEG_INFINITY, f64::max);
        let min_y = corners.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
        let max_y = corners
            .iter()
            .map(|p| p.y)
            .fold(f64::NEG_INFINITY, f64::max);
        let needs_crop =
            min_x > 0.5 || min_y > 0.5 || max_x < width as f64 - 0.5 || max_y < height as f64 - 0.5;
        if needs_crop {
            return Ok(None);
        }
    }

    // Only engage for large Flate `/Contents` streams with no XObjects,
    // Shadings, or Patterns.
    if let Some(r) = page.raw().get::<Dict<'_>>(keys::RESOURCES) {
        if r.get::<Dict<'_>>(keys::XOBJECT).is_some()
            || r.get::<Dict<'_>>(keys::SHADING).is_some()
            || r.get::<Dict<'_>>(keys::PATTERN).is_some()
        {
            return Ok(None);
        }
    }
    let Some(contents_obj) = page.raw().get::<Object<'_>>(keys::CONTENTS) else {
        return Ok(None);
    };

    const MIN_PIPELINED_FLATE_BYTES: usize = 8 * 1024 * 1024;
    let mut raw_streams: Vec<(std::borrow::Cow<'_, [u8]>, bool)> = Vec::new();
    let mut total_compressed: usize = 0;
    let stream_flate_kind = |s: &Stream<'_>| -> Option<bool> {
        let dict = s.dict();
        if dict.get::<Object<'_>>(b"F").is_some() {
            return None;
        }
        let is_flate_name = |name: &Name<'_>| matches!(name.as_ref(), b"FlateDecode" | b"Fl");
        let flate = match dict.get::<Object<'_>>(keys::FILTER) {
            None => false,
            Some(Object::Name(n)) if is_flate_name(&n) => true,
            Some(Object::Array(a)) => {
                let mut filters = a.iter::<Object<'_>>();
                if !matches!(filters.next(), Some(Object::Name(n)) if is_flate_name(&n))
                    || filters.next().is_some()
                {
                    return None;
                }
                true
            }
            _ => return None,
        };
        let params = match dict.get::<Object<'_>>(keys::DECODE_PARMS) {
            Some(Object::Array(a)) if flate => {
                let mut items = a.iter::<Object<'_>>();
                let first = items.next()?;
                if items.next().is_some() {
                    return None;
                }
                Some(first)
            }
            other => other,
        };
        match params {
            None | Some(Object::Null(_)) => {}
            Some(Object::Dict(d)) if flate => match d.get::<Object<'_>>(b"Predictor") {
                None | Some(Object::Null(_)) => {}
                Some(Object::Number(n)) if n.as_f64() == 1.0 => {}
                _ => return None,
            },
            _ => return None,
        }
        Some(flate)
    };

    match contents_obj {
        Object::Stream(s) => {
            let Some(is_flate) = stream_flate_kind(&s) else {
                return Ok(None);
            };
            let raw = s.raw_data();
            if !is_flate || raw.len() < MIN_PIPELINED_FLATE_BYTES {
                return Ok(None);
            }
            raw_streams.push((raw, true));
        }
        Object::Array(arr) => {
            for item in arr.iter::<Object<'_>>() {
                let Object::Stream(s) = item else {
                    return Ok(None);
                };
                let Some(is_flate) = stream_flate_kind(&s) else {
                    return Ok(None);
                };
                let raw = s.raw_data();
                total_compressed = total_compressed.saturating_add(raw.len());
                raw_streams.push((raw, is_flate));
            }
            if raw_streams.is_empty() || total_compressed < MIN_PIPELINED_FLATE_BYTES {
                return Ok(None);
            }
        }
        _ => return Ok(None),
    }

    let (Ok(w_u16), Ok(h_u16)) = (u16::try_from(width), u16::try_from(height)) else {
        return Ok(None);
    };

    // Fast O(16 KiB) prefix pre-check before launching multi-threaded parallel
    // inflate: if the start of stream 0 already uses an unmodelled operator or
    // a non-axis-aligned/curved clip (`W n` / `W* n`), decline in < 0.1 ms
    // instead of decompressing tens of megabytes only to bail at replay time.
    {
        let (first_raw, first_is_flate) = &raw_streams[0];
        let mut prefix_buf = [0u8; 16 * 1024];
        let filled = if *first_is_flate {
            use std::io::Read;
            let mut dec = flate2::read::ZlibDecoder::new(first_raw.as_ref());
            let mut n_read = 0usize;
            while n_read < prefix_buf.len() {
                match dec.read(&mut prefix_buf[n_read..]) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => n_read += n,
                }
            }
            n_read
        } else {
            let n = first_raw.len().min(prefix_buf.len());
            prefix_buf[..n].copy_from_slice(&first_raw[..n]);
            n
        };
        if filled > 0 {
            let probe_end = if filled == prefix_buf.len() {
                find_safe_pdf_op_split(&prefix_buf[..filled]).unwrap_or(0)
            } else {
                filled
            };
            if probe_end > 0 {
                let probe = parse_massive_chunk_parallel(
                    &prefix_buf[..probe_end],
                    base_transform,
                    w_u16,
                    h_u16,
                );
                if !probe.ok {
                    return Ok(None);
                }
                let mut p_ctm = base_transform;
                let mut p_stack: Vec<Affine> = Vec::new();
                for draw in &probe.draws {
                    match draw {
                        ChunkDrawOp::SaveState => p_stack.push(p_ctm),
                        ChunkDrawOp::RestoreState => {
                            if let Some(prev) = p_stack.pop() {
                                p_ctm = prev;
                            }
                        }
                        ChunkDrawOp::ConcatMatrix(m) => p_ctm *= *m,
                        ChunkDrawOp::ClipRect {
                            op_start, op_len, ..
                        } => {
                            let ops = &probe.ops_arena
                                [*op_start as usize..(*op_start + *op_len) as usize];
                            if extract_axis_aligned_clip_rect(ops, p_ctm).is_none() {
                                return Ok(None);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let total_decompressed = AtomicU64::new(0);
    let budget_exceeded = AtomicBool::new(false);
    let any_bail = AtomicBool::new(false);

    let per_stream_slots: Vec<std::sync::Mutex<Vec<(usize, MassiveChunkOut)>>> = (0..raw_streams.len())
        .map(|_| std::sync::Mutex::new(Vec::new()))
        .collect();

    rayon::scope(|s| {
        for (stream_idx, (raw_cow, is_flate)) in raw_streams.iter().enumerate() {
            let raw_slice: &[u8] = raw_cow.as_ref();
            let is_flate = *is_flate;
            let total_decompressed = &total_decompressed;
            let budget_exceeded = &budget_exceeded;
            let any_bail = &any_bail;
            let slot_mtx = &per_stream_slots[stream_idx];

            s.spawn(move |s2| {
                if budget_exceeded.load(Ordering::Relaxed) || any_bail.load(Ordering::Relaxed) {
                    return;
                }
                if !is_flate {
                    let prev =
                        total_decompressed.fetch_add(raw_slice.len() as u64, Ordering::Relaxed);
                    if prev.saturating_add(raw_slice.len() as u64) > MAX_PARALLEL_FLATE_BYTES {
                        budget_exceeded.store(true, Ordering::Relaxed);
                        return;
                    }
                    let res = parse_massive_chunk_parallel(raw_slice, base_transform, w_u16, h_u16);
                    if !res.ok {
                        any_bail.store(true, Ordering::Relaxed);
                        return;
                    }
                    slot_mtx.lock().unwrap().push((0, res));
                    return;
                }

                let stream_limit =
                    effective_flate_stream_limit(raw_slice.len(), MAX_PARALLEL_FLATE_BYTES);

                if raw_slice.len() >= 8 * 1024 * 1024 {
                    let prev_total = total_decompressed.load(Ordering::Relaxed);
                    let eff_cap = MAX_PARALLEL_FLATE_BYTES
                        .min(prev_total.saturating_add(stream_limit));
                    match crate::parallel_deflate::parallel_inflate_zlib_streaming(
                        raw_slice,
                        eff_cap,
                        total_decompressed,
                        budget_exceeded,
                        any_bail,
                        find_safe_pdf_op_split,
                        |chunk| {
                            let res = parse_massive_chunk_parallel(
                                chunk,
                                base_transform,
                                w_u16,
                                h_u16,
                            );
                            if res.ok { Some(res) } else { None }
                        },
                    ) {
                        Ok(Some(ordered_chunks)) => {
                            let mut guard_slots = slot_mtx.lock().unwrap();
                            for (idx, res) in ordered_chunks.into_iter().enumerate() {
                                guard_slots.push((idx, res));
                            }
                            return;
                        }
                        Err(()) => {
                            budget_exceeded.store(true, Ordering::Relaxed);
                            return;
                        }
                        Ok(None) => {
                            if budget_exceeded.load(Ordering::Relaxed)
                                || any_bail.load(Ordering::Relaxed)
                            {
                                return;
                            }
                            total_decompressed.store(prev_total, Ordering::Relaxed);
                        }
                    }
                }

                use std::io::Read;
                const CHUNK_TARGET: usize = 2 * 1024 * 1024;
                let mut dec = flate2::read::ZlibDecoder::new(raw_slice);
                let mut carry: Vec<u8> = Vec::new();
                let mut chunk_idx = 0usize;
                let mut stream_total = 0u64;
                let pool_cap = rayon::current_num_threads().clamp(4, 12);
                let (free_tx, free_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(pool_cap);
                for _ in 0..pool_cap {
                    let _ = free_tx.send(Vec::with_capacity(CHUNK_TARGET + 64 * 1024));
                }

                loop {
                    if budget_exceeded.load(Ordering::Relaxed) || any_bail.load(Ordering::Relaxed) {
                        return;
                    }
                    let mut chunk = free_rx
                        .recv()
                        .unwrap_or_else(|_| Vec::with_capacity(CHUNK_TARGET + 64 * 1024));
                    chunk.clear();
                    chunk.extend_from_slice(&carry);
                    carry.clear();
                    let mut eof = false;
                    while chunk.len() < CHUNK_TARGET {
                        let start = chunk.len();
                        let want = (CHUNK_TARGET - start).min(512 * 1024);
                        chunk.resize(start + want, 0);
                        match dec.read(&mut chunk[start..start + want]) {
                            Ok(0) => {
                                chunk.truncate(start);
                                eof = true;
                                break;
                            }
                            Ok(n) => {
                                chunk.truncate(start + n);
                                stream_total = stream_total.saturating_add(n as u64);
                                let prev =
                                    total_decompressed.fetch_add(n as u64, Ordering::Relaxed);
                                if stream_total > stream_limit
                                    || prev.saturating_add(n as u64) > MAX_PARALLEL_FLATE_BYTES
                                {
                                    budget_exceeded.store(true, Ordering::Relaxed);
                                    return;
                                }
                            }
                            Err(_) => {
                                chunk.truncate(start);
                                eof = true;
                                break;
                            }
                        }
                    }
                    if !chunk.is_empty() {
                        if !eof {
                            if let Some(split_at) = find_safe_pdf_op_split(&chunk) {
                                carry.extend_from_slice(&chunk[split_at..]);
                                chunk.truncate(split_at);
                            }
                        }
                        if !chunk.is_empty() {
                            let my_idx = chunk_idx;
                            chunk_idx += 1;
                            let return_tx = free_tx.clone();
                            s2.spawn(move |_| {
                                if !budget_exceeded.load(Ordering::Relaxed)
                                    && !any_bail.load(Ordering::Relaxed)
                                {
                                    let res = parse_massive_chunk_parallel(
                                        &chunk,
                                        base_transform,
                                        w_u16,
                                        h_u16,
                                    );
                                    if !res.ok {
                                        any_bail.store(true, Ordering::Relaxed);
                                    } else {
                                        slot_mtx.lock().unwrap().push((my_idx, res));
                                    }
                                }
                                let _ = return_tx.send(chunk);
                            });
                        } else {
                            let _ = free_tx.send(chunk);
                        }
                    } else {
                        let _ = free_tx.send(chunk);
                    }
                    if eof {
                        if !carry.is_empty() {
                            let my_idx = chunk_idx;
                            let tail = std::mem::take(&mut carry);
                            s2.spawn(move |_| {
                                if budget_exceeded.load(Ordering::Relaxed)
                                    || any_bail.load(Ordering::Relaxed)
                                {
                                    return;
                                }
                                let res = parse_massive_chunk_parallel(
                                    &tail,
                                    base_transform,
                                    w_u16,
                                    h_u16,
                                );
                                if !res.ok {
                                    any_bail.store(true, Ordering::Relaxed);
                                    return;
                                }
                                slot_mtx.lock().unwrap().push((my_idx, res));
                            });
                        }
                        break;
                    }
                }
            });
        }
    });

    if budget_exceeded.load(Ordering::Relaxed) {
        return Err(ReaderError::Pdf(
            "compressed stream exceeds safe decompressed size limit".into(),
        ));
    }
    if any_bail.load(Ordering::Relaxed) {
        return Ok(None);
    }

    let mut per_stream_results: Vec<Vec<MassiveChunkOut>> = per_stream_slots
        .into_iter()
        .map(|m| {
            let mut v = m.into_inner().unwrap();
            v.sort_by_key(|(idx, _)| *idx);
            v.into_iter().map(|(_, res)| res).collect()
        })
        .collect();

    // Conformance check: if any chunk changed CTM or pushed a clip, verify no
    // subsequent chunk culled/splatted geometry under the stale `base_transform`,
    // and no visible text was collected under a modified transform/clip.
    let mut seen_xform_or_clip = false;
    let mut any_visible_text = false;
    for stream_chunks in &per_stream_results {
        for res in stream_chunks {
            if !res.visible_text.is_empty() {
                any_visible_text = true;
            }
            if seen_xform_or_clip && res.did_cull_or_splat {
                        return Ok(None);
            }
            if res.has_xform_or_clip {
                seen_xform_or_clip = true;
            }
        }
    }
    if seen_xform_or_clip && any_visible_text {
        return Ok(None);
    }

    // Extract splat vectors (tagged with each chunk's resolved inherited fill RGB)
    // so splat accumulation AND parallel `Vec<u16>` slice deallocation execute
    // concurrently with vector / scanline / dot rendering inside `std::thread::scope`.
    let mut splat_batches: Vec<([u8; 3], Vec<(u32, f32)>, Vec<(u32, [f32; 4])>)> = Vec::new();
    {
        let mut scan_fill_rgb = [0u8; 3];
        for stream_chunks in &mut per_stream_results {
            for res in stream_chunks.iter_mut() {
                if !res.inherited_splats.is_empty() || !res.splats.is_empty() {
                    splat_batches.push((
                        scan_fill_rgb,
                        std::mem::take(&mut res.inherited_splats),
                        std::mem::take(&mut res.splats),
                    ));
                }
                if let Some(rgb) = res.exit_fill_rgb {
                    scan_fill_rgb = rgb;
                }
            }
        }
    }

    #[derive(Clone)]
    struct ReplayState {
        ctm: Affine,
        clip_rect: Option<Rect>,
        fill_rgb: [u8; 3],
        stroke_rgb: [u8; 3],
        lw: f64,
        cap: hayro::vello_cpu::kurbo::Cap,
        join: hayro::vello_cpu::kurbo::Join,
        miter: f64,
        dash: Vec<f64>,
        dash_phase: f64,
    }

    let mut st = ReplayState {
        ctm: base_transform,
        clip_rect: None,
        fill_rgb: [0, 0, 0],
        stroke_rgb: [0, 0, 0],
        lw: 1.0,
        cap: hayro::vello_cpu::kurbo::Cap::Butt,
        join: hayro::vello_cpu::kurbo::Join::Miter,
        miter: 10.0,
        dash: Vec::new(),
        dash_phase: 0.0,
    };
    let mut gstack: Vec<ReplayState> = Vec::with_capacity(16);

    let mut device: Option<TrueCoverageDevice> = None;
    let mut canvas: Option<Vec<u8>> = None;
    let mut active_clip_on_device: Option<Rect> = None;
    let mut visible_text_all: Vec<u8> = Vec::new();
    let mut pending_slices: Vec<&[FastPathOp]> = Vec::new();
    let mut pending_tail_clip = false;
    let mut total_chunks = 0usize;
    let mut fill_bez = BezPath::new();
    let mut bg_splat_rgba: Vec<[f32; 4]> = Vec::new();
    let bg_has_splats = !splat_batches.is_empty();
    let n_pixels = (width as usize) * (height as usize);
    let mut replay_declined = false;

    let flush_device_to_canvas =
        |device: &mut Option<TrueCoverageDevice>,
         canvas: &mut Option<Vec<u8>>,
         active_clip: &mut Option<Rect>| {
            if let Some(mut dev) = device.take() {
                if active_clip.take().is_some() {
                    dev.pop_clip_path();
                }
                if let Some(dst) = canvas.as_mut() {
                    dev.composite_onto(dst);
                } else {
                    *canvas = Some(dev.finish().rgba);
                }
            }
        };

    let ensure_device =
        |device: &mut Option<TrueCoverageDevice>,
         canvas: &Option<Vec<u8>>,
         active_clip: &mut Option<Rect>,
         want_clip: Option<Rect>| {
            let dev = device.get_or_insert_with(|| {
                if canvas.is_some() {
                    TrueCoverageDevice::new_transparent(w_u16, h_u16)
                } else {
                    TrueCoverageDevice::new(w_u16, h_u16)
                }
            });
            if *active_clip != want_clip {
                if active_clip.take().is_some() {
                    dev.pop_clip_path();
                }
                if let Some(cr) = want_clip {
                    let clip_path = cr.to_path(0.1);
                    dev.push_clip_path(&ClipPath {
                        path: clip_path,
                        fill: FillRule::NonZero,
                    });
                    *active_clip = Some(cr);
                }
            }
        };

    let mut pending_dot_batches: Vec<(&[(f32, f32)], Affine, Option<Rect>, f64)> = Vec::new();
    let mut pending_dot_rgb: Option<[u8; 3]> = None;
    let mut dot_grid: Option<DotSubpixelCanvas> = None;
    let use_dot_grid = n_pixels <= 4_000_000;

    // Flush consecutive same-color dot batches into `dot_grid` (or directly
    // onto `canvas` for > 4 MP canvases).
    let flush_dot_batches_to_grid =
        |batches: &mut Vec<(&[(f32, f32)], Affine, Option<Rect>, f64)>,
         dot_rgb: &mut Option<[u8; 3]>,
         dot_grid: &mut Option<DotSubpixelCanvas>,
         device: &mut Option<TrueCoverageDevice>,
         canvas: &mut Option<Vec<u8>>,
         active_clip: &mut Option<Rect>| {
            if let Some(rgb) = dot_rgb.take() {
                if !batches.is_empty() {
                    flush_device_to_canvas(device, canvas, active_clip);
                    if use_dot_grid {
                        let grid = dot_grid
                            .get_or_insert_with(|| DotSubpixelCanvas::new(width as usize, height as usize));
                        if !grid.splat_batches(batches, rgb) {
                            let dst = canvas.get_or_insert_with(|| vec![255u8; n_pixels * 4]);
                            grid.resolve_onto(dst);
                            grid.clear();
                            let _ = grid.splat_batches(batches, rgb);
                        }
                    } else {
                        let dst = canvas.get_or_insert_with(|| vec![255u8; n_pixels * 4]);
                        rasterise_zero_len_dots(batches, rgb, width, height, dst);
                    }
                    batches.clear();
                }
            }
        };

    // Resolve all accumulated dot layers onto `canvas` before any non-dot draw.
    let resolve_all_dots =
        |batches: &mut Vec<(&[(f32, f32)], Affine, Option<Rect>, f64)>,
         dot_rgb: &mut Option<[u8; 3]>,
         dot_grid: &mut Option<DotSubpixelCanvas>,
         device: &mut Option<TrueCoverageDevice>,
         canvas: &mut Option<Vec<u8>>,
         active_clip: &mut Option<Rect>| {
            flush_dot_batches_to_grid(batches, dot_rgb, dot_grid, device, canvas, active_clip);
            if let Some(grid) = dot_grid.as_mut() {
                if !grid.is_empty() {
                    flush_device_to_canvas(device, canvas, active_clip);
                    let dst = canvas.get_or_insert_with(|| vec![255u8; n_pixels * 4]);
                    grid.resolve_onto(dst);
                    grid.clear();
                }
            }
        };

    std::thread::scope(|s| {
        if bg_has_splats {
            let out_splats = &mut bg_splat_rgba;
            s.spawn(move || {
                    let mut acc = vec![[0.0f32; 4]; n_pixels];
                    for (inherited_rgb, inh, sp) in splat_batches {
                        for (idx, cov) in inh {
                            let slot = &mut acc[idx as usize];
                            slot[0] += f32::from(inherited_rgb[0]) * cov;
                            slot[1] += f32::from(inherited_rgb[1]) * cov;
                            slot[2] += f32::from(inherited_rgb[2]) * cov;
                            slot[3] += cov;
                        }
                        for (idx, sv) in sp {
                            let slot = &mut acc[idx as usize];
                            slot[0] += sv[0];
                            slot[1] += sv[1];
                            slot[2] += sv[2];
                            slot[3] += sv[3];
                        }
                    }
                *out_splats = acc;
            });
        }

        'outer: for stream_chunks in &per_stream_results {
            for res in stream_chunks {
                total_chunks += 1;
                for draw in &res.draws {
                    match draw {
                        ChunkDrawOp::SaveState => {
                            gstack.push(st.clone());
                        }
                        ChunkDrawOp::RestoreState => {
                            if let Some(prev) = gstack.pop() {
                                st = prev;
                            }
                        }
                        ChunkDrawOp::ConcatMatrix(m) => {
                            st.ctm *= *m;
                        }
                        ChunkDrawOp::SetFillRgb(rgb) => st.fill_rgb = *rgb,
                        ChunkDrawOp::SetStrokeRgb(rgb) => st.stroke_rgb = *rgb,
                        ChunkDrawOp::SetLineWidth(lw) => st.lw = *lw,
                        ChunkDrawOp::SetLineCap(cap) => st.cap = *cap,
                        ChunkDrawOp::SetLineJoin(join) => st.join = *join,
                        ChunkDrawOp::SetMiterLimit(m) => st.miter = *m,
                        ChunkDrawOp::SetDash(pat, phase) => {
                            st.dash.clear();
                            st.dash.extend_from_slice(pat);
                            st.dash_phase = *phase;
                        }
                        ChunkDrawOp::EndPath { continues_prev } => {
                            if *continues_prev {
                                if pending_tail_clip {
                                    pending_tail_clip = false;
                                    let mut all_ops = Vec::new();
                                    for sl in pending_slices.drain(..) {
                                        all_ops.extend_from_slice(sl);
                                    }
                                    if let Some(rect) = extract_axis_aligned_clip_rect(&all_ops, st.ctm) {
                                        st.clip_rect = Some(match st.clip_rect {
                                            Some(prev) => prev.intersect(rect),
                                            None => rect,
                                        });
                                    } else {
                                        replay_declined = true;
                                        break 'outer;
                                    }
                                } else {
                                    pending_slices.clear();
                                }
                            }
                        }
                        ChunkDrawOp::ClipRect {
                            op_start,
                            op_len,
                            continues_prev,
                        } => {
                            let ops = &res.ops_arena
                                [*op_start as usize..(*op_start + *op_len) as usize];
                            let rect_opt = if *continues_prev && !pending_slices.is_empty() {
                                let mut all_ops = Vec::new();
                                for sl in pending_slices.drain(..) {
                                    all_ops.extend_from_slice(sl);
                                }
                                all_ops.extend_from_slice(ops);
                                extract_axis_aligned_clip_rect(&all_ops, st.ctm)
                            } else {
                                if *continues_prev {
                                    pending_slices.clear();
                                }
                                extract_axis_aligned_clip_rect(ops, st.ctm)
                            };
                            pending_tail_clip = false;
                            if let Some(rect) = rect_opt {
                                st.clip_rect = Some(match st.clip_rect {
                                    Some(prev) => prev.intersect(rect),
                                    None => rect,
                                });
                            } else {
                                replay_declined = true;
                                break 'outer;
                            }
                        }
                        ChunkDrawOp::ZeroLenDots { start, len } => {
                            if st.cap != hayro::vello_cpu::kurbo::Cap::Round
                                || st.lw <= 0.0
                                || !st.dash.is_empty()
                            {
                                continue;
                            }
                            let Some(iso_s) = isotropic_scale(st.ctm) else {
                                replay_declined = true;
                                break 'outer;
                            };
                            let r_px = 0.5 * st.lw * iso_s;
                            let slice = &res.zero_dots[*start as usize..(*start + *len) as usize];
                            if r_px > 0.0 && r_px <= 4.0 {
                                if pending_dot_rgb != Some(st.stroke_rgb) {
                                    flush_dot_batches_to_grid(
                                        &mut pending_dot_batches,
                                        &mut pending_dot_rgb,
                                        &mut dot_grid,
                                        &mut device,
                                        &mut canvas,
                                        &mut active_clip_on_device,
                                    );
                                    pending_dot_rgb = Some(st.stroke_rgb);
                                }
                                pending_dot_batches.push((slice, st.ctm, st.clip_rect, r_px));
                            } else if r_px > 4.0 {
                                resolve_all_dots(
                                    &mut pending_dot_batches,
                                    &mut pending_dot_rgb,
                                    &mut dot_grid,
                                    &mut device,
                                    &mut canvas,
                                    &mut active_clip_on_device,
                                );
                                ensure_device(
                                    &mut device,
                                    &canvas,
                                    &mut active_clip_on_device,
                                    st.clip_rect,
                                );
                                let dev = device.as_mut().unwrap();
                                let [r, g, bl] = st.stroke_rgb;
                                dev.ctx.set_transform(st.ctm);
                                dev.ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(
                                    r, g, bl, 255,
                                )));
                                dev.ctx.set_fill_rule(VelloFill::NonZero);
                                for &(zx, zy) in slice {
                                    let circle = hayro::vello_cpu::kurbo::Circle::new(
                                        (f64::from(zx), f64::from(zy)),
                                        0.5 * st.lw,
                                    )
                                    .to_path(0.1);
                                    dev.ctx.fill_path(&circle);
                                }
                            }
                        }
                        ChunkDrawOp::Fill {
                            op_start,
                            op_len,
                            even_odd,
                            continues_prev,
                        } => {
                            if pending_tail_clip && *continues_prev {
                                replay_declined = true;
                                break 'outer;
                            }
                            let ops = &res.ops_arena
                                [*op_start as usize..(*op_start + *op_len) as usize];
                            let had_pending = *continues_prev && !pending_slices.is_empty();
                            if !had_pending && ops.is_empty() {
                                if *continues_prev {
                                    pending_slices.clear();
                                }
                                continue;
                            }
                            resolve_all_dots(
                                &mut pending_dot_batches,
                                &mut pending_dot_rgb,
                                &mut dot_grid,
                                &mut device,
                                &mut canvas,
                                &mut active_clip_on_device,
                            );
                            let total_ops: usize = (if had_pending {
                                pending_slices.iter().map(|sl| sl.len()).sum::<usize>()
                            } else {
                                0
                            }) + ops.len();
                            let [r, g, bl] = st.fill_rgb;

                            if total_ops >= GIANT_PATH_SEGMENTS {
                                flush_device_to_canvas(
                                    &mut device,
                                    &mut canvas,
                                    &mut active_clip_on_device,
                                );
                                let mut segs = Vec::with_capacity(total_ops);
                                if had_pending {
                                    pending_slices.push(ops);
                                    flatten_fast_ops_slices_to_segments(
                                        &pending_slices,
                                        st.ctm,
                                        &mut segs,
                                    );
                                    pending_slices.clear();
                                } else {
                                    if *continues_prev {
                                        pending_slices.clear();
                                    }
                                    flatten_fast_ops_to_segments(ops, st.ctm, &mut segs);
                                }
                                let dst = canvas.get_or_insert_with(|| vec![255u8; n_pixels * 4]);
                                rasterise_giant_path_scanline(
                                    &segs,
                                    [
                                        f32::from(r) / 255.0,
                                        f32::from(g) / 255.0,
                                        f32::from(bl) / 255.0,
                                    ],
                                    1.0,
                                    *even_odd,
                                    st.clip_rect,
                                    width,
                                    height,
                                    dst,
                                );
                                continue;
                            }

                            fill_bez.truncate(0);
                            let mut cur = (0.0, 0.0);
                            let mut sub = (0.0, 0.0);
                            if had_pending {
                                for sl in pending_slices.drain(..) {
                                    append_fast_path_ops(&mut fill_bez, sl, &mut cur, &mut sub);
                                }
                            } else if *continues_prev {
                                pending_slices.clear();
                            }
                            append_fast_path_ops(&mut fill_bez, ops, &mut cur, &mut sub);
                            ensure_device(
                                &mut device,
                                &canvas,
                                &mut active_clip_on_device,
                                st.clip_rect,
                            );
                            let dev = device.as_mut().unwrap();
                            dev.ctx.set_transform(st.ctm);
                            dev.ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(
                                r, g, bl, 255,
                            )));
                            dev.ctx.set_fill_rule(if *even_odd {
                                VelloFill::EvenOdd
                            } else {
                                VelloFill::NonZero
                            });
                            dev.ctx.fill_path(&fill_bez);
                        }
                        ChunkDrawOp::Stroke {
                            op_start,
                            op_len,
                            continues_prev,
                        } => {
                            if pending_tail_clip && *continues_prev {
                                replay_declined = true;
                                break 'outer;
                            }
                            let ops = &res.ops_arena
                                [*op_start as usize..(*op_start + *op_len) as usize];
                            let had_pending = *continues_prev && !pending_slices.is_empty();
                            if !had_pending && ops.is_empty() {
                                if *continues_prev {
                                    pending_slices.clear();
                                }
                                continue;
                            }
                            // Check if a chunk-boundary (or small) stroke is zero-length:
                            // handles BOTH `had_pending == false` (first stroke of a chunk
                            // when previous chunk ended cleanly after a paint op) and
                            // `had_pending == true` (stroke split across chunk seam).
                            let zero_pt: Option<(f64, f64)> = if had_pending {
                                let total_len: usize =
                                    pending_slices.iter().map(|sl| sl.len()).sum::<usize>()
                                        + ops.len();
                                if total_len <= 4 {
                                    let mut tmp = Vec::with_capacity(total_len);
                                    for sl in &pending_slices {
                                        tmp.extend_from_slice(sl);
                                    }
                                    tmp.extend_from_slice(ops);
                                    is_zero_len_stroke(&tmp)
                                } else {
                                    None
                                }
                            } else if ops.len() <= 4 {
                                is_zero_len_stroke(ops)
                            } else {
                                None
                            };
                            if let Some((zx, zy)) = zero_pt {
                                if *continues_prev {
                                    pending_slices.clear();
                                }
                                if st.cap == hayro::vello_cpu::kurbo::Cap::Round
                                    && st.lw > 0.0
                                    && st.dash.is_empty()
                                {
                                    let Some(iso_s) = isotropic_scale(st.ctm) else {
                                        replay_declined = true;
                                        break 'outer;
                                    };
                                    let r_px = 0.5 * st.lw * iso_s;
                                    if r_px > 0.0 && r_px <= 4.0 {
                                        // Splat this boundary dot directly into the active dot grid
                                        // without flushing the grid to `canvas`!
                                        flush_dot_batches_to_grid(
                                            &mut pending_dot_batches,
                                            &mut pending_dot_rgb,
                                            &mut dot_grid,
                                            &mut device,
                                            &mut canvas,
                                            &mut active_clip_on_device,
                                        );
                                        let pt = [(zx as f32, zy as f32)];
                                        let batch = [(pt.as_slice(), st.ctm, st.clip_rect, r_px)];
                                        if use_dot_grid {
                                            flush_device_to_canvas(
                                                &mut device,
                                                &mut canvas,
                                                &mut active_clip_on_device,
                                            );
                                            let grid = dot_grid.get_or_insert_with(|| {
                                                DotSubpixelCanvas::new(
                                                    width as usize,
                                                    height as usize,
                                                )
                                            });
                                            if !grid.splat_batches(&batch, st.stroke_rgb) {
                                                let dst = canvas.get_or_insert_with(|| {
                                                    vec![255u8; n_pixels * 4]
                                                });
                                                grid.resolve_onto(dst);
                                                grid.clear();
                                                let _ = grid.splat_batches(&batch, st.stroke_rgb);
                                            }
                                        } else {
                                            flush_device_to_canvas(
                                                &mut device,
                                                &mut canvas,
                                                &mut active_clip_on_device,
                                            );
                                            let dst = canvas.get_or_insert_with(|| {
                                                vec![255u8; n_pixels * 4]
                                            });
                                            rasterise_zero_len_dots(
                                                &batch,
                                                st.stroke_rgb,
                                                width,
                                                height,
                                                dst,
                                            );
                                        }
                                    } else if r_px > 4.0 {
                                        resolve_all_dots(
                                            &mut pending_dot_batches,
                                            &mut pending_dot_rgb,
                                            &mut dot_grid,
                                            &mut device,
                                            &mut canvas,
                                            &mut active_clip_on_device,
                                        );
                                        ensure_device(
                                            &mut device,
                                            &canvas,
                                            &mut active_clip_on_device,
                                            st.clip_rect,
                                        );
                                        let dev = device.as_mut().unwrap();
                                        let [r, g, bl] = st.stroke_rgb;
                                        let circle = hayro::vello_cpu::kurbo::Circle::new(
                                            (zx, zy),
                                            0.5 * st.lw,
                                        )
                                        .to_path(0.1);
                                        dev.ctx.set_transform(st.ctm);
                                        dev.ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(
                                            r, g, bl, 255,
                                        )));
                                        dev.ctx.set_fill_rule(VelloFill::NonZero);
                                        dev.ctx.fill_path(&circle);
                                    }
                                }
                                continue;
                            }

                            // PDF hairline (`0 w`) has exact 1-device-pixel width even under
                            // anisotropic CTM; decline to `graphics::render` for exact handling.
                            if st.lw == 0.0 {
                                replay_declined = true;
                                break 'outer;
                            }
                            let scale = max_scale_factor(st.ctm).max(1e-12);
                            let dev_w = st.lw * scale;
                            if dev_w < 0.015 {
                                if *continues_prev {
                                    pending_slices.clear();
                                }
                                continue;
                            }
                            resolve_all_dots(
                                &mut pending_dot_batches,
                                &mut pending_dot_rgb,
                                &mut dot_grid,
                                &mut device,
                                &mut canvas,
                                &mut active_clip_on_device,
                            );

                            let [r, g, bl] = st.stroke_rgb;
                            let mut alpha_f = if dev_w < 1.0 { dev_w } else { 1.0 };
                            let eff_w = if dev_w < 1.0 { 1.0 / scale } else { st.lw };
                            let mut use_dash: &[f64] = &st.dash;
                            if !use_dash.is_empty() {
                                let period: f64 = use_dash.iter().sum();
                                if period > 0.0 && period * scale < SUBPIXEL_DASH_PX {
                                    let repeats = 1 + use_dash.len() % 2;
                                    let mut ink = 0.0;
                                    for (i, &len) in use_dash
                                        .iter()
                                        .cycle()
                                        .take(use_dash.len() * repeats)
                                        .enumerate()
                                    {
                                        ink += if i % 2 == 0 {
                                            len
                                        } else {
                                            match st.cap {
                                                Cap::Butt => 0.0,
                                                Cap::Square => len.min(st.lw),
                                                Cap::Round => {
                                                    let u = (len / st.lw).clamp(0.0, 1.0);
                                                    st.lw
                                                        * 0.5
                                                        * (u * (1.0 - u * u).sqrt() + u.asin())
                                                }
                                            }
                                        };
                                    }
                                    alpha_f *= (ink / (period * repeats as f64)).clamp(0.0, 1.0);
                                    use_dash = &[];
                                }
                            }
                            let alpha = (255.0 * alpha_f).round().clamp(0.0, 255.0) as u8;
                            if alpha == 0 {
                                if *continues_prev {
                                    pending_slices.clear();
                                }
                                continue;
                            }

                            ensure_device(
                                &mut device,
                                &canvas,
                                &mut active_clip_on_device,
                                st.clip_rect,
                            );
                            let dev = device.as_mut().unwrap();
                            dev.ctx.set_transform(st.ctm);
                            dev.ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(
                                r, g, bl, alpha,
                            )));
                            let mut stroke = Stroke::new(eff_w)
                                .with_caps(st.cap)
                                .with_join(st.join)
                                .with_miter_limit(st.miter);
                            if !use_dash.is_empty() {
                                stroke = stroke.with_dashes(st.dash_phase, use_dash.to_vec());
                            }
                            dev.ctx.set_stroke(stroke);

                            let total_ops = (if had_pending {
                                pending_slices.iter().map(|sl| sl.len()).sum::<usize>()
                            } else {
                                0
                            }) + ops.len();
                            if total_ops > 2048 {
                                let mut chunk_count = 0usize;
                                let mut cur = (0.0, 0.0);
                                let mut sub = (0.0, 0.0);
                                fill_bez.truncate(0);
                                let mut push_op =
                                    |op: FastPathOp,
                                     dev: &mut TrueCoverageDevice,
                                     bez: &mut BezPath,
                                     cur: &mut (f64, f64),
                                     sub: &mut (f64, f64)| {
                                        let is_subpath_start = matches!(
                                            op,
                                            FastPathOp::MoveTo(..) | FastPathOp::Rect(..)
                                        );
                                        if is_subpath_start
                                            && chunk_count >= 1024
                                            && !bez.is_empty()
                                        {
                                            dev.ctx.stroke_path(bez);
                                            bez.truncate(0);
                                            chunk_count = 0;
                                        }
                                        append_fast_path_ops(bez, &[op], cur, sub);
                                        chunk_count += 1;
                                    };
                                if had_pending {
                                    for sl in pending_slices.drain(..) {
                                        for &op in sl {
                                            push_op(op, dev, &mut fill_bez, &mut cur, &mut sub);
                                        }
                                    }
                                } else if *continues_prev {
                                    pending_slices.clear();
                                }
                                for &op in ops {
                                    push_op(op, dev, &mut fill_bez, &mut cur, &mut sub);
                                }
                                if !fill_bez.is_empty() {
                                    dev.ctx.stroke_path(&fill_bez);
                                }
                            } else {
                                fill_bez.truncate(0);
                                let mut cur = (0.0, 0.0);
                                let mut sub = (0.0, 0.0);
                                if had_pending {
                                    for sl in pending_slices.drain(..) {
                                        append_fast_path_ops(&mut fill_bez, sl, &mut cur, &mut sub);
                                    }
                                } else if *continues_prev {
                                    pending_slices.clear();
                                }
                                append_fast_path_ops(&mut fill_bez, ops, &mut cur, &mut sub);
                                dev.ctx.stroke_path(&fill_bez);
                            }
                        }
                    }
                }
                if !res.tail_path_ops.is_empty() {
                    pending_slices.push(&res.tail_path_ops);
                }
                if res.tail_pending_clip {
                    pending_tail_clip = true;
                }
                if !res.visible_text.is_empty() {
                    visible_text_all.extend_from_slice(&res.visible_text);
                }
            }
        }

        if !replay_declined {
            resolve_all_dots(
                &mut pending_dot_batches,
                &mut pending_dot_rgb,
                &mut dot_grid,
                &mut device,
                &mut canvas,
                &mut active_clip_on_device,
            );
            if total_chunks > 0 && !visible_text_all.is_empty() {
                ensure_device(&mut device, &canvas, &mut active_clip_on_device, None);
                let dev = device.as_mut().unwrap();
                let cache = InterpreterCache::new();
                let clip_bbox = Rect::new(0.0, 0.0, f64::from(w_u16), f64::from(h_u16));
                let mut ctx = InterpretContext::new(
                    base_transform,
                    clip_bbox,
                    &cache,
                    xref,
                    InterpreterSettings::default(),
                );
                hayro::hayro_interpret::interpret(
                    TypedIter::new(&visible_text_all),
                    page.resources(),
                    &mut ctx,
                    dev,
                );
            }
        }
    });

    if replay_declined || total_chunks == 0 {
        return Ok(None);
    }

    if let Some(mut dst) = canvas {
        if let Some(mut dev) = device {
            if active_clip_on_device.take().is_some() {
                dev.pop_clip_path();
            }
            if bg_has_splats {
                dev.splat_rgba = bg_splat_rgba;
                dev.has_splats = true;
            }
            dev.composite_onto(&mut dst);
        } else if bg_has_splats {
            let row_bytes = (width as usize) * 4;
            let w_usize = width as usize;
            for_each_chunk_mut(&mut dst, row_bytes, |y, row| {
                let row_splats = &bg_splat_rgba[y * w_usize..(y + 1) * w_usize];
                for (x, s) in row_splats.iter().enumerate() {
                    let cov = s[3];
                    if cov <= 1e-4 {
                        continue;
                    }
                    let a = (1.0 - (-cov).exp()).clamp(0.0, 1.0);
                    let inv_cov = a / cov;
                    let off = x * 4;
                    let inv = 1.0 - a;
                    row[off] = (row[off] as f32 * inv + s[0] * inv_cov + 0.5).clamp(0.0, 255.0) as u8;
                    row[off + 1] =
                        (row[off + 1] as f32 * inv + s[1] * inv_cov + 0.5).clamp(0.0, 255.0) as u8;
                    row[off + 2] =
                        (row[off + 2] as f32 * inv + s[2] * inv_cov + 0.5).clamp(0.0, 255.0) as u8;
                }
            });
        }
        Ok(Some(Raster::from_rgba(width, height, dst)))
    } else if let Some(mut dev) = device {
        if active_clip_on_device.take().is_some() {
            dev.pop_clip_path();
        }
        if bg_has_splats {
            dev.splat_rgba = bg_splat_rgba;
            dev.has_splats = true;
        }
        Ok(Some(dev.finish()))
    } else {
        Ok(Some(Raster::from_rgba(
            width,
            height,
            vec![255u8; n_pixels * 4],
        )))
    }
}

#[inline(always)]
fn fast_parse_f64(bytes: &[u8]) -> Option<f64> {
    let mut i = 0usize;
    let v = scan_parse_f64(bytes, &mut i)?;
    (i == bytes.len()).then_some(v)
}

#[derive(Clone, Copy)]
enum FastPathOp {
    MoveTo(f64, f64),
    LineTo(f64, f64),
    CurveTo(f64, f64, f64, f64, f64, f64),
    /// Cubic Bézier `x2 y2 x3 y3 v` whose first control point is the current
    /// point when the chunk did not yet know the current point from a preceding chunk.
    CurveToV(f64, f64, f64, f64),
    Rect(f64, f64, f64, f64),
    Close,
}

/// Append `ops` onto `bez`, tracking `(cur_x, cur_y, sub_x, sub_y)` so any
/// chunk-boundary `CurveToV` resolves its exact initial control point.
fn append_fast_path_ops(bez: &mut BezPath, ops: &[FastPathOp], cur: &mut (f64, f64), sub: &mut (f64, f64)) {
    for &op in ops {
        match op {
            FastPathOp::MoveTo(x, y) => {
                bez.move_to((x, y));
                *cur = (x, y);
                *sub = (x, y);
            }
            FastPathOp::LineTo(x, y) => {
                bez.line_to((x, y));
                *cur = (x, y);
            }
            FastPathOp::CurveTo(x1, y1, x2, y2, x3, y3) => {
                bez.curve_to((x1, y1), (x2, y2), (x3, y3));
                *cur = (x3, y3);
            }
            FastPathOp::CurveToV(x2, y2, x3, y3) => {
                bez.curve_to(*cur, (x2, y2), (x3, y3));
                *cur = (x3, y3);
            }
            FastPathOp::Rect(x, y, w, h) => {
                bez.move_to((x, y));
                bez.line_to((x + w, y));
                bez.line_to((x + w, y + h));
                bez.line_to((x, y + h));
                bez.close_path();
                *cur = (x, y);
                *sub = (x, y);
            }
            FastPathOp::Close => {
                bez.close_path();
                *cur = *sub;
            }
        }
    }
}

/// Check if `ops` represents a single zero-length subpath (e.g. `x y m x y l`,
/// `x y m`, `x y m h`, or all points/control points coinciding at `(x0, y0)`).
/// Per ISO 32000-1 §8.5.3.2, stroking a zero-length subpath draws a disk of
/// diameter `line_width` ONLY for round caps (`1 J`), and nothing for butt
/// (`0 J`) or projecting square (`2 J`) caps.
#[inline]
fn is_zero_len_stroke(ops: &[FastPathOp]) -> Option<(f64, f64)> {
    let first = *ops.first()?;
    let FastPathOp::MoveTo(x0, y0) = first else {
        return None;
    };
    if ops.len() == 2 {
        match ops[1] {
            FastPathOp::LineTo(x1, y1) if x1 == x0 && y1 == y0 => return Some((x0, y0)),
            FastPathOp::Close => return Some((x0, y0)),
            _ => return None,
        }
    }
    if ops.len() == 1 {
        return Some((x0, y0));
    }
    for &op in &ops[1..] {
        match op {
            FastPathOp::LineTo(x, y) if x == x0 && y == y0 => {}
            FastPathOp::CurveTo(x1, y1, x2, y2, x3, y3)
                if x1 == x0 && y1 == y0 && x2 == x0 && y2 == y0 && x3 == x0 && y3 == y0 => {}
            FastPathOp::CurveToV(x2, y2, x3, y3)
                if x2 == x0 && y2 == y0 && x3 == x0 && y3 == y0 => {}
            FastPathOp::Close => {}
            _ => return None,
        }
    }
    Some((x0, y0))
}

/// Parse a flat numeric PDF array starting right after `[` (so `buf[*pos - 1] == b'['`).
/// Advances `*pos` past the matching `]`. Returns `Some(count)` when every entry
/// inside `[...]` is a finite number and `count <= out.len()`, or `None` if nested
/// arrays/strings/names or > `out.len()` numbers are present (still skipping the
/// entire balanced `[...]`).
fn parse_pdf_num_array(buf: &[u8], pos: &mut usize, out: &mut [f64; 16]) -> Option<usize> {
    let len = buf.len();
    let mut i = *pos;
    let mut count = 0usize;
    let mut valid = true;
    let mut depth = 1usize;

    while i < len && depth > 0 {
        let b = buf[i];
        if b <= b' ' {
            i += 1;
            continue;
        }
        if b == b'%' {
            i += 1;
            while i < len && buf[i] != b'\n' && buf[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        if b == b']' {
            depth -= 1;
            i += 1;
            continue;
        }
        if b == b'[' {
            valid = false;
            depth += 1;
            i += 1;
            continue;
        }
        if b == b'(' {
            valid = false;
            i += 1;
            let mut pd = 1usize;
            while i < len && pd > 0 {
                match buf[i] {
                    b'\\' => i += 2,
                    b'(' => {
                        pd += 1;
                        i += 1;
                    }
                    b')' => {
                        pd -= 1;
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            continue;
        }
        if valid && depth == 1 && (b.is_ascii_digit() || b == b'-' || b == b'+' || b == b'.') {
            if let Some(v) = scan_parse_f64(buf, &mut i) {
                if count < out.len() && v.is_finite() {
                    out[count] = v;
                    count += 1;
                } else {
                    valid = false;
                }
            } else {
                valid = false;
            }
            continue;
        }
        valid = false;
        i += 1;
    }
    *pos = i;
    if valid && depth == 0 {
        Some(count)
    } else {
        None
    }
}

/// Normalize a PDF dash array & phase (ISO 32000-1 §8.4.3.6).
/// Doubles odd-length arrays so `on`/`off` pairs are always even-length,
/// normalizes negative/wrapped phases into `[0, period)`, and returns `None`
/// on invalid negative/non-finite entries.
fn normalize_dash_pattern(raw: &[f64], phase: f64) -> Option<(Vec<f64>, f64)> {
    if !phase.is_finite() {
        return None;
    }
    if raw.is_empty() {
        return Some((Vec::new(), 0.0));
    }
    let mut sum = 0.0f64;
    for &v in raw {
        if !v.is_finite() || v < 0.0 {
            return None;
        }
        sum += v;
    }
    if sum <= 0.0 {
        return Some((Vec::new(), 0.0));
    }
    let mut pat = Vec::with_capacity(if raw.len() % 2 == 1 {
        raw.len() * 2
    } else {
        raw.len()
    });
    pat.extend_from_slice(raw);
    if raw.len() % 2 == 1 {
        pat.extend_from_slice(raw);
    }
    let period: f64 = pat.iter().sum();
    let norm_phase = phase.rem_euclid(period);
    Some((pat, norm_phase))
}

struct TrueCoverageDevice {
    ctx: SettledContext,
    width: u32,
    height: u32,
    outline_cache: HashMap<u128, (Rc<BezPath>, Rect)>,
    /// Batched opaque solid-color glyph fills (flushed on color/clip/path change
    /// or every 512 glyphs) so tens of thousands of tiny text labels dispatch to
    /// multi-threaded `vello_cpu` in ~80 batches instead of 40,000 tiny messages.
    glyph_batch_rgba: Option<[u8; 4]>,
    glyph_batch_path: BezPath,
    glyph_batch_count: usize,
    /// Deferred area-weighted sub-pixel splats `(r_sum, g_sum, b_sum, cov_sum)`
    /// for tiny filled polygons (< 0.85 px) so millions of microscopic buildings
    /// composite cleanly without flooding `vello_cpu`.
    splat_rgba: Vec<[f32; 4]>,
    has_splats: bool,
    clip_depth: usize,
}

impl TrueCoverageDevice {
    fn new(width: u16, height: u16) -> Self {
        let mut ctx = SettledContext::new(width, height, VelloSettings::default());
        ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(255, 255, 255, 255)));
        ctx.fill_rect(&Rect::new(0.0, 0.0, width as f64, height as f64));
        Self {
            ctx,
            width: width as u32,
            height: height as u32,
            outline_cache: HashMap::new(),
            glyph_batch_rgba: None,
            glyph_batch_path: BezPath::new(),
            glyph_batch_count: 0,
            splat_rgba: Vec::new(),
            has_splats: false,
            clip_depth: 0,
        }
    }

    fn new_transparent(width: u16, height: u16) -> Self {
        let ctx = SettledContext::new(width, height, VelloSettings::default());
        Self {
            ctx,
            width: width as u32,
            height: height as u32,
            outline_cache: HashMap::new(),
            glyph_batch_rgba: None,
            glyph_batch_path: BezPath::new(),
            glyph_batch_count: 0,
            splat_rgba: Vec::new(),
            has_splats: false,
            clip_depth: 0,
        }
    }

    fn composite_onto(mut self, dst: &mut [u8]) {
        self.flush_glyph_batch();
        let mut src = vec![0u8; (self.width as usize) * (self.height as usize) * 4];
        let mut res = hayro::vello_cpu::Resources::new();
        self.ctx.flush();
        self.ctx.render_to_buffer(
            &mut res,
            &mut src,
            self.width as u16,
            self.height as u16,
            RenderMode::OptimizeSpeed,
        );
        let row_bytes = (self.width as usize) * 4;
        for_each_chunk_mut(dst, row_bytes, |y, drow| {
            let srow = &src[y * row_bytes..(y + 1) * row_bytes];
            for x in 0..(row_bytes / 4) {
                let o = x * 4;
                let sa = srow[o + 3];
                if sa == 0 {
                    continue;
                }
                if sa == 255 {
                    drow[o] = srow[o];
                    drow[o + 1] = srow[o + 1];
                    drow[o + 2] = srow[o + 2];
                    drow[o + 3] = 255;
                } else {
                    // `vello_cpu::render_to_buffer` outputs premultiplied RGBA8.
                    let inv = 1.0 - f32::from(sa) * (1.0 / 255.0);
                    drow[o] = (f32::from(srow[o]) + f32::from(drow[o]) * inv + 0.5).min(255.0) as u8;
                    drow[o + 1] =
                        (f32::from(srow[o + 1]) + f32::from(drow[o + 1]) * inv + 0.5).min(255.0)
                            as u8;
                    drow[o + 2] =
                        (f32::from(srow[o + 2]) + f32::from(drow[o + 2]) * inv + 0.5).min(255.0)
                            as u8;
                    drow[o + 3] = 255;
                }
            }
        });
        if self.has_splats {
            let splats = &self.splat_rgba;
            let w_usize = self.width as usize;
            for_each_chunk_mut(dst, row_bytes, |y, row| {
                let row_splats = &splats[y * w_usize..(y + 1) * w_usize];
                for (x, s) in row_splats.iter().enumerate() {
                    let cov = s[3];
                    if cov <= 1e-4 {
                        continue;
                    }
                    let a = (1.0 - (-cov).exp()).clamp(0.0, 1.0);
                    let inv_cov = a / cov;
                    let off = x * 4;
                    let inv = 1.0 - a;
                    row[off] = (row[off] as f32 * inv + s[0] * inv_cov + 0.5).clamp(0.0, 255.0) as u8;
                    row[off + 1] =
                        (row[off + 1] as f32 * inv + s[1] * inv_cov + 0.5).clamp(0.0, 255.0) as u8;
                    row[off + 2] =
                        (row[off + 2] as f32 * inv + s[2] * inv_cov + 0.5).clamp(0.0, 255.0) as u8;
                }
            });
        }
    }

    fn flush_glyph_batch(&mut self) {
        if let Some([r, g, b, a]) = self.glyph_batch_rgba.take() {
            if !self.glyph_batch_path.is_empty() {
                self.ctx.set_transform(Affine::IDENTITY);
                self.ctx
                    .set_paint(PaintType::Solid(AlphaColor::from_rgba8(r, g, b, a)));
                self.ctx.set_fill_rule(VelloFill::NonZero);
                self.ctx.fill_path(&self.glyph_batch_path);
                self.glyph_batch_path.truncate(0);
            }
        }
        self.glyph_batch_count = 0;
    }

    fn finish(mut self) -> Raster {
        self.flush_glyph_batch();
        let mut rgba = vec![0u8; (self.width as usize) * (self.height as usize) * 4];
        let mut res = hayro::vello_cpu::Resources::new();
        self.ctx.flush();
        self.ctx.render_to_buffer(
            &mut res,
            &mut rgba,
            self.width as u16,
            self.height as u16,
            RenderMode::OptimizeSpeed,
        );

        if self.has_splats {
            let splats = &self.splat_rgba;
            let row_bytes = (self.width as usize) * 4;
            let w_usize = self.width as usize;
            for_each_chunk_mut(&mut rgba, row_bytes, |y, row| {
                let row_splats = &splats[y * w_usize..(y + 1) * w_usize];
                for (x, s) in row_splats.iter().enumerate() {
                    let cov = s[3];
                    if cov <= 1e-4 {
                        continue;
                    }
                    // `1 - exp(-cov)` is the exact expected coverage of overlapping
                    // sub-pixel primitives inside a pixel cell.
                    let a = (1.0 - (-cov).exp()).clamp(0.0, 1.0);
                    let inv_cov = a / cov;
                    let off = x * 4;
                    let inv = 1.0 - a;
                    row[off] = (row[off] as f32 * inv + s[0] * inv_cov + 0.5).clamp(0.0, 255.0) as u8;
                    row[off + 1] =
                        (row[off + 1] as f32 * inv + s[1] * inv_cov + 0.5).clamp(0.0, 255.0) as u8;
                    row[off + 2] =
                        (row[off + 2] as f32 * inv + s[2] * inv_cov + 0.5).clamp(0.0, 255.0) as u8;
                }
            });
        }

        Raster::from_rgba(self.width, self.height, rgba)
    }

    fn fast_transformed_bbox(path: &BezPath, transform: Affine) -> Option<Rect> {
        let c = transform.as_coeffs();
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        );
        let mut any = false;
        let mut push = |p: Point| {
            let tx = c[0] * p.x + c[2] * p.y + c[4];
            let ty = c[1] * p.x + c[3] * p.y + c[5];
            min_x = min_x.min(tx);
            min_y = min_y.min(ty);
            max_x = max_x.max(tx);
            max_y = max_y.max(ty);
            any = true;
        };
        for el in path.elements() {
            match *el {
                PathEl::MoveTo(p) | PathEl::LineTo(p) => push(p),
                PathEl::QuadTo(p1, p2) => {
                    push(p1);
                    push(p2);
                }
                PathEl::CurveTo(p1, p2, p3) => {
                    push(p1);
                    push(p2);
                    push(p3);
                }
                PathEl::ClosePath => {}
            }
        }
        any.then_some(Rect::new(min_x, min_y, max_x, max_y))
    }

    fn splat_subpixel(&mut self, bbox: Rect, rgba8: [u8; 4]) {
        let cx = (0.5 * (bbox.x0 + bbox.x1)).floor() as i32;
        let cy = (0.5 * (bbox.y0 + bbox.y1)).floor() as i32;
        if cx < 0 || cy < 0 || cx >= self.width as i32 || cy >= self.height as i32 {
            return;
        }
        let cov = ((bbox.width() * bbox.height()) * 0.78) as f32 * (rgba8[3] as f32 / 255.0);
        if cov <= 1e-4 {
            return;
        }
        if self.splat_rgba.is_empty() {
            self.splat_rgba = vec![[0.0; 4]; (self.width * self.height) as usize];
        }
        self.has_splats = true;
        let slot = &mut self.splat_rgba[(cy as usize) * (self.width as usize) + (cx as usize)];
        slot[0] += rgba8[0] as f32 * cov;
        slot[1] += rgba8[1] as f32 * cov;
        slot[2] += rgba8[2] as f32 * cov;
        slot[3] += cov;
    }
}

impl<'a> Device<'a> for TrueCoverageDevice {
    fn set_soft_mask(&mut self, _mask: Option<SoftMask<'a>>) {}
    fn set_blend_mode(&mut self, _blend_mode: BlendMode) {}

    fn draw_path(
        &mut self,
        path: &BezPath,
        transform: Affine,
        paint: &Paint<'a>,
        draw_mode: &PathDrawMode,
    ) {
        let Paint::Color(color) = paint else {
            return;
        };
        let mut rgba8 = color.to_rgba().to_rgba8();
        if rgba8[3] == 0 {
            return;
        }
        if self.glyph_batch_count > 0 {
            self.flush_glyph_batch();
        }

        match draw_mode {
            PathDrawMode::Fill(rule) => {
                if let Some(bbox) = Self::fast_transformed_bbox(path, transform) {
                    if bbox.x1 < 0.0
                        || bbox.y1 < 0.0
                        || bbox.x0 > self.width as f64
                        || bbox.y0 > self.height as f64
                    {
                        return;
                    }
                    if bbox.width() < 0.85 && bbox.height() < 0.85 && self.clip_depth == 0 {
                        self.splat_subpixel(bbox, rgba8);
                        return;
                    }
                }
                self.ctx.set_transform(transform);
                self.ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(
                    rgba8[0], rgba8[1], rgba8[2], rgba8[3],
                )));
                self.ctx.set_fill_rule(match rule {
                    FillRule::NonZero => VelloFill::NonZero,
                    FillRule::EvenOdd => VelloFill::EvenOdd,
                });
                self.ctx.fill_path(path);
            }
            PathDrawMode::Stroke(stroke_props) => {
                let scale = max_scale_factor(transform).max(1e-12);
                let raw_w = stroke_props.line_width as f64;
                let dev_w = raw_w * scale;

                // True analytical sub-pixel stroke coverage: never inflate a
                // 0.004 px stroke into a 100% opaque 1.0 px wall!
                if dev_w < 0.015 {
                    return;
                }
                let effective_w = if dev_w < 1.0 {
                    rgba8[3] = ((rgba8[3] as f64 * dev_w).round() as u8).max(1);
                    1.0 / scale
                } else {
                    raw_w
                };

                self.ctx.set_transform(transform);
                self.ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(
                    rgba8[0], rgba8[1], rgba8[2], rgba8[3],
                )));
                let mut stroke = Stroke::new(effective_w)
                    .with_caps(stroke_props.line_cap)
                    .with_join(stroke_props.line_join)
                    .with_miter_limit(stroke_props.miter_limit as f64);
                if !stroke_props.dash_array.is_empty() {
                    let dashes: Vec<f64> =
                        stroke_props.dash_array.iter().map(|&v| v as f64).collect();
                    stroke = stroke.with_dashes(stroke_props.dash_offset as f64, dashes);
                }
                self.ctx.set_stroke(stroke);
                self.ctx.stroke_path(path);
            }
        }
    }

    fn push_clip_path(&mut self, clip_path: &ClipPath) {
        if self.glyph_batch_count > 0 {
            self.flush_glyph_batch();
        }
        self.ctx.set_transform(Affine::IDENTITY);
        self.ctx.set_fill_rule(match clip_path.fill {
            FillRule::NonZero => VelloFill::NonZero,
            FillRule::EvenOdd => VelloFill::EvenOdd,
        });
        self.ctx.push_clip_path(&clip_path.path);
        self.clip_depth += 1;
    }

    fn pop_clip_path(&mut self) {
        if self.glyph_batch_count > 0 {
            self.flush_glyph_batch();
        }
        if self.clip_depth > 0 {
            self.ctx.pop_clip_path();
            self.clip_depth -= 1;
        }
    }

    fn push_transparency_group(
        &mut self,
        _opacity: f32,
        _mask: Option<SoftMask<'a>>,
        _blend_mode: BlendMode,
    ) {
    }

    fn pop_transparency_group(&mut self) {}

    fn draw_glyph(
        &mut self,
        glyph: &Glyph<'a>,
        transform: Affine,
        glyph_transform: Affine,
        paint: &Paint<'a>,
        draw_mode: &GlyphDrawMode,
    ) {
        let GlyphDrawMode::Fill = draw_mode else {
            return;
        };
        let Glyph::Outline(o) = glyph else {
            return;
        };
        let full = transform * glyph_transform;
        let id = o.identifier().cache_key();
        let (outline, raw_bbox) = self
            .outline_cache
            .entry(id)
            .or_insert_with(|| {
                let p = o.outline();
                let b = p.bounding_box();
                (Rc::new(p), b)
            })
            .clone();

        let scale = max_scale_factor(full);
        if raw_bbox.width() * scale < 0.7 && raw_bbox.height() * scale < 0.7 {
            return;
        }
        let Paint::Color(color) = paint else {
            return;
        };
        let rgba8 = color.to_rgba().to_rgba8();
        if rgba8[3] == 0 {
            return;
        }
        if rgba8[3] == 255 {
            if self.glyph_batch_rgba != Some(rgba8) || self.glyph_batch_count >= 512 {
                self.flush_glyph_batch();
                self.glyph_batch_rgba = Some(rgba8);
            }
            for el in outline.elements() {
                match *el {
                    PathEl::MoveTo(p) => self.glyph_batch_path.move_to(full * p),
                    PathEl::LineTo(p) => self.glyph_batch_path.line_to(full * p),
                    PathEl::QuadTo(p1, p2) => self.glyph_batch_path.quad_to(full * p1, full * p2),
                    PathEl::CurveTo(p1, p2, p3) => {
                        self.glyph_batch_path
                            .curve_to(full * p1, full * p2, full * p3);
                    }
                    PathEl::ClosePath => self.glyph_batch_path.close_path(),
                }
            }
            self.glyph_batch_count += 1;
        } else {
            self.flush_glyph_batch();
            self.ctx.set_transform(full);
            self.ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(
                rgba8[0], rgba8[1], rgba8[2], rgba8[3],
            )));
            self.ctx.set_fill_rule(VelloFill::NonZero);
            self.ctx.fill_path(outline.as_ref());
        }
    }

    fn draw_image(&mut self, _image: InterpretImage<'a, '_>, _transform: Affine) {}
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn giant_scanline_rasteriser_handles_union_evenodd_and_opposite_bridges() {
        // Two overlapping unit squares [2..6]x[2..6] and [4..8]x[2..6], plus an
        // exact opposite zero-area bridge pair (0,0)->(9,9) and (9,9)->(0,0).
        let rect_segs = |x0: f32, y0: f32, x1: f32, y1: f32| {
            [
                (x0, y0, x1, y0),
                (x1, y0, x1, y1),
                (x1, y1, x0, y1),
                (x0, y1, x0, y0),
            ]
        };
        let mut segs = Vec::new();
        segs.extend_from_slice(&rect_segs(2.0, 2.0, 6.0, 6.0));
        segs.extend_from_slice(&rect_segs(4.0, 2.0, 8.0, 6.0));
        segs.push((0.0, 0.0, 9.0, 9.0));
        segs.push((9.0, 9.0, 0.0, 0.0));

        // NonZero: overlap [4..6]x[2..6] has winding 2 -> filled (red), bridge cancelled -> white.
        let mut nz = vec![255u8; 10 * 10 * 4];
        rasterise_giant_path_scanline(&segs, [1.0, 0.0, 0.0], 1.0, false, None, 10, 10, &mut nz);
        let at = |buf: &[u8], x: usize, y: usize| -> [u8; 3] {
            let o = (y * 10 + x) * 4;
            [buf[o], buf[o + 1], buf[o + 2]]
        };
        assert_eq!(at(&nz, 3, 3), [255, 0, 0]);
        assert_eq!(at(&nz, 5, 3), [255, 0, 0]);
        assert_eq!(at(&nz, 0, 0), [255, 255, 255]);
        assert_eq!(at(&nz, 9, 9), [255, 255, 255]);

        // EvenOdd: overlap [4..6]x[2..6] has winding 2 -> hole (white)!
        let mut eo = vec![255u8; 10 * 10 * 4];
        rasterise_giant_path_scanline(&segs, [1.0, 0.0, 0.0], 1.0, true, None, 10, 10, &mut eo);
        assert_eq!(at(&eo, 3, 3), [255, 0, 0]);
        assert_eq!(at(&eo, 5, 3), [255, 255, 255]);
        assert_eq!(at(&eo, 7, 3), [255, 0, 0]);
    }

    #[test]
    fn dash_and_clip_rect_parsers_validate_and_decline_unmodelled() {
        let mut arr = [0.0f64; 16];
        let mut pos = 1usize;
        let n = parse_pdf_num_array(b"[507.6\n338.4]", &mut pos, &mut arr).unwrap();
        assert_eq!(n, 2);
        let (pat, phase) = normalize_dash_pattern(&arr[..n], 253.8).unwrap();
        assert_eq!(pat, vec![507.6, 338.4]);
        assert!((phase - 253.8).abs() < 1e-9);

        // Odd-length dash array doubles to even length; negative phase wraps.
        let (pat_odd, phase_odd) = normalize_dash_pattern(&[3.0], -1.0).unwrap();
        assert_eq!(pat_odd, vec![3.0, 3.0]);
        assert!((phase_odd - 5.0).abs() < 1e-9);

        // Negative dash entry is invalid -> None (declines cleanly).
        assert!(normalize_dash_pattern(&[3.0, -1.0], 0.0).is_none());

        // Axis-aligned 4-corner clip rect accepted; triangle and rotated rect declined.
        let rect_ops = [
            FastPathOp::MoveTo(10.0, 20.0),
            FastPathOp::LineTo(50.0, 20.0),
            FastPathOp::LineTo(50.0, 80.0),
            FastPathOp::LineTo(10.0, 80.0),
            FastPathOp::Close,
        ];
        assert_eq!(
            extract_axis_aligned_clip_rect(&rect_ops, Affine::IDENTITY),
            Some(Rect::new(10.0, 20.0, 50.0, 80.0))
        );
        assert!(extract_axis_aligned_clip_rect(&rect_ops, Affine::rotate(0.3)).is_none());
        let tri_ops = [
            FastPathOp::MoveTo(0.0, 0.0),
            FastPathOp::LineTo(10.0, 0.0),
            FastPathOp::LineTo(5.0, 10.0),
            FastPathOp::Close,
        ];
        assert!(extract_axis_aligned_clip_rect(&tri_ops, Affine::IDENTITY).is_none());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn massive_chunk_parser_supports_vy_dashes_clips_dots_and_declines_unknown() {
        let valid = b"q 0 0 100 100 re W n 1 0 0 RG [10 5] 2 d 4 w 1 J \
                      10 10 m 50 10 50 10 v 50 10 50 50 y S \
                      25 25 m 25 25 l S \
                      0 J 30 30 m 30 30 l S Q";
        let res = parse_massive_chunk_parallel(valid, Affine::IDENTITY, 100, 100);
        assert!(res.ok);
        // First zero-length stroke (1 J) recorded; second (0 J) skipped in O(0) bytes.
        assert_eq!(res.zero_dots, vec![(25.0, 25.0)]);

        // Unmodelled operator must decline (`ok == false`), never silently drop.
        let bad = b"0 0 10 10 re f /Im0 Do";
        let res_bad = parse_massive_chunk_parallel(bad, Affine::IDENTITY, 100, 100);
        assert!(!res_bad.ok);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn dot_subpixel_canvas_composites_overlapping_layers_in_order() {
        let mut grid = DotSubpixelCanvas::new(10, 10);
        // Layer 1: red disk covering pixel (5, 5) fully (r = 1.0 px).
        let d1 = [(5.5f32, 5.5f32)];
        assert!(grid.splat_batches(&[(&d1, Affine::IDENTITY, None, 1.0)], [200, 0, 0]));
        // Layer 2: blue disk clipped to left half x <= 5.5 (covers 8/16 subpixels of pixel (5,5)).
        let clip_left = Some(Rect::new(0.0, 0.0, 5.5, 10.0));
        assert!(grid.splat_batches(&[(&d1, Affine::IDENTITY, clip_left, 1.0)], [0, 0, 200]));
        let mut rgba = vec![255u8; 10 * 10 * 4];
        grid.resolve_onto(&mut rgba);
        let o = (5 * 10 + 5) * 4;
        // Exact 50/50 blend of [200,0,0] and [0,0,200] -> [100, 0, 100], zero background bleed.
        assert_eq!([rgba[o], rgba[o + 1], rgba[o + 2]], [100, 0, 100]);
    }
}
