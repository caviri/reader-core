//! Bounded multi-core parallel Flate inflate, parallel PDF content-stream
//! chunking/parsing, exact scanline giant-path fill rasterizer, and lock-free
//! 4x4 supersampled dot-cloud canvas for very large Flate content streams
//! (`>= 8 MiB` compressed) on native multi-core targets.
//!
//! Chunks are parsed out of order but painted in order. Each becomes a list
//! of [`ChunkDrawOp`]s, [`replay`] walks the lists in stream order with the
//! graphics state, and [`Painter`] composites what it is given in that order.
//!
//! Strictly gated on `#[cfg(not(target_arch = "wasm32"))]` and
//! `rayon::current_num_threads() >= 2` so single-threaded callers
//! (`RAYON_NUM_THREADS=1`) and WebAssembly targets route cleanly through the
//! sequential streaming reader (`input::Input::read` + `graphics::render`)
//! without ever deadlocking.

#![cfg(not(target_arch = "wasm32"))]

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use hayro::hayro_interpret::font::{Glyph, GlyphRun};
use hayro::hayro_interpret::{
    BlendMode, ClipPath, Context as InterpretContext, Device, DrawMode, DrawProps, FillRule,
    Image as InterpretImage, ImageDrawProps, InterpreterCache, InterpreterSettings, Paint,
    SoftMask,
};
use hayro::hayro_syntax::content::TypedIter;
use hayro::hayro_syntax::object::dict::keys;
use hayro::hayro_syntax::object::{Dict, Name, Object};
use hayro::hayro_syntax::page::Page;
use hayro::vello_cpu::color::AlphaColor;
use hayro::vello_cpu::kurbo::{
    Affine, BezPath, Cap, Circle, CubicBez, Join, ParamCurve, PathEl, Point, Rect, Shape, Stroke,
    Vec2,
};
use hayro::vello_cpu::peniko::Fill as VelloFill;
use hayro::vello_cpu::{PaintType, Pixmap, RenderSettings as VelloSettings};
use rayon::prelude::*;

use super::elements::{self, Borrowed, Graphs, Kind, Loans};
use super::input::{Part, MIN_PIPELINED_FLATE_BYTES};
use super::{
    effective_flate_stream_limit, ext_gstate_is_inert, for_each_chunk_mut, gap_cap_alpha,
    max_scale_factor, scan_parse_f64, subpixel_dash_alpha, GIANT_PATH_SEGMENTS,
};
use crate::parallel_deflate::ChunkParser;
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

    let min_sub_row =
        ((clip_y0 * sub_y_f - 0.5).ceil() as i32).clamp(0, total_sub_rows as i32) as u32;
    let max_sub_row =
        ((clip_y1 * sub_y_f - 0.5).ceil() as i32).clamp(0, total_sub_rows as i32) as u32;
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

/// Flatten multiple contiguous slices of [`FastPathOp`]s (e.g. stitched across
/// parallel chunks), transformed by `ctm`, directly into the device-space line
/// segments `(x0, y0, x1, y1)` that [`rasterise_giant_path_scanline`] takes.
/// Straight cubic Béziers emit one segment; curved ones are flattened adaptively.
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
            || (len2 > 1e-12
                && c1 * c1 <= tol2 * len2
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
    let xform =
        |x: f64, y: f64| -> (f64, f64) { (c[0] * x + c[2] * y + c[4], c[1] * x + c[3] * y + c[5]) };
    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(6);
    let mut subpaths = 0usize;
    let mut cur = (0.0, 0.0);
    let mut closed = false;
    for &op in ops {
        if closed && !matches!(op, FastPathOp::Close) {
            return None;
        }
        match op {
            FastPathOp::Rect(x, y, w, h) => {
                closed = true;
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
                // A zero chord has zero cross products even for a loop.
                if (len2 == 0. && (p1 != cur || p2 != cur))
                    || c1 * c1 > 1e-4 * len2
                    || c2 * c2 > 1e-4 * len2
                {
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
                if (len2 == 0. && p2 != cur) || c2 * c2 > 1e-4 * len2 {
                    return None;
                }
                cur = p3;
                pts.push(cur);
            }
            FastPathOp::Close => closed = true,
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
    if subpaths != 1 || clean.len() != 4 {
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
        // Four axis-aligned edges can retrace an L instead of enclosing
        // the rectangle. Opposite corners must differ on both axes.
        let opposite = clean[(i + 2) % 4];
        if (a.0 - opposite.0).abs() <= 1e-3 || (a.1 - opposite.1).abs() <= 1e-3 {
            return None;
        }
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

type DotSlice<'a> = (&'a [(f32, f32)], Affine, Option<Rect>, f64);

/// Rasterise batches of same-color zero-length round-cap strokes (`x y m x y l S`
/// with `1 J`) into a 4×4 supersampled subpixel bitmask (`2 bytes/pixel`) in
/// parallel across CPU cores, then composite onto `rgba`.
fn rasterise_zero_len_dots(
    batches: &[DotSlice<'_>],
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

    {
        // Flatten batches into ~16k-dot parallel work units for balanced multi-core scaling.
        const DOT_CHUNK: usize = 16_384;
        let mut work: Vec<DotSlice<'_>> = Vec::new();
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
struct DotSubpixelCanvas {
    width: usize,
    height: usize,
    /// `width * height * 16` subpixels stored pixel-major (`(py * w + px) * 16 + sy * 4 + sx`).
    sub_buf: Vec<std::sync::atomic::AtomicU8>,
    palette: Vec<[u8; 3]>,
    // An interleaved line or label can end a run after just a few dots.
    // Resolve and clear only the pixels touched since the preceding run.
    dirty: Vec<std::sync::atomic::AtomicBool>,
    touched: Vec<u32>,
}

impl DotSubpixelCanvas {
    fn new(width: usize, height: usize) -> Self {
        use std::sync::atomic::AtomicU8;
        Self {
            width,
            height,
            sub_buf: (0..width * height * 16).map(|_| AtomicU8::new(0)).collect(),
            palette: vec![[0, 0, 0]],
            dirty: (0..width * height)
                .map(|_| std::sync::atomic::AtomicBool::new(false))
                .collect(),
            touched: Vec::new(),
        }
    }

    fn is_empty(&self) -> bool {
        self.palette.len() <= 1
    }

    fn clear(&mut self) {
        use std::sync::atomic::Ordering;
        for pixel in self.touched.drain(..) {
            let i = pixel as usize;
            self.dirty[i].store(false, Ordering::Relaxed);
            for slot in &self.sub_buf[i * 16..i * 16 + 16] {
                slot.store(0, Ordering::Relaxed);
            }
        }
        self.palette.truncate(1);
    }

    /// Paint batches of same-color dots into the 4×4 subpixel grid in parallel.
    /// Returns `false` if the 255-color palette is full (caller should resolve & clear first).
    fn splat_batches(&mut self, batches: &[DotSlice<'_>], rgb: [u8; 3]) -> bool {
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
        let mut work: Vec<DotSlice<'_>> = Vec::new();
        for &(dots, ctm, clip, r_px) in batches {
            for chunk in dots.chunks(DOT_CHUNK) {
                work.push((chunk, ctm, clip, r_px));
            }
        }

        let dirty = &self.dirty;
        let added: Vec<u32> = work
            .par_iter()
            .flat_map_iter(|&(dots, ctm, clip, r_px)| {
                let mut changed = Vec::new();
                let mut cover = |pixel: usize, sub: usize| {
                    let slot = &sub_buf[pixel * 16 + sub];
                    if slot.load(Ordering::Relaxed) != color_id {
                        slot.store(color_id, Ordering::Relaxed);
                        if !dirty[pixel].load(Ordering::Relaxed)
                            && !dirty[pixel].swap(true, Ordering::Relaxed)
                        {
                            changed.push(pixel as u32);
                        }
                    }
                };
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
                    return changed;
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
                            cover(py * w + px, sub);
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
                                cover(row_base + px, sub);
                            }
                        }
                    }
                }
                changed
            })
            .collect();
        self.touched.extend(added);
        true
    }

    fn resolve_onto(&self, rgba: &mut [u8]) {
        use std::sync::atomic::Ordering;
        if self.is_empty() {
            return;
        }
        let palette = &self.palette;
        let sub_buf = &self.sub_buf;
        for &pixel in &self.touched {
            let base = pixel as usize * 16;
            let off = pixel as usize * 4;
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
                    rgba[off..off + 3].copy_from_slice(&c);
                    rgba[off + 3] = 255;
                }
                continue;
            }
            let bg = [
                u32::from(rgba[off]),
                u32::from(rgba[off + 1]),
                u32::from(rgba[off + 2]),
            ];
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
            rgba[off] = ((r_sum + 8) >> 4) as u8;
            rgba[off + 1] = ((g_sum + 8) >> 4) as u8;
            rgba[off + 2] = ((b_sum + 8) >> 4) as u8;
            rgba[off + 3] = 255;
        }
    }
}
/// What a chunk of the content stream asks to be painted, in stream order.
enum ChunkDrawOp {
    SaveState,
    RestoreState,
    ConcatMatrix(Affine),
    SetFillRgb([u8; 3]),
    SetStrokeRgb([u8; 3]),
    SetLineWidth(f64),
    SetLineCap(Cap),
    SetLineJoin(Join),
    SetMiterLimit(f64),
    SetDash(Vec<f64>, f64),
    /// The operand of `Tf`; the name is a range of `MassiveChunkOut::text`.
    SetFont {
        start: u32,
        len: u32,
        size: f64,
    },
    SetTextParam(TextParam, f64),
    Clip {
        op_start: u32,
        op_len: u32,
        even_odd: bool,
        continues_prev: bool,
    },
    /// An operator that paints something for another renderer, with its
    /// operand. This and the next three are ranges of `MassiveChunkOut::text`.
    Element {
        start: u32,
        len: u32,
    },
    /// A `gs` to repeat for whoever paints under it.
    ForeignState {
        start: u32,
        len: u32,
    },
    /// A colour, or the space for one, that is not a device colour.
    ForeignInk {
        start: u32,
        len: u32,
        stroke: bool,
        space: bool,
    },
    /// A colour came without its space, and was taken for a device colour.
    ExpectDeviceInk {
        stroke: bool,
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
    /// A run of marks too small to resolve, a range of `MassiveChunkOut::splats`.
    Splats {
        start: u32,
        len: u32,
    },
    /// One `BT..ET` object, a range of `MassiveChunkOut::text`.
    Text {
        start: u32,
        len: u32,
    },
    EndPath {
        continues_prev: bool,
    },
}

/// The text settings that, like the font, belong to the graphics state and
/// so outlive the text object that made them (ISO 32000-1 §9.3.1).
#[derive(Clone, Copy, Debug, PartialEq)]
enum TextParam {
    CharSpace,
    WordSpace,
    Scale,
    Leading,
    Rise,
    Mode,
}

const TEXT_PARAMS: [(TextParam, &str); 6] = [
    (TextParam::CharSpace, "Tc"),
    (TextParam::WordSpace, "Tw"),
    (TextParam::Scale, "Tz"),
    (TextParam::Leading, "TL"),
    (TextParam::Rise, "Ts"),
    (TextParam::Mode, "Tr"),
];

/// Values indexed by [`TextParam`]. The horizontal scale starts at 100 %.
type TextParams = [f64; 6];
const INITIAL_TEXT_PARAMS: TextParams = [0., 0., 100., 0., 0., 0.];
/// Every parameter but the leading, which matters only to `T*`, `'` and `"`.
const SHOW_PARAMS: u8 = 0b11_0111;

impl TextParam {
    fn bit(self) -> u8 {
        1 << self as u8
    }
}

/// Coverage left in one pixel by a mark too small to resolve.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Splat {
    pixel: u32,
    coverage: f32,
    rgb: [u8; 3],
    /// The chunk had not set a colour yet: use the one in force on entry.
    inherited: bool,
}

/// What a glyph too small to resolve amounts to, in glyph space.
#[derive(Clone, Copy)]
struct GlyphInk {
    bbox: Rect,
    area: f64,
    advance: f64,
}

/// What a page's resources tell the chunk parser.
#[derive(Default)]
struct PageFacts {
    /// Ink and advance of all 256 codes of each simple font.
    fonts: HashMap<Vec<u8>, Vec<GlyphInk>>,
    /// Graphics state dictionaries that change nothing here.
    inert_states: HashSet<Vec<u8>>,
    /// Those that can be left to whoever paints under them.
    foreign_states: HashSet<Vec<u8>>,
}

impl PageFacts {
    /// Names as they are, without measuring any font.
    fn states_of(page: &Page<'_>) -> Self {
        let states = &page.resources().ext_g_states;
        let named = |test: fn(&Dict<'_>) -> bool| {
            states
                .keys()
                .filter(|name| {
                    states
                        .get::<Dict<'_>>(name.as_ref())
                        .is_some_and(|dict| test(&dict))
                })
                .map(|name| name.as_ref().to_vec())
                .collect()
        };
        Self {
            fonts: HashMap::new(),
            inert_states: named(ext_gstate_is_inert),
            foreign_states: named(elements::can_repeat_state),
        }
    }

    /// Learn each simple font from the interpreter, by having it show every
    /// code once. Encodings, substitution and widths stay hayro's business.
    fn measure_fonts(&mut self, page: &Page<'_>, settings: &InterpreterSettings) {
        const MAX_FONTS: usize = 64;
        let resources = page.resources();
        for name in resources.fonts.keys().take(MAX_FONTS) {
            let simple = resources
                .get_font(&name)
                .and_then(|font| font.get::<Name<'_>>(keys::SUBTYPE))
                .is_some_and(|kind| matches!(kind.as_ref(), b"Type1" | b"MMType1" | b"TrueType"));
            if !simple {
                continue;
            }
            let mut show = Vec::with_capacity(4096);
            show.extend_from_slice(b"BT ");
            write_name(&mut show, name.as_ref());
            show.extend_from_slice(b" 1 Tf ");
            for code in 0..=255u8 {
                show.extend_from_slice(format!("<{code:02x}> Tj ").as_bytes());
            }
            show.extend_from_slice(b"ET");
            let cache = InterpreterCache::new();
            let mut ctx = InterpretContext::new(
                Affine::IDENTITY,
                Rect::new(0., 0., 1., 1.),
                &cache,
                page.xref(),
                settings.clone(),
            );
            let mut scale = GlyphScale::default();
            hayro::hayro_interpret::interpret(
                TypedIter::new(&show),
                resources,
                &mut ctx,
                &mut scale,
            );
            if !scale.unsupported && scale.metrics.len() == 256 {
                self.fonts.insert(name.as_ref().to_vec(), scale.metrics);
            }
        }
    }
}

/// Weighs glyphs instead of drawing them.
#[derive(Default)]
struct GlyphScale {
    metrics: Vec<GlyphInk>,
    unsupported: bool,
}

impl<'a> Device<'a> for GlyphScale {
    fn draw_glyph_run(&mut self, run: &GlyphRun<'_, 'a>, props: DrawProps<'a>, _: &DrawMode) {
        self.unsupported |= props.soft_mask.is_some() || props.blend_mode != BlendMode::Normal;

        let selector = crate::pdf::glyph::Selector::new(run);
        for positioned in run.glyphs() {
            let glyph: &Glyph<'a> = positioned;

            let Glyph::Outline(glyph) = glyph else {
                self.unsupported = true;
                continue;
            };
            let outline = selector.select(glyph).outline();
            self.metrics.push(GlyphInk {
                bbox: outline.bounding_box(),
                area: outline.area().abs(),
                // The interpreter, too, does not move for a code without a width.
                advance: f64::from(glyph.advance_width().unwrap_or(0.)),
            });
        }
    }
    fn draw_path(&mut self, _: &BezPath, _: DrawProps<'a>, _: &DrawMode) {
        self.unsupported = true;
    }
    fn draw_image(&mut self, _: InterpretImage<'a, '_>, _: ImageDrawProps<'a>) {
        self.unsupported = true;
    }
    fn push_clip_path(&mut self, _: &ClipPath) {}
    fn pop_clip(&mut self) {}
    fn push_transparency_group(
        &mut self,
        _: f32,
        _: Option<SoftMask<'a>>,
        _: BlendMode,
        _: bool,
        _: bool,
    ) {
    }
    fn pop_transparency_group(&mut self) {}
}

fn is_regular(b: u8) -> bool {
    b > b' ' && !matches!(b, b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'/' | b'%')
}

/// Write a decoded name so that it reads back as the same name.
fn write_name(out: &mut Vec<u8>, name: &[u8]) {
    out.push(b'/');
    for &b in name {
        if b.is_ascii_graphic() && is_regular(b) && b != b'#' {
            out.push(b);
        } else {
            out.extend_from_slice(format!("#{b:02x}").as_bytes());
        }
    }
}

/// The end of the literal string opening at `start`, or `None` if it does
/// not close.
fn literal_end(buf: &[u8], start: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut i = start;
    while i < buf.len() {
        match buf[i] {
            b'\\' => i += 1,
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// The end of the dictionary opening at `start`, stepping over strings, which
/// may hold any bracket.
fn dict_end(buf: &[u8], start: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut i = start;
    while i < buf.len() {
        match buf[i] {
            b'(' => {
                i = literal_end(buf, i)?;
                continue;
            }
            b'<' if buf.get(i + 1) == Some(&b'<') => {
                depth += 1;
                i += 2;
                continue;
            }
            b'>' if buf.get(i + 1) == Some(&b'>') => {
                depth -= 1;
                i += 2;
                if depth == 0 {
                    return Some(i);
                }
                continue;
            }
            b'<' => i += buf[i..].iter().position(|&b| b == b'>')?,
            b'%' => i += buf[i..].iter().position(|&b| b == b'\n' || b == b'\r')?,
            _ => {}
        }
        i += 1;
    }
    None
}

/// Whether an inline property list could name optional content. An escaped
/// name might spell anything, so `#` counts as a yes.
fn may_be_optional_content(dict: &[u8]) -> bool {
    dict.contains(&b'#')
        || dict
            .windows(3)
            .enumerate()
            .any(|(i, w)| w == b"/OC" && dict.get(i + 3).is_none_or(|&b| !is_regular(b)))
}

/// The bytes a string operand stands for (ISO 32000-1 §7.3.4), one at a time.
fn for_each_code(string: &[u8], mut f: impl FnMut(u8)) {
    if string.first() == Some(&b'<') {
        let mut high = None;
        for &b in &string[1..] {
            let Some(digit) = (b as char).to_digit(16) else {
                continue;
            };
            match high.take() {
                Some(h) => f((h << 4 | digit) as u8),
                None => high = Some(digit),
            }
        }
        // A missing final digit is zero.
        if let Some(h) = high {
            f((h << 4) as u8);
        }
        return;
    }
    let body = &string[1..string.len() - 1];
    let mut i = 0;
    while i < body.len() {
        let b = body[i];
        i += 1;
        if b == b'\r' {
            // An unescaped line ending of any kind reads as a line feed.
            i += usize::from(body.get(i) == Some(&b'\n'));
            f(b'\n');
            continue;
        }
        if b != b'\\' {
            f(b);
            continue;
        }
        let Some(&e) = body.get(i) else { return };
        i += 1;
        match e {
            b'n' => f(b'\n'),
            b'r' => f(b'\r'),
            b't' => f(b'\t'),
            b'b' => f(8),
            b'f' => f(12),
            b'\n' => {}
            b'\r' => i += usize::from(body.get(i) == Some(&b'\n')),
            b'0'..=b'7' => {
                let mut v = u32::from(e - b'0');
                for _ in 0..2 {
                    match body.get(i) {
                        Some(&d @ b'0'..=b'7') => {
                            v = v * 8 + u32::from(d - b'0');
                            i += 1;
                        }
                        _ => break,
                    }
                }
                f(v as u8);
            }
            other => f(other),
        }
    }
}

/// Glyphs and shapes below this many pixels are marks, not outlines. The
/// sequential reader draws the same line (`Canvas::draw_glyph`).
const SMALL_GLYPH_PX: f64 = 0.5;
const SMALL_SHAPE_PX: f64 = 0.85;

/// Share the ink of a small mark among the pixels its box touches.
#[inline]
fn deposit(bbox: Rect, area: f64, width: u16, height: u16, mut put: impl FnMut(u32, f32)) {
    let (w, h) = (f64::from(width), f64::from(height));
    if !(bbox.x1 > 0. && bbox.y1 > 0. && bbox.x0 < w && bbox.y0 < h && area > 0.) {
        return;
    }
    let box_area = bbox.area();
    if !(box_area > 0. && box_area.is_finite()) {
        return;
    }
    let (x0, y0) = (bbox.x0.floor(), bbox.y0.floor());
    if x0 >= 0. && y0 >= 0. && bbox.x1 <= x0 + 1. && bbox.y1 <= y0 + 1. {
        let pixel = y0 as u32 * u32::from(width) + x0 as u32;
        // Coverage can underflow during conversion. The sparse vector path
        // unpremultiplies by this value and needs the same guard as below.
        let coverage = area.min(box_area) as f32;
        if coverage > 0. {
            put(pixel, coverage);
        }
        return;
    }
    let density = (area / box_area).min(1.);
    for y in bbox.y0 as u32..(bbox.y1.ceil() as u32).min(height.into()) {
        let dy = bbox.y1.min(f64::from(y + 1)) - bbox.y0.max(f64::from(y));
        for x in bbox.x0 as u32..(bbox.x1.ceil() as u32).min(width.into()) {
            let dx = bbox.x1.min(f64::from(x + 1)) - bbox.x0.max(f64::from(x));
            let coverage = (density * dx * dy) as f32;
            if coverage > 0. {
                put(y * u32::from(width) + x, coverage);
            }
        }
    }
}

/// Give each pixel the exact area that a small contour covers of it.
///
/// `false`, with nothing put, if the path is not a single contour narrower
/// than a pixel each way: the overlaps and holes of several are for a real
/// rasteriser to settle.
fn deposit_contour(
    ops: &[FastPathOp],
    ctm: Affine,
    clip: Option<Rect>,
    width: u16,
    height: u16,
    mut put: impl FnMut(u32, f32),
) -> bool {
    if let &[FastPathOp::Rect(x, y, w, h)] = ops {
        let [a, b, c, d, _, _] = ctm.as_coeffs();
        if (b == 0. && c == 0.) || (a == 0. && d == 0.) {
            // With axis-aligned sides (including quarter turns and reflections),
            // the bounding box is the contour. Its area in each pixel is exact.
            let rect = Rect::from_points(ctm * Point::new(x, y), ctm * Point::new(x + w, y + h));
            if !(rect.width() < 1. && rect.height() < 1.) {
                return false;
            }
            // The intersection remains an axis-aligned rectangle. In
            // particular a crop through a subpixel cell should leave only
            // its visible ink, not flush the batch to the vector rasterizer.
            let rect = clip.map_or(rect, |clip| clip.intersect(rect));
            deposit(rect, rect.area(), width, height, put);
            return true;
        }
    }

    const MAX_POINTS: usize = 64;
    let mut points = [Point::ZERO; MAX_POINTS];
    let mut n = 0;
    let mut push = |p: Point| {
        let fits = n < MAX_POINTS;
        if fits {
            points[n] = ctm * p;
            n += 1;
        }
        fits
    };
    let Some((first, rest)) = ops.split_first() else {
        return false;
    };
    let mut cur = match *first {
        FastPathOp::MoveTo(x, y) => Point::new(x, y),
        FastPathOp::Rect(x, y, w, h) if rest.is_empty() => {
            push(Point::new(x, y));
            push(Point::new(x + w, y));
            push(Point::new(x + w, y + h));
            Point::new(x, y + h)
        }
        _ => return false,
    };
    if !push(cur) {
        return false;
    }
    for (i, &op) in rest.iter().enumerate() {
        let (a, b, end) = match op {
            FastPathOp::LineTo(x, y) => {
                cur = Point::new(x, y);
                if !push(cur) {
                    return false;
                }
                continue;
            }
            FastPathOp::CurveTo(x1, y1, x2, y2, x, y) => {
                (Point::new(x1, y1), Point::new(x2, y2), Point::new(x, y))
            }
            FastPathOp::CurveToV(x2, y2, x, y) => (cur, Point::new(x2, y2), Point::new(x, y)),
            // Only as the end of the contour.
            FastPathOp::Close if i + 1 == rest.len() => continue,
            _ => return false,
        };
        let curve = CubicBez::new(cur, a, b, end);
        for t in curve_steps(curve, ctm) {
            if !push(curve.eval(t)) {
                return false;
            }
        }
        cur = end;
    }

    let points = &points[..n];
    let mut bbox = Rect::from_points(points[0], points[0]);
    for &p in points {
        bbox = bbox.union_pt(p);
    }
    // Narrower than a pixel, it touches two at most in each direction, and
    // the lines between them are all there is to know.
    if !(bbox.width() < 1. && bbox.height() < 1.) {
        return false;
    }
    if let Some(clip) = clip {
        if clip.intersect(bbox).area() == 0. {
            return true;
        }
        if !clip.contains_rect(bbox) {
            return false;
        }
    }
    let (x0, y0) = (bbox.x0.floor(), bbox.y0.floor());
    let (split_x, split_y) = (x0 + 1., y0 + 1.);
    // A whole contour in one pixel needs only the signed area. Work in
    // pixel-local coordinates, just as in the split integral below, to
    // retain the precision of very small marks far from the origin.
    if bbox.x1 <= split_x && bbox.y1 <= split_y {
        if x0 >= 0. && y0 >= 0. && x0 < width.into() && y0 < height.into() {
            let origin = Vec2::new(x0, y0);
            let mut a = points[n - 1] - origin;
            let mut twice = 0.;
            for &p in points {
                let b = p - origin;
                twice += (a.x + b.x) * (b.y - a.y);
                a = b;
            }
            let coverage = (0.5 * twice.abs()).min(1.) as f32;
            if coverage > 0. {
                put(y0 as u32 * u32::from(width) + x0 as u32, coverage);
            }
        }
        return true;
    }
    // The area left of, above, and both, by Green's theorem: the integral of
    // min(x, split_x) dy around the part of the contour above split_y.
    let [mut all, mut left, mut above, mut corner] = [0.; 4];
    let mut a = points[n - 1] - Vec2::new(x0, y0);
    for &p in points {
        let b = p - Vec2::new(x0, y0);
        all += (a.x + b.x) * (b.y - a.y);
        left += ramp(a, b);
        if bbox.y1 > split_y {
            let (ca, cb) = (clamp_y(a, b), clamp_y(b, a));
            above += (ca.x + cb.x) * (cb.y - ca.y);
            corner += ramp(ca, cb);
        }
        a = b;
    }
    if bbox.y1 <= split_y {
        above = all;
        corner = left;
    }
    if bbox.x1 <= split_x {
        left = all;
        corner = above;
    }
    let sign = 0.5 * all.signum();
    for (dx, dy, twice) in [
        (0., 0., corner),
        (1., 0., above - corner),
        (0., 1., left - corner),
        (1., 1., all - left - above + corner),
    ] {
        let (x, y) = (x0 + dx, y0 + dy);
        let coverage = (sign * twice).min(1.) as f32;
        if coverage > 0. && x >= 0. && y >= 0. && x < width.into() && y < height.into() {
            put(y as u32 * u32::from(width) + x as u32, coverage);
        }
    }
    true
}

/// Twice the integral of min(x, 1) dy along a segment.
#[inline]
fn ramp(a: Point, b: Point) -> f64 {
    let dy = b.y - a.y;
    match (a.x <= 1., b.x <= 1.) {
        (true, true) => (a.x + b.x) * dy,
        (false, false) => 2. * dy,
        (inside, _) => {
            let t = (1. - a.x) / (b.x - a.x);
            if inside {
                ((a.x + 1.) * t + 2. * (1. - t)) * dy
            } else {
                (2. * t + (1. + b.x) * (1. - t)) * dy
            }
        }
    }
}

/// `p`, or where the segment to `other` crosses y = 1 if `p` is beyond it.
#[inline]
fn clamp_y(p: Point, other: Point) -> Point {
    if p.y <= 1. {
        p
    } else if other.y >= 1. {
        Point::new(p.x, 1.)
    } else {
        let t = (1. - p.y) / (other.y - p.y);
        Point::new(p.x + t * (other.x - p.x), 1.)
    }
}

/// Parameters at which to cut a curve into lines: its end alone if it is
/// straight to a hundredth of a pixel, as it often is.
fn curve_steps(curve: CubicBez, ctm: Affine) -> impl Iterator<Item = f64> {
    const FLAT_PX: f64 = 0.01;
    let CubicBez { p0, p1, p2, p3 } = ctm * curve;
    let chord = p3 - p0;
    let off = chord.cross(p1 - p0).abs().max(chord.cross(p2 - p0).abs());
    let inside = |p: Point| {
        let along = chord.dot(p - p0);
        (0. ..=chord.hypot2()).contains(&along)
    };
    let flat = off <= FLAT_PX * chord.hypot() && inside(p1) && inside(p2);
    // The error of n chords falls with n squared; the control polygon bounds
    // the length.
    let steps = if flat {
        1
    } else {
        let length = (p1 - p0).hypot() + (p2 - p1).hypot() + (p3 - p2).hypot();
        (length / FLAT_PX).sqrt().ceil().clamp(4., 256.) as u32
    };
    (1..=steps).map(move |i| f64::from(i) / f64::from(steps))
}

/// Integrate the ink of thin solid lines over the pixels they cross, with no
/// limit on how thin.
///
/// Ink adds up where lines cross, while a stroke is painted once. The two
/// differ by at most half the square of the sum in a pixel, so `None` once a
/// sum is large enough for that to show; the same if a curve or a transform is
/// beyond this.
fn thin_line_coverage(
    path: &[&[FastPathOp]],
    ctm: Affine,
    line_width: f64,
    width: u16,
    height: u16,
) -> Option<Vec<f32>> {
    use std::sync::atomic::{AtomicU64, Ordering};
    const UNIT: f64 = (1u64 << 32) as f64;
    const MAX_SUM: f64 = 0.25;

    // A slice may begin in the middle of a contour.
    let mut starts = Vec::with_capacity(path.len());
    let (mut cur, mut start) = (Point::ZERO, Point::ZERO);
    for ops in path {
        starts.push((*ops, cur, start));
        let origin = |op: &FastPathOp| match *op {
            FastPathOp::MoveTo(x, y) | FastPathOp::Rect(x, y, _, _) => Some(Point::new(x, y)),
            _ => None,
        };
        start = ops.iter().rev().find_map(origin).unwrap_or(start);
        cur = match ops.last() {
            Some(
                &(FastPathOp::LineTo(x, y)
                | FastPathOp::CurveTo(_, _, _, _, x, y)
                | FastPathOp::CurveToV(_, _, x, y)),
            ) => Point::new(x, y),
            Some(_) => start,
            None => cur,
        };
    }

    let (w, h) = (usize::from(width), usize::from(height));
    let sums: Vec<AtomicU64> = (0..w * h).map(|_| AtomicU64::new(0)).collect();
    // The area of a stroked line is its length times the pen, whichever way
    // it runs, and a transform scales every area alike.
    let pen = line_width * ctm.determinant().abs();
    let add = |a: Point, b: Point| {
        let ink = a.distance(b) * pen;
        walk_pixels(ctm * a, ctm * b, width, height, |pixel, share| {
            sums[pixel].fetch_add((ink * share * UNIT) as u64, Ordering::Relaxed);
        });
    };
    starts.par_iter().for_each(|&(ops, mut cur, mut start)| {
        for &op in ops {
            let (a, b, end) = match op {
                FastPathOp::MoveTo(x, y) => {
                    start = Point::new(x, y);
                    cur = start;
                    continue;
                }
                FastPathOp::Rect(x, y, w, h) => {
                    let corners = Rect::new(x, y, x + w, y + h);
                    let [p, q] = [Point::new(corners.x1, y), Point::new(x, corners.y1)];
                    start = Point::new(x, y);
                    cur = start;
                    add(cur, p);
                    add(p, Point::new(p.x, q.y));
                    add(Point::new(p.x, q.y), q);
                    add(q, cur);
                    continue;
                }
                FastPathOp::LineTo(x, y) => {
                    let end = Point::new(x, y);
                    add(cur, end);
                    cur = end;
                    continue;
                }
                FastPathOp::Close => {
                    add(cur, start);
                    cur = start;
                    continue;
                }
                FastPathOp::CurveTo(x1, y1, x2, y2, x, y) => {
                    (Point::new(x1, y1), Point::new(x2, y2), Point::new(x, y))
                }
                FastPathOp::CurveToV(x2, y2, x, y) => (cur, Point::new(x2, y2), Point::new(x, y)),
            };
            let curve = CubicBez::new(cur, a, b, end);
            for t in curve_steps(curve, ctm) {
                let next = curve.eval(t);
                add(cur, next);
                cur = next;
            }
            cur = end;
        }
    });
    let limit = (MAX_SUM * UNIT) as u64;
    sums.into_par_iter()
        .map(|sum| {
            let sum = sum.into_inner();
            (sum <= limit).then_some((sum as f64 / UNIT) as f32)
        })
        .collect()
}

/// Visit the pixels a segment crosses with the share of its length in each.
fn walk_pixels(a: Point, b: Point, width: u16, height: u16, mut visit: impl FnMut(usize, f64)) {
    let d = b - a;
    if !(a.is_finite() && b.is_finite()) {
        return;
    }
    // Keep the part on the canvas.
    let (mut t, mut t_end) = (0f64, 1f64);
    for (p, v, limit) in [(a.x, d.x, f64::from(width)), (a.y, d.y, f64::from(height))] {
        if v == 0. {
            if p < 0. || p >= limit {
                return;
            }
        } else {
            let (enter, leave) = (-p / v, (limit - p) / v);
            t = t.max(enter.min(leave));
            t_end = t_end.min(enter.max(leave));
        }
    }
    if t >= t_end {
        return;
    }
    let from = a + d * t;
    // Which pixel, and at which `t` the next one begins, along each axis.
    let axis = |p: f64, origin: f64, v: f64, cells: u16| {
        let last = i32::from(cells) - 1;
        let mut cell = (p.floor() as i32).clamp(0, last);
        if v < 0. && f64::from(cell) == p && cell > 0 {
            cell -= 1;
        }
        let (step, next, delta) = if v > 0. {
            (1, (f64::from(cell + 1) - origin) / v, 1. / v)
        } else if v < 0. {
            (-1, (f64::from(cell) - origin) / v, -1. / v)
        } else {
            (0, f64::INFINITY, f64::INFINITY)
        };
        (cell, step, next, delta)
    };
    let (mut x, step_x, mut next_x, delta_x) = axis(from.x, a.x, d.x, width);
    let (mut y, step_y, mut next_y, delta_y) = axis(from.y, a.y, d.y, height);
    loop {
        let next = next_x.min(next_y).min(t_end);
        if next > t {
            visit(y as usize * usize::from(width) + x as usize, next - t);
            t = next;
        }
        if next >= t_end {
            return;
        }
        if next_x <= next_y {
            x += step_x;
            next_x += delta_x;
        } else {
            y += step_y;
            next_y += delta_y;
        }
        // Rounding may leave a sliver of `t` at the edge of the canvas.
        if x < 0 || y < 0 || x >= i32::from(width) || y >= i32::from(height) {
            return;
        }
    }
}

/// The length of a path's lines in device space. Curves count as their
/// chords, which is all that matters for something under a pixel across.
fn outline_length(ops: &[FastPathOp], ctm: Affine) -> f64 {
    let (mut cur, mut start) = (Point::ZERO, Point::ZERO);
    let mut length = 0.;
    for &op in ops {
        let end = match op {
            FastPathOp::MoveTo(x, y) => {
                start = ctm * Point::new(x, y);
                cur = start;
                continue;
            }
            FastPathOp::Rect(x, y, w, h) => {
                let corner = ctm * Point::new(x, y);
                length += 2. * corner.distance(ctm * Point::new(x + w, y));
                length += 2. * corner.distance(ctm * Point::new(x, y + h));
                start = corner;
                cur = corner;
                continue;
            }
            FastPathOp::LineTo(x, y)
            | FastPathOp::CurveTo(_, _, _, _, x, y)
            | FastPathOp::CurveToV(_, _, x, y) => ctm * Point::new(x, y),
            FastPathOp::Close => start,
        };
        length += cur.distance(end);
        cur = end;
    }
    length
}

/// A straight stroke with two round caps is a rectangle and two half
/// circles. When its entire footprint is smaller than a pixel, preserve
/// that ink instead of expanding the pen to one pixel before capping it.
fn tiny_round_line(
    ops: &[FastPathOp],
    ctm: Affine,
    clip: Option<Rect>,
    pen_px: f64,
) -> Option<(Rect, f64)> {
    let &[FastPathOp::MoveTo(x, y), FastPathOp::LineTo(u, v)] = ops else {
        return None;
    };
    if pen_px >= SMALL_SHAPE_PX || isotropic_scale(ctm).is_none() {
        return None;
    }
    let a = ctm * Point::new(x, y);
    let b = ctm * Point::new(u, v);
    let radius = pen_px * 0.5;
    let bbox = Rect::from_points(a, b).inflate(radius, radius);
    if bbox.width().max(bbox.height()) >= SMALL_SHAPE_PX
        || clip.is_some_and(|cr| !cr.contains_rect(bbox))
    {
        return None;
    }
    Some((
        bbox,
        pen_px * a.distance(b) + std::f64::consts::PI * radius * radius,
    ))
}

#[derive(Clone, Copy, PartialEq)]
struct ChunkPen {
    width: f64,
    color: [u8; 3],
    cap: Cap,
    solid: bool,
}

#[derive(Clone, Copy)]
struct ChunkState {
    ctm: Affine,
    params: TextParams,
    clip: Option<Rect>,
    pen: ChunkPen,
    /// Something in force belongs to another renderer. No mark can be
    /// resolved while parsing.
    foreign: bool,
}

impl ChunkState {
    fn new(ctm: Affine) -> Self {
        Self {
            ctm,
            params: INITIAL_TEXT_PARAMS,
            clip: None,
            pen: ChunkPen {
                width: 1.,
                color: [0; 3],
                cap: Cap::Butt,
                solid: true,
            },
            foreign: false,
        }
    }
}

struct MassiveChunkOut {
    ok: bool,
    /// Entry state used to cull or splat.
    assumed: Option<ChunkState>,
    assumed_pen: bool,
    /// Text parameters ([`TextParam::bit`]) on which those marks depend.
    assumed_params: u8,
    splats: Vec<Splat>,
    /// Flat arena holding all `FastPathOp`s referenced by `draws` (one Vec per
    /// chunk instead of thousands of small per-path Vec heap allocations).
    ops_arena: Vec<FastPathOp>,
    /// Flat arena holding user-space `(x, y)` coordinates of zero-length strokes.
    zero_dots: Vec<(f32, f32)>,
    /// Flat arena of text objects and font names, as written.
    text: Vec<u8>,
    draws: Vec<ChunkDrawOp>,
    /// Any unpainted path ops left open at the end of this chunk (e.g. a giant
    /// multi-chunk path) to be stitched onto the next chunk's first paint op!
    tail_path_ops: Vec<FastPathOp>,
    /// A `W`/`W*` clip seen at the end of this chunk before its `n`, and
    /// whether it was `W*`.
    tail_pending_clip: Option<bool>,
    entry_foreign: bool,
}

impl MassiveChunkOut {
    fn needs_retry(&self, actual: ChunkState) -> bool {
        (actual.foreign && !self.entry_foreign)
            || self.assumed.is_some_and(|entry| {
                entry.ctm != actual.ctm
                    || entry.clip != actual.clip
                    || (self.assumed_pen && entry.pen != actual.pen)
                    || TEXT_PARAMS.iter().any(|&(param, _)| {
                        let i = param as usize;
                        self.assumed_params & param.bit() != 0
                            && actual.params[i] != entry.params[i]
                    })
            })
    }
}

/// State at the wave boundary and the state saved by earlier chunks.
/// Only device-space work depends on this prediction. Paths, text objects
/// and state changes are otherwise recorded in user space.
#[derive(Clone)]
struct PageChunkParser<'a> {
    current: ChunkState,
    /// A drawing often begins with a transform that lasts for the whole
    /// page. Use the existing prefix scan for speculation, never for replay.
    first_wave: Option<ChunkState>,
    stack: Vec<ChunkState>,
    width: u16,
    height: u16,
    facts: &'a PageFacts,
}

impl ChunkParser for PageChunkParser<'_> {
    type State = ChunkState;
    type Output = MassiveChunkOut;

    fn state(&self) -> Self::State {
        self.current
    }

    fn prediction(&self) -> Self::State {
        self.first_wave.unwrap_or(self.current)
    }

    fn parse(&self, bytes: &[u8], state: Self::State) -> Option<MassiveChunkOut> {
        let out = parse_massive_chunk_parallel(bytes, state, self.width, self.height, self.facts);
        out.ok.then_some(out)
    }

    fn advance(&mut self, chunk: &MassiveChunkOut) -> std::result::Result<Option<Self::State>, ()> {
        let entry = self.current;
        self.first_wave = None;
        self.apply_changes(chunk)?;
        Ok(chunk.needs_retry(entry).then_some(entry))
    }
}

impl<'a> PageChunkParser<'a> {
    fn new(base: Affine, width: u16, height: u16, facts: &'a PageFacts) -> Self {
        Self {
            current: ChunkState::new(base),
            first_wave: None,
            stack: Vec::new(),
            width,
            height,
            facts,
        }
    }

    fn probe(mut self, bytes: &[u8]) -> Option<ChunkState> {
        let chunk = self.parse(bytes, self.current)?;
        self.apply_changes(&chunk).ok()?;
        Some(self.current)
    }

    fn apply_changes(&mut self, chunk: &MassiveChunkOut) -> std::result::Result<(), ()> {
        for draw in &chunk.draws {
            match *draw {
                ChunkDrawOp::SaveState => {
                    if self.stack.len() >= super::MAX_SAFE_Q_DEPTH {
                        return Err(());
                    }
                    self.stack.push(self.current);
                }
                ChunkDrawOp::RestoreState => {
                    self.current = self.stack.pop().ok_or(())?;
                }
                ChunkDrawOp::ConcatMatrix(m) => {
                    self.current.ctm *= m;
                    if !self.current.ctm.is_finite() {
                        return Err(());
                    }
                }
                ChunkDrawOp::SetTextParam(param, value) => {
                    self.current.params[param as usize] = value;
                }
                ChunkDrawOp::SetStrokeRgb(color) => self.current.pen.color = color,
                ChunkDrawOp::SetLineWidth(width) => self.current.pen.width = width,
                ChunkDrawOp::SetLineCap(cap) => self.current.pen.cap = cap,
                ChunkDrawOp::SetDash(ref dash, _) => self.current.pen.solid = dash.is_empty(),
                ChunkDrawOp::Clip {
                    op_start, op_len, ..
                } => {
                    let ops = slice_of(&chunk.ops_arena, op_start, op_len);
                    let canvas = Rect::new(0., 0., self.width.into(), self.height.into());
                    if let Some(rect) = extract_axis_aligned_clip_rect(ops, self.current.ctm) {
                        if !rect.contains_rect(canvas) {
                            self.current.clip =
                                Some(self.current.clip.map_or(rect, |cr| cr.intersect(rect)));
                        }
                    }
                }
                ChunkDrawOp::ForeignState { .. } | ChunkDrawOp::ForeignInk { .. } => {
                    self.current.foreign = true;
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// Extend the current run by the splats from `start` on, or begin one.
fn note_splats(out: &mut MassiveChunkOut, start: u32) {
    let added = out.splats.len() as u32 - start;
    if added == 0 {
        return;
    }
    if let Some(ChunkDrawOp::Splats { len, .. }) = out.draws.last_mut() {
        *len += added;
    } else {
        out.draws.push(ChunkDrawOp::Splats { start, len: added });
    }
}

/// Find a safe PDF statement split index near the end of `buf` right after a
/// complete operator token (`ET`, `Q`, `f`, `F`, `f*`, `S`, `s`, `n`, `h`,
/// `re`, `m`, `l`, `c`, `v`, `y`, `rg`, `RG`, `w`, `scn`, `SCN`) followed by
/// whitespace, verified to be outside literal strings `(...)`, arrays `[...]`,
/// and `BT..ET` text blocks.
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
            while i < n
                && tail[i] > b' '
                && !matches!(
                    tail[i],
                    b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'/' | b'%'
                )
            {
                i += 1;
            }
            continue;
        }
        let s = i;
        i += 1;
        while i < n
            && tail[i] > b' '
            && !matches!(
                tail[i],
                b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'/' | b'%'
            )
        {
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
                b"h" | b"re" | b"m" | b"l" | b"c" | b"v" | b"y" | b"rg" | b"RG" | b"g" | b"G"
                | b"w" | b"scn" | b"SCN" => {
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
/// `q`/`Q`/`cm`, axis-aligned rect `W n`/`W* n`, zero-length dot compaction and
/// text objects; returns `ok = false` on any unmodelled operator so the caller
/// declines cleanly.
///
/// A chunk predicts the starting transform, pen, clip and text settings.
/// Record assumptions in `assumed` and `assumed_params` for
/// [`replay`] to check, even after any in-wave retries.
// The flush at the end clears flags that nobody reads again.
#[allow(unused_assignments)]
fn parse_massive_chunk_parallel(
    chunk: &[u8],
    entry: ChunkState,
    width: u16,
    height: u16,
    facts: &PageFacts,
) -> MassiveChunkOut {
    let w_f = f64::from(width);
    let h_f = f64::from(height);
    let mut ctm = entry.ctm;
    let mut scale = max_scale_factor(ctm).max(1e-12);
    let mut c = ctm.as_coeffs();
    let mut local_stack = Vec::new();

    let mut out = MassiveChunkOut {
        ok: true,
        assumed: None,
        assumed_pen: false,
        assumed_params: 0,
        splats: Vec::new(),
        ops_arena: Vec::new(),
        zero_dots: Vec::new(),
        draws: Vec::new(),
        tail_path_ops: Vec::new(),
        tail_pending_clip: None,
        entry_foreign: entry.foreign,
        text: Vec::new(),
    };
    let mut first_paint_seen = false;
    let mut allow_cull_splat = !entry.foreign;
    // Whether the colour space for fills, and for strokes, is a device one.
    let mut device_ink = [None::<bool>; 2];
    let mut instruction = 0;
    let len = chunk.len();
    let mut i = 0usize;

    let mut fill_rgb = [0u8; 3];
    let mut has_fill_rgb = false;
    let mut dirty_fill_rgb = false;
    let mut stroke_rgb = entry.pen.color;
    let mut has_stroke_rgb = true;
    let mut dirty_stroke_rgb = false;
    let mut line_width = entry.pen.width;
    let mut has_line_width = true;
    let mut dirty_lw = false;
    let mut line_cap = entry.pen.cap;
    let mut has_cap = true;
    let mut known_non_round_cap = false;
    let mut dirty_cap = false;
    let mut line_join = Join::Miter;
    let mut dirty_join = false;
    let mut miter_limit = 10.0f64;
    let mut dirty_miter = false;
    let mut dash_array: Vec<f64> = Vec::new();
    let mut dash_phase = 0.0f64;
    let mut has_dash = entry.pen.solid;
    let mut dirty_dash = false;

    let mut nums = [0.0f64; 8];
    let mut n_nums = 0usize;
    let mut last_name: &[u8] = b"";
    let mut last_array: [f64; 16] = [0.0; 16];
    let mut last_array_len: usize = 0;
    let mut last_array_valid = false;
    // The last string, text array or inline dictionary, as it was written.
    let mut last_object: Option<&[u8]> = None;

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
    let mut pending_clip: Option<bool> = None;

    // Text settings persist from one `BT..ET` to the next and into later
    // chunks. Those not made in this chunk are unknown here.
    let mut font: Option<(&[u8], f64)> = None;
    let mut metrics: Option<&[GlyphInk]> = None;
    let mut dirty_font = false;
    let mut params = entry.params;
    let mut known_params = 0u8;
    let mut dirty_params = 0u8;

    let mut in_text = false;
    let mut bt_start = 0usize;
    // Settings owed to the replay as of `BT`; the text object makes its own.
    let mut bt_fill: Option<[u8; 3]> = None;
    let mut bt_font: Option<(&[u8], f64)> = None;
    let mut bt_params = (INITIAL_TEXT_PARAMS, 0u8);
    let mut matrix = Affine::IDENTITY;
    let mut line_matrix = Affine::IDENTITY;
    // Still nothing but glyphs too small to resolve, held in `small_type`.
    let mut all_small = false;
    let mut small_type: Vec<Splat> = Vec::new();
    let mut small_assumed = 0u8;
    let mut bt_known_params = 0u8;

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
    macro_rules! push_font {
        ($font:expr) => {
            if let Some((name, size)) = $font {
                let start = out.text.len() as u32;
                out.text.extend_from_slice(name);
                out.draws.push(ChunkDrawOp::SetFont {
                    start,
                    len: name.len() as u32,
                    size,
                });
            }
        };
    }
    macro_rules! push_params {
        ($params:expr, $dirty:expr) => {
            for (param, _) in TEXT_PARAMS {
                if $dirty & param.bit() != 0 {
                    out.draws
                        .push(ChunkDrawOp::SetTextParam(param, $params[param as usize]));
                }
            }
        };
    }
    macro_rules! flush_all_state {
        () => {
            flush_fill_state!();
            flush_stroke_state!();
            if dirty_font {
                push_font!(font);
                dirty_font = false;
            }
            push_params!(params, dirty_params);
            dirty_params = 0;
        };
    }
    macro_rules! push_splats {
        ($splats:expr) => {
            let start = out.splats.len() as u32;
            out.splats.extend($splats);
            note_splats(&mut out, start);
        };
    }
    macro_rules! set_param {
        ($param:expr, $value:expr) => {
            params[$param as usize] = $value;
            known_params |= $param.bit();
            dirty_params |= $param.bit();
        };
    }
    macro_rules! next_line {
        ($x:expr, $y:expr) => {
            line_matrix *= Affine::translate(($x, $y));
            matrix = line_matrix;
        };
    }
    macro_rules! next_leading {
        () => {
            small_assumed |= TextParam::Leading.bit();
            next_line!(0., -params[TextParam::Leading as usize]);
        };
    }
    macro_rules! decline {
        () => {{
            out.ok = false;
            return out;
        }};
    }
    // Keep the instruction that ends here as it was written.
    macro_rules! keep {
        () => {{
            let start = out.text.len() as u32;
            out.text.extend_from_slice(&chunk[instruction..i]);
            (start, out.text.len() as u32 - start)
        }};
    }
    macro_rules! foreign_ink {
        ($stroke:expr, $space:expr) => {
            if in_text {
                decline!();
            }
            // A device colour chosen before this one is no longer in force.
            flush_fill_state!();
            flush_stroke_state!();
            allow_cull_splat = false;
            let (start, len) = keep!();
            out.draws.push(ChunkDrawOp::ForeignInk {
                start,
                len,
                stroke: $stroke,
                space: $space,
            });
        };
    }
    // Show a string whose every glyph is below the resolution of the page,
    // or give the whole text object up to the interpreter.
    macro_rules! show {
        ($string:expr) => {
            if let (true, Some((_, size)), Some(metrics)) = (all_small, font, metrics) {
                let [char_space, word_space, stretch, _, rise, _] = params;
                let stretch = stretch / 100.;
                let unit = size / 1000.;
                let to_px = ctm * matrix * Affine::new([unit * stretch, 0., 0., unit, 0., rise]);
                let [a, b, cc, d, e, f] = to_px.as_coeffs();
                let ink = to_px.determinant().abs();
                let first = small_type.len();
                let mut along = 0.;
                let string: &[u8] = $string;
                all_small &= unit != 0.;
                for_each_code(string, |code| {
                    let glyph = &metrics[usize::from(code)];
                    let r = glyph.bbox;
                    if glyph.area > 0. {
                        // The box of a transformed box, one term per axis.
                        let (ax, bx) = (a * (r.x0 + along), a * (r.x1 + along));
                        let (ay, by) = (cc * r.y0, cc * r.y1);
                        let (cx, dx) = (b * (r.x0 + along), b * (r.x1 + along));
                        let (cy, dy) = (d * r.y0, d * r.y1);
                        let px = Rect::new(
                            e + ax.min(bx) + ay.min(by),
                            f + cx.min(dx) + cy.min(dy),
                            e + ax.max(bx) + ay.max(by),
                            f + cx.max(dx) + cy.max(dy),
                        );
                        // Written so that a NaN is not small.
                        all_small &= px.width().max(px.height()) < SMALL_GLYPH_PX;
                        if all_small {
                            deposit(px, ink * glyph.area, width, height, |pixel, coverage| {
                                // The glyphs of a string share pixels more often
                                // than not. They stand side by side, so what
                                // they cover adds up.
                                let recent = first.max(small_type.len().saturating_sub(4));
                                if let Some(shared) =
                                    small_type[recent..].iter_mut().find(|s| s.pixel == pixel)
                                {
                                    shared.coverage = (shared.coverage + coverage).min(1.);
                                } else {
                                    small_type.push(Splat {
                                        pixel,
                                        coverage,
                                        rgb: fill_rgb,
                                        inherited: !has_fill_rgb,
                                    });
                                }
                            });
                        }
                    }
                    let space = if code == b' ' { word_space } else { 0. };
                    // In glyph units, which `to_px` stretches along with the rest.
                    along += glyph.advance + (char_space + space) / unit;
                });
                matrix *= Affine::translate((along * unit * stretch, 0.));
                small_assumed |= SHOW_PARAMS;
            } else {
                all_small = false;
            }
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
            // A decoder boundary is not an end-of-line marker. Let the
            // streaming lexer carry this comment up to its real terminator.
            if i == len {
                decline!();
            }
            continue;
        }
        if b == b'(' || b == b'<' {
            let end = if b == b'(' {
                literal_end(chunk, i)
            } else if chunk.get(i + 1) == Some(&b'<') {
                dict_end(chunk, i)
            } else {
                chunk[i..]
                    .iter()
                    .position(|&b| b == b'>')
                    .map(|n| i + n + 1)
            };
            let Some(end) = end else { decline!() };
            last_object = Some(&chunk[i..end]);
            i = end;
            continue;
        }
        if b == b'[' {
            let start = i;
            i += 1;
            if in_text {
                let mut depth = 1usize;
                while i < len && depth > 0 {
                    match chunk[i] {
                        b'(' => {
                            let Some(end) = literal_end(chunk, i) else {
                                decline!()
                            };
                            i = end;
                            continue;
                        }
                        b'[' => depth += 1,
                        b']' => depth -= 1,
                        _ => {}
                    }
                    i += 1;
                }
                if depth > 0 {
                    decline!();
                }
                last_object = Some(&chunk[start..i]);
                last_array_valid = false;
            } else if let Some(cnt) = parse_pdf_num_array(chunk, &mut i, &mut last_array) {
                last_array_len = cnt;
                last_array_valid = true;
            } else {
                decline!();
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
            // An operand that is not a number, or one too many, would shift
            // the others along.
            match scan_parse_f64(chunk, &mut i) {
                Some(v) if n_nums < nums.len() && v.is_finite() => {
                    nums[n_nums] = v;
                    n_nums += 1;
                }
                _ => decline!(),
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

        // Between `BT` and `ET` only text, state and marked content operators
        // may appear, and the path must be painted before the state changes.
        let out_of_place = match op {
            b"m" | b"l" | b"c" | b"v" | b"y" | b"re" | b"h" | b"W" | b"W*" | b"f" | b"F"
            | b"f*" | b"S" | b"s" | b"n" | b"BT" | b"cm" | b"q" | b"Q"
                if in_text =>
            {
                true
            }
            b"Td" | b"TD" | b"Tm" | b"T*" | b"Tj" | b"TJ" | b"'" | b"\"" | b"ET" => !in_text,
            b"BT" | b"cm" | b"q" | b"Q" | b"Do" | b"sh" | b"gs" => {
                !path_ops.is_empty() || pending_clip.is_some()
            }
            _ => false,
        };
        if out_of_place {
            decline!();
        }

        match op {
            b"BT" => {
                in_text = true;
                bt_start = op_start;
                bt_fill = dirty_fill_rgb.then_some(fill_rgb);
                bt_font = font.filter(|_| dirty_font);
                bt_params = (params, dirty_params);
                bt_known_params = known_params;
                dirty_fill_rgb = false;
                dirty_font = false;
                dirty_params = 0;
                matrix = Affine::IDENTITY;
                line_matrix = Affine::IDENTITY;
                all_small = allow_cull_splat
                    && entry.clip.is_none()
                    && params[TextParam::Mode as usize] == 0.;
                small_type.clear();
                small_assumed = 0;
            }
            b"ET" => {
                in_text = false;
                if all_small {
                    // Drawn. What it leaves unsaid is still owed.
                    // A glyph culled outside the viewport can be visible in
                    // the actual transform or with the actual rise/spacing.
                    if small_assumed != 0 {
                        out.assumed = Some(entry);
                        out.assumed_params |= small_assumed & !bt_known_params;
                        push_splats!(small_type.iter().copied());
                    }
                    dirty_fill_rgb |= bt_fill.is_some();
                    dirty_font |= bt_font.is_some();
                    dirty_params |= bt_params.1;
                } else {
                    if let Some(rgb) = bt_fill {
                        out.draws.push(ChunkDrawOp::SetFillRgb(rgb));
                    }
                    push_font!(bt_font);
                    push_params!(bt_params.0, bt_params.1);
                    let start = out.text.len() as u32;
                    out.text.extend_from_slice(&chunk[bt_start..i]);
                    out.draws.push(ChunkDrawOp::Text {
                        start,
                        len: (i - bt_start) as u32,
                    });
                }
            }
            b"Tf" if n_nums >= 1 && !last_name.is_empty() => {
                font = Some((last_name, nums[n_nums - 1]));
                dirty_font = true;
                metrics = facts
                    .fonts
                    .get(last_name)
                    .filter(|_| !last_name.contains(&b'#'))
                    .map(Vec::as_slice);
            }
            b"Tc" if n_nums >= 1 => {
                set_param!(TextParam::CharSpace, nums[n_nums - 1]);
            }
            b"Tw" if n_nums >= 1 => {
                set_param!(TextParam::WordSpace, nums[n_nums - 1]);
            }
            b"Tz" if n_nums >= 1 => {
                set_param!(TextParam::Scale, nums[n_nums - 1]);
            }
            b"TL" if n_nums >= 1 => {
                set_param!(TextParam::Leading, nums[n_nums - 1]);
            }
            b"Ts" if n_nums >= 1 => {
                set_param!(TextParam::Rise, nums[n_nums - 1]);
            }
            b"Tr" if n_nums >= 1 => {
                // Filled or invisible. Outlined text and text as a clip are
                // for the other renderers.
                let mode = nums[n_nums - 1];
                if mode != 0. && mode != 3. {
                    decline!();
                }
                all_small &= mode == 0.;
                set_param!(TextParam::Mode, mode);
            }
            b"Td" if n_nums >= 2 => {
                next_line!(nums[n_nums - 2], nums[n_nums - 1]);
            }
            b"TD" if n_nums >= 2 => {
                set_param!(TextParam::Leading, -nums[n_nums - 1]);
                next_line!(nums[n_nums - 2], nums[n_nums - 1]);
            }
            b"Tm" if n_nums >= 6 => {
                line_matrix = Affine::new([
                    nums[n_nums - 6],
                    nums[n_nums - 5],
                    nums[n_nums - 4],
                    nums[n_nums - 3],
                    nums[n_nums - 2],
                    nums[n_nums - 1],
                ]);
                matrix = line_matrix;
            }
            b"T*" => {
                next_leading!();
            }
            b"Tj" | b"'" | b"\"" => {
                let Some(string) =
                    last_object.filter(|s| !s.starts_with(b"[") && !s.starts_with(b"<<"))
                else {
                    decline!()
                };
                if op == b"\"" {
                    if n_nums < 2 {
                        decline!();
                    }
                    set_param!(TextParam::WordSpace, nums[n_nums - 2]);
                    set_param!(TextParam::CharSpace, nums[n_nums - 1]);
                }
                if op != b"Tj" {
                    next_leading!();
                }
                show!(string);
            }
            b"TJ" => {
                let Some(array) = last_object.filter(|s| s.starts_with(b"[")) else {
                    decline!()
                };
                let mut at = 1;
                while all_small && at < array.len() - 1 {
                    match array[at] {
                        b'(' => {
                            let Some(end) = literal_end(array, at) else {
                                decline!()
                            };
                            show!(&array[at..end]);
                            at = end;
                        }
                        b'<' if array[at + 1] != b'<' => {
                            let Some(n) = array[at..].iter().position(|&b| b == b'>') else {
                                decline!()
                            };
                            show!(&array[at..at + n + 1]);
                            at += n + 1;
                        }
                        b if b <= b' ' => at += 1,
                        b'0'..=b'9' | b'-' | b'+' | b'.' => {
                            let (Some(v), Some((_, size))) = (scan_parse_f64(array, &mut at), font)
                            else {
                                all_small = false;
                                break;
                            };
                            let stretch = params[TextParam::Scale as usize] / 100.;
                            matrix *= Affine::translate((-v / 1000. * size * stretch, 0.));
                        }
                        // A comment or something stranger.
                        _ => all_small = false,
                    }
                }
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
                    push_pt(
                        &c,
                        x,
                        y,
                        &mut p_min_x,
                        &mut p_min_y,
                        &mut p_max_x,
                        &mut p_max_y,
                    );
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
                    push_pt(
                        &c,
                        x,
                        y,
                        &mut p_min_x,
                        &mut p_min_y,
                        &mut p_max_x,
                        &mut p_max_y,
                    );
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
                    push_pt(
                        &c,
                        x1,
                        y1,
                        &mut p_min_x,
                        &mut p_min_y,
                        &mut p_max_x,
                        &mut p_max_y,
                    );
                    push_pt(
                        &c,
                        x2,
                        y2,
                        &mut p_min_x,
                        &mut p_min_y,
                        &mut p_max_x,
                        &mut p_max_y,
                    );
                    push_pt(
                        &c,
                        x3,
                        y3,
                        &mut p_min_x,
                        &mut p_min_y,
                        &mut p_max_x,
                        &mut p_max_y,
                    );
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
                    push_pt(
                        &c,
                        x2,
                        y2,
                        &mut p_min_x,
                        &mut p_min_y,
                        &mut p_max_x,
                        &mut p_max_y,
                    );
                    push_pt(
                        &c,
                        x3,
                        y3,
                        &mut p_min_x,
                        &mut p_min_y,
                        &mut p_max_x,
                        &mut p_max_y,
                    );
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
                    push_pt(
                        &c,
                        x1,
                        y1,
                        &mut p_min_x,
                        &mut p_min_y,
                        &mut p_max_x,
                        &mut p_max_y,
                    );
                    push_pt(
                        &c,
                        x3,
                        y3,
                        &mut p_min_x,
                        &mut p_min_y,
                        &mut p_max_x,
                        &mut p_max_y,
                    );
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
                    push_pt(
                        &c,
                        x,
                        y,
                        &mut p_min_x,
                        &mut p_min_y,
                        &mut p_max_x,
                        &mut p_max_y,
                    );
                    push_pt(
                        &c,
                        x + rw,
                        y + rh,
                        &mut p_min_x,
                        &mut p_min_y,
                        &mut p_max_x,
                        &mut p_max_y,
                    );
                    // With rotation or shear the opposite pair alone need
                    // not bound a rectangle in device space.
                    if c[1] != 0. || c[2] != 0. {
                        for (u, v) in [(x + rw, y), (x, y + rh)] {
                            push_pt(
                                &c,
                                u,
                                v,
                                &mut p_min_x,
                                &mut p_min_y,
                                &mut p_max_x,
                                &mut p_max_y,
                            );
                        }
                    }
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
                allow_cull_splat = false;
                pending_clip = Some(op == b"W*");
            }
            b"f" | b"F" | b"f*" => {
                if pending_clip.is_some() {
                    decline!();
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
                        out.assumed = Some(entry);
                    } else {
                        let start = out.splats.len() as u32;
                        let bw = p_max_x - p_min_x;
                        let bh = p_max_y - p_min_y;
                        let small = bw.max(bh) < SMALL_SHAPE_PX
                            && deposit_contour(
                                &path_ops,
                                ctm,
                                entry.clip,
                                width,
                                height,
                                |pixel, coverage| {
                                    out.splats.push(Splat {
                                        pixel,
                                        coverage,
                                        rgb: fill_rgb,
                                        inherited: !has_fill_rgb,
                                    });
                                },
                            );
                        if small {
                            out.assumed = Some(entry);
                            note_splats(&mut out, start);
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
                if pending_clip.is_some() {
                    decline!();
                }
                // ISO 32000-1 Table 60 defines s as h S. The entire open
                // subpath can be in an earlier chunk, even its last segment.
                if op == b"s" {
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
                        last_object = None;
                        instruction = i;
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
                    // An inherited pen may be wider than the distance to the
                    // viewport. A zero-width hairline still paints one pixel.
                    if has_line_width
                        && line_width > 0.
                        && ((dev_w < MIN_STROKE_PX && path_ops.len() <= 64)
                            || p_max_x < -dev_w.max(2.0)
                            || p_max_y < -dev_w.max(2.0)
                            || p_min_x > w_f + dev_w.max(2.0)
                            || p_min_y > h_f + dev_w.max(2.0))
                    {
                        out.assumed = Some(entry);
                        out.assumed_pen = true;
                    } else {
                        let bw = p_max_x - p_min_x;
                        let bh = p_max_y - p_min_y;
                        let line = matches!(
                            &path_ops[..],
                            [FastPathOp::MoveTo(..), FastPathOp::LineTo(..)]
                        );
                        let closed = matches!(
                            path_ops.last(),
                            Some(FastPathOp::Close | FastPathOp::Rect(..))
                        );
                        let tiny_line = line && bw.max(bh) < SMALL_SHAPE_PX;
                        if tiny_line {
                            out.assumed = Some(entry);
                            out.assumed_pen = true;
                        }
                        let can_splat_stroke = has_line_width
                            && line_width > 0.
                            && has_stroke_rgb
                            && has_dash
                            && dash_array.is_empty()
                            && bw < SMALL_SHAPE_PX
                            && bh < SMALL_SHAPE_PX
                            && dev_w < 1.0;
                        let mark = if can_splat_stroke && closed && entry.clip.is_none() {
                            let pad = 0.5 * dev_w;
                            let bbox =
                                Rect::new(p_min_x, p_min_y, p_max_x, p_max_y).inflate(pad, pad);
                            Some((bbox, outline_length(&path_ops, ctm) * dev_w))
                        } else if can_splat_stroke && has_cap && line_cap == Cap::Round {
                            tiny_round_line(&path_ops, ctm, entry.clip, dev_w)
                        } else {
                            None
                        };
                        if let Some((bbox, ink)) = mark {
                            out.assumed = Some(entry);
                            out.assumed_pen = true;
                            let start = out.splats.len() as u32;
                            deposit(bbox, ink, width, height, |pixel, coverage| {
                                out.splats.push(Splat {
                                    pixel,
                                    coverage,
                                    rgb: stroke_rgb,
                                    inherited: false,
                                });
                            });
                            note_splats(&mut out, start);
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
                if let Some(even_odd) = pending_clip.take() {
                    let op_start = out.ops_arena.len() as u32;
                    let op_len = path_ops.len() as u32;
                    out.ops_arena.extend_from_slice(&path_ops);
                    out.draws.push(ChunkDrawOp::Clip {
                        op_start,
                        op_len,
                        even_odd,
                        continues_prev,
                    });
                } else if continues_prev {
                    // An initial n can complete a W or W* in the preceding
                    // chunk. Let replay apply that clip before placing marks.
                    if path_ops.is_empty() {
                        allow_cull_splat = false;
                    }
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
                if local_stack.len() >= super::MAX_SAFE_Q_DEPTH {
                    decline!();
                }
                local_stack.push((ctm, params, known_params, allow_cull_splat, device_ink));
                out.draws.push(ChunkDrawOp::SaveState);
            }
            b"Q" => {
                flush_all_state!();
                out.draws.push(ChunkDrawOp::RestoreState);
                // Restored state may come from an earlier chunk; clear local assumptions.
                has_fill_rgb = false;
                has_stroke_rgb = false;
                has_cap = false;
                has_line_width = false;
                has_dash = false;
                known_non_round_cap = false;
                if let Some(saved) = local_stack.pop() {
                    (ctm, params, known_params, allow_cull_splat, device_ink) = saved;
                    c = ctm.as_coeffs();
                    scale = max_scale_factor(ctm).max(1e-12);
                } else {
                    // The matching q was in an earlier chunk. Keep raw
                    // coordinates for the replay until the next chunk.
                    allow_cull_splat = false;
                    device_ink = [None; 2];
                }
                font = None;
                metrics = None;
            }
            b"cm" if n_nums >= 6 => {
                let m = Affine::new([
                    nums[n_nums - 6],
                    nums[n_nums - 5],
                    nums[n_nums - 4],
                    nums[n_nums - 3],
                    nums[n_nums - 2],
                    nums[n_nums - 1],
                ]);
                if allow_cull_splat {
                    ctm *= m;
                    allow_cull_splat &= ctm.is_finite();
                    c = ctm.as_coeffs();
                    scale = max_scale_factor(ctm).max(1e-12);
                }
                out.draws.push(ChunkDrawOp::ConcatMatrix(m));
            }
            b"rg" if n_nums >= 3 => {
                device_ink[0] = Some(true);
                fill_rgb = [
                    (nums[n_nums - 3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (nums[n_nums - 2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                ];
                has_fill_rgb = true;
                dirty_fill_rgb = true;
            }
            b"RG" if n_nums >= 3 => {
                device_ink[1] = Some(true);
                stroke_rgb = [
                    (nums[n_nums - 3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (nums[n_nums - 2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                ];
                has_stroke_rgb = true;
                dirty_stroke_rgb = true;
            }
            b"g" if n_nums >= 1 => {
                device_ink[0] = Some(true);
                let v = (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                fill_rgb = [v, v, v];
                has_fill_rgb = true;
                dirty_fill_rgb = true;
            }
            b"G" if n_nums >= 1 => {
                device_ink[1] = Some(true);
                let v = (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                stroke_rgb = [v, v, v];
                has_stroke_rgb = true;
                dirty_stroke_rgb = true;
            }
            b"k" if n_nums >= 4 => {
                device_ink[0] = Some(true);
                let (cc, m, y, k) = (
                    nums[n_nums - 4],
                    nums[n_nums - 3],
                    nums[n_nums - 2],
                    nums[n_nums - 1],
                );
                fill_rgb = super::cmyk_to_rgb(cc, m, y, k).map(super::f64_to_u8);
                has_fill_rgb = true;
                dirty_fill_rgb = true;
            }
            b"K" if n_nums >= 4 => {
                device_ink[1] = Some(true);
                let (cc, m, y, k) = (
                    nums[n_nums - 4],
                    nums[n_nums - 3],
                    nums[n_nums - 2],
                    nums[n_nums - 1],
                );
                stroke_rgb = super::cmyk_to_rgb(cc, m, y, k).map(super::f64_to_u8);
                has_stroke_rgb = true;
                dirty_stroke_rgb = true;
            }
            // Choosing a colour space also chooses its initial colour, which
            // is black in all three.
            b"cs" | b"CS" => {
                let stroke = op == b"CS";
                let device = matches!(last_name, b"DeviceGray" | b"DeviceRGB" | b"DeviceCMYK");
                device_ink[usize::from(stroke)] = Some(device);
                if !device {
                    foreign_ink!(stroke, true);
                } else if op == b"cs" {
                    fill_rgb = [0; 3];
                    has_fill_rgb = true;
                    dirty_fill_rgb = true;
                } else {
                    stroke_rgb = [0; 3];
                    has_stroke_rgb = true;
                    dirty_stroke_rgb = true;
                }
            }
            // The space may have been chosen in an earlier chunk, but each of
            // the three takes a different number of components.
            b"sc" | b"scn" | b"SC" | b"SCN"
                if !last_name.is_empty()
                    || device_ink[usize::from(op[0] == b'S')] == Some(false) =>
            {
                foreign_ink!(op[0] == b'S', false);
            }
            b"sc" | b"scn" | b"SC" | b"SCN" => {
                let stroke = op[0] == b'S';
                if device_ink[usize::from(stroke)].is_none() {
                    out.draws.push(ChunkDrawOp::ExpectDeviceInk { stroke });
                }
                let to_u8 = |v: f64| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                let rgb = match nums[..n_nums] {
                    [v] => [to_u8(v); 3],
                    [r, g, b] => [r, g, b].map(to_u8),
                    [c, m, y, k] => [c, m, y].map(|v| to_u8((1.0 - v) * (1.0 - k))),
                    _ => decline!(),
                };
                if op[0] == b's' {
                    fill_rgb = rgb;
                    has_fill_rgb = true;
                    dirty_fill_rgb = true;
                } else {
                    stroke_rgb = rgb;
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
                    1 => Cap::Round,
                    2 => Cap::Square,
                    _ => Cap::Butt,
                };
                known_non_round_cap = line_cap != Cap::Round;
                has_cap = true;
                dirty_cap = true;
            }
            b"j" if n_nums >= 1 => {
                line_join = match nums[n_nums - 1] as i32 {
                    1 => Join::Round,
                    2 => Join::Bevel,
                    _ => Join::Miter,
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
                    decline!();
                };
                dash_array = pat;
                dash_phase = phase;
                has_dash = true;
                dirty_dash = true;
            }
            // Hints and marks that paint nothing.
            b"i" | b"ri" | b"BMC" | b"EMC" | b"MP" | b"DP" | b"BX" | b"EX" => {}
            // Only a property list written out here can be seen not to be
            // optional content, which may be hidden.
            b"BDC" => match last_object {
                Some(dict)
                    if dict.starts_with(b"<<")
                        && !may_be_optional_content(dict)
                        && last_name != b"OC"
                        && !last_name.contains(&b'#') => {}
                _ => decline!(),
            },
            b"gs"
                if !last_name.contains(&b'#')
                    && !entry.foreign
                    && allow_cull_splat
                    && facts.inert_states.contains(last_name) => {}
            b"gs"
                if !in_text
                    && !last_name.contains(&b'#')
                    && facts.foreign_states.contains(last_name) =>
            {
                // One that states initial values may undo another, which only
                // the replay knows.
                let (start, len) = keep!();
                allow_cull_splat &= facts.inert_states.contains(last_name);
                out.draws.push(ChunkDrawOp::ForeignState { start, len });
            }
            b"Do" | b"sh" if !in_text && !last_name.is_empty() && n_nums == 0 => {
                flush_all_state!();
                let (start, len) = keep!();
                out.draws.push(ChunkDrawOp::Element { start, len });
            }
            _ => {
                // Any unmodelled operator declines cleanly.
                out.ok = false;
                return out;
            }
        }
        n_nums = 0;
        last_name = b"";
        last_object = None;
        last_array_valid = false;
        instruction = i;
    }

    flush_all_state!();
    // /Contents may split an instruction between any two tokens. A forced
    // parallel boundary must not drop operands (e.g. RGB scn becoming gray).
    // The sequential reader retains the instruction across all windows.
    if in_text || n_nums != 0 || !last_name.is_empty() || last_object.is_some() || last_array_valid
    {
        out.ok = false;
    } else {
        if !path_ops.is_empty() {
            path_ops.shrink_to_fit();
            out.tail_path_ops = path_ops;
        }
        out.tail_pending_clip = pending_clip;
    }
    // These stay until the whole page is painted.
    out.ops_arena.shrink_to_fit();
    out.splats.shrink_to_fit();
    out
}

/// The graphics state at one point of the replay.
#[derive(Clone)]
struct ReplayState<'r> {
    /// Default user space to device space, times every `cm` in force.
    ctm: Affine,
    /// The `cm`s alone, for an interpreter that starts from the page.
    user: Affine,
    clip_rect: Option<Rect>,
    fill_rgb: [u8; 3],
    stroke_rgb: [u8; 3],
    lw: f64,
    cap: Cap,
    join: Join,
    miter: f64,
    dash: Vec<f64>,
    dash_phase: f64,
    /// The name as written, and the size.
    font: Option<(&'r [u8], f64)>,
    params: TextParams,
    /// Clips that are not upright rectangles, each a mask of the sink's.
    masks: usize,
    /// What only another renderer has a use for, once there is any.
    borrowed: Option<Rc<Borrowed>>,
}

impl ReplayState<'_> {
    fn borrow(&mut self, base: Affine) -> &mut Borrowed {
        let borrowed = self
            .borrowed
            .get_or_insert_with(|| Rc::new(Borrowed::new(base)));
        let borrowed = Rc::make_mut(borrowed);
        borrowed.user = self.user;
        borrowed
    }

    fn style(&self) -> super::GState {
        let color = |rgb: [u8; 3]| rgb.map(|v| f32::from(v) / 255.);
        super::GState {
            ctm: self.ctm,
            stroke_rgb: color(self.stroke_rgb),
            fill_rgb: color(self.fill_rgb),
            line_width: self.lw,
            line_cap: self.cap,
            line_join: self.join,
            miter_limit: self.miter,
            dash_array: self.dash.clone(),
            dash_offset: self.dash_phase,
            ..Default::default()
        }
    }

    /// Whether a path painted now is for another renderer to paint.
    fn lends(&self, fills: bool) -> bool {
        self.borrowed.as_ref().is_some_and(|b| {
            b.has_states()
                || if fills {
                    b.fill.is_set()
                } else {
                    b.stroke.is_set()
                }
        })
    }
}

/// Receives the marks of a page in the order they were painted.
trait Sink<'r> {
    fn dots(&mut self, st: &ReplayState<'r>, dots: &'r [(f32, f32)], radius_px: f64);
    /// A chunk-boundary dot, which no chunk holds a slice of.
    fn dot(&mut self, st: &ReplayState<'r>, at: (f64, f64), radius_px: f64);
    fn splats(&mut self, splats: &'r [Splat], inherited: [u8; 3]);
    fn text(&mut self, st: &ReplayState<'r>, object: &'r [u8]);
    fn fill(&mut self, st: &ReplayState<'r>, path: &[&'r [FastPathOp]], even_odd: bool);
    fn stroke(&mut self, st: &ReplayState<'r>, path: &[&'r [FastPathOp]]);
    /// Something for another renderer, which `kind` says how to choose.
    fn lend(&mut self, st: &ReplayState<'r>, what: Lent<'_, 'r>) -> Option<()>;
    /// Everything up to the matching `unmask` shows only inside the path.
    fn mask(&mut self, path: BezPath, even_odd: bool) -> Option<()>;
    fn unmask(&mut self);
}

#[derive(Clone, Copy)]
enum Lent<'s, 'r> {
    /// `Do` or `sh`, with its name.
    Object(&'r [u8]),
    Text(&'r [u8]),
    Path {
        ops: &'s [&'r [FastPathOp]],
        paint: &'static [u8],
    },
}

/// Longest path written out for another renderer.
const MAX_LENT_PATH: usize = 16 * 1024;
/// Masks on a page, each of which copies it twice.
const MAX_MASKS: usize = 64;

/// Paints nothing: a rehearsal, to learn whether [`replay`] declines before
/// there is anything to throw away.
#[derive(Default)]
struct Rehearsal {
    elements: usize,
    masks: usize,
}

impl<'r> Sink<'r> for Rehearsal {
    fn dots(&mut self, _: &ReplayState<'r>, _: &'r [(f32, f32)], _: f64) {}
    fn dot(&mut self, _: &ReplayState<'r>, _: (f64, f64), _: f64) {}
    fn splats(&mut self, _: &'r [Splat], _: [u8; 3]) {}
    fn text(&mut self, _: &ReplayState<'r>, _: &'r [u8]) {}
    fn fill(&mut self, _: &ReplayState<'r>, _: &[&'r [FastPathOp]], _: bool) {}
    fn stroke(&mut self, _: &ReplayState<'r>, _: &[&'r [FastPathOp]]) {}
    fn lend(&mut self, _: &ReplayState<'r>, what: Lent<'_, 'r>) -> Option<()> {
        self.elements += 1;
        let long = matches!(what, Lent::Path { ops, .. }
            if ops.iter().map(|ops| ops.len()).sum::<usize>() > MAX_LENT_PATH);
        (self.elements <= 4096 && !long).then_some(())
    }
    fn mask(&mut self, _: BezPath, _: bool) -> Option<()> {
        self.masks += 1;
        (self.masks <= MAX_MASKS).then_some(())
    }
    fn unmask(&mut self) {}
}

fn slice_of<T>(arena: &[T], start: u32, len: u32) -> &[T] {
    &arena[start as usize..(start + len) as usize]
}

/// Walk the chunks in stream order, carrying the graphics state across them,
/// and hand every mark to `sink`. `None` if something is not modelled, or if a
/// chunk was parsed on an assumption that turns out to be false.
fn replay<'r>(
    chunks: &[&'r MassiveChunkOut],
    base: Affine,
    canvas: Rect,
    sink: &mut impl Sink<'r>,
) -> Option<()> {
    let mut st = ReplayState {
        ctm: base,
        user: Affine::IDENTITY,
        clip_rect: None,
        fill_rgb: [0; 3],
        stroke_rgb: [0; 3],
        lw: 1.0,
        cap: Cap::Butt,
        join: Join::Miter,
        miter: 10.0,
        dash: Vec::new(),
        dash_phase: 0.0,
        font: None,
        params: INITIAL_TEXT_PARAMS,
        masks: 0,
        borrowed: None,
    };
    let mut stack: Vec<ReplayState<'r>> = Vec::with_capacity(16);
    // A path left open by earlier chunks, and whether it is to be a clip.
    let mut pending: Vec<&'r [FastPathOp]> = Vec::new();
    let mut pending_clip: Option<bool> = None;

    for res in chunks {
        if res.needs_retry(ChunkState {
            ctm: st.ctm,
            params: st.params,
            clip: st.clip_rect,
            pen: ChunkPen {
                width: st.lw,
                color: st.stroke_rgb,
                cap: st.cap,
                solid: st.dash.is_empty(),
            },
            foreign: st.borrowed.is_some(),
        }) {
            return None;
        }
        for draw in &res.draws {
            if !pending.is_empty()
                && matches!(
                    draw,
                    ChunkDrawOp::SaveState
                        | ChunkDrawOp::RestoreState
                        | ChunkDrawOp::ConcatMatrix(_)
                        | ChunkDrawOp::Text { .. }
                        | ChunkDrawOp::Element { .. }
                        | ChunkDrawOp::ForeignState { .. }
                )
            {
                return None;
            }
            match *draw {
                ChunkDrawOp::SaveState => {
                    if stack.len() >= super::MAX_SAFE_Q_DEPTH {
                        return None;
                    }
                    stack.push(st.clone());
                }
                ChunkDrawOp::RestoreState => {
                    let saved = stack.pop()?;
                    for _ in saved.masks..st.masks {
                        sink.unmask();
                    }
                    st = saved;
                }
                ChunkDrawOp::ConcatMatrix(m) => {
                    st.user *= m;
                    st.ctm *= m;
                    if !st.ctm.is_finite() {
                        return None;
                    }
                }
                ChunkDrawOp::SetFillRgb(rgb) => {
                    st.fill_rgb = rgb;
                    if st.borrowed.as_ref().is_some_and(|b| b.fill.is_set()) {
                        st.borrow(base).fill.clear();
                    }
                }
                ChunkDrawOp::SetStrokeRgb(rgb) => {
                    st.stroke_rgb = rgb;
                    if st.borrowed.as_ref().is_some_and(|b| b.stroke.is_set()) {
                        st.borrow(base).stroke.clear();
                    }
                }
                ChunkDrawOp::ExpectDeviceInk { stroke } => {
                    if st.borrowed.as_ref().is_some_and(|b| {
                        let ink = if stroke { &b.stroke } else { &b.fill };
                        ink.is_set()
                    }) {
                        return None;
                    }
                }
                ChunkDrawOp::ForeignInk {
                    start,
                    len,
                    stroke,
                    space,
                } => {
                    let raw = slice_of(&res.text, start, len);
                    let borrowed = st.borrow(base);
                    let ink = if stroke {
                        &mut borrowed.stroke
                    } else {
                        &mut borrowed.fill
                    };
                    if space {
                        ink.set_space(raw);
                    } else if ink.is_set() {
                        ink.set_color(raw);
                    } else {
                        return None;
                    }
                }
                ChunkDrawOp::ForeignState { start, len } => {
                    st.borrow(base)
                        .push_state(slice_of(&res.text, start, len))?;
                }
                ChunkDrawOp::Element { start, len } => {
                    st.borrow(base);
                    sink.lend(&st, Lent::Object(slice_of(&res.text, start, len)))?;
                }
                ChunkDrawOp::SetLineWidth(lw) => st.lw = lw,
                ChunkDrawOp::SetLineCap(cap) => st.cap = cap,
                ChunkDrawOp::SetLineJoin(join) => st.join = join,
                ChunkDrawOp::SetMiterLimit(m) => st.miter = m,
                ChunkDrawOp::SetDash(ref pat, phase) => {
                    st.dash.clone_from(pat);
                    st.dash_phase = phase;
                }
                ChunkDrawOp::SetFont { start, len, size } => {
                    st.font = Some((slice_of(&res.text, start, len), size));
                }
                ChunkDrawOp::SetTextParam(param, value) => st.params[param as usize] = value,
                ChunkDrawOp::EndPath { continues_prev } => {
                    if continues_prev {
                        if let Some(even_odd) = pending_clip.take() {
                            clip_to(&mut st, &pending.concat(), even_odd, canvas, sink)?;
                        }
                        pending.clear();
                    }
                }
                ChunkDrawOp::Clip {
                    op_start,
                    op_len,
                    even_odd,
                    continues_prev,
                } => {
                    let ops = slice_of(&res.ops_arena, op_start, op_len);
                    if continues_prev {
                        pending.push(ops);
                        clip_to(&mut st, &pending.concat(), even_odd, canvas, sink)?;
                        pending.clear();
                        pending_clip = None;
                    } else {
                        clip_to(&mut st, ops, even_odd, canvas, sink)?;
                    }
                }
                ChunkDrawOp::ZeroLenDots { start, len } => {
                    if st.lends(false) {
                        // The coordinates left are too coarse to write out.
                        return None;
                    } else if let Some(radius) = dot_radius(&st)? {
                        sink.dots(&st, slice_of(&res.zero_dots, start, len), radius);
                    }
                }
                ChunkDrawOp::Splats { start, len } => {
                    sink.splats(slice_of(&res.splats, start, len), st.fill_rgb);
                }
                ChunkDrawOp::Text { start, len } => {
                    let object = slice_of(&res.text, start, len);
                    if st.lends(true) {
                        st.borrow(base);
                        sink.lend(&st, Lent::Text(object))?;
                    } else {
                        sink.text(&st, object);
                    }
                }
                ChunkDrawOp::Fill {
                    op_start,
                    op_len,
                    even_odd,
                    continues_prev,
                } => {
                    if pending_clip.is_some() && continues_prev {
                        return None;
                    }
                    let ops = slice_of(&res.ops_arena, op_start, op_len);
                    if continues_prev {
                        pending.push(ops);
                    }
                    let path = if continues_prev { &pending[..] } else { &[ops] };
                    if st.lends(true) {
                        st.borrow(base);
                        let paint: &[u8] = if even_odd { b"f*" } else { b"f" };
                        sink.lend(&st, Lent::Path { ops: path, paint })?;
                    } else {
                        sink.fill(&st, path, even_odd);
                    }
                    if continues_prev {
                        pending.clear();
                    }
                }
                ChunkDrawOp::Stroke {
                    op_start,
                    op_len,
                    continues_prev,
                } => {
                    if pending_clip.is_some() && continues_prev {
                        return None;
                    }
                    let ops = slice_of(&res.ops_arena, op_start, op_len);
                    if continues_prev {
                        pending.push(ops);
                    }
                    let path = if continues_prev { &pending[..] } else { &[ops] };
                    if st.lends(false) {
                        st.borrow(base);
                        sink.lend(
                            &st,
                            Lent::Path {
                                ops: path,
                                paint: b"S",
                            },
                        )?;
                    } else {
                        stroke_to(&st, path, sink)?;
                    }
                    if continues_prev {
                        pending.clear();
                    }
                }
            }
        }
        if !res.tail_path_ops.is_empty() {
            pending.push(&res.tail_path_ops);
        }
        pending_clip = pending_clip.or(res.tail_pending_clip);
    }
    // Balance applies to the complete page program, not to each stream.
    (stack.is_empty() && pending.is_empty() && pending_clip.is_none()).then_some(())
}

/// Intersect the clip with a path. An upright rectangle is part of the
/// state, or no clip at all if it covers the canvas. Any other shape is a mask.
fn clip_to<'r>(
    st: &mut ReplayState<'r>,
    ops: &[FastPathOp],
    even_odd: bool,
    canvas: Rect,
    sink: &mut impl Sink<'r>,
) -> Option<()> {
    let Some(rect) = extract_axis_aligned_clip_rect(ops, st.ctm) else {
        let mut path: BezPath = path_elements(&[ops]).collect();
        path.apply_affine(st.ctm);
        sink.mask(path, even_odd)?;
        st.masks += 1;
        return Some(());
    };
    if rect.contains_rect(canvas) {
        return Some(());
    }
    st.clip_rect = Some(match st.clip_rect {
        Some(prev) => prev.intersect(rect),
        None => rect,
    });
    Some(())
}

/// The radius in pixels of a round-capped point, `Some(None)` if the pen
/// leaves no mark there, and `None` if it is not a circle on the canvas.
fn dot_radius(st: &ReplayState<'_>) -> Option<Option<f64>> {
    if st.cap != Cap::Round || st.lw <= 0.0 || !st.dash.is_empty() {
        return Some(None);
    }
    let radius = 0.5 * st.lw * isotropic_scale(st.ctm)?;
    Some((radius > 0.0).then_some(radius))
}

fn stroke_to<'r>(
    st: &ReplayState<'r>,
    path: &[&'r [FastPathOp]],
    sink: &mut impl Sink<'r>,
) -> Option<()> {
    let total: usize = path.iter().map(|ops| ops.len()).sum();
    if total == 0 || (total == 1 && path.iter().any(|p| matches!(p, [FastPathOp::MoveTo(..)]))) {
        return Some(());
    }
    if total <= 4 {
        // Usually a dot at the seam between two chunks, which the parser
        // could not know to be whole.
        if let Some(at) = is_zero_len_stroke(&path.concat()) {
            if let Some(radius) = dot_radius(st)? {
                sink.dot(st, at, radius);
            }
            return Some(());
        }
    }
    // A hairline (`0 w`) is one device pixel wide even under an anisotropic
    // CTM; `graphics::render` draws those exactly.
    if st.lw == 0.0 {
        return None;
    }
    // Leave clipping and phase recovery to the sequential graphics reader
    // before even the first oversized dash expansion can reach Vello.
    if !st.dash.is_empty() && subpixel_dash_alpha(&st.dash, max_scale_factor(st.ctm)).is_none() {
        let mut length = super::work_limits::Length::default();
        for &op in path.iter().copied().flatten() {
            match op {
                FastPathOp::MoveTo(x, y) => length.start((x, y).into()),
                FastPathOp::LineTo(x, y) => length.to((x, y).into()),
                FastPathOp::Rect(x, y, w, h) => length.rect((x, y).into(), w, h),
                FastPathOp::CurveTo(x, y, u, v, a, b) => {
                    length.to((x, y).into());
                    length.to((u, v).into());
                    length.to((a, b).into());
                }
                FastPathOp::CurveToV(u, v, a, b) => {
                    length.to((u, v).into());
                    length.to((a, b).into());
                }
                FastPathOp::Close => length.close(),
            }
        }
        if length.steps(&st.dash) > super::work_limits::MAX_DASH_STEPS {
            return None;
        }
    }
    sink.stroke(st, path);
    Some(())
}

type DotBatch<'r> = (Cow<'r, [(f32, f32)]>, Affine, Option<Rect>, f64);

/// Composites the page strictly in paint order.
///
/// Four kinds of mark have a rasteriser each, and each is fastest with a long
/// run of its own kind. So the kinds are layers over `pixels`, and a mark
/// first settles every layer that has to lie beneath it:
///
/// ```text
/// pixels < vector drawing < text < splats
/// pixels < dots
/// ```
struct Painter<'r, 'p, 'a> {
    page: &'p Page<'a>,
    cache: InterpreterCache<'a>,
    settings: InterpreterSettings,
    base: Affine,
    width: u16,
    height: u16,
    /// Opaque RGBA8.
    pixels: Vec<u8>,

    device: VectorLayer,
    /// The clip pushed on `device`.
    clip: Option<Rect>,
    /// Path elements drawn on `device` since it was last composited.
    queued: usize,

    /// Text objects for the interpreter, each with the state it needs, all
    /// under `text_clip`.
    text: Vec<u8>,
    text_clip: Option<Rect>,
    font_reads: super::work_limits::FontReads,

    /// Runs of splats, each with its inherited colour.
    splats: Vec<(Cow<'r, [Splat]>, [u8; 3])>,
    ink: Vec<[f32; 4]>,
    touched: Vec<u32>,

    dots: Vec<DotBatch<'r>>,
    dots_rgb: [u8; 3],
    grid: Option<DotSubpixelCanvas>,

    loans: Loans,
    loans_clip: Option<Rect>,
    graphs: Graphs,
    /// For each mask in force, the page before it and its coverage.
    masks: Vec<(Vec<u8>, Vec<u8>)>,
    /// An element could not be painted.
    declined: bool,
}

impl<'r, 'p, 'a> Painter<'r, 'p, 'a> {
    /// Composite the vector layer when it holds this many path elements, so
    /// that its memory does not grow with the page.
    const MAX_QUEUED: usize = 1024 * 1024;
    const MAX_TEXT_BYTES: usize = 1024 * 1024;

    fn new(
        page: &'p Page<'a>,
        base: Affine,
        width: u16,
        height: u16,
        settings: &InterpreterSettings,
    ) -> Self {
        Self {
            page,
            cache: InterpreterCache::new(),
            settings: settings.clone(),
            base,
            width,
            height,
            pixels: vec![255; usize::from(width) * usize::from(height) * 4],
            device: VectorLayer::new(width, height),
            clip: None,
            queued: 0,
            text: Vec::new(),
            text_clip: None,
            font_reads: super::work_limits::FontReads::default(),
            splats: Vec::new(),
            ink: Vec::new(),
            touched: Vec::new(),
            dots: Vec::new(),
            dots_rgb: [0; 3],
            grid: None,
            loans: Loans::default(),
            loans_clip: None,
            graphs: Graphs::default(),
            masks: Vec::new(),
            declined: false,
        }
    }

    /// Bring `pixels` up to date.
    fn settle_all(&mut self) {
        self.settle_loans();
        self.settle_dots();
        self.settle_splats();
        self.settle_vectors();
    }

    /// Paint what was lent out. Everything before it is already in `pixels`.
    fn settle_loans(&mut self) {
        if self.loans.is_empty() {
            return;
        }
        let Ok(Some(element)) = self.loans.take() else {
            self.declined = true;
            return;
        };
        if self.declined {
            return;
        }
        let mut picture = Pixmap::new(self.width, self.height);
        picture.data_as_u8_slice_mut().copy_from_slice(&self.pixels);
        let scope = (self.page.xref(), &self.cache, &self.settings);
        // An error means giving up too. The sequential reader reports it.
        if !matches!(
            element.paint(self.page.resources(), scope, &mut picture),
            Ok(true)
        ) {
            self.declined = true;
            return;
        }
        let painted = picture.data_as_u8_slice();
        let Some(clip) = self.loans_clip else {
            self.pixels.copy_from_slice(painted);
            return;
        };
        let clip = clip.intersect(self.bounds());
        if clip.is_zero_area() {
            return;
        }
        let share = |at: usize, low: f64, high: f64| {
            let at = at as f64;
            ((at + 1.).min(high) - at.max(low)).clamp(0., 1.)
        };
        let row = 4 * usize::from(self.width);
        for y in clip.y0 as usize..clip.y1.ceil() as usize {
            for x in clip.x0 as usize..clip.x1.ceil() as usize {
                let covered = share(x, clip.x0, clip.x1) * share(y, clip.y0, clip.y1);
                let at = y * row + 4 * x;
                let covered = (covered * 255.).round() as u8;
                mix(&mut self.pixels[at..at + 4], &painted[at..at + 4], covered);
            }
        }
    }

    fn bounds(&self) -> Rect {
        Rect::new(0., 0., self.width.into(), self.height.into())
    }

    /// `None` if the interpreter drew something the vector layer does not do.
    fn finish(mut self) -> Option<Raster> {
        while !self.masks.is_empty() {
            self.unmask();
        }
        self.settle_all();
        (!self.device.unsupported && !self.declined)
            .then(|| Raster::from_rgba(self.width.into(), self.height.into(), self.pixels))
    }

    /// Make the vector layer the top one, clipped to `clip`.
    fn vectors(&mut self, clip: Option<Rect>) -> &mut VectorLayer {
        self.settle_dots();
        self.settle_splats();
        self.settle_text();
        self.set_clip(clip);
        &mut self.device
    }

    fn set_clip(&mut self, clip: Option<Rect>) {
        if self.clip == clip {
            return;
        }
        if self.clip.take().is_some() {
            self.device.pop_clip();
        }
        if let Some(rect) = clip {
            self.device.push_clip_path(&ClipPath {
                path: rect.to_path(0.1),
                fill: FillRule::NonZero,
            });
            self.clip = clip;
        }
    }

    /// Count what was just drawn on the vector layer.
    fn charge(&mut self, elements: usize) {
        self.queued += elements;
        if self.queued >= Self::MAX_QUEUED {
            self.settle_vectors();
        }
    }

    fn settle_vectors(&mut self) {
        self.settle_text();
        self.set_clip(None);
        if self.queued > 0 {
            self.device.composite_onto(&mut self.pixels);
            self.queued = 0;
        }
    }

    fn settle_text(&mut self) {
        if self.text.is_empty() {
            return;
        }
        let text = std::mem::take(&mut self.text);
        if !self.font_reads.accepts(self.page.resources(), &text) {
            self.device.unsupported = true;
            return;
        }
        self.set_clip(self.text_clip);
        let mut ctx = InterpretContext::new(
            self.base,
            self.bounds(),
            &self.cache,
            self.page.xref(),
            self.settings.clone(),
        );
        hayro::hayro_interpret::interpret(
            TypedIter::new(&text),
            self.page.resources(),
            &mut ctx,
            &mut self.device,
        );
        self.device.flush_glyphs();
        self.queued += std::mem::take(&mut self.device.glyph_elements);
        self.charge(1);
    }

    /// Paths crossing a chunk boundary or following a clip are resolved
    /// at replay time. Keep their explicit colors in ordered batches, without
    /// copying a preceding borrowed run or allocating a Vec per shape.
    fn add_splat(&mut self, pixel: u32, coverage: f32, rgb: [u8; 3]) {
        let mark = Splat {
            pixel,
            coverage,
            rgb,
            inherited: false,
        };
        if let Some((Cow::Owned(batch), _)) = self.splats.last_mut() {
            if batch.len() < 16 * 1024 {
                batch.push(mark);
                return;
            }
        }
        self.splats.push((Cow::Owned(vec![mark]), rgb));
    }

    fn settle_splats(&mut self) {
        if self.splats.is_empty() {
            return;
        }
        let runs = std::mem::take(&mut self.splats);
        let total: usize = runs.iter().map(|(run, _)| run.len()).sum();
        let over = |ink: &mut [f32; 4], splat: &Splat, inherited: [u8; 3]| {
            let rgb = if splat.inherited {
                inherited
            } else {
                splat.rgb
            };
            let rest = 1. - splat.coverage;
            for (sum, channel) in ink.iter_mut().zip(rgb) {
                *sum = *sum * rest + f32::from(channel) * splat.coverage;
            }
            ink[3] = ink[3] * rest + splat.coverage;
        };

        let composite = |pixels: &mut [u8], pixel: u32, ink: [f32; 4]| {
            let start = pixel as usize * 4;
            let rest = 1. - ink[3];
            for (channel, sum) in pixels[start..start + 3].iter_mut().zip(&ink[..3]) {
                *channel = (f32::from(*channel) * rest + sum + 0.5) as u8;
            }
        };
        // A sparse run need not allocate a second canvas, or force a
        // pending vector layer to composite across the whole page.
        let vectors_pending = self.queued > 0 || !self.text.is_empty();
        if (vectors_pending || self.ink.is_empty()) && total < self.pixels.len() / 512 {
            // A stable sort groups the same pixel's marks in paint order.
            // The scratch here is bounded by the sparse threshold above.
            let mut marks = Vec::with_capacity(total);
            for (run, inherited) in &runs {
                marks.extend(run.iter().map(|mark| (mark, *inherited)));
            }
            marks.sort_by_key(|(mark, _)| mark.pixel);
            let ink = marks
                .chunk_by(|(a, _), (b, _)| a.pixel == b.pixel)
                .map(|group| {
                    let (first, _) = group[0];
                    let mut color = [0.; 4];
                    for &(mark, inherited) in group {
                        over(&mut color, mark, inherited);
                    }
                    (first.pixel, color)
                });
            if !vectors_pending {
                for (pixel, color) in ink {
                    composite(&mut self.pixels, pixel, color);
                }
                return;
            }
            self.settle_text();
            self.set_clip(None);
            self.device.ctx.set_transform(Affine::IDENTITY);
            let mut painted = 0;
            for (pixel, [r, g, b, a]) in ink {
                painted += 1;
                let color = [r, g, b].map(|v| (v / a / 255.).clamp(0., 1.));
                self.device.ctx.set_paint(PaintType::Solid(AlphaColor::new([
                    color[0], color[1], color[2], a,
                ])));
                let x = f64::from(pixel % u32::from(self.width));
                let y = f64::from(pixel / u32::from(self.width));
                self.device.ctx.fill_rect(&Rect::new(x, y, x + 1., y + 1.));
            }
            self.charge(4 * painted);
            return;
        }

        self.settle_vectors();
        self.ink.resize(self.pixels.len() / 4, [0.; 4]);
        if total >= self.ink.len() / 2 {
            // Dense runs would walk a random list of nearly every pixel
            // twice. Accumulate in paint order, then independently resolve
            // disjoint blocks of the canvas and clear them for the next run.
            for (run, inherited) in &runs {
                for splat in run.iter() {
                    over(&mut self.ink[splat.pixel as usize], splat, *inherited);
                }
            }
            const BLOCK: usize = 4096;
            self.ink
                .par_chunks_mut(BLOCK)
                .zip(self.pixels.par_chunks_mut(4 * BLOCK))
                .for_each(|(ink, pixels)| {
                    for (index, color) in ink.iter_mut().enumerate() {
                        if color[3] > 0. {
                            composite(pixels, index as u32, std::mem::take(color));
                        }
                    }
                });
            return;
        }
        for (run, inherited) in &runs {
            for splat in run.iter() {
                let pixel = &mut self.ink[splat.pixel as usize];
                if pixel[3] == 0. && splat.coverage > 0. {
                    self.touched.push(splat.pixel);
                }
                over(pixel, splat, *inherited);
            }
        }
        for pixel in self.touched.drain(..) {
            let ink = std::mem::take(&mut self.ink[pixel as usize]);
            composite(&mut self.pixels, pixel, ink);
        }
    }

    /// Lay one colour over the pixels, as much of it as `coverage` says.
    fn tint(&mut self, coverage: &[f32], rgb: [u8; 3]) {
        let width = usize::from(self.width);
        for_each_chunk_mut(&mut self.pixels, width * 4, |y, row| {
            for (px, &a) in row.chunks_exact_mut(4).zip(&coverage[y * width..]) {
                for (channel, over) in px.iter_mut().zip(rgb) {
                    let under = f32::from(*channel);
                    *channel = (under + (f32::from(over) - under) * a + 0.5) as u8;
                }
            }
        });
    }

    /// Rasterise the dots of one colour. Later colours may still be laid over
    /// them on the grid.
    fn flush_dot_batches(&mut self) {
        if self.dots.is_empty() {
            return;
        }
        let batches = std::mem::take(&mut self.dots);
        let batches: Vec<DotSlice<'_>> = batches
            .iter()
            .map(|(dots, ctm, clip, r)| (dots.as_ref(), *ctm, *clip, *r))
            .collect();
        let (w, h) = (u32::from(self.width), u32::from(self.height));
        if self.pixels.len() > 4 * 4_000_000 {
            rasterise_zero_len_dots(&batches, self.dots_rgb, w, h, &mut self.pixels);
            return;
        }
        let grid = self
            .grid
            .get_or_insert_with(|| DotSubpixelCanvas::new(w as usize, h as usize));
        if !grid.splat_batches(&batches, self.dots_rgb) {
            grid.resolve_onto(&mut self.pixels);
            grid.clear();
            grid.splat_batches(&batches, self.dots_rgb);
        }
    }

    fn settle_dots(&mut self) {
        self.flush_dot_batches();
        if let Some(grid) = self.grid.as_mut().filter(|grid| !grid.is_empty()) {
            grid.resolve_onto(&mut self.pixels);
            grid.clear();
        }
    }

    fn push_dots(&mut self, st: &ReplayState<'r>, dots: Cow<'r, [(f32, f32)]>, radius_px: f64) {
        if radius_px > 4.0 {
            let clip = st.clip_rect;
            let [r, g, b] = st.stroke_rgb;
            let ctx = &mut self.vectors(clip).ctx;
            ctx.set_transform(st.ctm);
            ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(r, g, b, 255)));
            ctx.set_fill_rule(VelloFill::NonZero);
            let tolerance = 0.05 / max_scale_factor(st.ctm).max(1e-12);
            let mut elements = 0;
            for &(x, y) in dots.iter() {
                let circle =
                    Circle::new((f64::from(x), f64::from(y)), 0.5 * st.lw).to_path(tolerance);
                elements += circle.elements().len();
                ctx.fill_path(&circle);
            }
            self.charge(elements);
            return;
        }
        self.settle_splats();
        self.settle_vectors();
        if self.dots_rgb != st.stroke_rgb {
            self.flush_dot_batches();
            self.dots_rgb = st.stroke_rgb;
        }
        self.dots.push((dots, st.ctm, st.clip_rect, radius_px));
    }
}

fn path_ops<'a>(parts: &[&'a [FastPathOp]]) -> Cow<'a, [FastPathOp]> {
    match parts {
        [ops] => Cow::Borrowed(*ops),
        _ => Cow::Owned(parts.concat()),
    }
}

fn write_text_state(out: &mut Vec<u8>, st: &ReplayState<'_>) {
    use std::io::Write;
    if let Some((name, size)) = st.font {
        out.push(b'/');
        out.extend_from_slice(name);
        let _ = write!(out, " {size} Tf ");
    }
    for (param, op) in TEXT_PARAMS {
        let value = st.params[param as usize];
        if value != INITIAL_TEXT_PARAMS[param as usize] {
            let _ = write!(out, "{value} {op} ");
        }
    }
}

/// `(1 - covered) * under + covered * over`, in 255ths.
fn mix(under: &mut [u8], over: &[u8], covered: u8) {
    let k = u16::from(covered);
    for (u, &o) in under.iter_mut().zip(over) {
        *u = ((u16::from(*u) * (255 - k) + u16::from(o) * k + 127) / 255) as u8;
    }
}

impl<'r> Sink<'r> for Painter<'r, '_, '_> {
    fn lend(&mut self, st: &ReplayState<'r>, what: Lent<'_, 'r>) -> Option<()> {
        self.settle_dots();
        self.settle_splats();
        self.settle_vectors();
        let borrowed = st.borrowed.as_ref()?;
        let resources = self.page.resources();
        let mut program = Vec::new();
        let kind = match what {
            Lent::Object(raw) => {
                program.extend_from_slice(raw);
                let raw = raw.trim_ascii();
                let (name, op) = raw.split_at(raw.len() - 2);
                let name = Name::new(name.trim_ascii().strip_prefix(b"/")?)?;
                if op == b"sh" {
                    elements::shading_kind(resources, &name)?
                } else if self.graphs.is_graph(resources, name.as_ref()) {
                    Kind::Graph
                } else {
                    Kind::General
                }
            }
            Lent::Text(object) => {
                write_text_state(&mut program, st);
                program.extend_from_slice(object);
                Kind::General
            }
            Lent::Path { ops, paint } => {
                elements::write_path(&mut program, path_elements(ops));
                program.extend_from_slice(paint);
                if paint == b"S" {
                    Kind::General
                } else {
                    borrowed.fill_kind(resources)
                }
            }
        };
        if self.loans_clip != st.clip_rect || !self.loans.accepts(kind, borrowed.origin) {
            self.settle_loans();
        }
        self.loans_clip = st.clip_rect;
        self.loans.push(kind, borrowed, &st.style(), &program);
        (!self.declined).then_some(())
    }

    fn mask(&mut self, path: BezPath, even_odd: bool) -> Option<()> {
        self.settle_all();
        let mut ctx = SettledContext::new(self.width, self.height, VelloSettings::default());
        ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(255, 255, 255, 255)));
        ctx.set_fill_rule(if even_odd {
            VelloFill::EvenOdd
        } else {
            VelloFill::NonZero
        });
        ctx.fill_path(&path);
        ctx.flush();
        let mut shape = Pixmap::new(self.width, self.height);
        ctx.render(&mut shape, &mut hayro::vello_cpu::Resources::new());
        let coverage = shape.data().iter().map(|p| p.a).collect();
        self.masks.push((self.pixels.clone(), coverage));
        Some(())
    }

    fn unmask(&mut self) {
        self.settle_all();
        let Some((under, coverage)) = self.masks.pop() else {
            return;
        };
        for ((pixel, under), &covered) in self
            .pixels
            .chunks_exact_mut(4)
            .zip(under.chunks_exact(4))
            .zip(&coverage)
        {
            match covered {
                255 => {}
                0 => pixel.copy_from_slice(under),
                _ => mix(pixel, under, 255 - covered),
            }
        }
    }

    fn dots(&mut self, st: &ReplayState<'r>, dots: &'r [(f32, f32)], radius_px: f64) {
        self.settle_loans();
        self.push_dots(st, Cow::Borrowed(dots), radius_px);
    }

    fn dot(&mut self, st: &ReplayState<'r>, at: (f64, f64), radius_px: f64) {
        self.settle_loans();
        self.push_dots(st, Cow::Owned(vec![(at.0 as f32, at.1 as f32)]), radius_px);
    }

    fn splats(&mut self, splats: &'r [Splat], inherited: [u8; 3]) {
        self.settle_loans();
        self.settle_dots();
        self.splats.push((Cow::Borrowed(splats), inherited));
    }

    fn text(&mut self, st: &ReplayState<'r>, object: &'r [u8]) {
        self.settle_loans();
        self.settle_dots();
        self.settle_splats();
        if self.text_clip != st.clip_rect || self.text.len() >= Self::MAX_TEXT_BYTES {
            self.settle_text();
        }
        self.text_clip = st.clip_rect;

        // `{}` writes an `f64` in full and without an exponent, as PDF needs.
        use std::io::Write;
        let out = &mut self.text;
        let _ = write!(out, "q ");
        if st.user != Affine::IDENTITY {
            let [a, b, c, d, e, f] = st.user.as_coeffs();
            let _ = write!(out, "{a} {b} {c} {d} {e} {f} cm ");
        }
        let [r, g, b] = st.fill_rgb.map(|v| f64::from(v) / 255.);
        let _ = write!(out, "{r} {g} {b} rg ");
        write_text_state(out, st);
        out.extend_from_slice(object);
        out.extend_from_slice(b"\nQ\n");
    }

    fn fill(&mut self, st: &ReplayState<'r>, path: &[&'r [FastPathOp]], even_odd: bool) {
        self.settle_loans();
        let total: usize = path.iter().map(|ops| ops.len()).sum();
        if total == 0 {
            return;
        }
        if total <= 64 {
            // Most likely the first shape of a chunk in a long run of them,
            // which must not be broken for its sake.
            self.settle_dots();
            if deposit_contour(
                &path_ops(path),
                st.ctm,
                st.clip_rect,
                self.width,
                self.height,
                |pixel, coverage| self.add_splat(pixel, coverage, st.fill_rgb),
            ) {
                return;
            }
        }
        let [r, g, b] = st.fill_rgb;
        if total >= GIANT_PATH_SEGMENTS {
            // Keep a fine compound fill together across stream boundaries.
            // Sampling just a few rows can miss every horizontal hairline.
            // The mask or cropped patch must fit this fill's geometry budget.
            if total <= crate::winding::MAX_SEGMENTS
                && super::fine_contours(path_elements(path), st.ctm)
            {
                let ctx = &mut self.vectors(st.clip_rect).ctx;
                ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(r, g, b, 255)));
                if crate::winding::bounded_fill(
                    ctx,
                    path_elements(path),
                    st.ctm,
                    even_odd,
                    total * size_of::<FastPathOp>(),
                ) {
                    self.charge(total);
                    return;
                }
            }
            self.settle_dots();
            self.settle_splats();
            self.settle_vectors();
            let mut segs = Vec::with_capacity(total);
            flatten_fast_ops_slices_to_segments(path, st.ctm, &mut segs);
            rasterise_giant_path_scanline(
                &segs,
                [r, g, b].map(|v| f32::from(v) / 255.0),
                1.0,
                even_odd,
                st.clip_rect,
                self.width.into(),
                self.height.into(),
                &mut self.pixels,
            );
            return;
        }
        let mut bez = BezPath::with_capacity(total);
        bez.extend(path_elements(path));
        let ctx = &mut self.vectors(st.clip_rect).ctx;
        ctx.set_transform(st.ctm);
        ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(r, g, b, 255)));
        ctx.set_fill_rule(if even_odd {
            VelloFill::EvenOdd
        } else {
            VelloFill::NonZero
        });
        if !super::fine_fill(ctx, &bez, st.ctm, even_odd) {
            ctx.fill_path(&bez);
        }
        self.charge(bez.elements().len());
    }

    fn stroke(&mut self, st: &ReplayState<'r>, path: &[&'r [FastPathOp]]) {
        self.settle_loans();
        let scale = max_scale_factor(st.ctm).max(1e-12);
        let dev_w = st.lw * scale;
        let total: usize = path.iter().map(|ops| ops.len()).sum();
        // Worth a pass over the canvas for a long path only.
        if dev_w < THIN_LINE_PX
            && st.dash.is_empty()
            && st.clip_rect.is_none()
            && total >= self.pixels.len() / 1024
        {
            if let Some(coverage) = thin_line_coverage(path, st.ctm, st.lw, self.width, self.height)
            {
                self.settle_dots();
                self.settle_splats();
                self.settle_vectors();
                self.tint(&coverage, st.stroke_rgb);
                return;
            }
        }
        if dev_w < MIN_STROKE_PX {
            return;
        }
        if total == 2 && st.cap == Cap::Round && st.dash.is_empty() && dev_w < SMALL_SHAPE_PX {
            if let Some((bbox, ink)) = tiny_round_line(&path_ops(path), st.ctm, st.clip_rect, dev_w)
            {
                self.settle_dots();
                deposit(bbox, ink, self.width, self.height, |pixel, coverage| {
                    self.add_splat(pixel, coverage, st.stroke_rgb);
                });
                return;
            }
        }
        // A pen thinner than a pixel is drawn a pixel wide and as much lighter.
        let mut alpha = dev_w.min(1.0);
        let width = if dev_w < 1.0 { 1.0 / scale } else { st.lw };
        let mut dash = st.dash.as_slice();
        if let Some(duty) = subpixel_dash_alpha(dash, scale) {
            alpha *= (duty + gap_cap_alpha(dash, st.cap, st.lw)).min(1.0);
            dash = &[];
        }
        let alpha = (255.0 * alpha).round() as u8;
        if alpha == 0 {
            return;
        }

        let mut stroke = Stroke::new(width)
            .with_caps(st.cap)
            .with_join(st.join)
            .with_miter_limit(st.miter);
        if !dash.is_empty() {
            stroke = stroke.with_dashes(st.dash_phase, dash.to_vec());
        }
        let [r, g, b] = st.stroke_rgb;
        let ctx = &mut self.vectors(st.clip_rect).ctx;
        ctx.set_transform(st.ctm);
        ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(r, g, b, alpha)));
        ctx.set_stroke(stroke);

        // Hand over long paths a batch of subpaths at a time.
        const BATCH: usize = 1024;
        let mut bez = BezPath::new();
        let mut drawn = 0;
        for el in path_elements(path) {
            if matches!(el, PathEl::MoveTo(_)) && bez.elements().len() >= BATCH {
                drawn += bez.elements().len();
                super::polygons::stroke(ctx, &bez);
                bez.truncate(0);
            }
            bez.push(el);
        }
        drawn += bez.elements().len();
        super::polygons::stroke(ctx, &bez);
        self.charge(drawn);
    }
}

/// Lines thinner than this many pixels cannot tint an 8-bit channel.
const MIN_STROKE_PX: f64 = 1. / 510.;
/// Lines thinner than this many pixels can be taken for their centres.
const THIN_LINE_PX: f64 = 0.15;

/// Pipelined streaming decompression (`parallel_deflate` / `zlib-rs`) +
/// parallel `rayon` chunk parsing for massive Flate vector/text pages
/// (`>= 8 MiB` total compressed, single `/Contents` stream or `/Contents [s1 s2 ...]`,
/// pure vector/text with no XObjects/Shadings/Patterns).
///
/// Marks are painted exactly in stream order: text, tiny shapes, vectors and
/// dots each lie over what came before them, under the clip and transform in
/// force at that point.
///
/// Supports `v`/`y` cubic Béziers, `[arr] phase d` dashes, `q`/`Q`/`cm`,
/// axis-aligned rect `W n`/`W* n`, giant filled paths (exact analytical scanline
/// rasteriser), and zero-length round-cap dot clouds (4×4 supersampled bitmask),
/// enforcing `MAX_PARALLEL_FLATE_BYTES` and the compression-ratio bomb
/// guard atomically on the fly.
pub(super) fn render(
    page: &Page<'_>,
    parts: &[Part<'_>],
    settings: &InterpreterSettings,
    base_transform: Affine,
    width: u32,
    height: u32,
) -> Result<Option<Raster>> {
    if width == 0 || height == 0 {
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

    // Querying Rayon can initialise its global pool. Ordinary pages below
    // the size threshold should not pay for threads that will never run.
    if rayon::current_num_threads() < 2 {
        return Ok(None);
    }

    let (Ok(w_u16), Ok(h_u16)) = (u16::try_from(width), u16::try_from(height)) else {
        return Ok(None);
    };

    let mut facts = PageFacts::states_of(page);
    let mut first_wave = None;

    // Fast O(16 KiB) prefix pre-check before launching multi-threaded parallel
    // inflate: if the start of stream 0 already uses an unmodelled operator or
    // a non-axis-aligned/curved clip (`W n` / `W* n`), decline in < 0.1 ms
    // instead of decompressing tens of megabytes only to bail at replay time.
    {
        let Part {
            data: first_raw,
            flate: first_is_flate,
        } = &parts[0];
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
                let Some(hint) = PageChunkParser::new(base_transform, w_u16, h_u16, &facts)
                    .probe(&prefix_buf[..probe_end])
                else {
                    return Ok(None);
                };
                first_wave = Some(hint);
            }
        }
    }

    facts.measure_fonts(page, settings);
    let mut parser = PageChunkParser::new(base_transform, w_u16, h_u16, &facts);
    parser.first_wave = first_wave;
    let Some(results) = parse_streams(parser, parts, MAX_PARALLEL_FLATE_BYTES)? else {
        return Ok(None);
    };
    let chunks: Vec<_> = results.iter().collect();
    if chunks.is_empty() {
        return Ok(None);
    }
    let raster = paint(page, base_transform, w_u16, h_u16, &chunks, settings);
    // Freeing hundreds of megabytes takes long enough to be worth sharing.
    results.into_par_iter().for_each(drop);
    Ok(raster)
}

const CHUNK_BYTES: usize = 2 * 1024 * 1024;

/// Small streams and streams unsuitable for parallel inflate share a bounded
/// buffer. Split only at operator boundaries and retain any incomplete tail.
fn parse_buffer(
    parser: &mut PageChunkParser<'_>,
    bytes: &mut Vec<u8>,
    end: bool,
    output: &mut Vec<MassiveChunkOut>,
) -> Option<()> {
    if bytes.is_empty() {
        return Some(());
    }
    let mut jobs = Vec::new();
    let mut rest = bytes.as_slice();
    while rest.len() > CHUNK_BYTES {
        let size = find_safe_pdf_op_split(&rest[..CHUNK_BYTES]).filter(|&n| n > 0)?;
        jobs.push(&rest[..size]);
        rest = &rest[size..];
    }
    if end && !rest.is_empty() {
        jobs.push(rest);
        rest = &[];
    }
    output.extend(crate::parallel_deflate::parse_wave(
        parser,
        &jobs,
        |_, job, parser, state| parser.parse(job, state),
    )?);
    let consumed = bytes.len() - rest.len();
    bytes.drain(..consumed);
    Some(())
}

/// Decode at most one window per worker ahead of the parser. This keeps
/// documents made of many small streams parallel and bounds read-ahead even
/// when those streams have unusually large expansion ratios.
struct FlateWindow {
    state: flate2::Decompress,
    bytes: Vec<u8>,
    done: bool,
}

impl FlateWindow {
    fn start(data: &[u8]) -> Option<Self> {
        let mut input = Self {
            state: flate2::Decompress::new(true),
            bytes: Vec::with_capacity(256 * 1024),
            done: false,
        };
        input.read(data)?;
        Some(input)
    }

    fn read(&mut self, data: &[u8]) -> Option<()> {
        let pos = self.state.total_in();
        self.bytes.clear();
        let status = self
            .state
            .decompress_vec(
                &data[pos as usize..],
                &mut self.bytes,
                flate2::FlushDecompress::None,
            )
            .ok()?;
        self.done = status == flate2::Status::StreamEnd;
        // A truncated stream is not a successful decode of its prefix.
        (self.done || !self.bytes.is_empty() || self.state.total_in() > pos).then_some(())
    }
}

/// A page's Contents array is one program. Decode its members in order, using
/// all workers within a wave. In particular q, cm, text settings, clips and
/// the current pen survive changes of stream, even when the filter changes.
fn parse_streams(
    mut parser: PageChunkParser<'_>,
    streams: &[Part<'_>],
    mut remaining: u64,
) -> Result<Option<Vec<MassiveChunkOut>>> {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    let overflow =
        || ReaderError::Pdf("compressed stream exceeds safe decompressed size limit".into());
    let workers = rayon::current_num_threads().clamp(2, 12);
    let wave_bytes = CHUNK_BYTES * workers;
    let mut pending = Vec::new();
    let mut output = Vec::new();
    let ahead = streams.chunks(workers).flat_map(|batch| {
        batch
            .par_iter()
            .map(|Part { data: raw, flate }| {
                let first = if *flate && raw.len() < MIN_PIPELINED_FLATE_BYTES {
                    Some(FlateWindow::start(raw)?)
                } else {
                    None
                };
                Some((raw.as_ref(), *flate, first))
            })
            .collect::<Vec<_>>()
    });
    for (index, member) in ahead.enumerate() {
        let Some((raw, flate, first)) = member else {
            return Ok(None);
        };
        if index > 0 {
            remaining = remaining.checked_sub(1).ok_or_else(overflow)?;
            if !pending.is_empty() {
                pending.push(b' ');
            }
        }
        let mut limit = if flate {
            effective_flate_stream_limit(raw.len(), remaining)
        } else {
            remaining
        };
        if flate && raw.len() >= MIN_PIPELINED_FLATE_BYTES {
            if parse_buffer(&mut parser, &mut pending, true, &mut output).is_none() {
                return Ok(None);
            }
            // A speculative split can fail after earlier waves were parsed.
            // Commit its state and byte count only on a complete decode.
            let mut trial = parser.clone();
            let written = AtomicU64::new(0);
            let budget_exceeded = AtomicBool::new(false);
            let declined = AtomicBool::new(false);
            match crate::parallel_deflate::parallel_inflate_zlib_streaming(
                raw,
                limit,
                &written,
                &budget_exceeded,
                &declined,
                find_safe_pdf_op_split,
                &mut trial,
            ) {
                Ok(Some(chunks)) => {
                    remaining = remaining
                        .checked_sub(written.into_inner())
                        .ok_or_else(overflow)?;
                    parser = trial;
                    output.extend(chunks);
                    continue;
                }
                Err(()) => return Err(overflow()),
                Ok(None) if declined.load(Ordering::Relaxed) => return Ok(None),
                Ok(None) => {}
            }
        }

        let mut append = |data: &[u8]| -> Result<bool> {
            let count = data.len() as u64;
            limit = limit.checked_sub(count).ok_or_else(overflow)?;
            remaining -= count;
            for chunk in data.chunks(CHUNK_BYTES) {
                pending.extend_from_slice(chunk);
                if pending.len() >= wave_bytes
                    && parse_buffer(&mut parser, &mut pending, false, &mut output).is_none()
                {
                    return Ok(false);
                }
            }
            Ok(true)
        };
        if !flate {
            if !append(raw)? {
                return Ok(None);
            }
            continue;
        }
        let Some(mut input) = first.or_else(|| FlateWindow::start(raw)) else {
            return Ok(None);
        };
        loop {
            if !append(&input.bytes)? {
                return Ok(None);
            }
            if input.done {
                break;
            }
            if input.read(raw).is_none() {
                return Ok(None);
            }
        }
    }
    if parse_buffer(&mut parser, &mut pending, true, &mut output).is_none() {
        return Ok(None);
    }
    Ok(Some(output))
}

/// Paint parsed chunks, or decline before anything is drawn.
fn paint(
    page: &Page<'_>,
    base: Affine,
    width: u16,
    height: u16,
    chunks: &[&MassiveChunkOut],
    settings: &InterpreterSettings,
) -> Option<Raster> {
    let canvas = Rect::new(0., 0., width.into(), height.into());
    replay(chunks, base, canvas, &mut Rehearsal::default())?;
    let mut painter = Painter::new(page, base, width, height, settings);
    replay(chunks, base, canvas, &mut painter)?;
    painter.finish()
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

/// Keep the current point across chunks, including a leading `v` after
/// `h` or `re`. Both winding sweeps can replay without materializing the
/// expanded path. Only a rectangle produces more than one element.
fn path_elements<'p>(parts: &'p [&'p [FastPathOp]]) -> impl Iterator<Item = PathEl> + Clone + 'p {
    let mut ops = parts.iter().copied().flatten();
    let (mut cur, mut sub) = (Point::ZERO, Point::ZERO);
    let mut pending: Option<std::array::IntoIter<PathEl, 4>> = None;
    std::iter::from_fn(move || {
        if let Some(el) = pending.as_mut().and_then(Iterator::next) {
            return Some(el);
        }
        Some(match *ops.next()? {
            FastPathOp::MoveTo(x, y) => {
                cur = Point::new(x, y);
                sub = cur;
                PathEl::MoveTo(cur)
            }
            FastPathOp::LineTo(x, y) => {
                cur = Point::new(x, y);
                PathEl::LineTo(cur)
            }
            FastPathOp::CurveTo(x1, y1, x2, y2, x3, y3) => {
                cur = Point::new(x3, y3);
                PathEl::CurveTo(Point::new(x1, y1), Point::new(x2, y2), cur)
            }
            FastPathOp::CurveToV(x2, y2, x3, y3) => {
                let start = cur;
                cur = Point::new(x3, y3);
                PathEl::CurveTo(start, Point::new(x2, y2), cur)
            }
            FastPathOp::Rect(x, y, w, h) => {
                cur = Point::new(x, y);
                sub = cur;
                pending = Some(
                    [
                        PathEl::LineTo(Point::new(x + w, y)),
                        PathEl::LineTo(Point::new(x + w, y + h)),
                        PathEl::LineTo(Point::new(x, y + h)),
                        PathEl::ClosePath,
                    ]
                    .into_iter(),
                );
                PathEl::MoveTo(cur)
            }
            FastPathOp::Close => {
                cur = sub;
                PathEl::ClosePath
            }
        })
    })
}

/// A single closed point or a segment whose points all coincide is
/// degenerate. An open moveto alone never paints, even with round caps.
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
        return None;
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
/// A transparent layer of vector drawing. As a [`Device`] it takes glyph
/// outlines from the interpreter, and nothing else.
struct VectorLayer {
    ctx: SettledContext,
    width: u16,
    height: u16,
    outlines: HashMap<u128, Rc<BezPath>>,
    /// Consecutive glyphs of one colour, filled as a single path so that tens
    /// of thousands of small labels are not as many messages to the workers.
    /// It also rounds their coverage once instead of once each.
    batch: BezPath,
    batch_rgba: [u8; 4],
    batch_glyphs: usize,
    /// Path elements of the glyphs drawn, for the painter's accounts.
    glyph_elements: usize,
    /// Something was asked for that this layer does not draw.
    unsupported: bool,
}

impl VectorLayer {
    fn new(width: u16, height: u16) -> Self {
        Self {
            ctx: SettledContext::new(width, height, VelloSettings::default()),
            width,
            height,
            outlines: HashMap::new(),
            batch: BezPath::new(),
            batch_rgba: [0; 4],
            batch_glyphs: 0,
            glyph_elements: 0,
            unsupported: false,
        }
    }

    /// Composite the layer over opaque pixels and empty it. No clip may be
    /// left on it.
    fn composite_onto(&mut self, dst: &mut [u8]) {
        self.flush_glyphs();
        self.ctx.flush();
        let target = hayro::vello_cpu::PixmapMut::new(self.width, self.height, dst).unwrap();
        self.ctx.render_with(
            target,
            &mut hayro::vello_cpu::Resources::new(),
            hayro::vello_cpu::RasterizerSettings {
                target_init: hayro::vello_cpu::TargetInit::SrcOver,
                ..Default::default()
            },
        );
        self.ctx.reset();
    }

    fn flush_glyphs(&mut self) {
        if self.batch_glyphs > 0 {
            let [r, g, b, a] = self.batch_rgba;
            self.ctx.set_transform(Affine::IDENTITY);
            self.ctx
                .set_paint(PaintType::Solid(AlphaColor::from_rgba8(r, g, b, a)));
            self.ctx.set_fill_rule(VelloFill::NonZero);
            self.ctx.fill_path(&self.batch);
            self.batch.truncate(0);
            self.batch_glyphs = 0;
        }
    }
}

impl<'a> Device<'a> for VectorLayer {
    fn draw_glyph_run(
        &mut self,
        run: &GlyphRun<'_, 'a>,
        props: DrawProps<'a>,
        draw_mode: &DrawMode,
    ) {
        self.unsupported |= props.soft_mask.is_some() || props.blend_mode != BlendMode::Normal;
        let transform = props.transform;
        let paint = &props.paint;
        let selector = crate::pdf::glyph::Selector::new(run);
        for positioned in run.glyphs() {
            let glyph_transform = positioned.transform();
            let glyph: &Glyph<'a> = positioned;

            if matches!(draw_mode, DrawMode::Invisible) {
                continue;
            }
            let (Glyph::Outline(glyph), DrawMode::Fill(_), Paint::Color(color)) =
                (glyph, draw_mode, paint)
            else {
                self.unsupported = true;
                continue;
            };
            let rgba = color.to_rgba().to_rgba8();
            if rgba != self.batch_rgba || self.batch_glyphs >= 512 {
                self.flush_glyphs();
                self.batch_rgba = rgba;
            }
            let selected = selector.select(glyph);
            let outline = self
                .outlines
                .entry(selected.key())
                .or_insert_with(|| Rc::new(selected.outline()));
            let full = transform * glyph_transform;
            self.batch
                .extend(outline.elements().iter().map(|&el| full * el));
            self.batch_glyphs += 1;
            self.glyph_elements += outline.elements().len();
        }
    }

    fn push_clip_path(&mut self, clip_path: &ClipPath) {
        self.flush_glyphs();
        self.ctx.set_transform(Affine::IDENTITY);
        self.ctx.set_fill_rule(match clip_path.fill {
            FillRule::NonZero => VelloFill::NonZero,
            FillRule::EvenOdd => VelloFill::EvenOdd,
        });
        self.ctx.push_clip_path(&clip_path.path);
    }
    fn pop_clip(&mut self) {
        self.flush_glyphs();
        self.ctx.pop_clip();
    }

    fn draw_path(&mut self, _: &BezPath, _: DrawProps<'a>, _: &DrawMode) {
        self.unsupported = true;
    }
    fn draw_image(&mut self, _: InterpretImage<'a, '_>, _: ImageDrawProps<'a>) {
        self.unsupported = true;
    }
    fn push_transparency_group(
        &mut self,
        _: f32,
        _: Option<SoftMask<'a>>,
        _: BlendMode,
        _: bool,
        _: bool,
    ) {
        self.unsupported = true;
    }
    fn pop_transparency_group(&mut self) {}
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

    #[test]
    fn massive_chunk_parser_supports_vy_dashes_clips_dots_and_declines_unknown() {
        let valid = b"q 0 0 100 100 re W n 1 0 0 RG [10 5] 2 d 4 w 1 J \
                      10 10 m 50 10 50 10 v 50 10 50 50 y S \
                      25 25 m 25 25 l S \
                      0 J 30 30 m 30 30 l S Q";
        let res = parse_massive_chunk_parallel(
            valid,
            ChunkState::new(Affine::IDENTITY),
            100,
            100,
            &PageFacts::default(),
        );
        assert!(res.ok);
        // First zero-length stroke (1 J) recorded; second (0 J) skipped in O(0) bytes.
        assert_eq!(res.zero_dots, vec![(25.0, 25.0)]);

        // Unmodelled operator must decline (`ok == false`), never silently drop.
        let bad = b"0 0 10 10 re f /Im0 Paint";
        let res_bad = parse_massive_chunk_parallel(
            bad,
            ChunkState::new(Affine::IDENTITY),
            100,
            100,
            &PageFacts::default(),
        );
        assert!(!res_bad.ok);
    }

    #[test]
    fn overlapping_dot_batches_resolve_each_pixel_once_and_clear() {
        let mut grid = DotSubpixelCanvas::new(10, 10);
        // Enough marks for several workers to cover the same four samples.
        let repeated = vec![(5.5, 5.5); 65_536];
        let mut rgba = vec![255; 10 * 10 * 4];
        assert!(grid.splat_batches(&[(&repeated, Affine::IDENTITY, None, 0.25)], [255, 0, 0]));
        assert_eq!(grid.touched, [55]);
        grid.resolve_onto(&mut rgba);
        assert_eq!(&rgba[220..224], &[255, 191, 191, 255]);
        grid.clear();
        assert!(grid.touched.is_empty());
        assert!(grid.splat_batches(
            &[(&[(2.5, 2.5)], Affine::IDENTITY, None, 0.25)],
            [0, 0, 255]
        ));
        grid.resolve_onto(&mut rgba);
        assert_eq!(&rgba[220..224], &[255, 191, 191, 255]);
        assert_eq!(&rgba[88..92], &[191, 191, 255, 255]);
    }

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

    /// One page of 100 by 100 units over a standard font.
    fn page_of(resources: &str) -> hayro::hayro_syntax::Pdf {
        let source = format!(
            "%PDF-1.7\n\
             1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n\
             2 0 obj << /Type /Pages /Count 1 /Kids [3 0 R] >> endobj\n\
             3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100]\n\
             /Resources << /Font << /F 4 0 R >> {resources} >> >> endobj\n\
             4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n\
             trailer << /Root 1 0 R >>\n"
        );
        hayro::hayro_syntax::Pdf::new(source.into_bytes()).expect("a readable document")
    }

    const SIDE: u16 = 200;

    /// Draw `parts` as the consecutive chunks of one content stream.
    fn draw_with(resources: &str, parts: &[&str]) -> Option<Vec<u8>> {
        let pdf = page_of(resources);
        let page = &pdf.pages()[0];
        let base = Affine::new([2., 0., 0., -2., 0., 200.]);
        let mut facts = PageFacts::states_of(page);
        facts.measure_fonts(page, &crate::fonts::settings());
        assert!(facts.fonts.contains_key(b"F".as_slice()));
        let chunks: Vec<_> = parts
            .iter()
            .map(|part| {
                parse_massive_chunk_parallel(
                    part.as_bytes(),
                    ChunkState::new(base),
                    SIDE,
                    SIDE,
                    &facts,
                )
            })
            .collect();
        if chunks.iter().any(|chunk| !chunk.ok) {
            return None;
        }
        let chunks: Vec<_> = chunks.iter().collect();
        paint(page, base, SIDE, SIDE, &chunks, &crate::fonts::settings()).map(|raster| raster.rgba)
    }

    fn draw(parts: &[&str]) -> Vec<u8> {
        draw_with("", parts).expect("a page this path draws")
    }

    /// The pixel over a point of the page.
    fn at(rgba: &[u8], x: f64, y: f64) -> [u8; 3] {
        let i = ((200. - 2. * y) as usize * usize::from(SIDE) + (2. * x) as usize) * 4;
        [rgba[i], rgba[i + 1], rgba[i + 2]]
    }

    /// Total darkness of the page, in fully black pixels.
    fn ink(rgba: &[u8]) -> f64 {
        rgba.chunks_exact(4)
            .map(|px| 1. - f64::from(px[1]) / 255.)
            .sum()
    }

    fn furthest(a: &[u8], b: &[u8]) -> u8 {
        a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).max().unwrap()
    }

    /// Enough tiny squares over [10, 40] x [10, 40] to be a layer of their own.
    fn specks(rgb: &str) -> String {
        let mut content = format!("{rgb} rg 1 1 1 1 re f\n");
        for i in 0..120 {
            for j in 0..120 {
                let (x, y) = (10. + f64::from(i) * 0.25, 10. + f64::from(j) * 0.25);
                content.push_str(&format!("{x} {y} .25 .25 re f\n"));
            }
        }
        content
    }

    const WHITE: [u8; 3] = [255; 3];

    #[test]
    fn crossing_screens_use_one_fill_across_chunks_and_around_a_curve() {
        for count in [512, 21_000] {
            // At two device pixels per point, these pitches span a quarter
            // of each pixel in both directions. Negative widths reverse
            // one family, so both fill rules must remove the intersection.
            let mut vertical = String::new();
            let mut horizontal = String::new();
            for i in 0..count {
                let t = 4 * i;
                vertical.push_str(&format!("{t} 0 1 2048 re "));
                horizontal.push_str(&format!("2048 {t} -2048 1 re "));
            }
            for rule in ["f", "f*"] {
                let image = draw(&[
                    "q 0 0 6 8 re W n .00390625 0 0 .00390625 0 0 cm",
                    &vertical,
                    "2500 0 m 3600 0 3600 2048 2500 2048 c h",
                    &horizontal,
                    rule,
                    "Q 0 0 1 rg 20 20 3 3 re f",
                ]);
                let p = at(&image, 3., 3.);
                assert!(p[0].abs_diff(159) <= 1, "{count} {rule} {p:?}");
                assert_eq!(at(&image, 7., 3.), WHITE);
                assert_eq!(at(&image, 21., 21.), [0, 0, 255]);
            }
        }
    }

    #[test]
    fn the_start_and_end_of_a_cubic_can_be_the_same_in_a_long_fill() {
        let path = [
            FastPathOp::MoveTo(0., 0.),
            FastPathOp::CurveTo(0., 8., 8., 0., 0., 0.),
        ];
        let mut segments = Vec::new();
        flatten_fast_ops_slices_to_segments(
            &[&path[..1], &path[1..]],
            Affine::IDENTITY,
            &mut segments,
        );
        assert!(segments.len() > 3);
    }

    #[test]
    fn iso_close_and_stroke_applies_to_the_path_in_the_previous_chunk() {
        let path = "2 w 10 10 m 70 10 l 70 70 l";
        let split = draw(&[path, "s"]);
        let closed = draw(&[&format!("{path} h S")]);
        assert_eq!(at(&closed, 40., 40.), [0; 3]);
        assert_eq!(furthest(&split, &closed), 0);
    }

    #[test]
    fn iso_open_moveto_is_not_a_degenerate_stroked_segment() {
        let page = draw(&["1 J 5 w 10 50 m S 30 50 m S 50 50 m h S 70 50 m 70 50 l S"]);
        for x in [10., 30.] {
            assert_eq!(at(&page, x, 50.), WHITE);
        }
        for x in [50., 70.] {
            assert_eq!(at(&page, x, 50.), [0; 3]);
        }
    }

    #[test]
    fn iso_pending_clip_precedes_tiny_marks_in_the_next_chunk() {
        for clip in ["W", "W*"] {
            let setup = format!("q 0 0 10 10 re {clip}");
            let body = "n 40 40 .25 .25 re f Q 60 60 .25 .25 re f";
            let split = draw(&[&setup, body]);
            assert_eq!(at(&split, 40.125, 40.125), WHITE, "{clip}");
            assert_ne!(
                at(&split, 60.125, 60.125),
                WHITE,
                "Q should restore the clip"
            );
            assert_eq!(furthest(&split, &draw(&[&format!("{setup} {body}")])), 0);
        }
    }

    #[test]
    fn iso_incomplete_chunk_operands_cannot_change_the_color_space() {
        let setup = "/DeviceRGB cs 1 0";
        // If a caller forces a chunk break within this operation, either
        // retain all three components or defer to the streaming interpreter.
        let tail = "0 scn 10 10 40 40 re f";
        let whole = draw(&[&format!("{setup} {tail}")]);
        assert_eq!(at(&whole, 30., 30.), [255, 0, 0]);
        if let Some(split) = draw_with("", &[setup, tail]) {
            assert_eq!(furthest(&split, &whole), 0);
        }
    }

    #[test]
    fn iso_a_clip_that_is_not_a_rectangle_keeps_its_shape() {
        // Walking two edges of a rectangle twice encloses no area.
        // A loop with coincident endpoints can enclose considerable area.
        for (path, inside, outside) in [
            ("0 0 m 100 0 l 0 0 l 0 100 l h", None, (25., 25.)),
            (
                "0 0 m 100 0 l 100 100 l h 0 100 l h",
                Some((75., 25.)),
                (25., 75.),
            ),
            (
                "0 0 m 100 0 l 100 100 l 0 100 l 90 80 50 10 0 100 c h",
                Some((90., 10.)),
                (39., 69.),
            ),
        ] {
            let source = format!("q {path} W* n 0 0 100 100 re f Q 0 0 5 5 re f");
            let whole = draw(&[&source]);
            if let Some((x, y)) = inside {
                assert_eq!(at(&whole, x, y), [0; 3], "{path}");
            }
            assert_eq!(at(&whole, outside.0, outside.1), WHITE, "{path}");
            assert_eq!(at(&whole, 2., 2.), [0; 3], "Q restores the clip: {path}");
        }
    }

    #[test]
    fn lent_elements_keep_their_order_and_state_across_chunks() {
        let resources = "/ExtGState << /Half << /ca .5 >> >> \
            /Shading << /Ramp << /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 100 0] \
              /Function << /FunctionType 2 /Domain [0 1] /C0 [0 0 1] /C1 [0 0 1] /N 1 >> >> >> \
            /ColorSpace << /Tint [/Separation /Ink /DeviceRGB << /FunctionType 2 /Domain [0 1] \
              /C0 [1 1 1] /C1 [0 1 0] /N 1 >>] >>";
        // Under the marks, among them with a clip of its own, and over them.
        let parts = [
            "1 1 0 rg 0 0 100 100 re f q 50 50 m 90 50 l 90 90 l h W n".to_owned(),
            format!(
                "/Ramp sh Q 1 0 0 rg 10 10 30 30 re f {} q /Half gs",
                specks("1 0 0")
            ),
            "0 g 20 20 10 10 re f 60 20 .2 .2 re f".to_owned(),
            "Q q /Tint cs 1 scn 45 5 10 10 re f".to_owned(),
            "0 0 5 5 re f Q 0 0 1 rg 95 95 5 5 re f".to_owned(),
        ];
        let parts: Vec<_> = parts.iter().map(String::as_str).collect();
        let split = draw_with(resources, &parts);
        // The state a chunk starts in is known only once it has been read.
        assert!(split.is_none());
        let whole = draw_with(resources, &[&parts.join("\n")]).unwrap();
        for ((x, y), rgb, what) in [
            ((85., 60.), [0, 0, 255], "a clipped gradient"),
            ((60., 80.), [255, 255, 0], "outside its clip"),
            ((15., 15.), [255, 0, 0], "the marks"),
            ((25., 25.), [128, 0, 0], "translucent, over the marks"),
            ((50., 10.), [0, 255, 0], "a tint"),
            ((2., 2.), [0, 255, 0], "the same tint, later"),
            ((97., 97.), [0, 0, 255], "a device colour after it"),
        ] {
            let got = at(&whole, x, y);
            assert!(
                got.iter()
                    .zip(rgb)
                    .all(|(a, b): (&u8, u8)| a.abs_diff(b) <= 2),
                "{what}: {got:?}"
            );
        }
        let retried = draw_with_resources_and_retries(resources, &parts);
        assert!(furthest(&retried, &whole) <= 1);
    }

    #[test]
    fn iso_comments_continue_until_an_actual_line_break() {
        // Our /Contents separator is a space. A decoder boundary by itself
        // must never end a comment and enable the following instructions.
        let start = "% annotation";
        let end = "1 0 0 rg 10 10 40 40 re f\n0 0 10 10 re f";
        let whole = draw(&[&format!("{start} {end}")]);
        assert_eq!(at(&whole, 25., 25.), WHITE);
        if let Some(split) = draw_with("", &[start, end]) {
            assert_eq!(furthest(&split, &whole), 0);
        }
    }

    #[test]
    fn iso_graphics_stack_must_balance_over_the_complete_page() {
        assert!(draw_with("", &["q", "q 0 0 10 10 re f Q", "Q"]).is_some());
        for tail in [
            "q",
            "Q",
            "1 0 m",
            "4 5 6 7 re W",
            "1 2",
            "/DeviceRGB",
            "[2 3]",
        ] {
            assert!(draw_with("", &["4 5 6 7 re f", tail]).is_none(), "{tail}");
        }
    }

    #[test]
    fn marks_of_every_kind_are_painted_in_stream_order() {
        // Specks, a box over half of them, specks over part of the box, dots
        // over those, and a letter on top.
        let first = specks("0 0 1");
        let second = "0 1 0 rg 25 5 40 40 re f\n";
        let third = specks("1 0 0");
        let last = "1 J 0 0 0 RG 3 w 0 0 m 0 0 l S 30 30 m 30 30 l S\n\
                    1 1 0 rg BT /F 40 Tf 12 12 Td (I) Tj ET\n";
        let page = draw(&[&first, second]);
        // Four quarters of a pixel, each over the last, leave (3/4)^4 of the
        // page showing.
        assert_eq!(at(&page, 20., 20.), [81, 81, 255], "specks beside the box");
        assert_eq!(at(&page, 35., 35.), [0, 255, 0], "the box over the specks");
        let page = draw(&[&first, second, &third, last]);
        assert_eq!(at(&page, 35., 35.), [174, 81, 0], "specks over the box");
        assert_eq!(at(&page, 50., 35.), [0, 255, 0], "the box alone");
        assert_eq!(at(&page, 30., 30.), [0, 0, 0], "a dot over the specks");
        assert_eq!(at(&page, 17.5, 25.), [255, 255, 0], "a letter over it all");
        // Where the page is cut must not matter.
        let whole = [first.as_str(), second, &third, last].concat();
        assert!(furthest(&page, &draw(&[&whole])) <= 1);
    }

    #[test]
    fn a_few_marks_and_many_are_the_same_paint() {
        // The same specks, whether they go through the vector layer in short
        // runs or are composited as one.
        let many = specks("0 0 1");
        let few: String = many
            .lines()
            .enumerate()
            .map(|(i, line)| match i % 500 {
                0 => format!("{line}\n1 0 0 rg 80 80 5 5 re f 0 0 1 rg\n"),
                _ => format!("{line}\n"),
            })
            .collect();
        let (a, b) = (draw(&[&many]), draw(&[&few]));
        for (x, y) in [(12., 12.), (25., 25.), (39., 39.), (60., 60.)] {
            let (a, b) = (at(&a, x, y), at(&b, x, y));
            assert!(furthest(&a, &b) <= 1, "{a:?} {b:?}");
        }
    }

    #[test]
    fn text_is_clipped_and_placed_where_it_was_shown() {
        // The clip and the transform hold for the text between them only.
        let page = draw(&[
            "BT /F 40 Tf ET q 0 0 50 100 re W n q 1 0 0 1 0 20 cm 1 0 0 rg",
            " BT 10 0 Td (HHH) Tj ET Q Q",
            " 0 0 1 rg BT 60 60 Td (HH) Tj ET",
        ]);
        assert_eq!(at(&page, 14.5, 25.), [255, 0, 0], "inside the clip");
        for x in 51..100 {
            assert_eq!(at(&page, f64::from(x), 34.), WHITE, "outside it, {x}");
        }
        assert_eq!(at(&page, 64.5, 65.), [0, 0, 255], "after it");
        // Text under paint that follows it.
        let page = draw(&["0 g BT /F 40 Tf 10 20 Td (H) Tj ET 1 0 0 rg 0 0 50 100 re f"]);
        assert_eq!(at(&page, 14.5, 25.), [255, 0, 0]);
    }

    #[test]
    fn text_settings_outlive_the_text_object() {
        let full = |state: &str| format!("0 g BT {state} 10 50 Td (HI) Tj T* (IH) Tj ET\n");
        let expected = draw(&[&full("/F 20 Tf 2 Tc 80 Tz 15 TL 1 Ts")]);
        assert!(ink(&expected) > 100.);
        let set = "BT /F 20 Tf 2 Tc 80 Tz 15 TL 1 Ts ET\n";
        let used = full("");
        for parts in [
            &[set, &used] as &[&str],
            &["/F 20 Tf 2 Tc 80 Tz 15 TL 1 Ts\n", &used],
            &[set, "q BT /F 3 Tf 0 Tc ET Q\n", &used],
            &[&[set, &used].concat()],
        ] {
            assert!(expected == draw(parts), "{parts:?}");
        }
        // A colour set inside a text object holds after it, too.
        let page = draw(&["BT 1 0 0 rg /F 1 Tf ET", " 10 10 30 30 re f"]);
        assert_eq!(at(&page, 20., 20.), [255, 0, 0]);
    }

    #[test]
    fn unreadably_small_text_still_leaves_its_ink() {
        // 0.2 units is 0.4 pixels.
        let line = |show: &str| {
            let mut content = String::from("0 g\n");
            for i in 0..60 {
                let y = 10.1 + f64::from(i);
                content.push_str(&format!("BT /F .2 Tf 10.03 {y} Td {show} ET\n"));
            }
            content
        };
        let text = "Haced Haced Haced Haced Haced Haced";
        let small = draw(&[&line(&format!("({text}) Tj"))]);
        // One line of it at ten times the size has a hundred times the ink.
        let large = draw(&[&format!("0 g BT /F 2 Tf 10 50 Td ({text}) Tj ET")]);
        let (small_ink, large_ink) = (ink(&small), 0.6 * ink(&large));
        assert!(
            (small_ink / large_ink - 1.).abs() < 0.05,
            "{small_ink} {large_ink}"
        );
        // Every way of writing the same string is the same string.
        for show in [
            "(Haced \\110ac\\145d Haced H\\\nac\\145d Haced Haced) Tj".to_string(),
            format!(
                "<{}> Tj",
                text.bytes()
                    .map(|b| format!("{b:02X} "))
                    .collect::<String>()
            ),
            format!("[(Haced Haced) 0 ({})] TJ", &text[11..]),
            format!("12 TL 0 12 Td ({text}) '"),
            format!("0 12 Td 12 TL 0 0 ({text}) \""),
        ] {
            let other = draw(&[&line(&show)]);
            assert!(furthest(&small, &other) <= 1, "{show}");
        }
        // The interpreter places it alike: `Q` hides the state from the
        // parser, which then leaves the text to it. Vello rounds the coverage of
        // outlines this small down, by a sixth of the ink here.
        let interpreted = draw(&[&format!("q Q {}", line(&format!("({text}) Tj")))]);
        let ratio = ink(&interpreted) / small_ink;
        assert!((0.75..1.1).contains(&ratio), "{ratio}");
        let spaced = "/F .2 Tf 1 Tc 2 Tw 50 Tz [(a b) -5000 (c)] TJ";
        let (a, b) = (line(spaced), format!("q Q {}", line(spaced)));
        let (a, b) = (draw(&[&a]), draw(&[&b]));
        // Mean and spread of the ink across the page, in pixels.
        let across = |page: &[u8]| {
            let (mut sum, mut mean, mut square) = (0., 0., 0.);
            for (i, px) in page.chunks_exact(4).enumerate() {
                let (x, v) = ((i % 200) as f64, 1. - f64::from(px[1]) / 255.);
                sum += v;
                mean += x * v;
                square += x * x * v;
            }
            (mean / sum, (square / sum - (mean / sum).powi(2)).sqrt())
        };
        let ((mean_a, spread_a), (mean_b, spread_b)) = (across(&a), across(&b));
        assert!((mean_a - mean_b).abs() < 0.3, "{mean_a} {mean_b}");
        assert!((spread_a - spread_b).abs() < 0.3, "{spread_a} {spread_b}");
        assert!(spread_a > 1., "{spread_a}");
    }

    fn draw_with_resources_and_retries(resources: &str, parts: &[&str]) -> Vec<u8> {
        retry(resources, parts).0
    }

    fn draw_with_retries(parts: &[&str]) -> (Vec<u8>, Vec<usize>) {
        retry("", parts)
    }

    fn retry(resources: &str, parts: &[&str]) -> (Vec<u8>, Vec<usize>) {
        let pdf = page_of(resources);
        let page = &pdf.pages()[0];
        let base = Affine::new([2., 0., 0., -2., 0., 200.]);
        let mut facts = PageFacts::states_of(page);
        facts.measure_fonts(page, &crate::fonts::settings());
        let mut parser = PageChunkParser::new(base, SIDE, SIDE, &facts);
        let initial = parser.state();
        let mut corrected = Vec::new();
        let mut chunks = Vec::new();
        for (i, part) in parts.iter().enumerate() {
            let mut chunk = parser.parse(part.as_bytes(), initial).unwrap();
            if let Some(entry) = parser.advance(&chunk).unwrap() {
                corrected.push(i);
                chunk = parser.parse(part.as_bytes(), entry).unwrap();
            }
            chunks.push(chunk);
        }
        let chunks: Vec<_> = chunks.iter().collect();
        let raster = paint(page, base, SIDE, SIDE, &chunks, &crate::fonts::settings()).unwrap();
        (raster.rgba, corrected)
    }

    #[test]
    fn a_prefix_predicts_the_first_wave_but_never_overrides_real_page_state() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let parts = [
            "q .5 0 0 .5 26 32 cm 0 0 1 rg 0 0 80 80 re W n\n",
            "8 22 .3 .4 re f 4 8 .4 .2 re f\n",
            "12 18 .3 .5 re f 17 25 .4 .3 re f\n",
            "Q 1 0 0 rg\n",
            "40 60 .2 .3 re f 11 17 .3 .2 re f\n",
        ];
        let pdf = page_of("");
        let page = &pdf.pages()[0];
        let base = Affine::new([2., 0., 0., -2., 0., 200.]);
        let facts = PageFacts::states_of(page);
        let mut parser = PageChunkParser::new(base, SIDE, SIDE, &facts);
        parser.first_wave = parser.clone().probe(parts[0].as_bytes());
        let calls = [const { AtomicUsize::new(0) }; 5];
        let chunks = crate::parallel_deflate::parse_wave(
            &mut parser,
            &[0usize, 1, 2, 3, 4],
            |_, &i, p, state| {
                calls[i].fetch_add(1, Ordering::Relaxed);
                p.parse(parts[i].as_bytes(), state)
            },
        )
        .unwrap();
        let chunks: Vec<_> = chunks.iter().collect();
        let raster = paint(page, base, SIDE, SIDE, &chunks, &crate::fonts::settings()).unwrap();
        assert!(raster.rgba == draw(&[&parts.concat()]));
        assert_eq!(calls.map(AtomicUsize::into_inner), [1, 1, 1, 1, 2]);
    }

    #[test]
    fn retries_track_nested_transforms_and_persistent_text_settings() {
        let parts = [
            "q .5 0 0 .5 10 20 cm q 1 0 0 1 -1000 0 cm 3 Ts\n",
            // All of this ink is off page under the initial transform.
            "0 g BT /F .3 Tf 1020 10 Td (Hello) Tj ET\n",
            "Q 0 0 1 rg\n",
            "30 20 .5 .5 re f 58 20 .4 .4 re f\n",
            "Q 8 Ts 90 Tz\n",
            "BT /F .2 Tf 42 16 Td (Fine print) Tj ET\n",
        ];
        let (actual, corrected) = draw_with_retries(&parts);
        assert_eq!(corrected, [1, 3, 5]);
        let expected = draw(&[&parts.concat()]);
        assert!(ink(&expected) > 0.4);
        assert!(actual == expected);
    }

    #[test]
    fn rectangles_and_short_lines_respect_the_inherited_clip_and_pen() {
        let parts = [
            "q 10 10 20 20 re W n .15 w 1 J 1 0 0 RG 0 0 1 rg\n",
            "9 11 .25 .25 re f 11 11 .25 .25 re f 31 11 .25 .25 re f\n",
            "22.2 20.2 m 22.3 20.2 l S 24.2 20.2 m 24.3 20.2 l S\n",
            // A mark cut by the clip must still reach the vector rasterizer.
            "9.9 19.1 .4 .4 re f Q\n",
        ];
        let (actual, retried) = draw_with_retries(&parts);
        assert_eq!(retried, [1, 2]);
        assert_eq!(at(&actual, 9.1, 11.1), WHITE);
        assert_eq!(at(&actual, 31.1, 11.1), WHITE);
        assert_eq!(at(&actual, 11.1, 11.1), [191, 191, 255]);
        assert!(at(&actual, 10.1, 19.2)[0] < 255);
        let red = at(&actual, 24.2, 20.2);
        let area = 0.3 * 0.2 + std::f64::consts::PI * 0.15 * 0.15;
        assert_eq!(red, [255, (255. * (1. - area)).round() as u8, red[1]]);
        assert!(actual == draw(&[&parts.concat()]));
    }

    #[test]
    fn dense_and_sparse_marks_match_across_batches() {
        // Same ink in the first rows of a short or tall canvas. Include
        // inherited colours, overlap, an incomplete final tile and a second
        // layer so stale coverage from the first cannot go unnoticed.
        let pdf = page_of("");
        let marks: Vec<_> = (0u32..7_031)
            .map(|i| Splat {
                pixel: (i * 569) % (157 * 31),
                coverage: (1 + i % 7) as f32 / 8.,
                rgb: [20, 170, 95],
                inherited: i % 3 == 0,
            })
            .collect();
        let draw = |height| {
            let mut painter = Painter::new(
                &pdf.pages()[0],
                Affine::IDENTITY,
                157,
                height,
                &crate::fonts::settings(),
            );
            painter.splats(&marks[..2363], [170, 35, 21]);
            painter.splats(&marks[2363..], [59, 181, 79]);
            painter.settle_splats();
            painter.splats(&marks[..557], [30, 24, 195]);
            painter.finish().unwrap().rgba
        };
        let dense = draw(31);
        // Compare a partial canvas pass and a sparse, sorted pass.
        for height in [830, 5830] {
            let sparse = draw(height);
            assert!(dense == sparse[..dense.len()]);
            assert!(sparse[dense.len()..].iter().all(|&v| v == 255));
        }
    }

    #[test]
    fn replayed_cells_share_storage_without_reordering_their_ink() {
        // A clip inside the chunk leaves the following paths for replay.
        let content = format!(
            "q 0 0 50 50 re W n {} Q",
            "1 0 0 rg 20 20 .25 .25 re f 0 0 1 rg 20 20 .25 .25 re f\n".repeat(4096)
        );
        let pdf = page_of("");
        let page = &pdf.pages()[0];
        let base = Affine::new([2., 0., 0., -2., 0., 200.]);
        let chunk = parse_massive_chunk_parallel(
            content.as_bytes(),
            ChunkState::new(base),
            SIDE,
            SIDE,
            &PageFacts::default(),
        );
        let mut painter = Painter::new(page, base, SIDE, SIDE, &crate::fonts::settings());
        assert!(chunk.ok);
        replay(&[&chunk], base, painter.bounds(), &mut painter).unwrap();
        assert!(
            painter.splats.len() < 16,
            "{} separate runs",
            painter.splats.len()
        );
        let rgba = painter.finish().unwrap().rgba;
        assert_eq!(at(&rgba, 20.1, 20.1), [109, 0, 146]);
        assert_eq!(at(&rgba, 21., 21.), WHITE);
    }

    #[test]
    fn clipped_cells_and_rotated_single_pixel_marks_keep_their_ink() {
        let mut marks = Vec::new();
        for (transform, clip) in [
            (Affine::IDENTITY, Some(Rect::new(8.25, 7.25, 9., 8.))),
            (Affine::new([0.5, 0.5, -0.5, 0.5, 8., 0.]), None),
        ] {
            assert!(deposit_contour(
                &[FastPathOp::Rect(8., 7., 0.5, 0.5)],
                transform,
                clip,
                10,
                10,
                |pixel, coverage| marks.push((pixel, coverage)),
            ));
        }
        assert_eq!(marks, [(78, 0.0625), (78, 0.125)]);
    }

    #[test]
    fn orthogonal_cells_cover_their_actual_pixel_intersections() {
        let marks = [
            (0.03, 0.14, 0.27, 0.45),
            (1.75, 1.96, 0.7, -0.6),
            (-0.27, 0.87, 0.31, 0.17),
            (4.04, 2.99, -0.35, 0.61),
            (3.2, 3.21, -0.1, 0.),
            (0., 0., 1e-24, 1e-24),
        ];
        for m in [
            Affine::IDENTITY,
            Affine::new([-1., 0., 0., 1., 4., 0.]),
            Affine::new([0., 1., -1., 0., 4., 0.]),
            Affine::new([0., -1., 1., 0., 0., 4.]),
            Affine::new([1.1, 0., 0., -0.85, 0.125, 4.05]),
        ] {
            for &(x, y, w, h) in &marks {
                let rect = Rect::from_points(m * Point::new(x, y), m * Point::new(x + w, y + h));
                let mut pixels = [0f32; 16];
                assert!(deposit_contour(
                    &[FastPathOp::Rect(x, y, w, h)],
                    m,
                    None,
                    4,
                    4,
                    |i, v| {
                        assert!(v > 0.);
                        pixels[i as usize] += v;
                    }
                ));
                for (i, v) in pixels.into_iter().enumerate() {
                    let x = (i % 4) as f64;
                    let y = (i / 4) as f64;
                    let area = rect.intersect(Rect::new(x, y, x + 1., y + 1.)).area();
                    assert!((f64::from(v) - area).abs() < 1e-7, "{rect:?} at {i}");
                }
            }
        }
    }

    #[test]
    fn rotated_bounds_include_the_other_two_corners() {
        // The diagonal from the first corner to its opposite is outside
        // the viewport. The right corner of the diamond is well inside.
        let image = draw(&["q 1 1 -1 1 -1 10 cm 0 0 1 rg 0 0 .1 .1 re f 0 0 4 4 re f Q"]);
        assert_eq!(at(&image, 1., 14.), [0, 0, 255]);
    }

    #[test]
    fn empty_ink_and_hairlines_keep_their_semantics() {
        let label = "BT /F .2 Tf 12 33 Td (Hidden) Tj ET";
        let hidden = draw(&[&format!("3 Tr {label}")]);
        assert_eq!(ink(&hidden), 0.);
        assert!(ink(&draw(&[label])) > 0.);
        assert!(draw_with("", &["0 0 1 1 re f 0 w 1 1 m 50 50 l S"]).is_none());
    }

    #[test]
    fn a_chunk_parsed_on_a_false_assumption_is_declined() {
        let small = "0 g BT /F .2 Tf 10 10 Td (Haced) Tj ET\n";
        assert!(draw_with("", &["2 w\n", small]).is_some());
        for leak in [
            "3 Tc\n",
            "BT 50 Tz ET\n",
            "2 0 0 2 0 0 cm\n",
            "10 10 5 5 re W n\n",
        ] {
            assert!(draw_with("", &[leak, small]).is_none(), "{leak}");
        }
        // These leave nothing behind, or nothing that matters.
        for harmless in [
            "q 3 Tc Q\n",
            "q 2 0 0 2 0 0 cm 10 10 5 5 re W n Q\n",
            "14 TL\n",
            "-5 -5 200 200 re W n\n",
        ] {
            assert!(draw_with("", &[harmless, small]).is_some(), "{harmless}");
        }
    }

    #[test]
    fn inert_operators_are_accepted_and_optional_content_is_not() {
        let states = "/ExtGState << /Plain << /Type /ExtGState /ca 1 /SA true >>\
                      /Faint << /ca .5 >> >>\
                      /Properties << /P << /Type /OCG /Name (Layer) >> >>";
        let square = "0 g 10 10 30 30 re f BT /F 20 Tf 14 TL 50 50 Td (H) Tj T* ET\n";
        let plain = draw_with(states, &[square]).unwrap();
        for before in [
            "/Perceptual ri",
            "50 i",
            "/Span BMC EMC",
            "/Span << /ActualText (>> BDC) /MCID 3 >> BDC EMC",
            "/Span << /OCR true >> BDC EMC",
            "/Plain gs",
            "/Mark MP BX EX",
        ] {
            let page = draw_with(states, &[before, "\n", square]);
            assert!(page.as_ref() == Some(&plain), "{before}");
        }
        for before in [
            "/OC /P BDC EMC",
            "/Span /P BDC EMC",
            "/OC << /Type /OCG >> BDC EMC",
            "/Span << /OC 5 0 R >> BDC EMC",
            "/Span << /#4FC 5 0 R >> BDC EMC",
            "/Faint gs",
            "/Missing gs",
            "BT 1 Tr ET",
            "BT 7 Tr ET",
            "BT 0 0 5 5 re ET",
            "0 0 5 5 re q Q n",
        ] {
            assert!(
                draw_with(states, &[before, "\n", square]).is_none(),
                "{before}"
            );
        }
    }

    #[test]
    fn black_is_added_to_each_device_ink_in_fill_and_stroke() {
        let page = draw(&[
            "0.25 0.50 0.75 0.25 k 0.25 0.50 0.75 0.25 K\n",
            "5 5 10 10 re f 4 w 30 30 m 50 30 l S\n",
        ]);
        for (x, y) in [(10., 10.), (40., 30.)] {
            assert_eq!(at(&page, x, y), [128, 64, 0]);
        }
    }

    #[test]
    fn a_colour_space_holds_across_chunks() {
        let page = draw(&[
            "1 0 0 rg /DeviceGray cs 5 5 10 10 re f\n",
            "0.5 sc 50 50 10 10 re f\n",
        ]);
        assert_eq!(at(&page, 10., 10.), [0; 3], "the initial colour");
        assert_eq!(at(&page, 55., 55.), [128; 3]);
    }

    #[test]
    fn fine_dashes_have_the_ink_of_their_cycle() {
        // [.1] is .1 on and .1 off, whichever way it is written. Half a
        // device pixel to a cycle, drawn as a tint.
        let line = |dash: &str| format!("0 G 10 w {dash} 0 d 10 50 m 90 50 l S");
        let odd = draw(&[&line("[.1]")]);
        assert_eq!(at(&odd, 50., 50.), [127; 3]);
        assert!(odd == draw(&[&line("[.1 .1]")]));
        // One on, two off, three on and so round: [a b c] is a duty of a half.
        assert_eq!(at(&draw(&[&line("[.05 .02 .03]")]), 50., 50.), [127; 3]);
        // Projecting caps close gaps no longer than the pen is wide.
        let square = format!("2 J {}", line("[.1 .1]"));
        assert_eq!(at(&draw(&[&square]), 50., 50.), [0; 3]);
    }

    #[test]
    fn small_shapes_cover_exactly_the_pixels_they_touch() {
        let cover = |ops: &[FastPathOp]| {
            let mut cells = std::collections::BTreeMap::new();
            let small = deposit_contour(ops, Affine::IDENTITY, None, 10, 10, |pixel, coverage| {
                *cells.entry((pixel % 10, pixel / 10)).or_insert(0.) += coverage;
            });
            small.then_some(cells)
        };
        let close = |a: f32, b: f64| (f64::from(a) - b).abs() < 1e-6;
        // Astride the corner of four pixels.
        let square = cover(&[FastPathOp::Rect(1.75, 2.5, 0.5, 0.75)]).unwrap();
        assert_eq!(square.len(), 4);
        assert!(close(square[&(1, 2)], 0.25 * 0.5));
        assert!(close(square[&(2, 2)], 0.25 * 0.5));
        assert!(close(square[&(1, 3)], 0.25 * 0.25));
        assert!(close(square[&(2, 3)], 0.25 * 0.25));
        // A triangle cut by a pixel edge, either way round.
        let mut triangle = [
            FastPathOp::MoveTo(3.5, 3.1),
            FastPathOp::LineTo(4.5, 3.1),
            FastPathOp::LineTo(4.5, 3.9),
        ];
        triangle[0] = FastPathOp::MoveTo(3.6, 3.1);
        let a = cover(&triangle).unwrap();
        triangle.reverse();
        let FastPathOp::LineTo(x, y) = triangle[0] else {
            unreachable!()
        };
        let last = FastPathOp::LineTo(3.6, 3.1);
        let b = cover(&[FastPathOp::MoveTo(x, y), triangle[1], last]).unwrap();
        let left = 0.5 * 0.4 * 0.8 * 0.4 / 0.9;
        for cells in [a, b] {
            assert!(close(cells[&(3, 3)], left), "{cells:?}");
            assert!(close(cells[&(4, 3)], 0.5 * 0.9 * 0.8 - left), "{cells:?}");
        }
        // Over the edge of the canvas, and a hole that needs a rasteriser.
        assert_eq!(
            cover(&[FastPathOp::Rect(-0.25, 0.25, 0.5, 0.5)])
                .unwrap()
                .len(),
            1
        );
        let hole = [
            FastPathOp::Rect(1.1, 1.1, 0.5, 0.5),
            FastPathOp::Rect(1.2, 1.2, 0.2, 0.2),
        ];
        assert!(cover(&hole).is_none());
        // A circle of radius 0.4 in four curves.
        let k = 0.4 * 0.552_284_75;
        let circle = cover(&[
            FastPathOp::MoveTo(5.4, 5.),
            FastPathOp::CurveTo(5.4, 5. + k, 5. + k, 5.4, 5., 5.4),
            FastPathOp::CurveTo(5. - k, 5.4, 4.6, 5. + k, 4.6, 5.),
            FastPathOp::CurveTo(4.6, 5. - k, 5. - k, 4.6, 5., 4.6),
            FastPathOp::CurveTo(5. + k, 4.6, 5.4, 5. - k, 5.4, 5.),
        ])
        .unwrap();
        let quarter = 0.04 * std::f64::consts::PI;
        assert_eq!(circle.len(), 4);
        assert!(circle
            .values()
            .all(|&a| (f64::from(a) - quarter).abs() < 2e-3));
    }

    #[test]
    fn thin_lines_keep_their_ink_however_thin() {
        let ctm = Affine::new([2., 0., 0., -1., 0., 20.]);
        let total = |ops: &[FastPathOp], w: f64| {
            thin_line_coverage(&[ops], ctm, w, 20, 20)
                .map(|cells| cells.iter().map(|&v| f64::from(v)).sum::<f64>())
        };
        // A stretched pen: 0.001 by 5 units is 0.002 by 5 or 0.001 by 10
        // pixels, the same area either way.
        for (x, y) in [(5., 0.), (0., 5.), (3., 4.), (-3., 4.)] {
            let line = [
                FastPathOp::MoveTo(4.3, 6.1),
                FastPathOp::LineTo(4.3 + x, 6.1 + y),
            ];
            let ink = total(&line, 0.001).unwrap();
            assert!((ink - 0.01).abs() < 1e-6, "{x} {y} {ink}");
        }
        // Along the edges of pixels, off the canvas, and clean across it.
        let square = [FastPathOp::Rect(2., 3., 4., 5.)];
        assert!((total(&square, 0.001).unwrap() - 0.036).abs() < 1e-6);
        let out = [FastPathOp::MoveTo(-9., 5.), FastPathOp::LineTo(-1., 5.)];
        assert_eq!(total(&out, 0.001), Some(0.));
        let across = [FastPathOp::MoveTo(-1e6, 5.5), FastPathOp::LineTo(1e6, 5.5)];
        assert!((total(&across, 0.001).unwrap() - 0.02).abs() < 1e-6);
        // A contour that goes on in the next slice.
        let square = square_in_lines();
        let (a, b) = square.split_at(3);
        let cells = thin_line_coverage(&[a, b], ctm, 0.001, 20, 20).unwrap();
        let whole = thin_line_coverage(&[&square], ctm, 0.001, 20, 20).unwrap();
        assert_eq!(cells, whole);
        // The same line again and again is one line, which a sum cannot tell.
        let scribble: Vec<_> = (0..200)
            .map(|i| match i % 2 {
                0 => FastPathOp::MoveTo(1., 1.5),
                _ => FastPathOp::LineTo(9., 1.5),
            })
            .collect();
        assert!(total(&scribble, 0.01).is_none());
    }

    fn square_in_lines() -> [FastPathOp; 5] {
        [
            FastPathOp::MoveTo(2., 3.),
            FastPathOp::LineTo(6., 3.),
            FastPathOp::LineTo(6., 8.),
            FastPathOp::LineTo(2., 8.),
            FastPathOp::Close,
        ]
    }

    fn uncompressed(data: &[u8]) -> Part<'_> {
        Part {
            data: Cow::Borrowed(data),
            flate: false,
        }
    }

    fn compressed(data: &[u8]) -> Part<'static> {
        use flate2::{write::ZlibEncoder, Compression};
        use std::io::Write;
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
        encoder.write_all(data).unwrap();
        Part {
            data: Cow::Owned(encoder.finish().unwrap()),
            flate: true,
        }
    }

    fn chunks_of(parts: &[Part<'_>], limit: u64) -> Result<Option<Vec<MassiveChunkOut>>> {
        let base = Affine::new([2., 0., 0., -2., 0., 200.]);
        let facts = PageFacts::default();
        let parser = PageChunkParser::new(base, SIDE, SIDE, &facts);
        parse_streams(parser, parts, limit)
    }

    #[test]
    fn mixed_streams_share_the_page_budget_and_need_complete_deflate() {
        let first = b"q 1 0 0 rg";
        let last = b"10 20 30 40 re f Q";
        let exact = (first.len() + 1 + last.len()) as u64;
        let mut parts = [uncompressed(first), compressed(last)];
        assert!(chunks_of(&parts, exact).unwrap().is_some());
        assert!(chunks_of(&parts, exact - 1).is_err());
        // The program itself survives truncation, but the zlib trailer does not.
        parts[1].data.to_mut().pop();
        assert!(chunks_of(&parts, exact).unwrap().is_none());
    }

    #[test]
    fn mixed_streams_share_state_and_do_not_deadlock_on_two_threads() {
        // Two small compressed members each expand beyond a full wave on a
        // two-worker pool. Keep the enclosing transform, pen and clip across
        // both wave and filter changes. Split one path across two members.
        let setup = "q .5 0 0 .5 20 15 cm 10 10 50 50 re W n 1 J .3 w 1 0 0 RG";
        let path = "20.1 20.1 m";
        let marks = "20.2 20.1 l S 40 40 .5 .5 re f 77 77 .5 .5 re f";
        let color = b"0 0 1 rg\n".repeat(600_000);
        let parts = [
            uncompressed(setup.as_bytes()),
            compressed(&color),
            uncompressed(path.as_bytes()),
            compressed(marks.as_bytes()),
            compressed(&color),
            uncompressed(b"Q"),
        ];
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let result = pool.install(|| chunks_of(&parts, MAX_PARALLEL_FLATE_BYTES));
                tx.send(result).unwrap();
            });
            let chunks = rx
                .recv_timeout(std::time::Duration::from_secs(15))
                .expect("two-worker content decoding stalled")
                .unwrap()
                .unwrap();
            assert!(chunks.len() > 2);
            let pdf = page_of("");
            let base = Affine::new([2., 0., 0., -2., 0., 200.]);
            let refs: Vec<_> = chunks.iter().collect();
            let actual = paint(
                &pdf.pages()[0],
                base,
                SIDE,
                SIDE,
                &refs,
                &crate::fonts::settings(),
            )
            .unwrap();
            let expected = draw(&[&format!("{setup} 0 0 1 rg {path} {marks} Q")]);
            assert!(ink(&expected) > 0.3);
            assert!(actual.rgba == expected);
        });
    }
}
