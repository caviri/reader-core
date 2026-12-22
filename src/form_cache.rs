//! Hierarchical Form XObject texture cache & compositor for deep Form DAGs.
//!
//! PDF documents with recursive or heavily instanced Form XObjects (e.g.
//! thousands to millions of repeated vector/shaded motifs with transparency
//! groups, blend modes, and soft masks) explode single-pass painters.
//!
//! This module is a bottom-up Form XObject texture cache for one shape of
//! page: forms that do nothing but place other forms, down to leaves made of
//! paths, device colours and shadings. A form holding anything else — text,
//! an image, a pattern, paint of its own beside its children — is not left
//! out of the texture: baking is abandoned and the page handed back.
//! 1. **Leaf Form XObjects** (paths, clips, fills, strokes, Type 1 PS shadings)
//!    are rasterised once at a quantised resolution into premultiplied RGBA.
//! 2. **Interior Form XObjects** compose their children in parallel with
//!    bilinear filtering, exact PDF blend modes (§11.3.5), `ca` opacity, and
//!    `/SMask` luminosity/alpha soft masks (§11.6.5), memoised by content hash
//!    and quantised resolution.
//! 3. **Page assembly** blits baked heavy Form XObjects onto the page canvas
//!    in exact paint order while rendering non-heavy content (such as page text
//!    and labels) through `hayro_interpret` with full font fidelity, laid over
//!    the finished canvas — so only when all of it comes after the last baked
//!    form.
//!
//! A texture is resampled once for every level of form above it. Detail finer
//! than a pixel survives that as its tone; detail a reader could see does not
//! come through as sharp as it was drawn.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use hayro::hayro_interpret::font::Glyph;
use hayro::hayro_interpret::pattern::{Pattern, ShadingPattern};
use hayro::hayro_interpret::{
    interpret, BlendMode, CacheKey, ClipPath, Context as InterpretContext, Device, FillRule,
    GlyphDrawMode, Image as InterpretImage, InterpreterCache, InterpreterSettings, Paint,
    PathDrawMode, SoftMask,
};
use hayro::hayro_syntax::content::ops::TypedInstruction;
use hayro::hayro_syntax::content::TypedIter;
use hayro::hayro_syntax::object::dict::keys;
use hayro::hayro_syntax::object::{Array, Dict, Name, Object, Rect as PdfRect, Stream};
use hayro::hayro_syntax::page::{Page, Resources};
use hayro::hayro_syntax::xref::XRef;
use hayro::vello_cpu::color::{AlphaColor, Srgb};
use hayro::vello_cpu::kurbo::{Affine, BezPath, Cap, Join, Point, Rect, Shape, Stroke};
use hayro::vello_cpu::peniko::{Fill as VelloFill, ImageQuality, ImageSampler};
use hayro::vello_cpu::{
    Image as VelloImage, ImageSource, PaintType, Pixmap, RenderContext,
    RenderSettings as VelloSettings,
};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::error::Result;
use crate::settled::SettledContext;
use crate::pdf_fast::{
    affine_from_pdf_array, cmyk_to_rgb, count_form_nodes, device_components_to_rgb, gap_cap_alpha,
    is_device_color_space, max_scale_factor, parse_ps_shading, render_shadings_into,
    subpixel_dash_alpha,
};
use crate::raster::Raster;

/// Minimum expanded Form XObject fanout before switching to hierarchical
/// texture caching (keeps ordinary documents on the standard `hayro` path).
pub(crate) const FORM_DAG_FANOUT_THRESHOLD: u64 = 500;

/// Minimum fanout for an individual top-level Form XObject to be baked.
const HEAVY_FORM_THRESHOLD: u64 = 200;

/// Maximum texture edge for a single baked Form XObject.
const MAX_TEX_DIM: u32 = 1024;
const MIN_TEX_DIM: u32 = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PdfBlendMode {
    Normal,
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    ColorDodge,
    ColorBurn,
    HardLight,
    SoftLight,
    Difference,
    Exclusion,
    Hue,
    Saturation,
    Color,
    Luminosity,
}

impl PdfBlendMode {
    /// `None` for a name that is not a blend mode this compositor has.
    fn from_name(name: &[u8]) -> Option<Self> {
        Some(match name {
            b"Normal" | b"Compatible" => Self::Normal,
            b"Multiply" => Self::Multiply,
            b"Screen" => Self::Screen,
            b"Overlay" => Self::Overlay,
            b"Darken" => Self::Darken,
            b"Lighten" => Self::Lighten,
            b"ColorDodge" => Self::ColorDodge,
            b"ColorBurn" => Self::ColorBurn,
            b"HardLight" => Self::HardLight,
            b"SoftLight" => Self::SoftLight,
            b"Difference" => Self::Difference,
            b"Exclusion" => Self::Exclusion,
            b"Hue" => Self::Hue,
            b"Saturation" => Self::Saturation,
            b"Color" => Self::Color,
            b"Luminosity" => Self::Luminosity,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SMaskSubtype {
    Luminosity,
    Alpha,
}

#[derive(Clone)]
struct ActiveSMask {
    subtype: SMaskSubtype,
    tex: Arc<BakedTex>,
    /// Backdrop colour used for luminosity masks when the mask group is transparent.
    bc: [f32; 3],
    /// Transform mapping destination texture pixels -> SMask form bbox coordinates.
    inv_ctm: Affine,
}

/// Baked textures, and whether baking them met something it does not draw.
///
/// The interpreters below read a form as paths, device colours, shadings
/// and child forms. Anything else they would leave out of the texture, so
/// they say so here, and the page is handed back whole rather than drawn
/// without it.
#[derive(Default)]
struct BakeCache {
    textures: HashMap<(u64, u32, u32), Arc<BakedTex>>,
    declined: bool,
}

/// Premultiplied RGBA texture baked from a Form XObject's `/BBox`.
struct BakedTex {
    w: u32,
    h: u32,
    bbox: Rect,
    /// Row-major `[r, g, b, a]` premultiplied floats in `[0.0, 1.0]`.
    /// Row `0` corresponds to `bbox.y0`, row `h - 1` corresponds to `bbox.y1`.
    premul: Vec<[f32; 4]>,
}

impl BakedTex {
    #[inline]
    fn sample_bilinear(&self, ux: f64, uy: f64) -> [f32; 4] {
        let bw = self.bbox.width();
        let bh = self.bbox.height();
        if bw <= 0.0 || bh <= 0.0 || self.w == 0 || self.h == 0 {
            return [0.0; 4];
        }
        let u = (ux - self.bbox.x0) / bw;
        let v = (uy - self.bbox.y0) / bh;
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return [0.0; 4];
        }
        let fx = u * self.w as f64 - 0.5;
        let fy = v * self.h as f64 - 0.5;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = (fx - x0 as f64) as f32;
        let ty = (fy - y0 as f64) as f32;

        let w = self.w as i32;
        let h = self.h as i32;
        let get = |x: i32, y: i32| -> [f32; 4] {
            if x < 0 || y < 0 || x >= w || y >= h {
                return [0.0; 4];
            }
            self.premul[(y as usize) * (self.w as usize) + (x as usize)]
        };

        let c00 = get(x0, y0);
        let c10 = get(x0 + 1, y0);
        let c01 = get(x0, y0 + 1);
        let c11 = get(x0 + 1, y0 + 1);

        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;

        [
            c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
            c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
            c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
            c00[3] * w00 + c10[3] * w10 + c01[3] * w01 + c11[3] * w11,
        ]
    }
}

#[derive(Clone)]
struct CompGState {
    ctm: Affine,
    fill_alpha: f32,
    blend_mode: PdfBlendMode,
    smask: Option<ActiveSMask>,
}

impl Default for CompGState {
    fn default() -> Self {
        Self {
            ctm: Affine::IDENTITY,
            fill_alpha: 1.0,
            blend_mode: PdfBlendMode::Normal,
            smask: None,
        }
    }
}

#[inline]
fn for_each_row_mut<F>(buf: &mut [[f32; 4]], width: usize, f: F)
where
    F: Fn(usize, &mut [[f32; 4]]) + Sync + Send,
{
    #[cfg(not(target_arch = "wasm32"))]
    {
        buf.par_chunks_mut(width)
            .enumerate()
            .for_each(|(y, row)| f(y, row));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (y, row) in buf.chunks_mut(width).enumerate() {
            f(y, row);
        }
    }
}

/// Entry point: render a page containing deep/exponential Form XObject DAGs
/// via bottom-up texture caching, preserving non-heavy content (e.g. text) via
/// `hayro_interpret`.
pub(crate) fn try_render_form_dag(
    page: &Page<'_>,
    xref: &XRef,
    base_transform: Affine,
    width: u32,
    height: u32,
) -> Result<Option<Raster>> {
    let mut top_forms: Vec<Vec<u8>> = Vec::new();
    let mut has_non_heavy_draw = false;
    let mut iter = page.typed_operations();
    while let Some(op) = iter.next() {
        match op {
            TypedInstruction::XObject(x) => {
                top_forms.push(x.0.as_ref().to_vec());
            }
            TypedInstruction::ShowText(_)
            | TypedInstruction::ShowTexts(_)
            | TypedInstruction::NextLineAndShowText(_)
            | TypedInstruction::ShowTextWithParameters(_)
            | TypedInstruction::FillPathNonZero(_)
            | TypedInstruction::FillPathNonZeroCompatibility(_)
            | TypedInstruction::FillPathEvenOdd(_)
            | TypedInstruction::StrokePath(_)
            | TypedInstruction::CloseAndStrokePath(_)
            | TypedInstruction::FillAndStrokeNonZero(_)
            | TypedInstruction::FillAndStrokeEvenOdd(_)
            | TypedInstruction::CloseFillAndStrokeNonZero(_)
            | TypedInstruction::CloseFillAndStrokeEvenOdd(_)
            | TypedInstruction::InlineImage(_) => {
                has_non_heavy_draw = true;
            }
            _ => {}
        }
    }
    if top_forms.is_empty() {
        return Ok(None);
    }

    let mut memo: HashMap<Vec<u8>, u64> = HashMap::new();
    let mut heavy_names: HashSet<Vec<u8>> = HashSet::new();
    let mut max_fanout = 0u64;
    for name in &top_forms {
        let f = count_form_nodes(page.resources(), name, 0, &mut memo);
        max_fanout = max_fanout.max(f);
        if f >= HEAVY_FORM_THRESHOLD {
            heavy_names.insert(name.clone());
        }
    }
    if max_fanout < FORM_DAG_FANOUT_THRESHOLD || heavy_names.is_empty() {
        return Ok(None);
    }

    let Some(page_stream) = page.page_stream() else {
        return Ok(None);
    };

    let w = width as usize;
    let h = height as usize;
    let mut canvas = vec![[1.0f32, 1.0, 1.0, 1.0]; w * h];
    let mut tex_cache = BakeCache::default();

    let mut state = CompGState {
        ctm: base_transform,
        ..CompGState::default()
    };
    let mut gstack: Vec<CompGState> = Vec::new();
    // What the page's own stream sets up around a baked form. A texture is
    // blitted whole and unclipped, and the page's other content is laid over
    // the finished canvas, so both a clip in force and anything painted
    // *before* a baked form put the page beyond this compositor.
    let mut clipped = false;
    let mut clip_stack: Vec<bool> = Vec::new();
    let mut painted_before = false;
    // How many of the page's own `sh` are on the canvas already, and so must
    // not be drawn again with the overlay.
    let mut canvas_shadings = 0usize;

    let mut piter = TypedIter::new(page_stream);
    while let Some(inst) = piter.next() {
        match inst {
            TypedInstruction::SaveState(_) => {
                gstack.push(state.clone());
                clip_stack.push(clipped);
            }
            TypedInstruction::RestoreState(_) => {
                if let Some(prev) = gstack.pop() {
                    state = prev;
                }
                if let Some(prev) = clip_stack.pop() {
                    clipped = prev;
                }
            }
            TypedInstruction::ClipNonZero(_) | TypedInstruction::ClipEvenOdd(_) => {
                clipped = true;
            }
            TypedInstruction::ShowText(_)
            | TypedInstruction::ShowTexts(_)
            | TypedInstruction::NextLineAndShowText(_)
            | TypedInstruction::ShowTextWithParameters(_)
            | TypedInstruction::FillPathNonZero(_)
            | TypedInstruction::FillPathNonZeroCompatibility(_)
            | TypedInstruction::FillPathEvenOdd(_)
            | TypedInstruction::StrokePath(_)
            | TypedInstruction::CloseAndStrokePath(_)
            | TypedInstruction::FillAndStrokeNonZero(_)
            | TypedInstruction::FillAndStrokeEvenOdd(_)
            | TypedInstruction::CloseFillAndStrokeNonZero(_)
            | TypedInstruction::CloseFillAndStrokeEvenOdd(_)
            | TypedInstruction::InlineImage(_) => {
                painted_before = true;
            }
            TypedInstruction::Transform(t) => {
                state.ctm *= Affine::new([
                    t.0.as_f64(),
                    t.1.as_f64(),
                    t.2.as_f64(),
                    t.3.as_f64(),
                    t.4.as_f64(),
                    t.5.as_f64(),
                ]);
            }
            TypedInstruction::SetGraphicsState(gs) => {
                apply_ext_gstate(
                    page.resources(),
                    &gs.0,
                    &mut state,
                    width,
                    height,
                    &mut tex_cache,
                    0,
                );
            }
            TypedInstruction::Shading(sh) => {
                // One that comes before everything the overlay holds belongs
                // under it, on the canvas. Any other, and any the canvas
                // cannot draw, is the overlay's, which like all of it must
                // then come after the last baked form.
                let parsed = if painted_before || clipped || state.smask.is_some() {
                    None
                } else {
                    parse_ps_shading(page.resources(), &sh.0, state.ctm)
                        .ok()
                        .flatten()
                };
                if parsed.is_none() {
                    has_non_heavy_draw = true;
                    painted_before = true;
                }
                if let Some(parsed) = parsed {
                    canvas_shadings += 1;
                    let mut sh_rgba = vec![0u8; w * h * 4];
                    render_shadings_into(&[parsed], width, height, &mut sh_rgba);
                    for (dst, src) in canvas.iter_mut().zip(sh_rgba.chunks_exact(4)) {
                        if src[3] == 0 {
                            continue;
                        }
                        let sa = (src[3] as f32 / 255.0) * state.fill_alpha;
                        let s = [
                            (src[0] as f32 / 255.0) * sa,
                            (src[1] as f32 / 255.0) * sa,
                            (src[2] as f32 / 255.0) * sa,
                            sa,
                        ];
                        *dst = composite_premul(*dst, s, state.blend_mode);
                    }
                }
            }
            TypedInstruction::XObject(x) => {
                if !heavy_names.contains(x.0.as_ref()) {
                    has_non_heavy_draw = true;
                    painted_before = true;
                    continue;
                }
                let Some(xstream) = page.resources().get_x_object(&x.0) else {
                    continue;
                };
                tex_cache.declined |= clipped || painted_before;
                if let Some(baked) = bake_form_for_ctm(
                    &xstream,
                    page.resources(),
                    state.ctm,
                    width,
                    height,
                    &mut tex_cache,
                    0,
                ) {
                    let form_matrix = xstream
                        .dict()
                        .get::<Array<'_>>(keys::MATRIX)
                        .and_then(|a| affine_from_pdf_array(&a))
                        .unwrap_or(Affine::IDENTITY);
                    let child_ctm = state.ctm * form_matrix;
                    blit_baked_tex(
                        &mut canvas,
                        width,
                        height,
                        &baked,
                        child_ctm,
                        state.fill_alpha,
                        state.blend_mode,
                        state.smask.as_ref(),
                    );
                }
            }
            _ => {}
        }
    }

    // If the page also contains text or non-heavy vector content (e.g. labels
    // on `infinito`), render a filtered stream with only what the canvas
    // already holds blanked out using `hayro_interpret` onto a transparent
    // overlay and composite it directly on top.
    if has_non_heavy_draw && !tex_cache.declined {
        let Some(filtered) = blank_canvas_ops(page_stream, &heavy_names, canvas_shadings) else {
            return Ok(None);
        };
        let w_u16 = u16::try_from(width).unwrap_or(1000);
        let h_u16 = u16::try_from(height).unwrap_or(1000);
        let mut device = OverlayDevice::new(w_u16, h_u16);
        let cache = InterpreterCache::new();
        let clip_bbox = Rect::new(0.0, 0.0, width as f64, height as f64);
        let mut ctx = InterpretContext::new(
            base_transform,
            clip_bbox,
            &cache,
            xref,
            InterpreterSettings::default(),
        );
        interpret(
            TypedIter::new(&filtered),
            page.resources(),
            &mut ctx,
            &mut device,
        );
        tex_cache.declined |= device.undrawn;
        let overlay = device.finish_premul();
        for (dst, src) in canvas.iter_mut().zip(overlay.iter()) {
            if src[3] > 1e-5 {
                *dst = composite_premul(*dst, *src, PdfBlendMode::Normal);
            }
        }
    }

    if tex_cache.declined {
        return Ok(None);
    }

    // Convert premultiplied floats over opaque white to final u8 RGBA.
    let mut out = vec![255u8; w * h * 4];
    for (dst, p) in out.chunks_exact_mut(4).zip(canvas.iter()) {
        let a = p[3].clamp(0.0, 1.0);
        if a > 1e-6 {
            dst[0] = ((p[0] / a).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            dst[1] = ((p[1] / a).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            dst[2] = ((p[2] / a).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            dst[3] = 255;
        }
    }

    Ok(Some(Raster::from_rgba(width, height, out)))
}

fn quantize_dim(px: f64) -> u32 {
    let target = (px * 1.5).ceil() as u32;
    let buckets = [256, 384, 512, 768, 1024];
    for &b in &buckets {
        if target <= b {
            return b.clamp(MIN_TEX_DIM, MAX_TEX_DIM);
        }
    }
    MAX_TEX_DIM
}

fn fnv1a_hash(bytes: &[u8], bbox: Rect) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    for v in [bbox.x0, bbox.y0, bbox.x1, bbox.y1] {
        for b in v.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn projected_bbox_size(bbox: Rect, ctm: Affine) -> (f64, f64, Rect) {
    let corners = [
        ctm * Point::new(bbox.x0, bbox.y0),
        ctm * Point::new(bbox.x1, bbox.y0),
        ctm * Point::new(bbox.x1, bbox.y1),
        ctm * Point::new(bbox.x0, bbox.y1),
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
    (
        (max_x - min_x).max(0.0),
        (max_y - min_y).max(0.0),
        Rect::new(min_x, min_y, max_x, max_y),
    )
}

#[allow(clippy::too_many_arguments)]
fn bake_form_for_ctm<'a>(
    stream: &Stream<'a>,
    parent_res: &Resources<'a>,
    ctm: Affine,
    dst_w: u32,
    dst_h: u32,
    cache: &mut BakeCache,
    depth: usize,
) -> Option<Arc<BakedTex>> {
    if depth > 32 {
        return None;
    }
    let dict = stream.dict();
    if dict.get::<Name<'_>>(keys::SUBTYPE).as_deref() != Some(b"Form") {
        return None;
    }
    let pdf_bbox = dict.get::<PdfRect>(keys::BBOX)?;
    let bbox = Rect::new(
        pdf_bbox.x0.min(pdf_bbox.x1),
        pdf_bbox.y0.min(pdf_bbox.y1),
        pdf_bbox.x0.max(pdf_bbox.x1),
        pdf_bbox.y0.max(pdf_bbox.y1),
    );
    if bbox.width() <= 0.0 || bbox.height() <= 0.0 {
        return None;
    }

    let form_matrix = dict
        .get::<Array<'_>>(keys::MATRIX)
        .and_then(|a| affine_from_pdf_array(&a))
        .unwrap_or(Affine::IDENTITY);
    let eff_ctm = ctm * form_matrix;
    let (pw, ph, proj) = projected_bbox_size(bbox, eff_ctm);

    // Off-screen or microscopic cull.
    if proj.x1 < 0.0
        || proj.y1 < 0.0
        || proj.x0 > dst_w as f64
        || proj.y0 > dst_h as f64
        || pw.max(ph) < 0.5
    {
        return None;
    }

    // Choose quantised texture dimensions preserving bbox aspect ratio.
    let aspect = bbox.width() / bbox.height();
    let max_edge = quantize_dim(pw.max(ph));
    let (tw, th) = if aspect >= 1.0 {
        (
            max_edge,
            ((max_edge as f64 / aspect).round() as u32).clamp(16, MAX_TEX_DIM),
        )
    } else {
        (
            ((max_edge as f64 * aspect).round() as u32).clamp(16, MAX_TEX_DIM),
            max_edge,
        )
    };

    bake_form_at_size(stream, parent_res, bbox, tw, th, cache, depth)
}

fn bake_form_at_size<'a>(
    stream: &Stream<'a>,
    parent_res: &Resources<'a>,
    bbox: Rect,
    tw: u32,
    th: u32,
    cache: &mut BakeCache,
    depth: usize,
) -> Option<Arc<BakedTex>> {
    if depth > 32 {
        return None;
    }
    let decoded = stream.decoded().ok()?;
    let dict = stream.dict();
    let child_res = dict
        .get::<Dict<'a>>(keys::RESOURCES)
        .map(|d| Resources::from_parent(d, parent_res.clone()))
        .unwrap_or_else(|| parent_res.clone());

    // The same bytes under other resources are another picture, so the form
    // itself is part of the key, not only what its stream says.
    let hash = fnv1a_hash(&decoded, bbox) ^ (dict.data().as_ptr() as u64).rotate_left(17);
    if let Some(hit) = cache.textures.get(&(hash, tw, th)) {
        return Some(Arc::clone(hit));
    }
    // A knockout group composites each element against the group's backdrop
    // rather than against the ones before it.
    if dict
        .get::<Dict<'_>>(b"Group")
        .and_then(|g| g.get::<bool>(b"K"))
        .unwrap_or(false)
    {
        cache.declined = true;
    }

    // Detect whether this Form invokes any child Form XObjects.
    let mut has_child_forms = false;
    {
        let mut scan = TypedIter::new(&decoded);
        while let Some(op) = scan.next() {
            if let TypedInstruction::XObject(x) = op {
                if let Some(xs) = child_res.get_x_object(&x.0) {
                    if xs.dict().get::<Name<'_>>(keys::SUBTYPE).as_deref() == Some(b"Form") {
                        has_child_forms = true;
                        break;
                    }
                }
            }
        }
    }

    let premul = if has_child_forms {
        bake_interior_form(&decoded, &child_res, bbox, tw, th, cache, depth)
    } else {
        bake_leaf_form(&decoded, &child_res, bbox, tw, th, &mut cache.declined)
    };

    let tex = Arc::new(BakedTex {
        w: tw,
        h: th,
        bbox,
        premul,
    });
    cache.textures.insert((hash, tw, th), Arc::clone(&tex));
    Some(tex)
}

fn is_form(stream: &Stream<'_>) -> bool {
    stream.dict().get::<Name<'_>>(keys::SUBTYPE).as_deref() == Some(b"Form")
}

/// Operators that paint nothing and change nothing a texture shows.
fn is_inert(inst: &TypedInstruction<'_, '_>) -> bool {
    matches!(
        inst,
        TypedInstruction::RenderingIntent(_)
            | TypedInstruction::FlatnessTolerance(_)
            | TypedInstruction::BeginCompatibility(_)
            | TypedInstruction::EndCompatibility(_)
            | TypedInstruction::MarkedContentPoint(_)
            | TypedInstruction::MarkedContentPointWithProperties(_)
            | TypedInstruction::BeginMarkedContent(_)
            | TypedInstruction::BeginMarkedContentWithProperties(_)
            | TypedInstruction::EndMarkedContent(_)
    )
}

fn form_bbox_to_tex_affine(bbox: Rect, tw: u32, th: u32) -> Affine {
    let sx = tw as f64 / bbox.width().max(f64::MIN_POSITIVE);
    let sy = th as f64 / bbox.height().max(f64::MIN_POSITIVE);
    Affine::scale_non_uniform(sx, sy) * Affine::translate((-bbox.x0, -bbox.y0))
}

fn bake_interior_form<'a>(
    decoded: &[u8],
    res: &Resources<'a>,
    bbox: Rect,
    tw: u32,
    th: u32,
    cache: &mut BakeCache,
    depth: usize,
) -> Vec<[f32; 4]> {
    let mut canvas = vec![[0.0f32; 4]; (tw as usize) * (th as usize)];
    let base = form_bbox_to_tex_affine(bbox, tw, th);
    let mut state = CompGState {
        ctm: base,
        ..CompGState::default()
    };
    let mut gstack: Vec<CompGState> = Vec::new();

    let mut iter = TypedIter::new(decoded);
    while let Some(inst) = iter.next() {
        match inst {
            TypedInstruction::SaveState(_) => gstack.push(state.clone()),
            TypedInstruction::RestoreState(_) => {
                if let Some(prev) = gstack.pop() {
                    state = prev;
                }
            }
            TypedInstruction::Transform(t) => {
                state.ctm *= Affine::new([
                    t.0.as_f64(),
                    t.1.as_f64(),
                    t.2.as_f64(),
                    t.3.as_f64(),
                    t.4.as_f64(),
                    t.5.as_f64(),
                ]);
            }
            TypedInstruction::SetGraphicsState(gs) => {
                apply_ext_gstate(res, &gs.0, &mut state, tw, th, cache, depth + 1);
            }
            TypedInstruction::XObject(x) => {
                let Some(xstream) = res.get_x_object(&x.0) else {
                    continue;
                };
                if !is_form(&xstream) {
                    cache.declined = true;
                    continue;
                }
                if let Some(child_tex) =
                    bake_form_for_ctm(&xstream, res, state.ctm, tw, th, cache, depth + 1)
                {
                    let form_matrix = xstream
                        .dict()
                        .get::<Array<'_>>(keys::MATRIX)
                        .and_then(|a| affine_from_pdf_array(&a))
                        .unwrap_or(Affine::IDENTITY);
                    let child_ctm = state.ctm * form_matrix;
                    blit_baked_tex(
                        &mut canvas,
                        tw,
                        th,
                        &child_tex,
                        child_ctm,
                        state.fill_alpha,
                        state.blend_mode,
                        state.smask.as_ref(),
                    );
                }
            }
            // Anything else an interior form holds — paths, clips, text,
            // colours and line state its children would inherit — is not
            // in the texture.
            other => cache.declined |= !is_inert(&other),
        }
    }

    canvas
}

fn apply_ext_gstate<'a>(
    res: &Resources<'a>,
    name: &Name<'_>,
    state: &mut CompGState,
    dst_w: u32,
    dst_h: u32,
    cache: &mut BakeCache,
    depth: usize,
) {
    let Some(dict) = res.get_ext_g_state(name) else {
        return;
    };
    if let Some(ca) = dict.get::<f32>(b"ca") {
        state.fill_alpha = ca.clamp(0.0, 1.0);
    }
    let blend_name = dict
        .get::<Name<'_>>(b"BM")
        .map(|n| n.as_ref().to_vec())
        .or_else(|| {
            let first = dict.get::<Array<'_>>(b"BM")?.iter::<Name<'_>>().next()?;
            Some(first.as_ref().to_vec())
        });
    if let Some(name) = blend_name {
        match PdfBlendMode::from_name(&name) {
            Some(mode) => state.blend_mode = mode,
            None => cache.declined = true,
        }
    }
    // A transfer function reshapes the mask; none is applied here.
    if dict
        .get::<Dict<'_>>(b"SMask")
        .is_some_and(|m| !matches!(m.get::<Object<'_>>(b"TR"), None | Some(Object::Name(_))))
    {
        cache.declined = true;
    }
    if let Some(smask_name) = dict.get::<Name<'_>>(b"SMask") {
        if smask_name.as_ref() == b"None" {
            state.smask = None;
        }
    } else if let Some(sm_dict) = dict.get::<Dict<'a>>(b"SMask") {
        let subtype = match sm_dict.get::<Name<'_>>(b"S").as_deref() {
            Some(b"Alpha") => SMaskSubtype::Alpha,
            _ => SMaskSubtype::Luminosity,
        };
        let mut bc = [0.0f32; 3];
        if let Some(bc_arr) = sm_dict.get::<Array<'_>>(b"BC") {
            let vals: Vec<f32> = bc_arr.iter::<f32>().collect();
            if vals.len() >= 3 {
                bc = [vals[0], vals[1], vals[2]];
            } else if vals.len() == 1 {
                bc = [vals[0], vals[0], vals[0]];
            }
        }
        if let Some(g_stream) = sm_dict.get::<Stream<'a>>(b"G") {
            if let Some(mask_tex) =
                bake_form_for_ctm(&g_stream, res, state.ctm, dst_w, dst_h, cache, depth + 1)
            {
                let form_matrix = g_stream
                    .dict()
                    .get::<Array<'_>>(keys::MATRIX)
                    .and_then(|a| affine_from_pdf_array(&a))
                    .unwrap_or(Affine::IDENTITY);
                let mask_ctm = state.ctm * form_matrix;
                state.smask = Some(ActiveSMask {
                    subtype,
                    tex: mask_tex,
                    bc,
                    inv_ctm: mask_ctm.inverse(),
                });
            }
        }
    }
}

/// Rasterise a leaf Form XObject (paths, clips, fills, strokes, Type 1 PS
/// shadings) into a transparent premultiplied RGBA texture.
fn bake_leaf_form<'a>(
    decoded: &[u8],
    res: &Resources<'a>,
    bbox: Rect,
    tw: u32,
    th: u32,
    declined: &mut bool,
) -> Vec<[f32; 4]> {
    let w = tw as usize;
    let h = th as usize;
    let base = form_bbox_to_tex_affine(bbox, tw, th);

    let mut out = vec![[0.0f32; 4]; w * h];
    let mut ctx = SettledContext::new(tw as u16, th as u16, VelloSettings::default());
    let mut has_vello_draws = false;

    #[derive(Clone)]
    struct LeafState {
        ctm: Affine,
        fill_rgb: [f32; 3],
        stroke_rgb: [f32; 3],
        fill_alpha: f32,
        stroke_alpha: f32,
        line_width: f64,
        cap: Cap,
        join: Join,
        miter_limit: f64,
        dashes: Vec<f64>,
        dash_offset: f64,
        clips: Vec<(BezPath, VelloFill)>,
    }
    // The stroke parameters a content stream starts with (ISO 32000-1
    // table 52), which are not the ones `kurbo` starts with.
    let mut st = LeafState {
        ctm: base,
        fill_rgb: [0.0, 0.0, 0.0],
        stroke_rgb: [0.0, 0.0, 0.0],
        fill_alpha: 1.0,
        stroke_alpha: 1.0,
        line_width: 1.0,
        cap: Cap::Butt,
        join: Join::Miter,
        miter_limit: 10.0,
        dashes: Vec::new(),
        dash_offset: 0.0,
        clips: Vec::new(),
    };
    let mut gstack: Vec<LeafState> = Vec::new();
    let mut path = BezPath::new();
    let mut cur_pt = Point::ZERO;
    let mut start_pt = Point::ZERO;
    let mut pending_clip: Option<VelloFill> = None;

    let mut iter = TypedIter::new(decoded);
    while let Some(inst) = iter.next() {
        match inst {
            TypedInstruction::SaveState(_) => gstack.push(st.clone()),
            TypedInstruction::RestoreState(_) => {
                if let Some(prev) = gstack.pop() {
                    st = prev;
                }
            }
            TypedInstruction::Transform(t) => {
                st.ctm *= Affine::new([
                    t.0.as_f64(),
                    t.1.as_f64(),
                    t.2.as_f64(),
                    t.3.as_f64(),
                    t.4.as_f64(),
                    t.5.as_f64(),
                ]);
            }
            TypedInstruction::LineWidth(lw) => st.line_width = lw.0.as_f64(),
            TypedInstruction::LineCap(c) => {
                st.cap = match c.0.as_f64() as i32 {
                    1 => Cap::Round,
                    2 => Cap::Square,
                    _ => Cap::Butt,
                };
            }
            TypedInstruction::LineJoin(j) => {
                st.join = match j.0.as_f64() as i32 {
                    1 => Join::Round,
                    2 => Join::Bevel,
                    _ => Join::Miter,
                };
            }
            TypedInstruction::MiterLimit(m) => st.miter_limit = m.0.as_f64(),
            TypedInstruction::DashPattern(d) => {
                st.dashes = d.0.iter::<f64>().collect();
                st.dash_offset = d.1.as_f64();
            }
            TypedInstruction::SetGraphicsState(gs) => {
                let Some(dict) = res.get_ext_g_state(&gs.0) else {
                    *declined = true;
                    continue;
                };
                // Constant alpha is drawn. Inside a leaf, a mask or a blend
                // mode is not.
                let masked = !matches!(
                    dict.get::<Object<'_>>(b"SMask"),
                    None | Some(Object::Name(_))
                );
                let blended = match dict.get::<Object<'_>>(b"BM") {
                    None => false,
                    Some(Object::Name(n)) => !matches!(n.as_ref(), b"Normal" | b"Compatible"),
                    Some(_) => true,
                };
                *declined |= masked || blended;
                if let Some(ca) = dict.get::<f32>(b"ca") {
                    st.fill_alpha = ca.clamp(0.0, 1.0);
                }
                if let Some(ca_s) = dict.get::<f32>(b"CA") {
                    st.stroke_alpha = ca_s.clamp(0.0, 1.0);
                }
                if let Some(lw) = dict.get::<f64>(b"LW") {
                    st.line_width = lw;
                }
            }
            TypedInstruction::ColorSpaceStroke(cs) => *declined |= !is_device_color_space(cs.0),
            TypedInstruction::ColorSpaceNonStroke(cs) => {
                *declined |= !is_device_color_space(cs.0);
            }
            TypedInstruction::NonStrokeColorCmyk(c) => {
                st.fill_rgb =
                    cmyk_to_rgb(c.0.as_f64(), c.1.as_f64(), c.2.as_f64(), c.3.as_f64())
                        .map(|v| v as f32);
            }
            TypedInstruction::StrokeColorCmyk(c) => {
                st.stroke_rgb =
                    cmyk_to_rgb(c.0.as_f64(), c.1.as_f64(), c.2.as_f64(), c.3.as_f64())
                        .map(|v| v as f32);
            }
            TypedInstruction::NonStrokeColorDeviceRgb(c) => {
                st.fill_rgb = [c.0.as_f32(), c.1.as_f32(), c.2.as_f32()];
            }
            TypedInstruction::StrokeColorDeviceRgb(c) => {
                st.stroke_rgb = [c.0.as_f32(), c.1.as_f32(), c.2.as_f32()];
            }
            TypedInstruction::NonStrokeColorDeviceGray(c) => {
                let g = c.0.as_f32();
                st.fill_rgb = [g, g, g];
            }
            TypedInstruction::StrokeColorDeviceGray(c) => {
                let g = c.0.as_f32();
                st.stroke_rgb = [g, g, g];
            }
            TypedInstruction::NonStrokeColor(c) => {
                let comps: Vec<f64> = c.0.iter().map(|n| n.as_f64()).collect();
                match device_components_to_rgb(&comps) {
                    Some(rgb) => st.fill_rgb = rgb.map(|v| v as f32),
                    None => *declined = true,
                }
            }
            TypedInstruction::NonStrokeColorNamed(c) => {
                let comps: Vec<f64> = c.0.iter().map(|n| n.as_f64()).collect();
                // A name here is a pattern, which is not a colour to fill with.
                match device_components_to_rgb(&comps).filter(|_| c.1.is_none()) {
                    Some(rgb) => st.fill_rgb = rgb.map(|v| v as f32),
                    None => *declined = true,
                }
            }
            TypedInstruction::StrokeColor(c) => {
                let comps: Vec<f64> = c.0.iter().map(|n| n.as_f64()).collect();
                match device_components_to_rgb(&comps) {
                    Some(rgb) => st.stroke_rgb = rgb.map(|v| v as f32),
                    None => *declined = true,
                }
            }
            TypedInstruction::StrokeColorNamed(c) => {
                let comps: Vec<f64> = c.0.iter().map(|n| n.as_f64()).collect();
                match device_components_to_rgb(&comps).filter(|_| c.1.is_none()) {
                    Some(rgb) => st.stroke_rgb = rgb.map(|v| v as f32),
                    None => *declined = true,
                }
            }
            TypedInstruction::MoveTo(m) => {
                let p = Point::new(m.0.as_f64(), m.1.as_f64());
                path.move_to(p);
                cur_pt = p;
                start_pt = p;
            }
            TypedInstruction::LineTo(l) => {
                let p = Point::new(l.0.as_f64(), l.1.as_f64());
                path.line_to(p);
                cur_pt = p;
            }
            TypedInstruction::CubicTo(c) => {
                let p1 = Point::new(c.0.as_f64(), c.1.as_f64());
                let p2 = Point::new(c.2.as_f64(), c.3.as_f64());
                let p3 = Point::new(c.4.as_f64(), c.5.as_f64());
                path.curve_to(p1, p2, p3);
                cur_pt = p3;
            }
            TypedInstruction::CubicStartTo(c) => {
                let p2 = Point::new(c.0.as_f64(), c.1.as_f64());
                let p3 = Point::new(c.2.as_f64(), c.3.as_f64());
                path.curve_to(cur_pt, p2, p3);
                cur_pt = p3;
            }
            TypedInstruction::CubicEndTo(c) => {
                let p1 = Point::new(c.0.as_f64(), c.1.as_f64());
                let p3 = Point::new(c.2.as_f64(), c.3.as_f64());
                path.curve_to(p1, p3, p3);
                cur_pt = p3;
            }
            TypedInstruction::ClosePath(_) => {
                path.close_path();
                cur_pt = start_pt;
            }
            TypedInstruction::RectPath(r) => {
                let rect = Rect::from_origin_size(
                    (r.0.as_f64(), r.1.as_f64()),
                    (r.2.as_f64(), r.3.as_f64()),
                );
                path.extend(rect.to_path(0.1));
            }
            TypedInstruction::ClipNonZero(_) => {
                pending_clip = Some(VelloFill::NonZero);
            }
            TypedInstruction::ClipEvenOdd(_) => {
                pending_clip = Some(VelloFill::EvenOdd);
            }
            TypedInstruction::EndPath(_) => {
                if let Some(rule) = pending_clip.take() {
                    if !path.elements().is_empty() {
                        let mut dev_path = path.clone();
                        dev_path.apply_affine(st.ctm);
                        st.clips.push((dev_path, rule));
                    }
                }
                path.truncate(0);
            }
            TypedInstruction::FillPathNonZero(_)
            | TypedInstruction::FillPathNonZeroCompatibility(_)
            | TypedInstruction::FillPathEvenOdd(_) => {
                let rule = if matches!(inst, TypedInstruction::FillPathEvenOdd(_)) {
                    VelloFill::EvenOdd
                } else {
                    VelloFill::NonZero
                };
                if !path.elements().is_empty() {
                    for (cp, cr) in &st.clips {
                        ctx.set_transform(Affine::IDENTITY);
                        ctx.set_fill_rule(*cr);
                        ctx.push_clip_path(cp);
                    }
                    ctx.set_transform(st.ctm);
                    ctx.set_fill_rule(rule);
                    ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(
                        (st.fill_rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (st.fill_rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (st.fill_rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (st.fill_alpha.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    )));
                    ctx.fill_path(&path);
                    for _ in 0..st.clips.len() {
                        ctx.pop_clip_path();
                    }
                    has_vello_draws = true;
                }
                if let Some(cr) = pending_clip.take() {
                    if !path.elements().is_empty() {
                        let mut dev_path = path.clone();
                        dev_path.apply_affine(st.ctm);
                        st.clips.push((dev_path, cr));
                    }
                }
                path.truncate(0);
            }
            TypedInstruction::StrokePath(_) | TypedInstruction::CloseAndStrokePath(_) => {
                if matches!(inst, TypedInstruction::CloseAndStrokePath(_)) {
                    path.close_path();
                }
                if !path.elements().is_empty() {
                    for (cp, cr) in &st.clips {
                        ctx.set_transform(Affine::IDENTITY);
                        ctx.set_fill_rule(*cr);
                        ctx.push_clip_path(cp);
                    }
                    ctx.set_transform(st.ctm);
                    let mut dashes = st.dashes.clone();
                    let scale = max_scale_factor(st.ctm);
                    let ink = average_fine_dashes(&mut dashes, st.cap, st.line_width, scale);
                    ctx.set_stroke(
                        Stroke::new(st.line_width)
                            .with_caps(st.cap)
                            .with_join(st.join)
                            .with_miter_limit(st.miter_limit)
                            .with_dashes(st.dash_offset, dashes),
                    );
                    ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(
                        (st.stroke_rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (st.stroke_rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (st.stroke_rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        ((st.stroke_alpha * ink).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    )));
                    ctx.stroke_path(&path);
                    for _ in 0..st.clips.len() {
                        ctx.pop_clip_path();
                    }
                    has_vello_draws = true;
                }
                pending_clip = None;
                path.truncate(0);
            }
            TypedInstruction::Shading(sh) => {
                // Flush any prior vector draws into `out` first so Z-order is exact.
                if has_vello_draws {
                    flush_vello_into_premul(&mut ctx, tw as u16, th as u16, &mut out);
                    ctx = SettledContext::new(tw as u16, th as u16, VelloSettings::default());
                    has_vello_draws = false;
                }
                let mut sh_rgba: Option<Vec<u8>> = None;
                if let Ok(Some(parsed)) = parse_ps_shading(res, &sh.0, st.ctm) {
                    let mut buf = vec![0u8; w * h * 4];
                    render_shadings_into(&[parsed], tw, th, &mut buf);
                    sh_rgba = Some(buf);
                } else if let Some(buf) = render_axial_or_radial_shading(res, &sh.0, st.ctm, tw, th)
                {
                    sh_rgba = Some(buf);
                } else {
                    // A mesh, a sampled function, a colour space with a profile.
                    *declined = true;
                }
                if let Some(sh_rgba) = sh_rgba {
                    // Rasterise active clip stack (if any) into an anti-aliased alpha mask.
                    let clip_alpha: Option<Vec<u8>> = if !st.clips.is_empty() {
                        let mut mctx =
                            SettledContext::new(tw as u16, th as u16, VelloSettings::default());
                        for (cp, cr) in &st.clips {
                            mctx.set_transform(Affine::IDENTITY);
                            mctx.set_fill_rule(*cr);
                            mctx.push_clip_path(cp);
                        }
                        mctx.set_transform(Affine::IDENTITY);
                        mctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(
                            255, 255, 255, 255,
                        )));
                        mctx.fill_rect(&Rect::new(0.0, 0.0, tw as f64, th as f64));
                        for _ in 0..st.clips.len() {
                            mctx.pop_clip_path();
                        }
                        let mut mpix = Pixmap::new(tw as u16, th as u16);
                        let mut mres = hayro::vello_cpu::Resources::new();
                        mctx.flush();
                        mctx.render_to_pixmap(&mut mres, &mut mpix);
                        Some(
                            mpix.take_unpremultiplied()
                                .into_iter()
                                .map(|p| p.a)
                                .collect(),
                        )
                    } else {
                        None
                    };

                    for i in 0..w * h {
                        let raw_a = sh_rgba[i * 4 + 3];
                        if raw_a == 0 {
                            continue;
                        }
                        let mask_a = clip_alpha.as_ref().map_or(1.0, |m| m[i] as f32 / 255.0);
                        if mask_a <= 1e-5 {
                            continue;
                        }
                        let sa = (raw_a as f32 / 255.0) * mask_a * st.fill_alpha;
                        let s = [
                            (sh_rgba[i * 4] as f32 / 255.0) * sa,
                            (sh_rgba[i * 4 + 1] as f32 / 255.0) * sa,
                            (sh_rgba[i * 4 + 2] as f32 / 255.0) * sa,
                            sa,
                        ];
                        out[i] = composite_premul(out[i], s, PdfBlendMode::Normal);
                    }
                }
            }
            // Text, images, fill-and-stroke: what a leaf holds beyond paths
            // and shadings is not in the texture.
            other => *declined |= !is_inert(&other),
        }
    }

    if has_vello_draws {
        flush_vello_into_premul(&mut ctx, tw as u16, th as u16, &mut out);
    }

    out
}

/// Replace a dash pattern too fine to resolve by a solid line, returning the
/// opacity that line needs to leave the same ink. Any other pattern is left
/// alone, at full opacity.
///
/// Dashing a line costs memory for every dash, and a pattern finer than a
/// pixel has as many as its author cares to ask for.
fn average_fine_dashes(dashes: &mut Vec<f64>, cap: Cap, line_width: f64, device_scale: f64) -> f32 {
    let Some(duty) = subpixel_dash_alpha(dashes, device_scale) else {
        return 1.0;
    };
    let ink = duty + gap_cap_alpha(dashes, cap, line_width);
    dashes.clear();
    ink.min(1.0) as f32
}

/// Evaluate ISO 32000-1 §8.7.4.5.4 (ShadingType 2 Axial) and §8.7.4.5.5
/// (ShadingType 3 Radial) shadings with FunctionType 2 (Exponential) or
/// FunctionType 3 (Stitching) color ramps.
fn render_axial_or_radial_shading<'a>(
    res: &Resources<'a>,
    name: &Name<'_>,
    ctm: Affine,
    width: u32,
    height: u32,
) -> Option<Vec<u8>> {
    let sh_dict = match res.get_shading(name)? {
        Object::Dict(d) => d,
        Object::Stream(s) => s.dict().clone(),
        _ => return None,
    };
    let sh_type = sh_dict.get::<i32>(keys::SHADING_TYPE)?;
    if sh_type != 2 && sh_type != 3 {
        return None;
    }

    let coords: Vec<f64> = sh_dict
        .get::<Array<'_>>(keys::COORDS)?
        .iter::<f64>()
        .collect();
    let domain_arr: Vec<f64> = sh_dict
        .get::<Array<'_>>(keys::DOMAIN)
        .map(|a| a.iter::<f64>().collect())
        .unwrap_or_else(|| vec![0.0, 1.0]);
    let t0 = domain_arr.first().copied().unwrap_or(0.0);
    let t1 = domain_arr.get(1).copied().unwrap_or(1.0);

    let (extend0, extend1) = sh_dict
        .get::<Array<'_>>(keys::EXTEND)
        .map(|a| {
            let v: Vec<bool> = a.iter::<bool>().collect();
            (
                v.first().copied().unwrap_or(false),
                v.get(1).copied().unwrap_or(false),
            )
        })
        .unwrap_or((false, false));

    let color_comps = match sh_dict.get::<Name<'_>>(keys::COLORSPACE).as_deref() {
        Some(b"DeviceGray") => 1usize,
        Some(b"DeviceCMYK") => 4usize,
        _ => 3usize,
    };

    let func = parse_1d_function(&sh_dict)?;
    let inv = ctm.inverse();
    let ic = inv.as_coeffs();
    let w = width as usize;
    let h = height as usize;
    let mut out = vec![0u8; w * h * 4];

    for py in 0..h {
        let fy = py as f64 + 0.5;
        for px in 0..w {
            let fx = px as f64 + 0.5;
            let ux = ic[0] * fx + ic[2] * fy + ic[4];
            let uy = ic[1] * fx + ic[3] * fy + ic[5];

            let s_opt = if sh_type == 2 {
                if coords.len() < 4 {
                    None
                } else {
                    let (x0, y0, x1, y1) = (coords[0], coords[1], coords[2], coords[3]);
                    let dx = x1 - x0;
                    let dy = y1 - y0;
                    let denom = dx * dx + dy * dy;
                    if denom <= 1e-18 {
                        None
                    } else {
                        Some(((ux - x0) * dx + (uy - y0) * dy) / denom)
                    }
                }
            } else if coords.len() < 6 {
                None
            } else {
                // Radial shading (ShadingType 3): solve |P - (C0 + s*dC)|^2 = (r0 + s*dr)^2.
                let (x0, y0, r0, x1, y1, r1) = (
                    coords[0], coords[1], coords[2], coords[3], coords[4], coords[5],
                );
                let dx = x1 - x0;
                let dy = y1 - y0;
                let dr = r1 - r0;
                let px0 = ux - x0;
                let py0 = uy - y0;
                let a = dx * dx + dy * dy - dr * dr;
                let b = -2.0 * (px0 * dx + py0 * dy + r0 * dr);
                let c = px0 * px0 + py0 * py0 - r0 * r0;
                if a.abs() < 1e-12 {
                    if b.abs() < 1e-12 {
                        None
                    } else {
                        let s = -c / b;
                        if r0 + s * dr >= 0.0 {
                            Some(s)
                        } else {
                            None
                        }
                    }
                } else {
                    let disc = b * b - 4.0 * a * c;
                    if disc < 0.0 {
                        None
                    } else {
                        let sq = disc.sqrt();
                        let s_hi = (-b + sq) / (2.0 * a);
                        let s_lo = (-b - sq) / (2.0 * a);
                        // ISO 32000-1: pick largest valid s in [0, 1] (or extended) with r(s) >= 0.
                        let valid = |s: f64| {
                            r0 + s * dr >= -1e-9
                                && ((0.0..=1.0).contains(&s)
                                    || (s < 0.0 && extend0)
                                    || (s > 1.0 && extend1))
                        };
                        let (first, second) = if s_hi >= s_lo {
                            (s_hi, s_lo)
                        } else {
                            (s_lo, s_hi)
                        };
                        if valid(first) {
                            Some(first)
                        } else if valid(second) {
                            Some(second)
                        } else {
                            None
                        }
                    }
                }
            };

            let Some(mut s) = s_opt else {
                continue;
            };
            if s < 0.0 {
                if !extend0 {
                    continue;
                }
                s = 0.0;
            } else if s > 1.0 {
                if !extend1 {
                    continue;
                }
                s = 1.0;
            }

            let t = t0 + (t1 - t0) * s;
            let vals = func.eval(t);
            let off = (py * w + px) * 4;
            match color_comps {
                1 => {
                    let g =
                        (vals.first().copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    out[off] = g;
                    out[off + 1] = g;
                    out[off + 2] = g;
                    out[off + 3] = 255;
                }
                4 => {
                    let cc = vals.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
                    let mm = vals.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                    let yy = vals.get(2).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                    let kk = vals.get(3).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                    out[off] = (((1.0 - cc) * (1.0 - kk)) * 255.0 + 0.5) as u8;
                    out[off + 1] = (((1.0 - mm) * (1.0 - kk)) * 255.0 + 0.5) as u8;
                    out[off + 2] = (((1.0 - yy) * (1.0 - kk)) * 255.0 + 0.5) as u8;
                    out[off + 3] = 255;
                }
                _ => {
                    out[off] =
                        (vals.first().copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    out[off + 1] =
                        (vals.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    out[off + 2] =
                        (vals.get(2).copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    out[off + 3] = 255;
                }
            }
        }
    }

    Some(out)
}

enum Simple1DFn {
    Exp {
        d0: f64,
        d1: f64,
        c0: Vec<f64>,
        c1: Vec<f64>,
        n: f64,
    },
    Stitch {
        d0: f64,
        d1: f64,
        bounds: Vec<f64>,
        encode: Vec<f64>,
        fns: Vec<Simple1DFn>,
    },
}

impl Simple1DFn {
    fn eval(&self, x: f64) -> Vec<f64> {
        match self {
            Self::Exp { d0, d1, c0, c1, n } => {
                let t = if (d1 - d0).abs() > 1e-18 {
                    ((x - d0) / (d1 - d0)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let tn = t.powf(*n);
                c0.iter()
                    .zip(c1.iter())
                    .map(|(&a, &b)| a + tn * (b - a))
                    .collect()
            }
            Self::Stitch {
                d0,
                d1,
                bounds,
                encode,
                fns,
            } => {
                let xc = x.clamp(*d0, *d1);
                let mut idx = 0usize;
                while idx < bounds.len() && xc >= bounds[idx] {
                    idx += 1;
                }
                idx = idx.min(fns.len().saturating_sub(1));
                let lo = if idx == 0 { *d0 } else { bounds[idx - 1] };
                let hi = if idx < bounds.len() { bounds[idx] } else { *d1 };
                let e0 = encode.get(idx * 2).copied().unwrap_or(0.0);
                let e1 = encode.get(idx * 2 + 1).copied().unwrap_or(1.0);
                let u = if (hi - lo).abs() > 1e-18 {
                    e0 + ((xc - lo) / (hi - lo)) * (e1 - e0)
                } else {
                    e0
                };
                fns[idx].eval(u)
            }
        }
    }
}

fn parse_1d_function(sh_dict: &Dict<'_>) -> Option<Simple1DFn> {
    let fn_dict = sh_dict.get::<Dict<'_>>(keys::FUNCTION)?;
    parse_1d_fn_dict(&fn_dict)
}

fn parse_1d_fn_dict(dict: &Dict<'_>) -> Option<Simple1DFn> {
    let ftype = dict.get::<i32>(keys::FUNCTION_TYPE)?;
    let dom: Vec<f64> = dict
        .get::<Array<'_>>(keys::DOMAIN)
        .map(|a| a.iter::<f64>().collect())
        .unwrap_or_else(|| vec![0.0, 1.0]);
    let d0 = dom.first().copied().unwrap_or(0.0);
    let d1 = dom.get(1).copied().unwrap_or(1.0);
    match ftype {
        2 => {
            let c0: Vec<f64> = dict
                .get::<Array<'_>>(keys::C0)
                .map(|a| a.iter::<f64>().collect())
                .unwrap_or_else(|| vec![0.0]);
            let c1: Vec<f64> = dict
                .get::<Array<'_>>(keys::C1)
                .map(|a| a.iter::<f64>().collect())
                .unwrap_or_else(|| vec![1.0]);
            let n = dict.get::<f64>(keys::N).unwrap_or(1.0);
            Some(Simple1DFn::Exp { d0, d1, c0, c1, n })
        }
        3 => {
            let bounds: Vec<f64> = dict
                .get::<Array<'_>>(keys::BOUNDS)
                .map(|a| a.iter::<f64>().collect())
                .unwrap_or_default();
            let encode: Vec<f64> = dict
                .get::<Array<'_>>(keys::ENCODE)
                .map(|a| a.iter::<f64>().collect())
                .unwrap_or_default();
            let mut fns = Vec::new();
            if let Some(arr) = dict.get::<Array<'_>>(keys::FUNCTIONS) {
                for sub in arr.iter::<Dict<'_>>() {
                    fns.push(parse_1d_fn_dict(&sub)?);
                }
            }
            if fns.is_empty() {
                return None;
            }
            Some(Simple1DFn::Stitch {
                d0,
                d1,
                bounds,
                encode,
                fns,
            })
        }
        _ => None,
    }
}

fn flush_vello_into_premul(ctx: &mut RenderContext, w: u16, h: u16, dst: &mut [[f32; 4]]) {
    let mut pixmap = Pixmap::new(w, h);
    let mut vres = hayro::vello_cpu::Resources::new();
    ctx.flush();
    ctx.render_to_pixmap(&mut vres, &mut pixmap);
    for (d, p) in dst
        .iter_mut()
        .zip(pixmap.take_unpremultiplied().into_iter())
    {
        if p.a == 0 {
            continue;
        }
        let sa = p.a as f32 / 255.0;
        let s = [
            (p.r as f32 / 255.0) * sa,
            (p.g as f32 / 255.0) * sa,
            (p.b as f32 / 255.0) * sa,
            sa,
        ];
        *d = composite_premul(*d, s, PdfBlendMode::Normal);
    }
}

#[allow(clippy::too_many_arguments)]
fn blit_baked_tex(
    canvas: &mut [[f32; 4]],
    dst_w: u32,
    dst_h: u32,
    src: &BakedTex,
    child_ctm: Affine,
    alpha: f32,
    bm: PdfBlendMode,
    smask: Option<&ActiveSMask>,
) {
    if alpha <= 1e-5 {
        return;
    }
    let (_, _, proj) = projected_bbox_size(src.bbox, child_ctm);
    let x0 = (proj.x0.floor() as i32).max(0) as usize;
    let x1 = (proj.x1.ceil() as i32).min(dst_w as i32).max(0) as usize;
    let y0 = (proj.y0.floor() as i32).max(0) as usize;
    let y1 = (proj.y1.ceil() as i32).min(dst_h as i32).max(0) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }

    let inv = child_ctm.inverse();
    let ic = inv.as_coeffs();
    let w = dst_w as usize;

    let slice = &mut canvas[y0 * w..y1 * w];
    for_each_row_mut(slice, w, |rel_y, row| {
        let py = (y0 + rel_y) as f64 + 0.5;
        for px_i in x0..x1 {
            let px = px_i as f64 + 0.5;
            let ux = ic[0] * px + ic[2] * py + ic[4];
            let uy = ic[1] * px + ic[3] * py + ic[5];
            let mut s = src.sample_bilinear(ux, uy);
            if s[3] <= 1e-5 {
                continue;
            }
            let mut mult = alpha;
            if let Some(sm) = smask {
                let mc = sm.inv_ctm.as_coeffs();
                let mx = mc[0] * px + mc[2] * py + mc[4];
                let my = mc[1] * px + mc[3] * py + mc[5];
                let ms = sm.tex.sample_bilinear(mx, my);
                let mask_val = match sm.subtype {
                    SMaskSubtype::Alpha => ms[3],
                    SMaskSubtype::Luminosity => {
                        // Composite mask group over `/BC` backdrop, then take ITU-R BT.601 luminance.
                        let inv_a = 1.0 - ms[3];
                        let r = ms[0] + sm.bc[0] * inv_a;
                        let g = ms[1] + sm.bc[1] * inv_a;
                        let b = ms[2] + sm.bc[2] * inv_a;
                        (0.30 * r + 0.59 * g + 0.11 * b).clamp(0.0, 1.0)
                    }
                };
                mult *= mask_val;
                if mult <= 1e-5 {
                    continue;
                }
            }
            s[0] *= mult;
            s[1] *= mult;
            s[2] *= mult;
            s[3] *= mult;
            row[px_i] = composite_premul(row[px_i], s, bm);
        }
    });
}

// ============================================================================
// Exact ISO 32000-1 §11.3.5 PDF Blend Modes (Premultiplied RGBA)
// ============================================================================

#[inline]
fn composite_premul(dst: [f32; 4], src: [f32; 4], bm: PdfBlendMode) -> [f32; 4] {
    let sa = src[3];
    if sa <= 1e-6 {
        return dst;
    }
    let da = dst[3];
    if da <= 1e-6 || bm == PdfBlendMode::Normal {
        let inv_sa = 1.0 - sa;
        return [
            src[0] + dst[0] * inv_sa,
            src[1] + dst[1] * inv_sa,
            src[2] + dst[2] * inv_sa,
            sa + da * inv_sa,
        ];
    }

    let inv_da = 1.0 / da;
    let inv_sa = 1.0 / sa;
    let cb = [
        (dst[0] * inv_da).clamp(0.0, 1.0),
        (dst[1] * inv_da).clamp(0.0, 1.0),
        (dst[2] * inv_da).clamp(0.0, 1.0),
    ];
    let cs = [
        (src[0] * inv_sa).clamp(0.0, 1.0),
        (src[1] * inv_sa).clamp(0.0, 1.0),
        (src[2] * inv_sa).clamp(0.0, 1.0),
    ];

    let blended = match bm {
        PdfBlendMode::Normal => cs,
        PdfBlendMode::Multiply => [cb[0] * cs[0], cb[1] * cs[1], cb[2] * cs[2]],
        PdfBlendMode::Screen => [
            cb[0] + cs[0] - cb[0] * cs[0],
            cb[1] + cs[1] - cb[1] * cs[1],
            cb[2] + cs[2] - cb[2] * cs[2],
        ],
        PdfBlendMode::Overlay => [
            hard_light(cs[0], cb[0]),
            hard_light(cs[1], cb[1]),
            hard_light(cs[2], cb[2]),
        ],
        PdfBlendMode::Darken => [cb[0].min(cs[0]), cb[1].min(cs[1]), cb[2].min(cs[2])],
        PdfBlendMode::Lighten => [cb[0].max(cs[0]), cb[1].max(cs[1]), cb[2].max(cs[2])],
        PdfBlendMode::ColorDodge => [
            color_dodge(cb[0], cs[0]),
            color_dodge(cb[1], cs[1]),
            color_dodge(cb[2], cs[2]),
        ],
        PdfBlendMode::ColorBurn => [
            color_burn(cb[0], cs[0]),
            color_burn(cb[1], cs[1]),
            color_burn(cb[2], cs[2]),
        ],
        PdfBlendMode::HardLight => [
            hard_light(cb[0], cs[0]),
            hard_light(cb[1], cs[1]),
            hard_light(cb[2], cs[2]),
        ],
        PdfBlendMode::SoftLight => [
            soft_light(cb[0], cs[0]),
            soft_light(cb[1], cs[1]),
            soft_light(cb[2], cs[2]),
        ],
        PdfBlendMode::Difference => [
            (cb[0] - cs[0]).abs(),
            (cb[1] - cs[1]).abs(),
            (cb[2] - cs[2]).abs(),
        ],
        PdfBlendMode::Exclusion => [
            cb[0] + cs[0] - 2.0 * cb[0] * cs[0],
            cb[1] + cs[1] - 2.0 * cb[1] * cs[1],
            cb[2] + cs[2] - 2.0 * cb[2] * cs[2],
        ],
        PdfBlendMode::Hue => set_lum(set_sat(cs, sat(cb)), lum(cb)),
        PdfBlendMode::Saturation => set_lum(set_sat(cb, sat(cs)), lum(cb)),
        PdfBlendMode::Color => set_lum(cs, lum(cb)),
        PdfBlendMode::Luminosity => set_lum(cb, lum(cs)),
    };

    let one_m_da = 1.0 - da;
    let one_m_sa = 1.0 - sa;
    let out_a = sa + da * one_m_sa;
    let r = sa * (one_m_da * cs[0] + da * blended[0]) + one_m_sa * dst[0];
    let g = sa * (one_m_da * cs[1] + da * blended[1]) + one_m_sa * dst[1];
    let b = sa * (one_m_da * cs[2] + da * blended[2]) + one_m_sa * dst[2];
    [r, g, b, out_a]
}

#[inline]
fn hard_light(b: f32, s: f32) -> f32 {
    if s <= 0.5 {
        b * (2.0 * s)
    } else {
        let s2 = 2.0 * s - 1.0;
        b + s2 - b * s2
    }
}

#[inline]
fn color_dodge(b: f32, s: f32) -> f32 {
    if b <= 0.0 {
        0.0
    } else if s >= 1.0 {
        1.0
    } else {
        (b / (1.0 - s)).min(1.0)
    }
}

#[inline]
fn color_burn(b: f32, s: f32) -> f32 {
    if b >= 1.0 {
        1.0
    } else if s <= 0.0 {
        0.0
    } else {
        1.0 - ((1.0 - b) / s).min(1.0)
    }
}

#[inline]
fn soft_light(b: f32, s: f32) -> f32 {
    if s <= 0.5 {
        b - (1.0 - 2.0 * s) * b * (1.0 - b)
    } else {
        let d = if b <= 0.25 {
            ((16.0 * b - 12.0) * b + 4.0) * b
        } else {
            b.sqrt()
        };
        b + (2.0 * s - 1.0) * (d - b)
    }
}

#[inline]
fn lum(c: [f32; 3]) -> f32 {
    0.30 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

#[inline]
fn sat(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

#[inline]
fn clip_color(mut c: [f32; 3]) -> [f32; 3] {
    let l = lum(c);
    let n = c[0].min(c[1]).min(c[2]);
    let x = c[0].max(c[1]).max(c[2]);
    if n < 0.0 {
        let inv = 1.0 / (l - n).max(1e-6);
        for v in &mut c {
            *v = l + (*v - l) * l * inv;
        }
    }
    if x > 1.0 {
        let inv = 1.0 / (x - l).max(1e-6);
        for v in &mut c {
            *v = l + (*v - l) * (1.0 - l) * inv;
        }
    }
    [
        c[0].clamp(0.0, 1.0),
        c[1].clamp(0.0, 1.0),
        c[2].clamp(0.0, 1.0),
    ]
}

#[inline]
fn set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let d = l - lum(c);
    clip_color([c[0] + d, c[1] + d, c[2] + d])
}

#[inline]
fn set_sat(mut c: [f32; 3], s: f32) -> [f32; 3] {
    let mut idx = [0usize, 1, 2];
    if c[idx[0]] > c[idx[1]] {
        idx.swap(0, 1);
    }
    if c[idx[1]] > c[idx[2]] {
        idx.swap(1, 2);
    }
    if c[idx[0]] > c[idx[1]] {
        idx.swap(0, 1);
    }
    let (lo, mid, hi) = (idx[0], idx[1], idx[2]);
    if c[hi] > c[lo] {
        c[mid] = ((c[mid] - c[lo]) * s) / (c[hi] - c[lo]);
        c[hi] = s;
    } else {
        c[mid] = 0.0;
        c[hi] = 0.0;
    }
    c[lo] = 0.0;
    c
}

// ============================================================================
// Filtered Page Overlay (Text & Non-Heavy Vectors via `hayro_interpret`)
// ============================================================================

/// Replace `/HeavyName Do` invocations, and the first `shadings` uses of
/// `/Name sh`, in a PDF content stream with ASCII spaces so `hayro_interpret`
/// renders text and ordinary paths without repeating what is already on the
/// canvas.
///
/// `None` if the stream does not hold that many `sh`: this scan and the
/// interpreter then read it differently, and which to blank is anyone's guess.
fn blank_canvas_ops(
    stream: &[u8],
    heavy_names: &HashSet<Vec<u8>>,
    mut shadings: usize,
) -> Option<Vec<u8>> {
    let mut out = stream.to_vec();
    let len = out.len();
    let mut i = 0usize;

    let is_ws = |b: u8| matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x00 | 0x0c);
    let is_delim = |b: u8| {
        is_ws(b)
            || matches!(
                b,
                b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
            )
    };

    while i < len {
        match out[i] {
            b'(' => {
                // Skip literal string with balanced parentheses and escapes.
                i += 1;
                let mut depth = 1usize;
                while i < len && depth > 0 {
                    match out[i] {
                        b'\\' => i += 2,
                        b'(' => {
                            depth += 1;
                            i += 1;
                        }
                        b')' => {
                            depth -= 1;
                            i += 1;
                        }
                        _ => i += 1,
                    }
                }
            }
            b'%' => {
                while i < len && out[i] != b'\n' && out[i] != b'\r' {
                    i += 1;
                }
            }
            b'/' => {
                let start = i;
                i += 1;
                let name_start = i;
                while i < len && !is_delim(out[i]) {
                    i += 1;
                }
                let heavy = heavy_names.contains(&out[name_start..i]);
                if heavy || shadings > 0 {
                    let mut j = i;
                    // Skip whitespace and inline comments between `/Name` and `Do`.
                    while j < len {
                        if is_ws(out[j]) {
                            j += 1;
                        } else if out[j] == b'%' {
                            while j < len && out[j] != b'\n' && out[j] != b'\r' {
                                j += 1;
                            }
                        } else {
                            break;
                        }
                    }
                    let ends = j + 2 <= len && (j + 2 == len || is_delim(out[j + 2]));
                    let is_do = ends && heavy && &out[j..j + 2] == b"Do";
                    let is_sh = ends && shadings > 0 && &out[j..j + 2] == b"sh";
                    if is_do || is_sh {
                        shadings -= usize::from(is_sh);
                        for b in &mut out[start..j + 2] {
                            *b = b' ';
                        }
                        i = j + 2;
                    }
                }
            }
            _ => i += 1,
        }
    }

    (shadings == 0).then_some(out)
}

/// Transparent-background `hayro_interpret::Device` for rendering page text
/// and light vector overlays on top of baked Form XObject textures.
struct OverlayDevice {
    ctx: SettledContext,
    width: u16,
    height: u16,
    outline_cache: HashMap<u128, Rc<BezPath>>,
    /// For each clip in force, the bounds of what it and those below it leave.
    clip_bounds: Vec<Rect>,
    /// Set when the page asked for something this device leaves out.
    undrawn: bool,
}

impl OverlayDevice {
    fn new(width: u16, height: u16) -> Self {
        Self {
            ctx: SettledContext::new(width, height, VelloSettings::default()),
            width,
            height,
            outline_cache: HashMap::new(),
            clip_bounds: Vec::new(),
            undrawn: false,
        }
    }

    /// The part of the canvas a drawing can still reach.
    fn visible(&self) -> Rect {
        let canvas = Rect::new(0.0, 0.0, self.width.into(), self.height.into());
        self.clip_bounds.last().copied().unwrap_or(canvas)
    }

    /// Paint with `shading`, faded by `ink`, what is drawn next under
    /// `transform` inside `bounds`, which are in device space.
    ///
    /// The shading is sampled once per device pixel, at its centre, in a
    /// pixmap laid exactly over the pixels it is for, so nothing resamples it
    /// and its detail is the page's own. `false` if there is nothing to draw.
    fn set_shading_paint(
        &mut self,
        shading: &ShadingPattern,
        transform: Affine,
        bounds: Rect,
        ink: f32,
    ) -> bool {
        // Inside the canvas, whose edges are whole pixels, rounding outwards
        // cannot leave it.
        let area = bounds.intersect(self.visible()).expand();
        let (w, h) = (area.width() as usize, area.height() as usize);
        if w == 0 || h == 0 {
            return false;
        }
        let to_user = transform.inverse();
        if !to_user.is_finite() {
            self.undrawn = true;
            return false;
        }

        let encoded = shading.encode();
        let mut samples = vec![[0.0f32; 4]; w * h];
        for_each_row_mut(&mut samples, w, |y, row| {
            for (x, sample) in row.iter_mut().enumerate() {
                let centre = Point::new(area.x0 + x as f64 + 0.5, area.y0 + y as f64 + 0.5);
                *sample = encoded.sample(encoded.base_transform * centre);
                sample[3] *= ink;
            }
        });
        let pixels = samples
            .into_iter()
            .map(|c| AlphaColor::<Srgb>::new(c).premultiply().to_rgba8())
            .collect();
        self.ctx
            .set_paint_transform(to_user * Affine::translate((area.x0, area.y0)));
        self.ctx.set_paint(PaintType::Image(VelloImage {
            image: ImageSource::Pixmap(Arc::new(Pixmap::from_parts(pixels, w as u16, h as u16))),
            sampler: ImageSampler {
                quality: ImageQuality::Low,
                ..ImageSampler::default()
            },
        }));
        true
    }

    fn finish_premul(mut self) -> Vec<[f32; 4]> {
        let mut pixmap = Pixmap::new(self.width, self.height);
        let mut res = hayro::vello_cpu::Resources::new();
        self.ctx.flush();
        self.ctx.render_to_pixmap(&mut res, &mut pixmap);
        pixmap
            .take_unpremultiplied()
            .into_iter()
            .map(|p| {
                let a = p.a as f32 / 255.0;
                [
                    (p.r as f32 / 255.0) * a,
                    (p.g as f32 / 255.0) * a,
                    (p.b as f32 / 255.0) * a,
                    a,
                ]
            })
            .collect()
    }
}

impl<'a> Device<'a> for OverlayDevice {
    fn set_soft_mask(&mut self, mask: Option<SoftMask<'a>>) {
        self.undrawn |= mask.is_some();
    }
    fn set_blend_mode(&mut self, blend_mode: BlendMode) {
        self.undrawn |= blend_mode != BlendMode::Normal;
    }

    fn draw_path(
        &mut self,
        path: &BezPath,
        transform: Affine,
        paint: &Paint<'a>,
        draw_mode: &PathDrawMode,
    ) {
        // How far past the path its paint can land, in device pixels.
        let mut reach = 0.0;
        let mut ink = 1.0;
        if let PathDrawMode::Stroke(props) = draw_mode {
            let scale = max_scale_factor(transform).max(1e-12);
            // A line thinner than a pixel covers that much less of it. Only
            // a width of nought asks for the thinnest line there is, one
            // pixel, as does the width `hayro` strokes with where a filled
            // path has none.
            let width = if props.line_width <= 0.001 {
                1.0 / scale
            } else {
                props.line_width as f64
            };
            let mut dashes: Vec<f64> = props.dash_array.iter().map(|&v| v as f64).collect();
            ink = average_fine_dashes(&mut dashes, props.line_cap, width, scale);
            // A mitre reaches its limit, and a square cap its diagonal.
            let furthest = match props.line_join {
                Join::Miter => (props.miter_limit as f64).max(std::f64::consts::SQRT_2),
                _ => std::f64::consts::SQRT_2,
            };
            // `scale` is that of the longer axis; skewed, the two can add up.
            reach = 0.5 * width * scale * std::f64::consts::SQRT_2 * furthest;
            self.ctx.set_stroke(
                Stroke::new(width)
                    .with_caps(props.line_cap)
                    .with_join(props.line_join)
                    .with_miter_limit(props.miter_limit as f64)
                    .with_dashes(props.dash_offset as f64, dashes),
            );
        }

        // A shading's `/BBox` is a clip on everything painted with it.
        let mut shading_clip = None;
        match paint {
            Paint::Color(color) => {
                let [r, g, b, a] = color.to_rgba().to_rgba8();
                let a = (a as f32 * ink + 0.5) as u8;
                if a == 0 {
                    return;
                }
                self.ctx
                    .set_paint(PaintType::Solid(AlphaColor::from_rgba8(r, g, b, a)));
            }
            Paint::Pattern(pattern) => {
                let Pattern::Shading(shading) = pattern.as_ref() else {
                    self.undrawn = true;
                    return;
                };
                let bounds = (transform * path).control_box().inflate(reach, reach);
                if !self.set_shading_paint(shading, transform, bounds, ink) {
                    return;
                }
                shading_clip = shading.shading.clip_path.as_ref();
            }
        }
        if let Some(clip) = shading_clip {
            self.ctx.set_transform(Affine::IDENTITY);
            self.ctx.set_fill_rule(VelloFill::NonZero);
            self.ctx.push_clip_path(clip);
        }
        self.ctx.set_transform(transform);
        match draw_mode {
            PathDrawMode::Fill(rule) => {
                self.ctx.set_fill_rule(match rule {
                    FillRule::NonZero => VelloFill::NonZero,
                    FillRule::EvenOdd => VelloFill::EvenOdd,
                });
                self.ctx.fill_path(path);
            }
            PathDrawMode::Stroke(_) => self.ctx.stroke_path(path),
        }
        if shading_clip.is_some() {
            self.ctx.pop_clip_path();
        }
        self.ctx.reset_paint_transform();
    }

    fn push_clip_path(&mut self, clip_path: &ClipPath) {
        self.ctx.set_transform(Affine::IDENTITY);
        self.ctx.set_fill_rule(match clip_path.fill {
            FillRule::NonZero => VelloFill::NonZero,
            FillRule::EvenOdd => VelloFill::EvenOdd,
        });
        self.ctx.push_clip_path(&clip_path.path);
        let bounds = self.visible().intersect(clip_path.path.control_box());
        self.clip_bounds.push(bounds);
    }

    fn pop_clip_path(&mut self) {
        if self.clip_bounds.pop().is_some() {
            self.ctx.pop_clip_path();
        }
    }

    fn push_transparency_group(
        &mut self,
        opacity: f32,
        mask: Option<SoftMask<'a>>,
        blend_mode: BlendMode,
    ) {
        self.undrawn |= opacity < 1.0 || mask.is_some() || blend_mode != BlendMode::Normal;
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
            self.undrawn |= !matches!(draw_mode, GlyphDrawMode::Invisible);
            return;
        };
        let Glyph::Outline(o) = glyph else {
            self.undrawn = true;
            return;
        };
        let id = o.identifier().cache_key();
        let outline = self
            .outline_cache
            .entry(id)
            .or_insert_with(|| Rc::new(o.outline()))
            .clone();
        self.draw_path(
            &outline,
            transform * glyph_transform,
            paint,
            &PathDrawMode::Fill(FillRule::NonZero),
        );
    }

    fn draw_image(&mut self, _image: InterpretImage<'a, '_>, _transform: Affine) {
        self.undrawn = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hayro::hayro_syntax::Pdf;
    use hayro::{RenderCache, RenderSettings};
    use std::time::{Duration, Instant};

    /// Device pixels along each side of the page, which is 200 units square.
    const SIDE: u32 = 400;
    /// Where the baked forms go: the top left quarter, in device pixels.
    const BAKED: (u32, u32, u32, u32) = (0, 0, 200, 200);
    /// Everything below them.
    const BELOW: (u32, u32, u32, u32) = (0, 204, 400, 400);

    const HEAVY: &str = "q .1 0 0 .1 0 100 cm /Heavy Do Q ";

    fn stream(dict: &str, data: &str) -> String {
        format!(
            "<< {dict} /Length {} >>\nstream\n{data}\nendstream",
            data.len()
        )
    }

    /// A page whose `/Heavy` is four levels of forms, five to a level, over a
    /// green leaf. Besides the graphics `states`, it has the shadings `/Axial`,
    /// `/Radial`, `/Boxed` and `/Fn`, and the first three as patterns too.
    fn page(content: &str, states: &str, leaf: &str) -> Pdf {
        let form = "/Type /XObject /Subtype /Form /BBox [0 0 1000 1000]";
        let ramp = "/Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >>";
        let axial = format!("/ShadingType 2 /ColorSpace /DeviceRGB /Coords [20 0 180 40] {ramp}");
        let radial = format!(
            "/ShadingType 3 /ColorSpace /DeviceRGB /Coords [60 50 5 90 50 45] {ramp} /Extend [true false]"
        );
        let mut objects = vec![
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".to_string(),
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R /Resources << \
                 /XObject << /Heavy 14 0 R /Leaf 15 0 R >> \
                 /Shading << /Axial 5 0 R /Radial 6 0 R /Boxed 7 0 R /Fn 8 0 R >> \
                 /Pattern << /PAxial << /PatternType 2 /Shading 5 0 R >> \
                 /PRadial << /PatternType 2 /Shading 6 0 R /Matrix [1.5 .2 0 1 -20 0] >> \
                 /PBoxed << /PatternType 2 /Shading 7 0 R >> /Tiles 16 0 R >> \
                 /ExtGState << /Half << /ca .5 /CA .5 >> {states} >> >> >>"
            ),
            stream("", content),
            format!("<< {axial} /Extend [true true] >>"),
            format!("<< {radial} >>"),
            format!("<< {axial} /BBox [50 20 120 70] /Extend [true true] >>"),
            "<< /ShadingType 1 /ColorSpace /DeviceRGB /Domain [0 200 0 200] /Function 9 0 R >>"
                .to_string(),
            stream(
                "/FunctionType 4 /Domain [0 200 0 200] /Range [0 1 0 1 0 1]",
                "{ 8 mul sin 1 add 2 div exch 8 mul sin 1 add 2 div 0.25 }",
            ),
            stream(form, leaf),
        ];
        for level in 11..=14 {
            objects.push(stream(
                &format!(
                    "{form} /Resources << /XObject << /F {} 0 R >> >>",
                    level - 1
                ),
                "q .5 0 0 .5 0 0 cm /F Do Q q .5 0 0 .5 500 0 cm /F Do Q \
                 q .5 0 0 .5 0 500 cm /F Do Q q .5 0 0 .5 500 500 cm /F Do Q \
                 q .5 0 0 .5 250 250 cm /F Do Q",
            ));
        }
        // The shape the hardened page draws once, large and turned.
        objects.push(stream(
            &format!("{form} /Resources << /Shading << /Fn 8 0 R >> >>"),
            "q 100 5 m 195 100 l 100 195 l 5 100 l h W n /Fn sh Q",
        ));
        objects.push(stream(
            "/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 9 9] /XStep 9 /YStep 9 \
             /Resources << >>",
            "1 0 0 rg 0 0 5 5 re f",
        ));

        objects.push(stream(
            &format!("{form} /Group << /S /Transparency /CS /DeviceGray >>"),
            "1 g 0 0 1000 1000 re f",
        ));

        let mut out = String::from("%PDF-1.7\n");
        let mut offsets = Vec::new();
        for (i, body) in objects.iter().enumerate() {
            offsets.push(out.len());
            out += &format!("{} 0 obj\n{body}\nendobj\n", i + 1);
        }
        let xref = out.len();
        out += &format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1);
        for offset in offsets {
            out += &format!("{offset:010} 00000 n \n");
        }
        out += &format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        );
        Pdf::new(Arc::new(out.into_bytes())).expect("a well-formed document")
    }

    const GREEN_LEAF: &str = "0 .6 0 rg 0 0 1000 1000 re f";

    fn plain(content: &str) -> Pdf {
        page(content, "", GREEN_LEAF)
    }

    fn cached(pdf: &Pdf) -> Option<Vec<u8>> {
        let k = f64::from(SIDE) / 200.0;
        let base = Affine::new([k, 0.0, 0.0, -k, 0.0, f64::from(SIDE)]);
        try_render_form_dag(&pdf.pages()[0], pdf.xref(), base, SIDE, SIDE)
            .expect("no error")
            .map(|raster| raster.rgba)
    }

    fn stock(pdf: &Pdf) -> Vec<u8> {
        let k = SIDE as f32 / 200.0;
        let settings = RenderSettings {
            x_scale: k,
            y_scale: k,
            width: Some(SIDE as u16),
            height: Some(SIDE as u16),
            bg_color: AlphaColor::from_rgba8(255, 255, 255, 255),
        };
        let page = &pdf.pages()[0];
        hayro::render(
            page,
            &RenderCache::new(),
            &InterpreterSettings::default(),
            &settings,
        )
        .data_as_u8_slice()
        .to_vec()
    }

    fn pixels(image: &[u8], area: (u32, u32, u32, u32)) -> impl Iterator<Item = [f64; 3]> + '_ {
        let (x0, y0, x1, y1) = area;
        (y0..y1).flat_map(move |y| {
            (x0..x1).map(move |x| {
                let i = ((y * SIDE + x) * 4) as usize;
                [image[i], image[i + 1], image[i + 2]].map(f64::from)
            })
        })
    }

    /// Mean level of each channel over an area.
    fn mean(image: &[u8], area: (u32, u32, u32, u32)) -> [f64; 3] {
        let (mut sum, mut n) = ([0.0; 3], 0.0);
        for p in pixels(image, area) {
            (0..3).for_each(|c| sum[c] += p[c]);
            n += 1.0;
        }
        sum.map(|v| v / n)
    }

    /// Mean difference per channel over an area.
    fn difference(a: &[u8], b: &[u8], area: (u32, u32, u32, u32)) -> f64 {
        let (mut sum, mut n) = (0.0, 0.0);
        for (p, q) in pixels(a, area).zip(pixels(b, area)) {
            sum += (0..3).map(|c| (p[c] - q[c]).abs()).sum::<f64>();
            n += 3.0;
        }
        sum / n
    }

    fn assert_levels(got: [f64; 3], want: [f64; 3], within: f64, what: &str) {
        let close = (0..3).all(|c| (got[c] - want[c]).abs() <= within);
        assert!(close, "{what}: got {got:?}, wanted about {want:?}");
    }

    #[test]
    fn shaded_paint_over_baked_forms_is_the_paint_hayro_draws() {
        for (what, content) in [
            ("axial fill", "/Pattern cs /PAxial scn 10 10 180 80 re f"),
            (
                "radial fill, turned",
                "/Pattern cs /PRadial scn q .9 .3 -.3 .9 20 0 cm 10 10 130 60 re f Q",
            ),
            (
                "even-odd fill",
                "/Pattern cs /PAxial scn 10 10 180 80 re 40 30 100 40 re f*",
            ),
            ("shading box", "/Pattern cs /PBoxed scn 10 10 180 80 re f"),
            (
                "faded fill",
                "/Half gs /Pattern cs /PAxial scn 10 10 180 80 re f",
            ),
            (
                "stroke",
                "/Pattern CS /PAxial SCN 14 w 1 J 20 20 m 100 85 l 180 20 l S",
            ),
            (
                "sh in a clip",
                "q 100 5 m 180 50 l 100 95 l 20 50 l h W n /Axial sh Q",
            ),
            ("faded sh", "/Half gs q 20 10 90 70 re W n /Radial sh Q"),
            ("sh in a turned form", "q .35 .3 -.3 .35 90 0 cm /Leaf Do Q"),
            (
                "paint above and below",
                "1 1 0 rg 0 0 90 90 re f /Pattern cs /PAxial scn \
              30 30 100 40 re f 0 g 60 0 20 60 re f",
            ),
        ] {
            let pdf = plain(&format!("{HEAVY} {content}"));
            let got = cached(&pdf).unwrap_or_else(|| panic!("{what}: declined"));
            let want = stock(&pdf);
            let blank = vec![255u8; got.len()];
            assert!(
                difference(&want, &blank, BELOW) > 5.0,
                "{what}: an empty test"
            );
            let off = difference(&got, &want, BELOW);
            assert!(off < 1.0, "{what}: {off} levels from hayro");
            assert_levels(mean(&got, BAKED), [0.0, 153.0, 0.0], 2.0, "the forms");
        }
    }

    /// The shading's own detail, not a resampling of it.
    #[test]
    fn a_shaded_form_is_as_sharp_as_its_function() {
        let pdf = plain(&format!("{HEAVY} q .5 0 0 .5 0 0 cm /Leaf Do Q"));
        let got = cached(&pdf).expect("accepted");
        // Unit space is one device pixel here, and y runs the other way.
        for (x, y) in [(100u32, 100u32), (60, 100), (99, 47), (123, 131)] {
            let wave = |v: u32| {
                let degrees = (f64::from(v) + 0.5) * 8.0;
                (degrees.to_radians().sin() + 1.0) / 2.0 * 255.0
            };
            let i = (((SIDE - 1 - y) * SIDE + x) * 4) as usize;
            let pixel = [got[i], got[i + 1], got[i + 2]].map(f64::from);
            assert_levels(
                pixel,
                [wave(y), wave(x), 63.75],
                1.5,
                "a pixel of the function",
            );
        }
    }

    #[test]
    fn a_page_shading_keeps_its_place_in_the_paint_order() {
        // Under the forms and the rectangle: the canvas has it, so the
        // overlay must not lay it over them again.
        let under = plain(&format!(
            "/Fn sh % /Fn sh\n {HEAVY} 1 1 0 rg 0 0 100 100 re f"
        ));
        let got = cached(&under).expect("accepted");
        assert_levels(mean(&got, BAKED), [0.0, 153.0, 0.0], 2.0, "forms over sh");
        assert_levels(
            mean(&got, (0, 204, 200, 400)),
            [255.0, 255.0, 0.0],
            1.0,
            "fill over sh",
        );
        assert!(difference(&got, &stock(&under), BELOW) < 1.0);

        // Over the rectangle, which is in the overlay.
        let over = plain(&format!("{HEAVY} 1 1 0 rg 0 0 200 90 re f /Fn sh"));
        let got = cached(&over).expect("accepted");
        assert!(difference(&got, &stock(&over), (0, 0, SIDE, SIDE)) < 1.0);

        // Between a drawing and the forms, neither layer can hold it.
        assert!(cached(&plain(&format!("0 0 50 50 re f /Fn sh {HEAVY}"))).is_none());
        assert!(cached(&plain(&format!("q 0 0 50 50 re W n /Fn sh Q {HEAVY}"))).is_none());
    }

    #[test]
    fn a_paint_the_overlay_lacks_still_declines_the_page() {
        let states = "/Masked << /SMask << /S /Alpha /G 17 0 R >> >> \
                      /Multiply << /BM /Multiply >>";
        for (content, states) in [
            ("/Pattern cs /Tiles scn 0 0 90 90 re f", ""),
            ("/Masked gs /Pattern cs /PAxial scn 0 0 90 90 re f", states),
            ("/Multiply gs q 0 0 90 90 re W n /Axial sh Q", states),
        ] {
            let pdf = page(&format!("{HEAVY} {content}"), states, GREEN_LEAF);
            assert!(cached(&pdf).is_none(), "{content}");
        }
    }

    #[test]
    fn a_thin_line_over_baked_forms_covers_its_own_width() {
        // Two device pixels to the unit. Fifty lines share the band.
        let tone = |width: &str| {
            let lines: String = (0..50)
                .map(|i| format!("0 {0} m 200 {0} l ", 10.0 + 0.8 * f64::from(i)))
                .collect();
            let pdf = plain(&format!("{HEAVY} 0 G {width} w {lines} S"));
            255.0 - mean(&cached(&pdf).expect("accepted"), (0, 310, 400, 370))[0]
        };
        // Lines are 1.6 pixels apart.
        assert!(
            (tone(".1") - 255.0 * 0.2 / 1.6).abs() < 3.0,
            "{}",
            tone(".1")
        );
        assert!((tone("0") - 255.0 * 1.0 / 1.6).abs() < 3.0, "{}", tone("0"));
    }

    #[test]
    fn blanking_removes_only_what_the_canvas_holds() {
        let heavy = HashSet::from([b"H".to_vec()]);
        let text = |s: &str, n| {
            blank_canvas_ops(s.as_bytes(), &heavy, n).map(|v| String::from_utf8(v).unwrap())
        };
        assert_eq!(text("/S sh /H Do /S sh", 1).unwrap(), "            /S sh");
        assert_eq!(text("/H Do /L Do /S sh", 0).unwrap(), "      /L Do /S sh");
        assert_eq!(text("(/S sh) Tj /S shx", 0).unwrap(), "(/S sh) Tj /S shx");
        assert_eq!(text("(/S sh) Tj /S shx", 1), None);
    }

    #[test]
    fn a_dash_storm_over_baked_forms_is_its_average_tone() {
        // Expanded, each of these lines would be two hundred million dashes.
        for (cap, share) in [(0, 0.25), (2, 1.0)] {
            let content = format!(
                "{HEAVY} 0 0 1 RG {cap} J 20 w [.00000025 .00000075] 0 d 0 50 m 200 50 l S"
            );
            let started = Instant::now();
            let got = cached(&plain(&content)).expect("accepted");
            assert!(started.elapsed() < Duration::from_secs(20));
            let rest = 255.0 * (1.0 - share);
            assert_levels(
                mean(&got, (10, 285, 390, 315)),
                [rest, rest, 255.0],
                1.0,
                "storm",
            );
            assert_levels(
                mean(&got, (10, 340, 390, 400)),
                [255.0; 3],
                0.0,
                "beside it",
            );
        }
        // The same average, of a shading.
        let content = format!(
            "{HEAVY} /Pattern CS /PAxial SCN 20 w [.00000025 .00000075] 0 d 0 50 m 200 50 l S"
        );
        let solid = cached(&plain(&content.replace("[.00000025 .00000075]", "[]"))).unwrap();
        let got = cached(&plain(&content)).expect("accepted");
        let band = (10, 285, 390, 315);
        let want = mean(&solid, band).map(|v| 255.0 - (255.0 - v) * 0.25);
        assert_levels(mean(&got, band), want, 1.5, "shaded storm");
    }

    #[test]
    fn a_dash_storm_in_a_cached_leaf_is_its_average_tone() {
        let leaf = |dash: &str| format!("0 0 1 RG 1000 w {dash} 0 d 0 500 m 1000 500 l S");
        let bake = |leaf: &str| {
            let pdf = page(HEAVY, "", leaf);
            let page = &pdf.pages()[0];
            let mut declined = false;
            let bbox = Rect::new(0.0, 0.0, 1000.0, 1000.0);
            let tex = bake_leaf_form(
                leaf.as_bytes(),
                page.resources(),
                bbox,
                256,
                256,
                &mut declined,
            );
            assert!(!declined);
            (tex, cached(&pdf).expect("accepted"))
        };
        let started = Instant::now();
        let (tex, drawn) = bake(&leaf("[.000001 .000003]"));
        assert!(started.elapsed() < Duration::from_secs(20));
        for p in &tex {
            assert!(
                (p[3] - 0.25).abs() < 0.01 && (p[2] - p[3]).abs() < 0.01,
                "{p:?}"
            );
        }
        // Overlapping a quarter at a time, the copies only build up; no gap
        // is left white, and nothing but blue is laid down.
        let [r, g, b] = mean(&drawn, (4, 4, 196, 196));
        assert!((r - g).abs() < 0.5 && r < 200.0 && b > 254.0, "{r} {g} {b}");

        // A pattern the texture can show is still drawn as dashes.
        let (tex, _) = bake(&leaf("[250 250]"));
        assert!(tex[128 * 256 + 20][3] > 0.99 && tex[128 * 256 + 90][3] < 0.01);
    }

    #[test]
    fn only_dashes_too_fine_to_see_are_averaged() {
        let mut coarse = vec![3.0, 1.0];
        assert_eq!(average_fine_dashes(&mut coarse, Cap::Butt, 1.0, 1.0), 1.0);
        assert_eq!(coarse, [3.0, 1.0]);

        let mut fine = vec![0.1, 0.3];
        assert!((average_fine_dashes(&mut fine, Cap::Butt, 9.0, 1.0) - 0.25).abs() < 1e-6);
        assert!(fine.is_empty());
        // Square caps wider than the gap close it.
        assert_eq!(
            average_fine_dashes(&mut vec![0.1, 0.3], Cap::Square, 9.0, 1.0),
            1.0
        );
        assert_eq!(
            average_fine_dashes(&mut Vec::new(), Cap::Butt, 1.0, 1.0),
            1.0
        );
    }
}
