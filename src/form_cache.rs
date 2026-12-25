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
//! A texture is resampled once for every level of form above it. Resolve
//! detail across the projected pixel footprint before compositing, while
//! its colour and coverage are still premultiplied.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use hayro::hayro_interpret::font::{Glyph, GlyphRun};
use hayro::hayro_interpret::pattern::{Pattern, ShadingPattern};
use hayro::hayro_interpret::{
    interpret, BlendMode, ClipPath, Context as InterpretContext, Device, DrawMode, DrawProps,
    FillRule, Image as InterpretImage, ImageDrawProps, InterpreterCache, InterpreterSettings,
    Paint, SoftMask,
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

use crate::error::{ReaderError, Result};
use crate::pdf_fast::{
    affine_from_pdf_array, cmyk_to_rgb, count_form_nodes, device_components_to_rgb, f64_to_u8,
    gap_cap_alpha, is_device_color_space, max_scale_factor, parse_ps_shading, render_shadings_into,
    subpixel_dash_alpha,
};
use crate::raster::Raster;
use crate::settled::SettledContext;

/// Minimum expanded Form XObject fanout before switching to hierarchical
/// texture caching (keeps ordinary documents on the standard `hayro` path).
pub(crate) const FORM_DAG_FANOUT_THRESHOLD: u64 = 500;

/// Minimum fanout for an individual top-level Form XObject to be baked.
const HEAVY_FORM_THRESHOLD: u64 = 200;

/// Placements per distinct form before textures are worth baking.
const MIN_REUSE: u64 = 4;

/// Whether forms are placed often enough, and share enough of their parts,
/// for each to be drawn once and reused. `distinct` may count a form again at
/// another depth, which only errs towards drawing it directly.
pub(crate) fn is_shared_graph(placements: u64, distinct: usize) -> bool {
    placements >= FORM_DAG_FANOUT_THRESHOLD && placements >= MIN_REUSE * distinct as u64
}

/// Largest graph to draw placement by placement if its textures do not fit.
const MAX_RETRIED_FANOUT: u64 = 20_000;
const CYCLE: &str = "cyclic form or mask";

/// Maximum texture edge for a single baked Form XObject.
const MAX_TEX_DIM: u32 = 1536;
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
    tex: TextureStack,
    /// Backdrop colour used for luminosity masks when the mask group is transparent.
    bc: [f32; 3],
    /// Transform from destination pixels to mask texels.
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
    textures: HashMap<TextureKey, TextureStack>,
    active: HashSet<FormSource>,
    pixels: usize,
    samples: u64,
    operations: usize,
    bytes: usize,
    calls: usize,
    limit: Option<&'static str>,
    declined: bool,
}

// Keep a per-page bound on the float surfaces, including parent canvases
// which are still being filled. A cache hit saves a bake but not a blit.
const MAX_FLOAT_PIXELS: usize = 24 * 1024 * 1024; // 384 MiB of premultiplied f32 RGBA
const MAX_SAMPLES: u64 = 256 * 1024 * 1024;
const MAX_FORM_BYTES: usize = 128 * 1024 * 1024;
const MAX_FORM_CALLS: usize = 256 * 1024;
const MAX_FORM_OPERATIONS: usize = 2 * 1024 * 1024;
const MAX_STATE_DEPTH: usize = 4096;

impl BakeCache {
    // Saving a leaf state copies its clips and dashes. Painting replays
    // that geometry, so many cheap-looking operations can be expensive.
    fn operation(&mut self, depth: usize, cost: usize) -> bool {
        self.operations = self.operations.saturating_add(cost);
        if depth > MAX_STATE_DEPTH || self.operations > MAX_FORM_OPERATIONS {
            self.limit = Some("graphics state or path work");
            return false;
        }
        true
    }

    fn reserve_pixels(&mut self, width: u32, height: u32) -> bool {
        self.pixels = self
            .pixels
            .saturating_add((width as usize).saturating_mul(height as usize));
        if self.pixels > MAX_FLOAT_PIXELS {
            self.limit = Some("texture storage");
            return false;
        }
        true
    }

    fn sample(&mut self, width: usize, height: usize, taps: usize) -> bool {
        self.samples = self
            .samples
            .saturating_add(width as u64 * height as u64 * taps as u64);
        if self.samples > MAX_SAMPLES {
            self.limit = Some("compositing work");
            return false;
        }
        true
    }

    fn stopped(&self) -> bool {
        self.declined || self.limit.is_some()
    }

    // A refused optimisation can retry through the general renderer.
    // A cycle or exhausted budget must never trigger an unbounded retry.
    fn check_limit(&self) -> Result<()> {
        if let Some(reason) = self.limit {
            return Err(ReaderError::Pdf(format!(
                "form work limit exceeded ({reason})"
            )));
        }
        Ok(())
    }
}

/// The stream and its effective resource scope, independent of resolution,
/// transformation and opacity. Dictionary byte slices borrow the document
/// and remain stable throughout this page-local cache's lifetime.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct FormSource {
    stream: usize,
    scope: [usize; 7],
}

impl FormSource {
    fn new(dict: &Dict<'_>, res: &Resources<'_>) -> Self {
        Self {
            stream: dict.data().as_ptr() as usize,
            scope: [
                &res.ext_g_states,
                &res.fonts,
                &res.properties,
                &res.color_spaces,
                &res.x_objects,
                &res.patterns,
                &res.shadings,
            ]
            .map(|d| d.data().as_ptr() as usize),
        }
    }
}

#[derive(PartialEq, Eq, Hash)]
struct TextureKey {
    source: FormSource,
    size: (u32, u32),
    opacity: [u32; 2],
    colors: [Option<[u8; 3]>; 2],
    pen: [u64; 5],
    dashes: Vec<u64>,
    separate_marks: bool,
}

// Most forms have one texture. Ordinary leaves under a blend mode or
// soft mask need one per mark, in the content stream's paint order.
type TextureStack = Arc<[BakedTex]>;

struct Placement {
    texture: TextureStack,
    ctm: Affine,
    opacity: f32,
}

impl Placement {
    fn paint(
        &self,
        canvas: &mut [[f32; 4]],
        (width, height): (u32, u32),
        state: &CompGState,
        to_page: bool,
        cache: &mut BakeCache,
    ) {
        for layer in self.texture.iter() {
            blit_baked_tex(
                canvas,
                width,
                height,
                layer,
                self.ctm,
                self.opacity,
                state.blend_mode,
                state.smask.as_ref(),
                to_page,
                cache,
            );
            if cache.stopped() {
                break;
            }
        }
    }
}

/// Premultiplied RGBA texture baked from a Form XObject's `/BBox`.
struct BakedTex {
    w: u32,
    h: u32,
    bbox: Rect,
    /// Portion of the full texture present in storage, in texels.
    stored: Rect,
    /// Row-major `[r, g, b, a]` premultiplied floats in `[0.0, 1.0]`.
    /// The first row corresponds to `stored.y0` in the original grid.
    premul: Vec<[f32; 4]>,
}

impl BakedTex {
    fn new(w: u32, h: u32, bbox: Rect, premul: Vec<[f32; 4]>) -> Self {
        Self {
            w,
            h,
            bbox,
            premul,
            stored: Rect::new(0., 0., w as f64, h as f64),
        }
    }

    // An ordinary blended form may hold hundreds of small marks. Keep
    // only the occupied rectangle and one clear texel for interpolation.
    // Retain the original sampling grid and clipping box.
    fn trim(&mut self, cache: &mut BakeCache) {
        let (w, h) = (self.w as usize, self.h as usize);
        if !cache.sample(w, h, 1) {
            return;
        }
        let (mut left, mut top, mut right, mut bottom) = (w, h, 0, 0);
        for (y, row) in self.premul.chunks_exact(w).enumerate() {
            let Some(first) = row.iter().position(|p| p[3] > 0.) else {
                continue;
            };
            let end = row.iter().rposition(|p| p[3] > 0.).unwrap() + 1;
            left = left.min(first.saturating_sub(1));
            right = right.max((end + 1).min(w));
            top = top.min(y.saturating_sub(1));
            bottom = (y + 2).min(h);
        }
        if right == 0 {
            (left, top, right, bottom) = (0, 0, 1, 1);
        }
        let stride = right - left;
        let len = stride * (bottom - top);
        if len == self.premul.len() {
            return;
        }
        for y in top..bottom {
            self.premul
                .copy_within(y * w + left..y * w + right, (y - top) * stride);
        }
        self.premul.truncate(len);
        self.premul.shrink_to_fit();
        cache.pixels -= (w * h).saturating_sub(self.premul.capacity());
        self.stored = Rect::new(left as f64, top as f64, right as f64, bottom as f64);
    }

    /// In texel space the first pixel covers [0, 1) on each axis.
    #[inline]
    fn sample_bilinear(&self, u: f64, v: f64) -> [f32; 4] {
        if !(0.0..self.w as f64).contains(&u) || !(0.0..self.h as f64).contains(&v) {
            return [0.0; 4];
        }
        self.sample_clamped(u, v)
    }

    /// Clip the form once at its box. Interpolation inside a boundary
    /// texel must not mix in transparent black from the other side.
    #[inline]
    fn sample_clamped(&self, u: f64, v: f64) -> [f32; 4] {
        let w = self.stored.width() as usize;
        let h = self.stored.height() as usize;
        let fx = (u - 0.5 - self.stored.x0).clamp(0., (w - 1) as f64);
        let fy = (v - 0.5 - self.stored.y0).clamp(0., (h - 1) as f64);
        let x0 = fx as usize;
        let y0 = fy as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = (fx - x0 as f64) as f32;
        let ty = (fy - y0 as f64) as f32;

        let c00 = self.premul[y0 * w + x0];
        let c10 = self.premul[y0 * w + x1];
        let c01 = self.premul[y1 * w + x0];
        let c11 = self.premul[y1 * w + x1];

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

    fn device_to_texels(&self, ctm: Affine) -> Affine {
        form_bbox_to_tex_affine(self.bbox, self.w, self.h) * ctm.inverse()
    }
}

// ISO 32000-1 8.10.1: a form starts with the caller's graphics state.
// A local resource dictionary changes name resolution, not that state.
#[derive(Clone)]
struct Marks {
    fill: Option<[u8; 3]>,
    stroke: Option<[u8; 3]>,
    fill_alpha: f32,
    stroke_alpha: f32,
    line_width: f64,
    cap: Cap,
    join: Join,
    miter_limit: f64,
    dashes: Arc<[f64]>,
    dash_offset: f64,
}

impl Default for Marks {
    fn default() -> Self {
        Self {
            fill: Some([0; 3]),
            stroke: Some([0; 3]),
            fill_alpha: 1.,
            stroke_alpha: 1.,
            line_width: 1.,
            cap: Cap::Butt,
            join: Join::Miter,
            miter_limit: 10.,
            dashes: Arc::default(),
            dash_offset: 0.,
        }
    }
}

impl Marks {
    fn cap(value: i32) -> Cap {
        match value {
            1 => Cap::Round,
            2 => Cap::Square,
            _ => Cap::Butt,
        }
    }

    fn join(value: i32) -> Join {
        match value {
            1 => Join::Round,
            2 => Join::Bevel,
            _ => Join::Miter,
        }
    }

    fn set_dashes(&mut self, array: &Array<'_>, offset: f64, cache: &mut BakeCache) {
        // Many small gs operators may reuse a single large dash array.
        // Charge the parse before collecting, even if no stroke follows.
        if cache.operation(0, array.data().len()) {
            self.dashes = array.iter::<f64>().collect();
            self.dash_offset = offset;
        }
    }

    fn set_graphics_state(&mut self, dict: &Dict<'_>, cache: &mut BakeCache) {
        if let Some(a) = dict.get::<f32>(b"ca") {
            self.fill_alpha = a.clamp(0., 1.);
        }
        if let Some(a) = dict.get::<f32>(b"CA") {
            self.stroke_alpha = a.clamp(0., 1.);
        }
        if let Some(w) = dict.get::<f64>(b"LW") {
            self.line_width = w;
        }
        if let Some(c) = dict.get::<i32>(b"LC") {
            self.cap = Self::cap(c);
        }
        if let Some(j) = dict.get::<i32>(b"LJ") {
            self.join = Self::join(j);
        }
        if let Some(m) = dict.get::<f64>(b"ML") {
            self.miter_limit = m;
        }
        if let Some(array) = dict.get::<Array<'_>>(b"D") {
            let mut it = array.flex_iter();
            if let (Some(dashes), Some(offset)) = (it.next::<Array<'_>>(), it.next::<f64>()) {
                self.set_dashes(&dashes, offset, cache);
            }
        }
    }

    fn update(&mut self, inst: &TypedInstruction<'_, '_>, cache: &mut BakeCache) -> bool {
        // None denotes an unhandled colour space or pattern. Only a
        // mark actually drawn with that colour has to decline the bake.
        let set = |ink: &mut Option<[u8; 3]>, values: Vec<f64>, named: bool| {
            if ink.is_some() {
                *ink = device_components_to_rgb(&values)
                    .filter(|_| !named)
                    .map(|rgb| rgb.map(f64_to_u8));
            }
        };
        match inst {
            TypedInstruction::LineWidth(w) => self.line_width = w.0.as_f64(),
            TypedInstruction::LineCap(c) => self.cap = Self::cap(c.0.as_f64() as i32),
            TypedInstruction::LineJoin(j) => self.join = Self::join(j.0.as_f64() as i32),
            TypedInstruction::MiterLimit(m) => self.miter_limit = m.0.as_f64(),
            TypedInstruction::DashPattern(d) => {
                self.set_dashes(d.0, d.1.as_f64(), cache);
            }
            TypedInstruction::ColorSpaceStroke(cs) => {
                self.stroke = is_device_color_space(cs.0).then_some([0; 3])
            }
            TypedInstruction::ColorSpaceNonStroke(cs) => {
                self.fill = is_device_color_space(cs.0).then_some([0; 3])
            }
            TypedInstruction::NonStrokeColorCmyk(c) => {
                self.fill = Some(
                    cmyk_to_rgb(c.0.as_f64(), c.1.as_f64(), c.2.as_f64(), c.3.as_f64())
                        .map(f64_to_u8),
                )
            }
            TypedInstruction::StrokeColorCmyk(c) => {
                self.stroke = Some(
                    cmyk_to_rgb(c.0.as_f64(), c.1.as_f64(), c.2.as_f64(), c.3.as_f64())
                        .map(f64_to_u8),
                )
            }
            TypedInstruction::NonStrokeColorDeviceRgb(c) => {
                self.fill = Some([c.0.as_f64(), c.1.as_f64(), c.2.as_f64()].map(f64_to_u8))
            }
            TypedInstruction::StrokeColorDeviceRgb(c) => {
                self.stroke = Some([c.0.as_f64(), c.1.as_f64(), c.2.as_f64()].map(f64_to_u8))
            }
            TypedInstruction::NonStrokeColorDeviceGray(c) => {
                self.fill = Some([f64_to_u8(c.0.as_f64()); 3])
            }
            TypedInstruction::StrokeColorDeviceGray(c) => {
                self.stroke = Some([f64_to_u8(c.0.as_f64()); 3])
            }
            TypedInstruction::NonStrokeColor(c) => set(
                &mut self.fill,
                c.0.iter().map(|v| v.as_f64()).collect(),
                false,
            ),
            TypedInstruction::StrokeColor(c) => set(
                &mut self.stroke,
                c.0.iter().map(|v| v.as_f64()).collect(),
                false,
            ),
            TypedInstruction::NonStrokeColorNamed(c) => set(
                &mut self.fill,
                c.0.iter().map(|v| v.as_f64()).collect(),
                c.1.is_some(),
            ),
            TypedInstruction::StrokeColorNamed(c) => set(
                &mut self.stroke,
                c.0.iter().map(|v| v.as_f64()).collect(),
                c.1.is_some(),
            ),
            _ => return false,
        }
        true
    }
}

#[derive(Clone)]
struct CompGState {
    ctm: Affine,
    marks: Marks,
    blend_mode: PdfBlendMode,
    smask: Option<ActiveSMask>,
}

impl Default for CompGState {
    fn default() -> Self {
        Self {
            ctm: Affine::IDENTITY,
            marks: Marks::default(),
            blend_mode: PdfBlendMode::Normal,
            smask: None,
        }
    }
}

#[inline]
fn for_each_row_mut<T: Send, F>(buf: &mut [T], width: usize, f: F)
where
    F: Fn(usize, &mut [T]) + Sync + Send,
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
    settings: &InterpreterSettings,
) -> Result<Option<Raster>> {
    let Some(content) = page.page_stream() else {
        return Ok(None);
    };
    render_content(
        content,
        page.resources(),
        xref,
        base_transform,
        (width, height),
        settings,
        None,
    )
}

/// The same for any content, over an opaque RGBA backdrop if there is one.
pub(crate) fn render_content(
    page_stream: &[u8],
    resources: &Resources<'_>,
    xref: &XRef,
    base_transform: Affine,
    (width, height): (u32, u32),
    settings: &InterpreterSettings,
    backdrop: Option<&[u8]>,
) -> Result<Option<Raster>> {
    let mut top_forms = HashSet::new();
    let mut placements = 0;
    let mut has_non_heavy_draw = false;
    let mut iter = TypedIter::new(page_stream);
    while let Some(op) = iter.next() {
        match op {
            TypedInstruction::XObject(x) => {
                placements += 1;
                if placements > MAX_FORM_CALLS {
                    return Err(ReaderError::Pdf(
                        "form work limit exceeded (form placements)".into(),
                    ));
                }
                if !top_forms.contains(x.0.as_ref()) {
                    top_forms.insert(x.0.as_ref().to_vec());
                }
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

    let mut memo = HashMap::new();
    let mut heavy_names: HashSet<Vec<u8>> = HashSet::new();
    let mut max_fanout = 0u64;
    for name in &top_forms {
        let f = count_form_nodes(resources, name, 0, &mut memo);
        max_fanout = max_fanout.max(f);
        if f >= HEAVY_FORM_THRESHOLD {
            heavy_names.insert(name.clone());
        }
    }
    // A texture pays for itself when it is used again. A page assembled
    // from hundreds of different forms is a list, not a graph.
    if !is_shared_graph(max_fanout, memo.len()) || heavy_names.is_empty() {
        return Ok(None);
    }

    let w = width as usize;
    let h = height as usize;
    let mut tex_cache = BakeCache::default();
    tex_cache.reserve_pixels(width, height);
    tex_cache.check_limit()?;
    let mut canvas = match backdrop {
        Some(rgba) => rgba
            .chunks_exact(4)
            .map(|p| [p[0], p[1], p[2], p[3]].map(|v| f32::from(v) / 255.))
            .collect(),
        None => vec![[1.0f32, 1.0, 1.0, 1.0]; w * h],
    };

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
        if tex_cache.stopped() || !tex_cache.operation(gstack.len(), 1) {
            break;
        }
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
                    (resources, resources),
                    gs.0,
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
                    parse_ps_shading(resources, sh.0, state.ctm).ok().flatten()
                };
                if parsed.is_none() {
                    has_non_heavy_draw = true;
                    painted_before = true;
                }
                if let Some(parsed) = parsed {
                    if !tex_cache.sample(w, h, 1) {
                        break;
                    }
                    canvas_shadings += 1;
                    let mut sh_rgba = vec![0u8; w * h * 4];
                    render_shadings_into(&[parsed], width, height, &mut sh_rgba);
                    for (dst, src) in canvas.iter_mut().zip(sh_rgba.chunks_exact(4)) {
                        if src[3] == 0 {
                            continue;
                        }
                        let sa = (src[3] as f32 / 255.0) * state.marks.fill_alpha;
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
                let Some(xstream) = resources.get_x_object(x.0) else {
                    continue;
                };
                tex_cache.declined |= clipped || painted_before;
                if let Some(baked) = bake_form_for_ctm(
                    &xstream,
                    resources,
                    &state,
                    width,
                    height,
                    &mut tex_cache,
                    0,
                ) {
                    baked.paint(&mut canvas, (width, height), &state, true, &mut tex_cache);
                }
            }
            other => {
                state.marks.update(&other, &mut tex_cache);
            }
        }
    }

    // The scan counted every placement of a small graph, so the general
    // renderer has a bounded amount of drawing to do without textures.
    if tex_cache.limit.is_some_and(|reason| reason != CYCLE) && max_fanout <= MAX_RETRIED_FANOUT {
        return Ok(None);
    }
    tex_cache.check_limit()?;
    tex_cache.textures.clear();
    // The scan above has ruled out marks painted before the cached forms.
    // Draw any remaining text and vector artwork on a transparent overlay.
    // Keep state changes in the stream and blank only operations whose
    // marks are already on the canvas.
    if has_non_heavy_draw && !tex_cache.declined {
        let Some(filtered) = blank_canvas_ops(page_stream, &heavy_names, canvas_shadings) else {
            return Ok(None);
        };
        let w_u16 = u16::try_from(width).unwrap_or(1000);
        let h_u16 = u16::try_from(height).unwrap_or(1000);
        let mut device = OverlayDevice::new(w_u16, h_u16);
        let cache = InterpreterCache::new();
        let clip_bbox = Rect::new(0.0, 0.0, width as f64, height as f64);
        let mut ctx =
            InterpretContext::new(base_transform, clip_bbox, &cache, xref, settings.clone());
        interpret(TypedIter::new(&filtered), resources, &mut ctx, &mut device);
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
    let target = px.round() as u32;
    let buckets = [256, 384, 512, 768, 1024, 1536];
    for &b in &buckets {
        if target <= b {
            return b.clamp(MIN_TEX_DIM, MAX_TEX_DIM);
        }
    }
    MAX_TEX_DIM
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
    page_res: &Resources<'a>,
    state: &CompGState,
    dst_w: u32,
    dst_h: u32,
    cache: &mut BakeCache,
    depth: usize,
) -> Option<Placement> {
    if cache.stopped() {
        return None;
    }
    cache.calls += 1;
    if cache.calls > MAX_FORM_CALLS {
        cache.limit = Some("form placements");
        return None;
    }
    if depth > 32 {
        cache.limit = Some("form nesting");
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
    let eff_ctm = state.ctm * form_matrix;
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

    // Choose quantised dimensions preserving the projected aspect ratio.
    // A rotated square still has the same sampling requirements. Its
    // axis-aligned enclosing box is for culling, not texture resolution.
    // Keep spare resolution for final filtering only at the root. Repeating
    // that factor at each depth would quickly make every child full size.
    let [a, b, c, d, ..] = eff_ctm.as_coeffs();
    let requested_w = bbox.width() * a.hypot(b);
    let requested_h = bbox.height() * c.hypot(d);
    let aspect = requested_w / requested_h;
    let scale = if depth == 0 { 3. } else { 1. };
    let max_edge = quantize_dim(requested_w.max(requested_h) * scale);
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

    // Only a transparency group resets the two alpha constants and
    // receives the caller's nonstroking alpha when composited. In an
    // ordinary form each mark inherits its own alpha, including overlaps.
    let group = dict
        .get::<Dict<'_>>(b"Group")
        .is_some_and(|g| g.get::<Name<'_>>(b"S").as_deref() == Some(b"Transparency"));
    let mut inherited = state.marks.clone();
    let opacity = if group {
        inherited.fill_alpha = 1.;
        inherited.stroke_alpha = 1.;
        state.marks.fill_alpha
    } else {
        1.
    };
    let separate_marks =
        !group && (state.blend_mode != PdfBlendMode::Normal || state.smask.is_some());
    let texture = bake_form_at_size(
        stream,
        page_res,
        bbox,
        (tw, th),
        (inherited, separate_marks),
        cache,
        depth,
    )?;
    Some(Placement {
        texture,
        ctm: eff_ctm,
        opacity,
    })
}

fn bake_form_at_size<'a>(
    stream: &Stream<'a>,
    page_res: &Resources<'a>,
    bbox: Rect,
    (tw, th): (u32, u32),
    (inherited, separate_marks): (Marks, bool),
    cache: &mut BakeCache,
    depth: usize,
) -> Option<TextureStack> {
    let dict = stream.dict();
    // ISO 32000-1, 7.8.3: an older form with no Resources uses the
    // page's dictionary, even if a different form invoked it. An explicit
    // dictionary is self-contained, including when it is empty.
    let child_res = dict
        .get::<Dict<'a>>(keys::RESOURCES)
        .map(Resources::new)
        .unwrap_or_else(|| page_res.clone());

    // A repeated placement should not decompress or hash its stream again.
    if !cache.operation(0, inherited.dashes.len()) {
        return None;
    }
    let source = FormSource::new(dict, &child_res);
    let key = TextureKey {
        source,
        size: (tw, th),
        opacity: [inherited.fill_alpha, inherited.stroke_alpha].map(f32::to_bits),
        colors: [inherited.fill, inherited.stroke],
        pen: [
            inherited.line_width.to_bits(),
            inherited.cap as u64,
            inherited.join as u64,
            inherited.miter_limit.to_bits(),
            inherited.dash_offset.to_bits(),
        ],
        dashes: inherited.dashes.iter().copied().map(f64::to_bits).collect(),
        separate_marks,
    };
    if let Some(hit) = cache.textures.get(&key) {
        return Some(Arc::clone(hit));
    }
    if cache.active.contains(&source) {
        cache.limit = Some(CYCLE);
        return None;
    }
    if !cache.reserve_pixels(tw, th) {
        return None;
    }
    // The interpreter's preflight follows its own resource fallback.
    // Check the actual stream selected here before decompressing it.
    if crate::pdf_fast::check_stream_budget(
        stream,
        MAX_FORM_BYTES.saturating_sub(cache.bytes) as u64,
        false,
    )
    .is_err()
        || crate::pdf_fast::check_fax_decode_size(dict, 0).is_err()
    {
        cache.limit = Some("decoded form contents");
        return None;
    }
    let Ok(decoded) = stream.decoded_data() else {
        cache.declined = true;
        return None;
    };
    cache.bytes = cache.bytes.saturating_add(decoded.len());
    if cache.bytes > MAX_FORM_BYTES {
        cache.limit = Some("decoded form contents");
        return None;
    }
    // A knockout group composites each element against the group's backdrop
    // rather than against the ones before it.
    if dict
        .get::<Dict<'_>>(b"Group")
        .and_then(|g| g.get::<bool>(b"K"))
        .unwrap_or(false)
    {
        cache.declined = true;
        return None;
    }

    // Without a group of its own, a form paints straight onto whatever is
    // beneath it, and so do its children (§8.10.1). A blend mode there needs
    // that backdrop, which a texture baked over nothing does not have.
    let is_group = dict
        .get::<Dict<'_>>(b"Group")
        .is_some_and(|g| g.get::<Name<'_>>(b"S").as_deref() == Some(b"Transparency"));

    // Detect whether this Form invokes any child Form XObjects.
    let mut has_child_forms = false;
    {
        let mut scan = TypedIter::new(&decoded);
        while let Some(op) = scan.next() {
            if matches!(op, TypedInstruction::Shading(_))
                && !cache.sample(tw as usize, th as usize, 1)
            {
                return None;
            }
            if let TypedInstruction::XObject(x) = op {
                if let Some(xs) = child_res.get_x_object(x.0) {
                    if xs.dict().get::<Name<'_>>(keys::SUBTYPE).as_deref() == Some(b"Form") {
                        has_child_forms = true;
                        break;
                    }
                }
            }
        }
    }

    if has_child_forms && separate_marks {
        cache.declined = true;
        return None;
    }
    cache.active.insert(source);
    let mut layers = Vec::new();
    let premul = if has_child_forms {
        bake_interior_form(
            &decoded,
            (&child_res, page_res),
            bbox,
            (tw, th),
            (inherited, is_group),
            cache,
            depth,
        )
    } else {
        bake_leaf_form(
            &decoded,
            &child_res,
            bbox,
            (tw, th),
            inherited,
            cache,
            separate_marks.then_some(&mut layers),
        )
    };
    cache.active.remove(&source);
    if cache.stopped() {
        return None;
    }

    let mut last = BakedTex::new(tw, th, bbox, premul);
    if !layers.is_empty() {
        last.trim(cache);
        if cache.stopped() {
            return None;
        }
    }
    layers.push(last);
    let tex: TextureStack = layers.into();
    cache.textures.insert(key, Arc::clone(&tex));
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
    (res, page_res): (&Resources<'a>, &Resources<'a>),
    bbox: Rect,
    (tw, th): (u32, u32),
    (marks, is_group): (Marks, bool),
    cache: &mut BakeCache,
    depth: usize,
) -> Vec<[f32; 4]> {
    let mut canvas = vec![[0.0f32; 4]; (tw as usize) * (th as usize)];
    let base = form_bbox_to_tex_affine(bbox, tw, th);
    let mut state = CompGState {
        ctm: base,
        marks,
        ..CompGState::default()
    };
    let mut gstack: Vec<CompGState> = Vec::new();

    let mut iter = TypedIter::new(decoded);
    while let Some(inst) = iter.next() {
        if cache.stopped() || !cache.operation(gstack.len(), 1) {
            break;
        }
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
                apply_ext_gstate((res, page_res), gs.0, &mut state, tw, th, cache, depth + 1);
            }
            TypedInstruction::XObject(x) => {
                let Some(xstream) = res.get_x_object(x.0) else {
                    continue;
                };
                if !is_form(&xstream) || (!is_group && state.blend_mode != PdfBlendMode::Normal) {
                    cache.declined = true;
                    continue;
                }
                if let Some(child) =
                    bake_form_for_ctm(&xstream, page_res, &state, tw, th, cache, depth + 1)
                {
                    child.paint(&mut canvas, (tw, th), &state, false, cache);
                }
            }
            other => {
                if !state.marks.update(&other, cache) && !is_inert(&other) {
                    cache.declined = true;
                }
            }
        }
    }

    canvas
}

fn apply_ext_gstate<'a>(
    (res, page_res): (&Resources<'a>, &Resources<'a>),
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
    state.marks.set_graphics_state(&dict, cache);
    if let Some(name) = crate::pdf_fast::blend_mode(&dict) {
        match PdfBlendMode::from_name(name) {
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
            let mask_state = CompGState {
                ctm: state.ctm,
                ..CompGState::default()
            };
            if let Some(mask) = bake_form_for_ctm(
                &g_stream,
                page_res,
                &mask_state,
                dst_w,
                dst_h,
                cache,
                depth + 1,
            ) {
                state.smask = Some(ActiveSMask {
                    subtype,
                    // Masks are baked with default (normal, unmasked) state.
                    inv_ctm: mask.texture[0].device_to_texels(mask.ctm),
                    tex: mask.texture,
                    bc,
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
    (tw, th): (u32, u32),
    marks: Marks,
    cache: &mut BakeCache,
    mut layers: Option<&mut Vec<BakedTex>>,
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
        marks: Marks,
        clips: Vec<(BezPath, VelloFill)>,
        clip_elements: usize,
    }
    let mut st = LeafState {
        ctm: base,
        marks,
        clips: Vec::new(),
        clip_elements: 0,
    };
    let mut gstack: Vec<LeafState> = Vec::new();
    let mut path = BezPath::new();
    let mut cur_pt = Point::ZERO;
    let mut start_pt = Point::ZERO;
    let mut pending_clip: Option<VelloFill> = None;
    let mut previous_mark = false;

    let mut iter = TypedIter::new(decoded);
    while let Some(inst) = iter.next() {
        let (cost, paints) = match &inst {
            TypedInstruction::SaveState(_) => (1 + st.clip_elements + st.marks.dashes.len(), false),
            TypedInstruction::StrokePath(_) | TypedInstruction::CloseAndStrokePath(_) => (
                1 + st.clip_elements + st.marks.dashes.len(),
                !path.elements().is_empty(),
            ),
            TypedInstruction::FillPathNonZero(_)
            | TypedInstruction::FillPathNonZeroCompatibility(_)
            | TypedInstruction::FillPathEvenOdd(_) => {
                (1 + st.clip_elements, !path.elements().is_empty())
            }
            TypedInstruction::Shading(_) => (1 + st.clip_elements, true),
            TypedInstruction::RectPath(_) => (5, false),
            _ => (1, false),
        };
        if cache.stopped() || !cache.operation(gstack.len(), cost) {
            return out;
        }
        if let Some(stack) = layers.as_deref_mut() {
            if paints && previous_mark {
                if has_vello_draws {
                    flush_vello_into_premul(&mut ctx, tw as u16, th as u16, &mut out);
                    ctx = SettledContext::new(tw as u16, th as u16, VelloSettings::default());
                    has_vello_draws = false;
                }
                let mut layer = BakedTex::new(tw, th, bbox, out);
                layer.trim(cache);
                if cache.stopped() || !cache.reserve_pixels(tw, th) {
                    return Vec::new();
                }
                stack.push(layer);
                out = vec![[0.; 4]; w * h];
            }
            previous_mark |= paints;
        }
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
            TypedInstruction::SetGraphicsState(gs) => {
                let Some(dict) = res.get_ext_g_state(gs.0) else {
                    cache.declined = true;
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
                cache.declined |= masked
                    || blended
                    || (layers.is_some()
                        && (dict.contains_key(b"BM") || dict.contains_key(b"SMask")));
                st.marks.set_graphics_state(&dict, cache);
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
                        st.clip_elements += dev_path.elements().len();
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
                    let Some([r, g, b]) = st.marks.fill else {
                        cache.declined = true;
                        return out;
                    };
                    for (cp, cr) in &st.clips {
                        ctx.set_transform(Affine::IDENTITY);
                        ctx.set_fill_rule(*cr);
                        ctx.push_clip_path(cp);
                    }
                    ctx.set_transform(st.ctm);
                    ctx.set_fill_rule(rule);
                    ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(
                        r,
                        g,
                        b,
                        (st.marks.fill_alpha.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    )));
                    ctx.fill_path(&path);
                    for _ in 0..st.clips.len() {
                        ctx.pop_clip();
                    }
                    has_vello_draws = true;
                }
                if let Some(cr) = pending_clip.take() {
                    if !path.elements().is_empty() {
                        let mut dev_path = path.clone();
                        dev_path.apply_affine(st.ctm);
                        st.clip_elements += dev_path.elements().len();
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
                    let Some([r, g, b]) = st.marks.stroke else {
                        cache.declined = true;
                        return out;
                    };
                    for (cp, cr) in &st.clips {
                        ctx.set_transform(Affine::IDENTITY);
                        ctx.set_fill_rule(*cr);
                        ctx.push_clip_path(cp);
                    }
                    ctx.set_transform(st.ctm);
                    let mut dashes = st.marks.dashes.to_vec();
                    let scale = max_scale_factor(st.ctm);
                    let ink =
                        average_fine_dashes(&mut dashes, st.marks.cap, st.marks.line_width, scale);
                    ctx.set_stroke(
                        Stroke::new(st.marks.line_width)
                            .with_caps(st.marks.cap)
                            .with_join(st.marks.join)
                            .with_miter_limit(st.marks.miter_limit)
                            .with_dashes(st.marks.dash_offset, dashes),
                    );
                    ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(
                        r,
                        g,
                        b,
                        ((st.marks.stroke_alpha * ink).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    )));
                    ctx.stroke_path(&path);
                    for _ in 0..st.clips.len() {
                        ctx.pop_clip();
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
                if let Ok(Some(parsed)) = parse_ps_shading(res, sh.0, st.ctm) {
                    let mut buf = vec![0u8; w * h * 4];
                    render_shadings_into(&[parsed], tw, th, &mut buf);
                    sh_rgba = Some(buf);
                } else if let Some(buf) = render_axial_or_radial_shading(res, sh.0, st.ctm, tw, th)
                {
                    sh_rgba = Some(buf);
                } else {
                    // A mesh, a sampled function, a colour space with a profile.
                    cache.declined = true;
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
                            mctx.pop_clip();
                        }
                        let mut mpix = Pixmap::new(tw as u16, th as u16);
                        let mut mres = hayro::vello_cpu::Resources::new();
                        mctx.flush();
                        mctx.render(&mut mpix, &mut mres);
                        Some(mpix.data().iter().map(|p| p.a).collect())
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
                        let sa = (raw_a as f32 / 255.0) * mask_a * st.marks.fill_alpha;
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
            other => {
                if !st.marks.update(&other, cache) && !is_inert(&other) {
                    cache.declined = true;
                }
            }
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

    // Components mean something else in a Separation, an ICC profile or a
    // space the resources give a name to.
    let color_comps = match sh_dict.get::<Name<'_>>(keys::COLORSPACE).as_deref()? {
        b"DeviceGray" => 1usize,
        b"DeviceRGB" => 3usize,
        b"DeviceCMYK" => 4usize,
        _ => return None,
    };

    let func = parse_1d_function(&sh_dict)?;
    let inv = ctm.inverse();
    let ic = inv.as_coeffs();
    let w = width as usize;
    let h = height as usize;
    let mut out = vec![0u8; w * h * 4];

    for_each_row_mut(&mut out, w * 4, |py, out| {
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
            let [a, b, c, k] = func.eval(t).map(|v| v.clamp(0., 1.));
            let rgb = match color_comps {
                1 => [a; 3],
                4 => cmyk_to_rgb(a, b, c, k),
                _ => [a, b, c],
            };
            let off = px * 4;
            out[off..off + 3].copy_from_slice(&rgb.map(|v| (v * 255. + 0.5) as u8));
            out[off + 3] = 255;
        }
    });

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
    fn eval(&self, x: f64) -> [f64; 4] {
        match self {
            Self::Exp { d0, d1, c0, c1, n } => {
                let t = if (d1 - d0).abs() > 1e-18 {
                    ((x - d0) / (d1 - d0)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let tn = t.powf(*n);
                let mut result = [0.; 4];
                for (out, (&a, &b)) in result.iter_mut().zip(c0.iter().zip(c1)) {
                    *out = a + tn * (b - a);
                }
                result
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
    ctx.render(&mut pixmap, &mut vres);
    for (d, p) in dst.iter_mut().zip(pixmap.data()) {
        if p.a == 0 {
            continue;
        }
        let sa = p.a as f32 / 255.0;
        let s = [
            p.r as f32 / 255.0,
            p.g as f32 / 255.0,
            p.b as f32 / 255.0,
            sa,
        ];
        *d = composite_premul(*d, s, PdfBlendMode::Normal);
    }
}

/// Sample the projected pixel along the two *destination* axes. A stretch
/// or shear can collapse many source texels along only one of them. Place
/// the grid once per blit and bound its work even for microscopic forms.
fn filter_offsets([a, b, c, d, ..]: [f64; 6]) -> Vec<(f64, f64)> {
    let count = |n: f64| n.round().clamp(1., 8.) as usize;
    let nx = count(a.hypot(b));
    let ny = count(c.hypot(d));
    if nx == 1 && ny == 1 {
        return Vec::new();
    }
    let mut offsets = Vec::with_capacity(nx * ny);
    for y in 0..ny {
        let dy = (y as f64 + 0.5) / ny as f64 - 0.5;
        for x in 0..nx {
            let dx = (x as f64 + 0.5) / nx as f64 - 0.5;
            offsets.push((a * dx + c * dy, b * dx + d * dy));
        }
    }
    offsets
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
    to_page: bool,
    cache: &mut BakeCache,
) {
    if alpha <= 1e-5 {
        return;
    }
    let (_, _, proj) = projected_bbox_size(
        src.stored,
        child_ctm * form_bbox_to_tex_affine(src.bbox, src.w, src.h).inverse(),
    );
    let x0 = (proj.x0.floor() as i32).max(0) as usize;
    let x1 = (proj.x1.ceil() as i32).min(dst_w as i32).max(0) as usize;
    let y0 = (proj.y0.floor() as i32).max(0) as usize;
    let y1 = (proj.y1.ceil() as i32).min(dst_h as i32).max(0) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }

    let inv = src.device_to_texels(child_ctm);
    let ic = inv.as_coeffs();
    let offsets = filter_offsets(ic);
    let taps = offsets.len().max(1) + usize::from(smask.is_some());
    if !cache.sample(x1 - x0, y1 - y0, taps) {
        return;
    }
    let w = dst_w as usize;

    let slice = &mut canvas[y0 * w..y1 * w];
    let draw_row = |rel_y: usize, row: &mut [[f32; 4]]| {
        let py = (y0 + rel_y) as f64 + 0.5;
        for (px_i, dst) in row.iter_mut().enumerate().take(x1).skip(x0) {
            let px = px_i as f64 + 0.5;
            let ux = ic[0] * px + ic[2] * py + ic[4];
            let uy = ic[1] * px + ic[3] * py + ic[5];
            let mut s = if offsets.is_empty() {
                src.sample_bilinear(ux, uy)
            } else {
                // Adjacent forms in an intermediate texture must meet at
                // a single edge. Fading both there opens a white seam.
                if !to_page
                    && (!(0.0..src.w as f64).contains(&ux) || !(0.0..src.h as f64).contains(&uy))
                {
                    continue;
                }
                let mut total = [0.; 4];
                for &(dx, dy) in &offsets {
                    let value = if to_page {
                        src.sample_bilinear(ux + dx, uy + dy)
                    } else {
                        src.sample_clamped(ux + dx, uy + dy)
                    };
                    for (acc, component) in total.iter_mut().zip(value) {
                        *acc += component;
                    }
                }
                total.map(|component| component / offsets.len() as f32)
            };
            if s[3] <= 1e-5 {
                continue;
            }
            let mut mult = alpha;
            if let Some(sm) = smask {
                let mc = sm.inv_ctm.as_coeffs();
                let mx = mc[0] * px + mc[2] * py + mc[4];
                let my = mc[1] * px + mc[3] * py + mc[5];
                let ms = sm.tex[0].sample_bilinear(mx, my);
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
            *dst = composite_premul(*dst, s, bm);
        }
    };
    // A sparse layer may cover only a few pixels. Scheduling a parallel
    // task for every such mark costs more than drawing it here.
    if (x1 - x0) * (y1 - y0) * taps < 64 * 1024 {
        for (y, row) in slice.chunks_exact_mut(w).enumerate() {
            draw_row(y, row);
        }
    } else {
        for_each_row_mut(slice, w, draw_row);
    }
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

        let mut pixels = Vec::with_capacity(w * h);
        shading.encode().sample_texture(area, 1., |mut sample| {
            sample[3] *= ink;
            pixels.push(AlphaColor::<Srgb>::new(sample).premultiply().to_rgba8());
        });
        self.ctx
            .set_paint_transform(to_user * Affine::translate((area.x0, area.y0)));
        self.ctx.set_paint(PaintType::Image(VelloImage {
            image: ImageSource::Pixmap(Arc::new(crate::pdf::premul_pixmap(
                pixels, w as u16, h as u16,
            ))),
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
        self.ctx.render(&mut pixmap, &mut res);
        pixmap
            .data()
            .iter()
            .map(|p| {
                let a = p.a as f32 / 255.0;
                [
                    p.r as f32 / 255.0,
                    p.g as f32 / 255.0,
                    p.b as f32 / 255.0,
                    a,
                ]
            })
            .collect()
    }
}

impl<'a> Device<'a> for OverlayDevice {
    fn draw_path(&mut self, path: &BezPath, props: DrawProps<'a>, draw_mode: &DrawMode) {
        self.undrawn |= props.soft_mask.is_some() || props.blend_mode != BlendMode::Normal;
        let transform = props.transform;
        let paint = &props.paint;
        // How far past the path its paint can land, in device pixels.
        let mut reach = 0.0;
        let mut ink = 1.0;
        if let DrawMode::Stroke(props) = draw_mode {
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
            DrawMode::Fill(rule) => {
                self.ctx.set_fill_rule(match rule {
                    FillRule::NonZero => VelloFill::NonZero,
                    FillRule::EvenOdd => VelloFill::EvenOdd,
                });
                self.ctx.fill_path(path);
            }
            DrawMode::Stroke(_) => self.ctx.stroke_path(path),
            DrawMode::Invisible => {}
            DrawMode::FillAndStroke(..) => self.undrawn = true,
        }
        if shading_clip.is_some() {
            self.ctx.pop_clip();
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

    fn pop_clip(&mut self) {
        if self.clip_bounds.pop().is_some() {
            self.ctx.pop_clip();
        }
    }

    fn push_transparency_group(
        &mut self,
        opacity: f32,
        mask: Option<SoftMask<'a>>,
        blend_mode: BlendMode,
        _isolated: bool,
        _knockout: bool,
    ) {
        self.undrawn |= opacity < 1.0 || mask.is_some() || blend_mode != BlendMode::Normal;
    }

    fn pop_transparency_group(&mut self) {}

    fn draw_glyph_run(
        &mut self,
        run: &GlyphRun<'_, 'a>,
        props: DrawProps<'a>,
        draw_mode: &DrawMode,
    ) {
        self.undrawn |= props.soft_mask.is_some() || props.blend_mode != BlendMode::Normal;
        let transform = props.transform;

        let selector = crate::pdf::glyph::Selector::new(run);
        for positioned in run.glyphs() {
            let glyph_transform = positioned.transform();
            let glyph: &Glyph<'a> = positioned;

            let DrawMode::Fill(_) = draw_mode else {
                self.undrawn |= !matches!(draw_mode, DrawMode::Invisible);
                continue;
            };
            let Glyph::Outline(o) = glyph else {
                self.undrawn = true;
                continue;
            };
            let selected = selector.select(o);
            let id = selected.key();
            let outline = self
                .outline_cache
                .entry(id)
                .or_insert_with(|| Rc::new(selected.outline()))
                .clone();
            self.draw_path(
                &outline,
                DrawProps {
                    transform: transform * glyph_transform,
                    ..props.clone()
                },
                &DrawMode::Fill(FillRule::NonZero),
            );
        }
    }

    fn draw_image(&mut self, _: InterpretImage<'a, '_>, _: ImageDrawProps<'a>) {
        self.undrawn = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hayro::hayro_syntax::Pdf;
    use hayro::RenderCache;
    use std::time::{Duration, Instant};

    /// Device pixels along each side of the page, which is 200 units square.
    const SIDE: u32 = 400;
    /// Where the baked forms go: the top left quarter, in device pixels.
    const BAKED: (u32, u32, u32, u32) = (0, 0, 200, 200);
    /// Everything below them.
    const BELOW: (u32, u32, u32, u32) = (0, 204, 400, 400);

    const HEAVY: &str = "q .1 0 0 .1 0 100 cm /Heavy Do Q ";

    #[test]
    fn a_minified_form_keeps_ink_between_pixel_centres() {
        // Each row has ink at the left edge only. Shrinking horizontally
        // must preserve its area without mixing colours between rows.
        let mut tex = BakedTex {
            w: 8,
            h: 2,
            bbox: Rect::new(-3., 10., 5., 12.),
            stored: Rect::new(0., 0., 8., 2.),
            premul: vec![[0.; 4]; 16],
        };
        tex.premul[..2].fill([1., 0., 0., 1.]);
        tex.premul[8..10].fill([0., 0., 1., 1.]);
        let mut dst = [[0.; 4]; 2];
        blit_baked_tex(
            &mut dst,
            1,
            2,
            &tex,
            Affine::scale_non_uniform(0.125, 1.) * Affine::translate((3., -10.)),
            0.5,
            PdfBlendMode::Normal,
            None,
            true,
            &mut BakeCache::default(),
        );
        assert_eq!(dst, [[0.125, 0., 0., 0.125], [0., 0., 0.125, 0.125]]);
    }

    #[test]
    fn compact_marks_keep_their_interpolation_and_original_clip() {
        let draw = |src: &BakedTex| {
            let mut dst = vec![[0.; 4]; 64 * 48];
            for ctm in [
                Affine::new([1.4, 0.35, -0.3, 1.8, 9.5, 3.5]),
                Affine::new([-0.21, 0.05, 0.11, 0.41, 53.3, 37.9]),
            ] {
                for to_page in [false, true] {
                    blit_baked_tex(
                        &mut dst,
                        64,
                        48,
                        src,
                        ctm,
                        0.8,
                        PdfBlendMode::Multiply,
                        None,
                        to_page,
                        &mut BakeCache::default(),
                    );
                }
            }
            dst
        };
        for (x, y) in [(0, 0), (12, 5), (30, 14)] {
            let mut src =
                BakedTex::new(32, 16, Rect::new(-3., 0., 29., 16.), vec![[0.; 4]; 32 * 16]);
            for r in y..y + 2 {
                src.premul[r * 32 + x..r * 32 + x + 2].fill([0.15, 0.45, 0.7, 0.75]);
            }
            let full = draw(&src);
            let mut cache = BakeCache::default();
            assert!(cache.reserve_pixels(32, 16));
            src.trim(&mut cache);
            assert!(src.premul.len() <= 16);
            assert_eq!(cache.pixels, src.premul.capacity());
            assert_eq!(draw(&src), full);
        }
    }

    #[test]
    fn abutting_opaque_forms_leave_no_transparent_fringe() {
        let tex = BakedTex {
            w: 2,
            h: 2,
            bbox: Rect::new(0., 0., 2., 2.),
            stored: Rect::new(0., 0., 2., 2.),
            premul: vec![[0., 1., 0., 1.]; 4],
        };
        let mut dst = [[0.; 4]; 4];
        for x in [-0.375, 1.625] {
            blit_baked_tex(
                &mut dst,
                4,
                1,
                &tex,
                Affine::translate((x, 0.)),
                1.,
                PdfBlendMode::Normal,
                None,
                false,
                &mut BakeCache::default(),
            );
        }
        assert_eq!(dst, [[0., 1., 0., 1.]; 4]);
    }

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
        page_with_leaf(content, states, leaf, "")
    }

    fn page_with_leaf(content: &str, states: &str, leaf: &str, attributes: &str) -> Pdf {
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
                 /XObject << /Heavy 14 0 R /Leaf 15 0 R /Mark 10 0 R >> \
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
            stream(&format!("{form} {attributes}"), leaf),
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

    #[test]
    fn cached_forms_inherit_fill_stroke_and_width_at_each_placement() {
        let pdf = page_with_leaf(
            "q 1 0 0 rg 0 1 0 RG 240 w .1 0 0 .1 0 100 cm /Heavy Do Q \
             q 0 0 1 rg 1 1 0 RG 440 w .1 0 0 .1 100 100 cm /Heavy Do Q",
            "",
            "0 0 1000 1000 re f 0 500 m 1000 500 l S",
            "/Resources << >>",
        );
        let got = cached(&pdf).expect("baked");
        // Each line spans the cell. It covers 24% of the red field,
        // then 44% of the blue one. All other pixels are opaque.
        assert_levels(mean(&got, (0, 0, 200, 200)), [193.8, 61.2, 0.], 1., "first");
        assert_levels(
            mean(&got, (200, 0, 400, 200)),
            [112.2, 112.2, 142.8],
            1.,
            "second",
        );
    }

    #[test]
    fn a_nested_legacy_form_without_resources_resolves_names_on_the_page() {
        let leaf = "/Half gs 0 0 1 rg 0 0 1000 1000 re f";
        let legacy = page(HEAVY, "", leaf);
        let local = page_with_leaf(
            HEAVY,
            "",
            leaf,
            "/Resources << /ExtGState << /Half << /ca .5 /CA .5 >> >> >>",
        );
        let got = cached(&legacy).expect("legacy page resources");
        assert!(got == cached(&local).expect("independent form resources"));
        // An explicitly empty dictionary does not inherit missing keys.
        let empty = page_with_leaf(HEAVY, "", leaf, "/Resources << >>");
        assert!(cached(&empty).is_none());
    }

    #[test]
    fn a_cached_form_distinguishes_inherited_page_resources() {
        let pdf = page(
            HEAVY,
            "/A << /Opacity << /ca .25 >> >> /B << /Opacity << /ca .75 >> >>",
            "/Opacity gs 1 0 0 rg 0 0 1000 1000 re f",
        );
        let resources = pdf.pages()[0].resources();
        let leaf = resources.x_objects.get::<Stream<'_>>(b"Mark").unwrap();
        let state = CompGState {
            ctm: Affine::scale(0.05),
            ..Default::default()
        };
        let mut cache = BakeCache::default();
        for (scope, alpha) in [(b"A", 0.25f32), (b"B", 0.75), (b"A", 0.25)] {
            let mut parent = resources.clone();
            parent.ext_g_states = resources.ext_g_states.get::<Dict<'_>>(scope).unwrap();
            let placed =
                bake_form_for_ctm(&leaf, &parent, &state, 100, 100, &mut cache, 0).unwrap();
            assert!((placed.texture[0].premul[100][3] - alpha).abs() < 0.01);
        }
        assert_eq!(cache.textures.len(), 2);
    }

    #[test]
    fn a_repeated_form_only_pays_for_new_textures_but_always_pays_for_drawing() {
        let pdf = plain(HEAVY);
        let resources = pdf.pages()[0].resources();
        let leaf = resources.x_objects.get::<Stream<'_>>(b"Mark").unwrap();
        let mut state = CompGState {
            ctm: Affine::scale(0.05),
            ..Default::default()
        };
        let mut cache = BakeCache::default();
        let draw = |cache: &mut BakeCache, state: &CompGState| {
            bake_form_for_ctm(&leaf, resources, state, 100, 100, cache, 0)
        };
        let first = draw(&mut cache, &state).unwrap();
        let bytes = cache.bytes;
        cache.pixels = MAX_FLOAT_PIXELS;
        let again = draw(&mut cache, &state).unwrap();
        assert!(Arc::ptr_eq(&first.texture, &again.texture));
        assert_eq!(cache.bytes, bytes);
        state.marks.stroke_alpha = 0.6;
        assert!(draw(&mut cache, &state).is_none());
        assert!(cache.check_limit().is_err());

        let mut cache = BakeCache {
            samples: MAX_SAMPLES,
            ..Default::default()
        };
        let mut dst = vec![[0.; 4]; 100 * 100];
        blit_baked_tex(
            &mut dst,
            100,
            100,
            &first.texture[0],
            first.ctm,
            1.,
            PdfBlendMode::Normal,
            None,
            true,
            &mut cache,
        );
        assert!(cache.check_limit().is_err());
        assert!(dst.iter().all(|p| p[3] == 0.));
    }

    #[test]
    fn setting_a_dash_array_costs_work_even_without_stroking() {
        let pdf = page(HEAVY, "/Dashed << /D [[4 2 3 1 5 3 8 6] 0] >>", GREEN_LEAF);
        for ops in [
            b"/Dashed gs /Dashed gs".as_slice(),
            b"[4 2 3 1 5 3 8 6] 0 d [4 2 3 1 5 3 8 6] 0 d",
        ] {
            let mut cache = BakeCache {
                operations: MAX_FORM_OPERATIONS - 24,
                ..Default::default()
            };
            bake_leaf_form(
                ops,
                pdf.pages()[0].resources(),
                Rect::new(0., 0., 10., 10.),
                (16, 16),
                Marks::default(),
                &mut cache,
                None,
            );
            assert!(cache.check_limit().is_err());
        }
    }

    #[test]
    fn a_saved_clip_is_charged_again_when_copied() {
        let pdf = plain(HEAVY);
        let mut cache = BakeCache {
            operations: MAX_FORM_OPERATIONS - 10,
            ..Default::default()
        };
        bake_leaf_form(
            b"0 0 10 10 re W n q",
            pdf.pages()[0].resources(),
            Rect::new(0., 0., 10., 10.),
            (16, 16),
            Marks::default(),
            &mut cache,
            None,
        );
        assert!(cache.check_limit().is_err());
    }

    #[test]
    fn a_cycle_is_an_error_even_when_each_invocation_changes_scale() {
        // A cycle via a caller's resources need not be an indirect object cycle.
        let pdf = page(HEAVY, "", ".75 0 0 .75 0 0 cm /Mark Do");
        let resources = pdf.pages()[0].resources();
        let form = resources.x_objects.get::<Stream<'_>>(b"Mark").unwrap();
        let mut cache = BakeCache::default();
        let state = CompGState {
            ctm: Affine::scale(0.2),
            ..Default::default()
        };
        assert!(bake_form_for_ctm(&form, resources, &state, 200, 200, &mut cache, 0).is_none());
        assert_eq!(cache.limit, Some("cyclic form or mask"));
        assert!(cache.active.is_empty());
        assert_eq!(cache.calls, 2);
    }

    #[test]
    fn overlapping_marks_inherit_blend_and_mask_individually() {
        let marks = "1 0 0 rg 0 0 1000 1000 re f 0 0 1 rg 0 0 1000 1000 re f";
        let group = "/Group << /S /Transparency /I true /CS /DeviceRGB >>";
        for (attributes, grouped) in [("", false), (group, true)] {
            let pdf = page_with_leaf(HEAVY, "", marks, attributes);
            let resources = pdf.pages()[0].resources();
            let form = resources.x_objects.get::<Stream<'_>>(b"Mark").unwrap();
            let mut cache = BakeCache::default();
            let mut paint = |mode, mask| {
                let state = CompGState {
                    ctm: Affine::scale(0.016),
                    blend_mode: mode,
                    smask: mask,
                    ..Default::default()
                };
                let placed =
                    bake_form_for_ctm(&form, resources, &state, 16, 16, &mut cache, 0).unwrap();
                let mut dst = [[0.; 4]; 16 * 16];
                placed.paint(&mut dst, (16, 16), &state, true, &mut cache);
                dst[8 * 16 + 8]
            };
            // Reuse the same stream first without, then with a blend.
            let blue = [0., 0., 1., 1.];
            assert_eq!(paint(PdfBlendMode::Normal, None), blue);
            let multiply = if grouped { blue } else { [0., 0., 0., 1.] };
            let screen = if grouped { blue } else { [1., 0., 1., 1.] };
            assert_eq!(paint(PdfBlendMode::Multiply, None), multiply);
            assert_eq!(paint(PdfBlendMode::Screen, None), screen);

            let half = ActiveSMask {
                tex: Arc::new([BakedTex {
                    w: 1,
                    h: 1,
                    bbox: Rect::new(0., 0., 1., 1.),
                    stored: Rect::new(0., 0., 1., 1.),
                    premul: vec![[0., 0., 0., 0.5]],
                }]),
                subtype: SMaskSubtype::Alpha,
                bc: [0.; 3],
                inv_ctm: Affine::scale(1. / 16.),
            };
            let masked = if grouped {
                [0., 0., 0.5, 0.5]
            } else {
                [0.25, 0., 0.5, 0.75]
            };
            assert_eq!(paint(PdfBlendMode::Normal, Some(half)), masked);
            assert_eq!(cache.textures.len(), if grouped { 1 } else { 2 });
        }
    }

    #[test]
    fn additional_blend_layers_reserve_texture_storage() {
        let pdf = page(HEAVY, "", "0 0 500 500 re f 250 0 750 500 re f");
        let resources = pdf.pages()[0].resources();
        let form = resources.x_objects.get::<Stream<'_>>(b"Mark").unwrap();
        let state = CompGState {
            ctm: Affine::scale(0.016),
            blend_mode: PdfBlendMode::Screen,
            ..Default::default()
        };
        let mut cache = BakeCache {
            pixels: MAX_FLOAT_PIXELS - (MIN_TEX_DIM * MIN_TEX_DIM) as usize,
            ..Default::default()
        };
        assert!(bake_form_for_ctm(&form, resources, &state, 16, 16, &mut cache, 0).is_none());
        assert_eq!(cache.limit, Some("texture storage"));
        assert!(cache.textures.is_empty() && cache.active.is_empty());
    }

    #[test]
    fn only_a_transparency_group_fades_as_one_picture() {
        // Draw the same form twice. Its nested leaf paints blue over red,
        // then strokes in black. The second draw uses the default state.
        let content = format!("q /Pale gs {HEAVY} Q q 1 0 0 1 100 0 cm {HEAVY} Q");
        let paint = "1 0 0 rg 0 0 1000 1000 re f 0 0 1 rg 0 0 1000 1000 re f \
                     0 G 500 w 0 750 m 1000 750 l S";
        for (attrs, overlap, stroke) in [
            ("", [128., 64., 191.], [0.; 3]),
            (
                "/Group << /S /Transparency /I true /CS /DeviceRGB >>",
                [128., 128., 255.],
                [128.; 3],
            ),
        ] {
            let pdf = page_with_leaf(&content, "/Pale << /ca .5 /CA 1 >>", paint, attrs);
            let got = cached(&pdf).expect("baked");
            assert_levels(
                mean(&got, (4, 197, 8, 199)),
                overlap,
                3.,
                "overlapping fills",
            );
            assert_levels(mean(&got, (2, 190, 4, 191)), stroke, 3., "stroke opacity");
            assert_levels(
                mean(&got, (204, 197, 208, 199)),
                [0., 0., 255.],
                3.,
                "opaque reuse",
            );
        }
    }

    fn plain(content: &str) -> Pdf {
        page(content, "", GREEN_LEAF)
    }

    fn cached(pdf: &Pdf) -> Option<Vec<u8>> {
        let k = f64::from(SIDE) / 200.0;
        let base = Affine::new([k, 0.0, 0.0, -k, 0.0, f64::from(SIDE)]);
        try_render_form_dag(
            &pdf.pages()[0],
            pdf.xref(),
            base,
            SIDE,
            SIDE,
            &crate::fonts::settings(),
        )
        .expect("no error")
        .map(|raster| raster.rgba)
    }

    fn stock(pdf: &Pdf) -> Vec<u8> {
        let k = SIDE as f32 / 200.0;
        let settings = hayro::PixmapSettings {
            x_scale: k,
            y_scale: k,
            bg_color: AlphaColor::from_rgba8(255, 255, 255, 255),
        };
        let page = &pdf.pages()[0];
        hayro::render(
            page,
            &RenderCache::new(),
            &InterpreterSettings::default(),
            &hayro::RenderSettings::default(),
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
            let mut cache = BakeCache::default();
            let bbox = Rect::new(0.0, 0.0, 1000.0, 1000.0);
            let tex = bake_leaf_form(
                leaf.as_bytes(),
                page.resources(),
                bbox,
                (256, 256),
                Marks::default(),
                &mut cache,
                None,
            );
            assert!(!cache.stopped());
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
