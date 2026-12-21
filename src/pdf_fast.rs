//! Accelerated hybrid PDF renderer for `reader-core`.
//!
//! Wraps `hayro` with general-purpose, specification-compliant fast paths for
//! PDF constructs that choke single-threaded CPU rasterisers:
//!
//! 1. **Compiled Parallel PostScript Type 4 Shadings** (`ShadingType 1`):
//!    compiles Type 4 calculator functions into loop-compressed bytecode
//!    ([`crate::ps_vm::CompiledPsFn`]) and evaluates across CPU cores via
//!    `rayon` (with 8-wide lane batching for branchless functions).
//! 2. **Sub-pixel Dash Duty-Cycle Replacement**: when a stroke's dash cycle is
//!    smaller than 0.75 device pixels, replaces dash expansion with a solid
//!    stroke whose opacity is scaled by the exact PDF duty cycle — preventing
//!    multi-gigabyte OOMs on microscopic dash patterns.
//! 3. **Parallel Analytical Area-Coverage Rasteriser for Giant Paths**: paths
//!    with tens of thousands of segments are rasterised directly in `rayon`
//!    scanline strips using exact signed trapezoidal area coverage.
//! 4. **Recursive Tiling Pattern (`PatternType 1`) `f64` LOD Engine**: builds
//!    a bottom-up memoised area-weighted average colour DAG over nested tiling
//!    patterns and renders in `f64` with 4×4 supersampling and sub-pixel LOD
//!    cutoff, keeping precision intact even at extreme zoom factors.
//! 5. **Recursive Form XObject Viewport & Sub-Pixel Culling**: prunes off-screen
//!    and sub-pixel Form XObjects before expanding exponential XObject DAGs.
//!
//! Each of these replaces `hayro::render` for the pages it takes, and each
//! draws less than `hayro` does. The contract they share is that a path
//! which meets something it does not draw returns `None` and the page goes
//! on to the next renderer; it never returns a page with that thing missing.
//! [`RenderPath`] records which renderer drew a page, `examples/difftest.rs`
//! compares a corpus against stock `hayro` with it, and `tests/against_hayro.rs`
//! holds, for each path, a page it must take and one it must not.
//!
//! Any page outside these fast paths falls straight through to `hayro::render`.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use hayro::hayro_interpret::font::Glyph;
use hayro::hayro_interpret::pattern::Pattern;
use hayro::hayro_interpret::{
    interpret_page, BlendMode, CacheKey, ClipPath, Context as InterpretContext, Device, FillRule,
    GlyphDrawMode, Image as InterpretImage, ImageData, InterpreterCache, InterpreterSettings,
    LumaData, Paint, PathDrawMode, RgbData, SoftMask,
};
use hayro::hayro_syntax::content::ops::TypedInstruction;
use hayro::hayro_syntax::content::TypedIter;
use hayro::hayro_syntax::object::dict::keys;
use hayro::hayro_syntax::object::{Array, Dict, Name, Object, Rect as PdfRect, Stream};
use hayro::hayro_syntax::page::{Page, Resources};
use hayro::hayro_syntax::Pdf;
use hayro::vello_cpu::color::{AlphaColor, PremulRgba8};
use hayro::vello_cpu::kurbo::{Affine, BezPath, PathEl, Point, Rect, Shape, Stroke};
use hayro::vello_cpu::peniko::{
    BlendMode as PenikoBlendMode, Compose as PenikoCompose, Extend as PenikoExtend,
    Fill as VelloFill, ImageQuality, ImageSampler, Mix as PenikoMix,
};
use hayro::vello_cpu::{
    Image as VelloImage, ImageSource, PaintType, Pixmap, RenderContext, RenderMode,
    RenderSettings as VelloSettings,
};
use hayro::RenderSettings;
use pic_scale::{
    ImageSize, ImageStore, ImageStoreMut, PicScaleError, Resampling, ResamplingFunction, Scaler,
};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

#[inline]
fn for_each_chunk_mut<F>(buf: &mut [u8], chunk_size: usize, f: F)
where
    F: Fn(usize, &mut [u8]) + Sync + Send,
{
    #[cfg(not(target_arch = "wasm32"))]
    {
        buf.par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(i, chunk)| f(i, chunk));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (i, chunk) in buf.chunks_mut(chunk_size).enumerate() {
            f(i, chunk);
        }
    }
}

use crate::error::{ReaderError, Result};
use crate::ps_vm::CompiledPsFn;
use crate::raster::Raster;

/// Threshold (segments in a single filled path) above which we switch to the
/// parallel strip-based analytical area-coverage rasteriser.
const GIANT_PATH_SEGMENTS: usize = 40_000;

/// Threshold (device pixels) below which a periodic dash pattern is replaced
/// by its exact average coverage alpha instead of exploding into segments.
const SUBPIXEL_DASH_PX: f64 = 0.75;

#[derive(Clone, Copy, Debug)]
struct FormSummary {
    expanded_nodes: u64,
    has_deep_pattern: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct FormCacheKey {
    dict_ptr: usize,
    xform_bits: [u64; 6],
    bx0: u32,
    by0: u32,
    bw: u32,
    bh: u32,
    fill_rgb: [u8; 4],
    stroke_rgb: [u8; 4],
    lw_bits: u64,
}

enum FormCacheEntry {
    SeenOnce,
    Cached(Arc<Pixmap>),
    Uncacheable,
}

/// `'static` persistent rendering state reusable across independent `render_fit`
/// calls on the same document (including across WebAssembly JS<->WASM calls
/// without requiring any `unsafe` self-referential borrows).
pub struct FastPersistentState {
    outline_cache: HashMap<u128, Rc<BezPath>>,
    form_summaries: HashMap<usize, FormSummary>,
    res_xobj_summaries: HashMap<usize, (u64, bool)>,
    no_deep_pat_res: HashSet<usize>,
    form_raster_cache: HashMap<FormCacheKey, FormCacheEntry>,
    safe_res_ptrs: HashSet<usize>,
    safe_xobj_ptrs: HashSet<usize>,
    reusable_ctx: Option<(u16, u16, RenderContext, hayro::vello_cpu::Resources)>,
    /// Resource dictionaries already inspected by
    /// [`resources_need_general_renderer`], and what it found.
    general_res: HashMap<usize, bool>,
    /// Pages the session device started and could not finish. A second visit
    /// goes straight to `hayro::render`.
    device_declined: HashSet<usize>,
    last_path: Option<RenderPath>,
}

impl FastPersistentState {
    pub fn new() -> Self {
        Self {
            outline_cache: HashMap::new(),
            form_summaries: HashMap::new(),
            res_xobj_summaries: HashMap::new(),
            no_deep_pat_res: HashSet::new(),
            form_raster_cache: HashMap::new(),
            safe_res_ptrs: HashSet::new(),
            safe_xobj_ptrs: HashSet::new(),
            reusable_ctx: None,
            general_res: HashMap::new(),
            device_declined: HashSet::new(),
            last_path: None,
        }
    }

    /// The renderer that drew the last page rendered with this state.
    pub fn last_path(&self) -> Option<RenderPath> {
        self.last_path
    }
}

impl Default for FastPersistentState {
    fn default() -> Self {
        Self::new()
    }
}

/// Which renderer drew a page.
///
/// Every accelerated path stands in for `hayro::render` on the pages it
/// accepts, so the only way to know one was right to accept a page is to know
/// that it did. A session records the answer for the last page it rendered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderPath {
    /// Chunked parser over a very large Flate content stream.
    MassiveFlate,
    /// Coverage device over a very large decoded content stream.
    TrueCoverage,
    /// Compiled Type 4 function shading, evaluated per pixel.
    PsShading,
    /// Lattice-form Gouraud mesh rasteriser.
    GouraudMesh,
    /// Level-of-detail sampler for deeply nested tiling patterns.
    NestedTiling,
    /// Texture cache over a deep Form XObject graph.
    FormDag,
    /// Sub-pixel dashes and giant paths.
    FastVector,
    /// The session's own `vello_cpu` device.
    Device,
    /// `hayro::render`, which draws everything.
    Hayro,
}

/// Reusable multi-page rendering cache holding persistent `hayro::RenderCache`,
/// `InterpreterCache`, glyph outlines, Form XObject summaries & raster cache,
/// and reusable `vello_cpu` contexts across pages of the same document.
pub struct FastSessionCache<'a> {
    hayro_cache: hayro::RenderCache<'a>,
    interp_cache: InterpreterCache<'a>,
    persistent: FastPersistentState,
}

impl<'a> FastSessionCache<'a> {
    pub fn new() -> Self {
        Self {
            hayro_cache: hayro::RenderCache::new(),
            interp_cache: InterpreterCache::new(),
            persistent: FastPersistentState::new(),
        }
    }

    /// The renderer that drew the last page of this session.
    pub fn last_path(&self) -> Option<RenderPath> {
        self.persistent.last_path
    }
}

impl Default for FastSessionCache<'_> {
    fn default() -> Self {
        Self::new()
    }
}

/// High-performance PDF handle supporting both `hayro` fallback and parallel
/// fast-path rendering.
pub struct FastPdf {
    pdf: Arc<Pdf>,
}

impl FastPdf {
    pub fn open(data: Vec<u8>) -> Result<Self> {
        let pdf = crate::pdf::open_pdf(data)?;
        Ok(Self { pdf })
    }

    pub fn page_count(&self) -> usize {
        self.pdf.pages().len()
    }

    pub(crate) fn pdf(&self) -> &Pdf {
        &self.pdf
    }

    pub fn page_size(&self, index: usize) -> Result<(f32, f32)> {
        let pages = self.pdf.pages();
        pages
            .get(index)
            .map(|p| p.render_dimensions())
            .ok_or(ReaderError::PageOutOfRange {
                requested: index,
                total: pages.len(),
            })
    }

    /// Render a page fitted so its longest side is `side` pixels.
    pub fn render_fit(&self, index: usize, side: u32) -> Result<Raster> {
        let mut session = FastSessionCache::new();
        self.render_fit_with_session(index, side, &mut session)
    }

    /// Render a page fitted so its longest side is `side` pixels, reusing `session`
    /// caches & rasteriser buffers across multiple pages of the same document.
    pub fn render_fit_with_session<'a>(
        &'a self,
        index: usize,
        side: u32,
        session: &mut FastSessionCache<'a>,
    ) -> Result<Raster> {
        let (wpt, hpt) = self.page_size(index)?;
        let longest = f64::from(wpt.max(hpt)).max(f64::MIN_POSITIVE);
        let scale = (side as f64 / longest) as f32;
        let w = ((f64::from(wpt) * side as f64 / longest).round() as u32).max(1);
        let h = ((f64::from(hpt) * side as f64 / longest).round() as u32).max(1);
        self.render_exact_with_session(index, scale, w, h, session)
    }

    /// Render a page fitted so its longest side is `side` pixels, reusing `'static`
    /// persistent caches (`outline_cache`, Form XObject summaries & raster cache,
    /// safety validation sets, and `vello_cpu` contexts) across calls.
    pub fn render_fit_with_persistent(
        &self,
        index: usize,
        side: u32,
        persistent: &mut FastPersistentState,
    ) -> Result<Raster> {
        let (wpt, hpt) = self.page_size(index)?;
        let longest = f64::from(wpt.max(hpt)).max(f64::MIN_POSITIVE);
        let scale = (side as f64 / longest) as f32;
        let w = ((f64::from(wpt) * side as f64 / longest).round() as u32).max(1);
        let h = ((f64::from(hpt) * side as f64 / longest).round() as u32).max(1);
        let mut session = FastSessionCache {
            hayro_cache: hayro::RenderCache::new(),
            interp_cache: InterpreterCache::new(),
            persistent: std::mem::take(persistent),
        };
        let res = self.render_exact_with_session(index, scale, w, h, &mut session);
        *persistent = session.persistent;
        res
    }

    /// Render a page fitted so its longest side is `side` pixels, reusing `cache`
    /// across multiple pages of the same document.
    pub fn render_fit_with_cache<'a>(
        &'a self,
        index: usize,
        side: u32,
        cache: &hayro::RenderCache<'a>,
    ) -> Result<Raster> {
        let (wpt, hpt) = self.page_size(index)?;
        let longest = f64::from(wpt.max(hpt)).max(f64::MIN_POSITIVE);
        let scale = (side as f64 / longest) as f32;
        let w = ((f64::from(wpt) * side as f64 / longest).round() as u32).max(1);
        let h = ((f64::from(hpt) * side as f64 / longest).round() as u32).max(1);
        self.render_exact_with_cache(index, scale, w, h, cache)
    }

    /// Render a page at `scale`.
    pub fn render(&self, index: usize, scale: f32) -> Result<Raster> {
        let (wpt, hpt) = self.page_size(index)?;
        let w = ((f64::from(wpt) * f64::from(scale)).ceil() as u32).max(1);
        let h = ((f64::from(hpt) * f64::from(scale)).ceil() as u32).max(1);
        self.render_exact(index, scale, w, h)
    }

    /// Render a page into exact `(width, height)` output dimensions.
    pub fn render_exact(
        &self,
        index: usize,
        scale: f32,
        width: u32,
        height: u32,
    ) -> Result<Raster> {
        let mut session = FastSessionCache::new();
        self.render_exact_with_session(index, scale, width, height, &mut session)
    }

    /// Render a page into exact `(width, height)` output dimensions, reusing `cache`.
    pub fn render_exact_with_cache<'a>(
        &'a self,
        index: usize,
        scale: f32,
        width: u32,
        height: u32,
        cache: &hayro::RenderCache<'a>,
    ) -> Result<Raster> {
        let mut session = FastSessionCache {
            hayro_cache: cache.clone(),
            interp_cache: InterpreterCache::new(),
            persistent: FastPersistentState::new(),
        };
        self.render_exact_with_session(index, scale, width, height, &mut session)
    }

    /// Render a page into exact `(width, height)` output dimensions, reusing
    /// persistent session caches & `vello_cpu` buffers.
    ///
    /// The page is stretched to those dimensions on each axis, so `_scale`
    /// has nothing left to decide; it is kept for the callers that pass it.
    pub fn render_exact_with_session<'a>(
        &'a self,
        index: usize,
        _scale: f32,
        width: u32,
        height: u32,
        session: &mut FastSessionCache<'a>,
    ) -> Result<Raster> {
        let pages = self.pdf.pages();
        let total = pages.len();
        let page = pages.get(index).ok_or(ReaderError::PageOutOfRange {
            requested: index,
            total,
        })?;

        let (wpt, hpt) = page.render_dimensions();
        let sx = width as f64 / f64::from(wpt).max(f64::MIN_POSITIVE);
        let sy = height as f64 / f64::from(hpt).max(f64::MIN_POSITIVE);
        let base_transform = page_to_device_affine(page, sx, sy);

        // Fast pipelined streaming + parallel chunk path for massive single
        // Flate content streams (>= 16 MiB compressed, pure vector/text):
        // overlaps `zlib-rs` decompression with parallel `rayon` chunk parsing
        // without allocating a 400+ MiB monolithic `Vec<u8>`, while enforcing
        // `MAX_SAFE_CONTENT_STREAM_BYTES` on the fly.
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(raster) = try_render_massive_flate_pipelined(
            page,
            self.pdf.xref(),
            base_transform,
            width,
            height,
        )? {
            session.persistent.last_path = Some(RenderPath::MassiveFlate);
            return Ok(raster);
        }

        let predecoded = preflight_page_safety_with_session(
            page,
            self.pdf.xref(),
            Some(&mut session.persistent.safe_res_ptrs),
            Some(&mut session.persistent.safe_xobj_ptrs),
        )?;

        if let Some((raster, path)) = try_render_page_fast_with_session(
            page,
            self.pdf.xref(),
            base_transform,
            width,
            height,
            predecoded.as_deref(),
            Some(&mut session.persistent.form_summaries),
            Some(&mut session.persistent.res_xobj_summaries),
            Some(&mut session.persistent.no_deep_pat_res),
        )? {
            session.persistent.last_path = Some(path);
            return Ok(raster);
        }

        // `vello_cpu` renderer reusing `FastPersistentState`
        // (`InterpreterCache`, glyph outlines, Form XObject raster cache, and
        // `RenderContext`/`Resources` buffers) with zero-copy `render_to_buffer`.
        // Uses single-threaded dispatch on wasm32 & <1M px native pages (avoiding
        // thread-pool spawn/barrier overhead during rapid scrolling) and multi-threaded
        // dispatch across CPU cores for high-resolution native pages (e.g. 4000 px zoom).
        //
        // The device draws no soft masks, no blend modes and no shadings. A
        // page whose resources name one, or that the device has already given
        // up on, is not interpreted here only to be interpreted again below.
        #[cfg(target_arch = "wasm32")]
        let min_vello_pixels: u64 = 12_000;
        #[cfg(not(target_arch = "wasm32"))]
        let min_vello_pixels: u64 = 200_000;
        if (width as u64) * (height as u64) >= min_vello_pixels
            && !session.persistent.device_declined.contains(&index)
            && !page_needs_general_renderer(page, &mut session.persistent.general_res)
        {
            if let (Ok(w_u16), Ok(h_u16)) = (u16::try_from(width), u16::try_from(height)) {
                let pixels = (width as u64) * (height as u64);
                let empty_deep = HashMap::new();
                let (ctx, vello_res) = match session.persistent.reusable_ctx.take() {
                    Some((cw, ch, mut c, r)) if cw == w_u16 && ch == h_u16 => {
                        c.reset();
                        (c, r)
                    }
                    _ => {
                        let mut vsettings = VelloSettings::default();
                        #[cfg(target_arch = "wasm32")]
                        {
                            let _ = pixels;
                            vsettings.num_threads = 0;
                        }
                        #[cfg(not(target_arch = "wasm32"))]
                        if pixels < 1_000_000 {
                            vsettings.num_threads = 0;
                        } else {
                            let avail = std::thread::available_parallelism()
                                .map(|n| n.get())
                                .unwrap_or(1);
                            vsettings.num_threads = avail.saturating_sub(1).clamp(1, 12) as u16;
                        }
                        (
                            RenderContext::new_with(w_u16, h_u16, vsettings),
                            hayro::vello_cpu::Resources::new(),
                        )
                    }
                };
                let outlines = std::mem::take(&mut session.persistent.outline_cache);
                let mut device = DeepPatternDevice::from_reusable(
                    ctx,
                    w_u16,
                    h_u16,
                    base_transform,
                    &empty_deep,
                    outlines,
                );
                let clip_bbox = Rect::new(0.0, 0.0, width as f64, height as f64);
                let mut ictx = InterpretContext::new(
                    base_transform,
                    clip_bbox,
                    &session.interp_cache,
                    self.pdf.xref(),
                    InterpreterSettings::default(),
                );
                let pushed_crop =
                    push_crop_clip_if_needed(page, base_transform, width, height, &mut device);
                interpret_page_with_form_cache(
                    page,
                    self.pdf.xref(),
                    base_transform,
                    width,
                    height,
                    &mut session.persistent.form_raster_cache,
                    &mut ictx,
                    &mut device,
                );
                if pushed_crop {
                    device.pop_clip_path();
                }
                let ok = !device.hit_unsupported;
                let (out_ctx, out_outlines, out_res, raster) =
                    device.finish_reusable(vello_res, ok);
                session.persistent.outline_cache = out_outlines;
                session.persistent.reusable_ctx = Some((w_u16, h_u16, out_ctx, out_res));
                // Keep persistent caches bounded so long multi-hundred-page mobile/WASM
                // sessions never accumulate unbounded linear memory.
                #[cfg(target_arch = "wasm32")]
                const MAX_FORM_CACHE_ENTRIES: usize = 24;
                #[cfg(not(target_arch = "wasm32"))]
                const MAX_FORM_CACHE_ENTRIES: usize = 128;
                if session.persistent.form_raster_cache.len() > MAX_FORM_CACHE_ENTRIES {
                    session.persistent.form_raster_cache.clear();
                }
                if session.persistent.outline_cache.len() > 4096 {
                    session.persistent.outline_cache.clear();
                }
                if let Some(r) = raster {
                    session.persistent.last_path = Some(RenderPath::Device);
                    return Ok(r);
                }
                session.persistent.device_declined.insert(index);
            }
        }

        // Fallback: full general-purpose `hayro` rasteriser (reusing `hayro_cache`!).
        // The same mapping every path above draws with: the page stretched to
        // exactly `width x height`. Rounding the size to whole pixels makes
        // the two axes differ by a fraction of a percent, and an image
        // sampled at two slightly different scales is two different pictures.
        let settings = RenderSettings {
            x_scale: sx as f32,
            y_scale: sy as f32,
            width: u16::try_from(width).ok(),
            height: u16::try_from(height).ok(),
            bg_color: AlphaColor::from_rgba8(0xFF, 0xFF, 0xFF, 0xFF),
        };
        let pixmap = hayro::render(
            page,
            &session.hayro_cache,
            &InterpreterSettings::default(),
            &settings,
        );
        let pw = pixmap.width() as u32;
        let ph = pixmap.height() as u32;
        let rgba = crate::pdf::opaque_pixmap_to_rgba(&pixmap);
        session.persistent.last_path = Some(RenderPath::Hayro);
        Ok(Raster::from_rgba(pw, ph, rgba))
    }
}

/// Whether a page uses something the session device does not draw: a soft
/// mask, a blend mode other than Normal, or a shading.
///
/// It reads dictionaries, and the names in the page's content, and never
/// interprets anything, so it is cheap enough to ask of every page. Only the
/// resources the page's own content names are looked at: the pages of a
/// document commonly share one resource dictionary, and a mask that page 40
/// uses is no reason to take page 1 away from the device. Below the page, in
/// forms and patterns, everything listed counts, which errs towards
/// `hayro::render` and costs such a page the session's caches and nothing else.
fn page_needs_general_renderer(page: &Page<'_>, seen: &mut HashMap<usize, bool>) -> bool {
    let Some(res) = page.raw().get::<Dict<'_>>(keys::RESOURCES) else {
        return false;
    };
    // `None` when a name is written with a `#` escape, or there is no stream
    // to read: then every resource counts, and the answer is the dictionary's.
    let used = page.page_stream().and_then(collect_stream_names);
    let mut visited = HashSet::new();
    resources_need_general_renderer(&res, used.as_ref(), 0, &mut visited, seen)
}

fn resources_need_general_renderer(
    res: &Dict<'_>,
    used: Option<&HashSet<&[u8]>>,
    depth: usize,
    visited: &mut HashSet<usize>,
    seen: &mut HashMap<usize, bool>,
) -> bool {
    let ptr = res.data().as_ptr() as usize;
    // An answer for the whole dictionary holds for any page; one for the
    // names a page uses holds for that page.
    if used.is_none() {
        if let Some(&known) = seen.get(&ptr) {
            return known;
        }
    }
    if depth > 8 || !visited.insert(ptr) {
        return false;
    }
    let needs = dictionary_needs_general_renderer(res, used, depth, visited, seen);
    if used.is_none() {
        seen.insert(ptr, needs);
    }
    needs
}

fn dictionary_needs_general_renderer(
    res: &Dict<'_>,
    used: Option<&HashSet<&[u8]>>,
    depth: usize,
    visited: &mut HashSet<usize>,
    seen: &mut HashMap<usize, bool>,
) -> bool {
    let wanted = |key: &[u8]| used.is_none_or(|names| names.contains(key));
    if let Some(shadings) = res.get::<Dict<'_>>(keys::SHADING) {
        if shadings.keys().any(|key| wanted(key.as_ref())) {
            return true;
        }
    }
    if let Some(states) = res.get::<Dict<'_>>(b"ExtGState") {
        for key in states.keys() {
            if !wanted(key.as_ref()) {
                continue;
            }
            let Some(state) = states.get::<Dict<'_>>(key.as_ref()) else {
                continue;
            };
            match state.get::<Object<'_>>(b"SMask") {
                None | Some(Object::Name(_)) => {}
                Some(_) => return true,
            }
            match state.get::<Object<'_>>(b"BM") {
                None => {}
                Some(Object::Name(n)) if matches!(n.as_ref(), b"Normal" | b"Compatible") => {}
                Some(_) => return true,
            }
        }
    }
    if let Some(patterns) = res.get::<Dict<'_>>(keys::PATTERN) {
        for key in patterns.keys() {
            if !wanted(key.as_ref()) {
                continue;
            }
            match patterns.get::<Object<'_>>(key.as_ref()) {
                // A shading pattern is a plain dictionary; a tiling one is a stream.
                Some(Object::Dict(_)) => return true,
                Some(Object::Stream(s)) => {
                    if let Some(child) = s.dict().get::<Dict<'_>>(keys::RESOURCES) {
                        if resources_need_general_renderer(&child, None, depth + 1, visited, seen) {
                            return true;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if let Some(xobjects) = res.get::<Dict<'_>>(keys::XOBJECT) {
        for key in xobjects.keys() {
            if !wanted(key.as_ref()) {
                continue;
            }
            let Some(Object::Stream(s)) = xobjects.get::<Object<'_>>(key.as_ref()) else {
                continue;
            };
            if let Some(child) = s.dict().get::<Dict<'_>>(keys::RESOURCES) {
                if resources_need_general_renderer(&child, None, depth + 1, visited, seen) {
                    return true;
                }
            }
        }
    }
    false
}

/// Push the page's intersected CropBox clip onto `device` ONLY when the
/// transformed CropBox is strictly smaller than the viewport `[0..width] × [0..height]`.
/// When CropBox covers the full viewport (99.9% of PDFs), `vello_cpu` already
/// clips to viewport bounds for free without a redundant full-screen clip pass.
fn push_crop_clip_if_needed<'a, D: Device<'a>>(
    page: &Page<'a>,
    base_transform: Affine,
    width: u32,
    height: u32,
    device: &mut D,
) -> bool {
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
    // Axis-aligned check: skip clip only when crop is axis-aligned and covers viewport.
    let c = base_transform.as_coeffs();
    let axis_aligned = (c[1].abs() < 1e-6 && c[2].abs() < 1e-6)
        || (c[0].abs() < 1e-6 && c[3].abs() < 1e-6);
    if axis_aligned
        && min_x <= 0.5
        && min_y <= 0.5
        && max_x >= width as f64 - 0.5
        && max_y >= height as f64 - 0.5
    {
        return false;
    }
    let mut crop_path = Rect::new(crop.x0, crop.y0, crop.x1, crop.y1).to_path(0.1);
    crop_path.apply_affine(base_transform);
    device.push_clip_path(&ClipPath {
        path: crop_path,
        fill: FillRule::NonZero,
    });
    true
}

/// Interpret `page` into `device` with a general-purpose session-level Form
/// XObject raster cache.
///
/// - **Cold Form XObjects (1st encounter in session)** and high-resolution
///   instances (`> 1.5M px`, e.g. 4000 px zoom) render **directly** into the
///   main canvas with zero intermediate buffer overhead.
/// - **Hot Form XObjects (2nd+ encounter at the same device transform & state,
///   `<= 1.5M px`)** are rasterised once into a transparent `Arc<Pixmap>`
///   cropped to their transformed `/BBox` and composited directly on subsequent
///   pages — accelerating multi-page scrolling on any PDF with shared headers,
///   footers, borders, watermarks, or letterheads.
#[allow(clippy::too_many_arguments)]
fn interpret_page_with_form_cache<'a, 'c>(
    page: &Page<'a>,
    xref: &'a hayro::hayro_syntax::xref::XRef,
    base_transform: Affine,
    width: u32,
    height: u32,
    form_cache: &mut HashMap<FormCacheKey, FormCacheEntry>,
    ictx: &mut InterpretContext<'c>,
    device: &mut DeepPatternDevice<'_>,
) where
    'a: 'c,
{
    // Pages with annotations or without a decoded page stream go straight
    // through `hayro_interpret::interpret_page`.
    if page.raw().get::<Array<'_>>(keys::ANNOTS).is_some() {
        interpret_page(page, ictx, device);
        return;
    }
    let Some(stream) = page.page_stream() else {
        interpret_page(page, ictx, device);
        return;
    };
    // Quick O(N) check: skip tokenization if the page stream contains no `Do`.
    if !stream.windows(2).any(|w| w == b"Do") {
        interpret_page(page, ictx, device);
        return;
    }

    #[derive(Clone, Copy)]
    struct StateSnap {
        ctm: Affine,
        dirty: bool,
        fill_rgb: [u8; 4],
        stroke_rgb: [u8; 4],
        lw: f64,
    }

    let mut state = StateSnap {
        ctm: Affine::IDENTITY,
        dirty: false,
        fill_rgb: [0, 0, 0, 255],
        stroke_rgb: [0, 0, 0, 255],
        lw: 1.0,
    };
    let mut stack: Vec<StateSnap> = Vec::with_capacity(8);
    let mut nums = [0.0f64; 8];
    let mut n_nums = 0usize;
    let mut last_name: Option<(usize, &[u8])> = None;
    let mut in_text = false;

    let resources = page.resources();
    let mut cursor = 0usize;
    let mut any_intercepted = false;
    let len = stream.len();
    let mut i = 0usize;

    while i < len {
        let b = stream[i];
        if b <= b' ' {
            i += 1;
            continue;
        }
        if b == b'%' {
            while i < len && stream[i] != b'\n' && stream[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        if b == b'(' {
            i += 1;
            let mut pd = 1usize;
            while i < len && pd > 0 {
                match stream[i] {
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
        if b == b'<' {
            if i + 1 < len && stream[i + 1] == b'<' {
                i += 2;
                let mut d = 1usize;
                while i + 1 < len && d > 0 {
                    if stream[i] == b'<' && stream[i + 1] == b'<' {
                        d += 1;
                        i += 2;
                    } else if stream[i] == b'>' && stream[i + 1] == b'>' {
                        d -= 1;
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
            } else {
                i += 1;
                while i < len && stream[i] != b'>' {
                    i += 1;
                }
                i = (i + 1).min(len);
            }
            continue;
        }
        if b == b'[' {
            i += 1;
            let mut d = 1usize;
            while i < len && d > 0 {
                match stream[i] {
                    b'(' => {
                        i += 1;
                        let mut pd = 1usize;
                        while i < len && pd > 0 {
                            match stream[i] {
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
        if b == b'/' {
            let token_start = i;
            let name_start = i + 1;
            i += 1;
            while i < len
                && stream[i] > b' '
                && !matches!(
                    stream[i],
                    b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'/' | b'%'
                )
            {
                i += 1;
            }
            last_name = Some((token_start, &stream[name_start..i]));
            continue;
        }
        if b.is_ascii_digit() || b == b'-' || b == b'+' || b == b'.' {
            let start = i;
            i += 1;
            while i < len
                && stream[i] > b' '
                && !matches!(
                    stream[i],
                    b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'/' | b'%'
                )
            {
                i += 1;
            }
            if let Some(v) = fast_parse_f64(&stream[start..i]) {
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
            && stream[i] > b' '
            && !matches!(
                stream[i],
                b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'/' | b'%'
            )
        {
            i += 1;
        }
        let op = &stream[op_start..i];

        if in_text {
            if op == b"ET" {
                in_text = false;
            }
            n_nums = 0;
            last_name = None;
            continue;
        }

        match op {
            b"BT" => in_text = true,
            b"q" => stack.push(state),
            b"Q" => {
                if let Some(prev) = stack.pop() {
                    state = prev;
                }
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
                state.ctm *= m;
            }
            b"rg" if n_nums >= 3 => {
                state.fill_rgb = [
                    (nums[n_nums - 3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (nums[n_nums - 2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    255,
                ];
            }
            b"RG" if n_nums >= 3 => {
                state.stroke_rgb = [
                    (nums[n_nums - 3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (nums[n_nums - 2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    255,
                ];
            }
            b"g" if n_nums >= 1 => {
                let v = (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                state.fill_rgb = [v, v, v, 255];
            }
            b"G" if n_nums >= 1 => {
                let v = (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                state.stroke_rgb = [v, v, v, 255];
            }
            b"k" if n_nums >= 4 => {
                let (cc, mm, yy, kk) = (
                    nums[n_nums - 4],
                    nums[n_nums - 3],
                    nums[n_nums - 2],
                    nums[n_nums - 1],
                );
                state.fill_rgb = [
                    (((1.0 - cc) * (1.0 - kk)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (((1.0 - mm) * (1.0 - kk)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (((1.0 - yy) * (1.0 - kk)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    255,
                ];
            }
            b"K" if n_nums >= 4 => {
                let (cc, mm, yy, kk) = (
                    nums[n_nums - 4],
                    nums[n_nums - 3],
                    nums[n_nums - 2],
                    nums[n_nums - 1],
                );
                state.stroke_rgb = [
                    (((1.0 - cc) * (1.0 - kk)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (((1.0 - mm) * (1.0 - kk)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (((1.0 - yy) * (1.0 - kk)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    255,
                ];
            }
            b"w" if n_nums >= 1 => state.lw = nums[n_nums - 1].abs(),
            b"W" | b"W*" | b"gs" | b"BMC" | b"BDC" | b"BI" | b"cs" | b"CS" | b"sc" | b"scn"
            | b"SC" | b"SCN" | b"d" => {
                state.dirty = true;
            }
            b"Do" if !state.dirty => {
                if let Some((do_start, name_bytes)) = last_name {
                    if let Some(name_obj) = Name::new(name_bytes) {
                        if let Some(f_stream) = resources.get_x_object(&name_obj) {
                            let f_dict = f_stream.dict();
                            let is_clean_form = f_dict
                                .get::<Name<'_>>(keys::SUBTYPE)
                                .as_deref()
                                == Some(b"Form")
                                && f_dict.get::<Dict<'_>>(b"Group").is_none()
                                && f_dict.get::<Object<'_>>(b"OC").is_none()
                                && f_dict
                                    .get::<Dict<'_>>(keys::RESOURCES)
                                    .and_then(|r| r.get::<Dict<'_>>(keys::PATTERN))
                                    .is_none();
                            if is_clean_form {
                                if let Some(bbox) = f_dict.get::<PdfRect>(keys::BBOX) {
                                    let f_mat = f_dict
                                        .get::<Array<'_>>(keys::MATRIX)
                                        .and_then(|a| affine_from_pdf_array(&a))
                                        .unwrap_or(Affine::IDENTITY);
                                    let dev_xform = base_transform * state.ctm * f_mat;
                                    let corners = [
                                        dev_xform * Point::new(bbox.x0, bbox.y0),
                                        dev_xform * Point::new(bbox.x1, bbox.y0),
                                        dev_xform * Point::new(bbox.x1, bbox.y1),
                                        dev_xform * Point::new(bbox.x0, bbox.y1),
                                    ];
                                    let min_x = corners.iter().map(|p| p.x).fold(f64::INFINITY, f64::min);
                                    let max_x = corners.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max);
                                    let min_y = corners.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
                                    let max_y = corners.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max);
                                    if min_x.is_finite()
                                        && max_x.is_finite()
                                        && min_y.is_finite()
                                        && max_y.is_finite()
                                    {
                                        let bx0 = (min_x.floor() as i64).clamp(0, width as i64) as u32;
                                        let by0 = (min_y.floor() as i64).clamp(0, height as i64) as u32;
                                        let bx1 = (max_x.ceil() as i64).clamp(0, width as i64) as u32;
                                        let by1 = (max_y.ceil() as i64).clamp(0, height as i64) as u32;
                                        let bw = bx1.saturating_sub(bx0);
                                        let bh = by1.saturating_sub(by0);
                                        if bw > 0
                                            && bh > 0
                                            && (bw as u64) * (bh as u64) <= 1_500_000
                                            && bw <= u32::from(u16::MAX)
                                            && bh <= u32::from(u16::MAX)
                                        {
                                            let c = dev_xform.as_coeffs();
                                            let key = FormCacheKey {
                                                dict_ptr: f_dict.data().as_ptr() as usize,
                                                xform_bits: [
                                                    c[0].to_bits(),
                                                    c[1].to_bits(),
                                                    c[2].to_bits(),
                                                    c[3].to_bits(),
                                                    c[4].to_bits(),
                                                    c[5].to_bits(),
                                                ],
                                                bx0,
                                                by0,
                                                bw,
                                                bh,
                                                fill_rgb: state.fill_rgb,
                                                stroke_rgb: state.stroke_rgb,
                                                lw_bits: state.lw.to_bits(),
                                            };

                                            let cached_pix = match form_cache.get(&key) {
                                                Some(FormCacheEntry::Cached(p)) => Some(Arc::clone(p)),
                                                Some(FormCacheEntry::SeenOnce) => {
                                                    // 2nd hit in session: rasterise once onto transparent
                                                    // Pixmap and cache for all subsequent pages!
                                                    let sub_base = Affine::translate((
                                                        -(bx0 as f64),
                                                        -(by0 as f64),
                                                    )) * base_transform
                                                        * state.ctm;
                                                    let mut vsettings = VelloSettings::default();
                                                    vsettings.num_threads = 0;
                                                    let empty_deep = HashMap::new();
                                                    let mut sub_dev = DeepPatternDevice {
                                                        ctx: RenderContext::new_with(
                                                            bw as u16,
                                                            bh as u16,
                                                            vsettings,
                                                        ),
                                                        width: bw,
                                                        height: bh,
                                                        base_transform: sub_base,
                                                        deep_patterns: &empty_deep,
                                                        outline_cache: HashMap::new(),
                                                        clip_depth: 0,
                                                        used_deep_pattern: false,
                                                        hit_unsupported: false,
                                                    };
                                                    let sub_cache = InterpreterCache::new();
                                                    let mut sub_ictx = InterpretContext::new(
                                                        sub_base,
                                                        Rect::new(0.0, 0.0, bw as f64, bh as f64),
                                                        &sub_cache,
                                                        xref,
                                                        InterpreterSettings::default(),
                                                    );
                                                    let preamble = format!(
                                                        "{:.5} {:.5} {:.5} rg {:.5} {:.5} {:.5} RG {:.5} w ",
                                                        f64::from(state.fill_rgb[0]) / 255.0,
                                                        f64::from(state.fill_rgb[1]) / 255.0,
                                                        f64::from(state.fill_rgb[2]) / 255.0,
                                                        f64::from(state.stroke_rgb[0]) / 255.0,
                                                        f64::from(state.stroke_rgb[1]) / 255.0,
                                                        f64::from(state.stroke_rgb[2]) / 255.0,
                                                        state.lw,
                                                    );
                                                    hayro::hayro_interpret::interpret(
                                                        TypedIter::new(preamble.as_bytes()),
                                                        resources,
                                                        &mut sub_ictx,
                                                        &mut sub_dev,
                                                    );
                                                    hayro::hayro_interpret::interpret(
                                                        TypedIter::new(&stream[do_start..i]),
                                                        resources,
                                                        &mut sub_ictx,
                                                        &mut sub_dev,
                                                    );
                                                    if !sub_dev.hit_unsupported {
                                                        let mut pix =
                                                            Pixmap::new(bw as u16, bh as u16);
                                                        let mut res =
                                                            hayro::vello_cpu::Resources::new();
                                                        sub_dev.ctx.flush();
                                                        sub_dev
                                                            .ctx
                                                            .render_to_pixmap(&mut res, &mut pix);
                                                        let arc = Arc::new(pix);
                                                        form_cache.insert(
                                                            key,
                                                            FormCacheEntry::Cached(Arc::clone(
                                                                &arc,
                                                            )),
                                                        );
                                                        Some(arc)
                                                    } else {
                                                        form_cache.insert(
                                                            key,
                                                            FormCacheEntry::Uncacheable,
                                                        );
                                                        None
                                                    }
                                                }
                                                None => {
                                                    // 1st hit (cold): render directly with zero extra
                                                    // buffer overhead, just mark seen once.
                                                    form_cache
                                                        .insert(key, FormCacheEntry::SeenOnce);
                                                    None
                                                }
                                                Some(FormCacheEntry::Uncacheable) => None,
                                            };

                                            if let Some(pix) = cached_pix {
                                                if do_start > cursor {
                                                    hayro::hayro_interpret::interpret(
                                                        TypedIter::new(&stream[cursor..do_start]),
                                                        resources,
                                                        ictx,
                                                        device,
                                                    );
                                                }
                                                device.ctx.set_transform(Affine::IDENTITY);
                                                device.ctx.set_paint_transform(Affine::translate((
                                                    bx0 as f64, by0 as f64,
                                                )));
                                                device.ctx.set_paint(PaintType::Image(
                                                    VelloImage {
                                                        image: ImageSource::Pixmap(pix),
                                                        sampler: ImageSampler {
                                                            x_extend: PenikoExtend::Pad,
                                                            y_extend: PenikoExtend::Pad,
                                                            quality: ImageQuality::Low,
                                                            alpha: 1.0,
                                                        },
                                                    },
                                                ));
                                                device.ctx.fill_rect(&Rect::new(
                                                    bx0 as f64,
                                                    by0 as f64,
                                                    bx1 as f64,
                                                    by1 as f64,
                                                ));
                                                cursor = i;
                                                any_intercepted = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }

        n_nums = 0;
        last_name = None;
    }

    if !any_intercepted {
        interpret_page(page, ictx, device);
    } else if cursor < len {
        hayro::hayro_interpret::interpret(TypedIter::new(&stream[cursor..]), resources, ictx, device);
    }
}

/// Try rendering a `hayro_syntax::page::Page` via all accelerated fast paths.
/// Returns `Ok(None)` for ordinary pages that should go straight to `hayro::render`.
pub(crate) fn try_render_page_fast(
    page: &Page<'_>,
    xref: &hayro::hayro_syntax::xref::XRef,
    base_transform: Affine,
    width: u32,
    height: u32,
) -> Result<Option<Raster>> {
    try_render_page_fast_with_stream(page, xref, base_transform, width, height, None)
}

/// Collect all unescaped PDF `/Name` tokens present in a decoded content stream
/// in a single O(N) byte scan. Returns `None` if any name contains a `#XX` hex
/// escape so callers fall back conservatively to full dictionary inspection.
fn collect_stream_names(stream: &[u8]) -> Option<HashSet<&[u8]>> {
    let mut names = HashSet::new();
    let len = stream.len();
    let mut i = 0usize;
    let mut paren_depth = 0usize;
    let mut in_hex = false;
    while i < len {
        let b = stream[i];
        if paren_depth > 0 {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'(' {
                paren_depth += 1;
            } else if b == b')' {
                paren_depth -= 1;
            }
            i += 1;
            continue;
        }
        if in_hex {
            if b == b'>' {
                in_hex = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'(' => {
                paren_depth = 1;
                i += 1;
            }
            b'<' if i + 1 < len && stream[i + 1] != b'<' => {
                in_hex = true;
                i += 1;
            }
            b'%' => {
                i += 1;
                while i < len && stream[i] != b'\n' && stream[i] != b'\r' {
                    i += 1;
                }
            }
            b'/' => {
                let start = i + 1;
                i = start;
                while i < len {
                    let c = stream[i];
                    if c == b'#' {
                        return None;
                    }
                    if c <= b' '
                        || matches!(
                            c,
                            b'/' | b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'%'
                        )
                    {
                        break;
                    }
                    i += 1;
                }
                if i > start {
                    names.insert(&stream[start..i]);
                }
            }
            _ => i += 1,
        }
    }
    Some(names)
}

fn inspect_page_xobjects_cached<'a>(
    page: &Page<'a>,
    res_dict: &Dict<'a>,
    resources: &Resources<'a>,
    cache: &mut HashMap<usize, FormSummary>,
    res_cache: Option<&mut HashMap<usize, (u64, bool)>>,
) -> (u64, bool) {
    let rptr = res_dict.data().as_ptr() as usize;
    if let Some(rc) = res_cache.as_deref() {
        if let Some(&cached_res) = rc.get(&rptr) {
            return cached_res;
        }
    }
    let Some(xobjs) = res_dict.get::<Dict<'a>>(keys::XOBJECT) else {
        return (0, false);
    };

    // For giant shared `/XObject` dictionaries (e.g. a single book-wide `/Resources`
    // dict containing 500+ XObjects referenced by every page), only resolve & inspect
    // XObjects whose `/Name` actually appears in this page's content stream!
    let mut keys_iter = xobjs.keys();
    let mut first_keys: Vec<Name<'a>> = Vec::with_capacity(25);
    let mut large_dict = false;
    for k in keys_iter.by_ref() {
        if first_keys.len() >= 24 {
            large_dict = true;
            break;
        }
        first_keys.push(k);
    }

    let mut max_nodes = 0u64;
    let mut any_deep_pat = false;
    let mut memo: HashMap<Vec<u8>, u64> = HashMap::new();

    let mut inspect_one = |key_bytes: &[u8]| {
        let Some(Object::Stream(xstream)) = xobjs.get::<Object<'a>>(key_bytes) else {
            return;
        };
        let dict = xstream.dict();
        if dict.get::<Name<'_>>(keys::SUBTYPE).as_deref() != Some(b"Form") {
            return;
        }
        let ptr = dict.data().as_ptr() as usize;
        let summary = if let Some(&s) = cache.get(&ptr) {
            s
        } else {
            let nodes = count_form_nodes(resources, key_bytes, 0, &mut memo);
            let mut has_deep_pattern = false;
            if let Some(child_res_dict) = dict.get::<Dict<'a>>(keys::RESOURCES) {
                if child_res_dict.get::<Dict<'a>>(keys::PATTERN).is_some()
                    || child_res_dict.get::<Dict<'a>>(keys::XOBJECT).is_some()
                {
                    let child_res = Resources::from_parent(child_res_dict.clone(), resources.clone());
                    let mut dp = HashMap::new();
                    let mut vis = HashSet::new();
                    collect_deep_tiling_patterns(&child_res_dict, &child_res, &mut vis, &mut dp, 1);
                    has_deep_pattern = !dp.is_empty();
                }
            }
            let s = FormSummary {
                expanded_nodes: nodes,
                has_deep_pattern,
            };
            cache.insert(ptr, s);
            s
        };
        max_nodes = max_nodes.max(summary.expanded_nodes);
        any_deep_pat |= summary.has_deep_pattern;
    };

    if large_dict {
        if let Some(stream_names) = page.page_stream().and_then(collect_stream_names) {
            for name in stream_names {
                inspect_one(name);
            }
            return (max_nodes, any_deep_pat);
        }
        for key in xobjs.keys() {
            inspect_one(key.as_ref());
        }
    } else {
        for key in first_keys {
            inspect_one(key.as_ref());
        }
    }

    if let Some(rc) = res_cache {
        rc.insert(rptr, (max_nodes, any_deep_pat));
    }
    (max_nodes, any_deep_pat)
}

fn try_render_page_fast_with_stream(
    page: &Page<'_>,
    xref: &hayro::hayro_syntax::xref::XRef,
    base_transform: Affine,
    width: u32,
    height: u32,
    predecoded_stream: Option<&[u8]>,
) -> Result<Option<Raster>> {
    let drawn = try_render_page_fast_with_session(
        page,
        xref,
        base_transform,
        width,
        height,
        predecoded_stream,
        None,
        None,
        None,
    )?;
    Ok(drawn.map(|(raster, _)| raster))
}

#[allow(clippy::too_many_arguments)]
fn try_render_page_fast_with_session(
    page: &Page<'_>,
    xref: &hayro::hayro_syntax::xref::XRef,
    base_transform: Affine,
    width: u32,
    height: u32,
    predecoded_stream: Option<&[u8]>,
    mut form_cache: Option<&mut HashMap<usize, FormSummary>>,
    res_xobj_cache: Option<&mut HashMap<usize, (u64, bool)>>,
    no_deep_pat_res: Option<&mut HashSet<usize>>,
) -> Result<Option<(Raster, RenderPath)>> {
    // Fast-Path 0: Massive vector/text pages (> 32 MB decoded content stream,
    // e.g. dense CAD/GIS blueprints with millions of sub-pixel strokes & labels).
    // Runs first so we don't scan a 400 MB stream three times before rendering,
    // and uses true sub-pixel stroke coverage instead of hayro's 1.0 px clamp.
    if let Some(raster) = try_render_large_true_coverage(
        page,
        xref,
        base_transform,
        width,
        height,
        predecoded_stream,
    )? {
        return Ok(Some((raster, RenderPath::TrueCoverage)));
    }

    // O(1) resource-dictionary gating: avoid scanning content streams with
    // `TypedIter` for constructs whose resource dictionaries are absent or empty!
    let res_dict = page.raw().get::<Dict<'_>>(keys::RESOURCES);
    let has_shading = res_dict
        .as_ref()
        .and_then(|r| r.get::<Dict<'_>>(keys::SHADING))
        .is_some_and(|d| d.keys().next().is_some());
    let has_pattern = res_dict
        .as_ref()
        .and_then(|r| r.get::<Dict<'_>>(keys::PATTERN))
        .is_some_and(|d| d.keys().next().is_some());
    let has_xobject = res_dict
        .as_ref()
        .and_then(|r| r.get::<Dict<'_>>(keys::XOBJECT))
        .is_some_and(|d| d.keys().next().is_some());

    let (max_form_nodes, any_form_deep_pat) = if has_xobject {
        if let Some(rd) = res_dict.as_ref() {
            if let Some(fc) = form_cache.as_deref_mut() {
                inspect_page_xobjects_cached(page, rd, page.resources(), fc, res_xobj_cache)
            } else {
                let mut tmp = HashMap::new();
                inspect_page_xobjects_cached(page, rd, page.resources(), &mut tmp, res_xobj_cache)
            }
        } else {
            (0, false)
        }
    } else {
        (0, false)
    };

    if has_shading {
        // Fast-Path 1: Compiled Parallel PostScript Type 4 Shading (ShadingType 1).
        if let Some(raster) = try_render_ps_shading(page, base_transform, width, height)? {
            return Ok(Some((raster, RenderPath::PsShading)));
        }

        // Fast-Path 1b: Streaming Type 5 Lattice-Form Gouraud triangle meshes.
        if let Some(raster) =
            crate::gouraud_mesh::try_render_gouraud_mesh_page(page, base_transform, width, height)?
        {
            return Ok(Some((raster, RenderPath::GouraudMesh)));
        }
    }

    if has_pattern || any_form_deep_pat {
        // Fast-Path 2: Recursive Tiling Pattern (`PatternType 1`) f64 LOD DAG.
        if let Some(raster) = try_render_nested_tiling_pattern_cached(
            page,
            xref,
            base_transform,
            width,
            height,
            no_deep_pat_res,
        )? {
            return Ok(Some((raster, RenderPath::NestedTiling)));
        }
    }

    if max_form_nodes >= 200 {
        // Fast-Path 2.5: Hierarchical Form XObject Texture Cache for deep Form DAGs
        // (>= 500 expanded nodes, e.g. recursive fractal/motif trees with blend modes
        // and soft masks, preserving page text and labels via `hayro_interpret`).
        if let Some(raster) =
            crate::form_cache::try_render_form_dag(page, xref, base_transform, width, height)?
        {
            return Ok(Some((raster, RenderPath::FormDag)));
        }
    }

    // Fast-Path 3: Sub-pixel dash duty-cycle OR giant path (>40k segments)
    // OR deep recursive Form XObject LOD culling.
    let maybe_fast_vector = max_form_nodes > 20_000
        || page
            .page_stream()
            .is_some_and(|s| s.len() >= 160_000 || has_dash_operator_bytes(s));
    if maybe_fast_vector {
        if let Some(raster) = try_render_fast_vector(page, base_transform, width, height)? {
            return Ok(Some((raster, RenderPath::FastVector)));
        }
    }

    Ok(None)
}

/// Fast O(N) byte check for whether a PDF content stream can possibly contain
/// a `d` (setdash) operator (`[dashArray] dashPhase d`). Avoids false positives
/// on text words like `" de"` while matching every valid PDF dash invocation.
fn has_dash_operator_bytes(s: &[u8]) -> bool {
    let n = s.len();
    for i in 1..n {
        if s[i] == b'd'
            && s[i - 1] <= b' '
            && (i + 1 == n
                || s[i + 1] <= b' '
                || matches!(s[i + 1], b'/' | b'[' | b'(' | b'<' | b'%'))
        {
            let mut j = i - 1;
            while j > 0 && s[j] <= b' ' {
                j -= 1;
            }
            while j > 0 && (s[j].is_ascii_digit() || matches!(s[j], b'.' | b'-' | b'+')) {
                j -= 1;
            }
            while j > 0 && s[j] <= b' ' {
                j -= 1;
            }
            if s[j] == b']' {
                return true;
            }
        }
    }
    false
}

/// Convenience entry point for `PdfDoc::render(index, scale)`.
pub(crate) fn try_render_page_at_scale(
    page: &Page<'_>,
    xref: &hayro::hayro_syntax::xref::XRef,
    scale: f32,
) -> Result<Option<Raster>> {
    let (wpt, hpt) = page.render_dimensions();
    let width = ((f64::from(wpt) * f64::from(scale)).round() as u32).max(1);
    let height = ((f64::from(hpt) * f64::from(scale)).round() as u32).max(1);
    let sx = width as f64 / f64::from(wpt).max(f64::MIN_POSITIVE);
    let sy = height as f64 / f64::from(hpt).max(f64::MIN_POSITIVE);
    let base_transform = page_to_device_affine(page, sx, sy);
    try_render_page_fast(page, xref, base_transform, width, height)
}

/// Convenience entry point for `PdfDoc::render_tile(index, scale, x, y, w, h)`.
pub(crate) fn try_render_page_tile(
    page: &Page<'_>,
    xref: &hayro::hayro_syntax::xref::XRef,
    scale: f32,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> Result<Option<Raster>> {
    if width == 0 || height == 0 || width > u32::from(u16::MAX) || height > u32::from(u16::MAX) {
        return Ok(None);
    }
    let s = f64::from(scale.max(1e-4));
    let base_transform =
        Affine::translate((-(x as f64), -(y as f64))) * page_to_device_affine(page, s, s);
    try_render_page_fast(page, xref, base_transform, width, height)
}

/// Replace ISO 32000-1 §7.2.3 PDF comments (`%...EOL`) occurring inside
/// dictionaries (`<< ... >>`) and arrays (`[ ... ]`) — outside literal strings
/// and binary streams — with equal-length ASCII spaces (`0x20`).
///
/// Byte offsets (and therefore every `xref` offset) remain completely unchanged.
/// This works around `hayro-syntax`'s `ObjRef` parser calling `skip_white_spaces`
/// instead of `skip_white_spaces_and_comments`, which otherwise fails on valid
/// PDF indirect references like `79 %comment\n0 R` or `17 0 %comment\nR`.
/// Fast pre-flight scan detecting degenerate `/Pages` trees with more than
/// `max_nodes` `/Type /Pages` dictionaries (e.g. a 50,000-level singly-linked
/// page tree) before handing raw bytes to `hayro-syntax`'s recursive page-tree
/// builder.
pub fn has_deep_page_tree(data: &[u8], max_nodes: usize) -> bool {
    let needle = b"/Pages";
    let len = data.len();
    if len < needle.len() {
        return false;
    }
    let mut count = 0usize;
    let mut i = 0usize;
    while i + needle.len() <= len {
        if &data[i..i + needle.len()] == needle {
            let after = data.get(i + needle.len()).copied().unwrap_or(b' ');
            // Ensure `/Pages` is a complete name token (not `/PagesFoo`).
            if !after.is_ascii_alphanumeric() && after != b'_' {
                // Walk backwards over whitespace to verify preceding `/Type`.
                let mut j = i;
                while j > 0 && matches!(data[j - 1], b' ' | b'\t' | b'\r' | b'\n' | 0x00 | 0x0c) {
                    j -= 1;
                }
                if j >= 5 && &data[j - 5..j] == b"/Type" {
                    count += 1;
                    if count > max_nodes {
                        return true;
                    }
                }
            }
            i += needle.len();
        } else {
            i += 1;
        }
    }
    false
}

/// Maximum total decompressed bytes allowed for a single page content stream
/// before rejecting as a decompression bomb (allows legitimate massive vector
/// pages up to 1.5 GiB while stopping multi-GiB Flate bombs in O(64 KiB) RAM).
const MAX_SAFE_CONTENT_STREAM_BYTES: u64 = 1536 * 1024 * 1024;

/// Minimum decompressed output size before enforcing the Flate expansion-ratio
/// bomb guard (allows small repetitive streams up to 256 MiB while stopping
/// high-ratio decompression bombs well before hitting the 1.5 GiB ceiling).
const BOMB_RATIO_MIN_BYTES: u64 = 256 * 1024 * 1024;

/// Maximum permitted `decompressed / compressed` ratio once output exceeds
/// [`BOMB_RATIO_MIN_BYTES`]. Legitimate ASCII PDF content streams expand ~3–20×,
/// whereas Flate bombs expand ~500–1032×.
const MAX_SAFE_DEFLATE_RATIO: u64 = 128;

#[inline]
fn effective_flate_stream_limit(compressed_len: usize, max_bytes: u64) -> u64 {
    let ratio_cap = (compressed_len as u64)
        .saturating_mul(MAX_SAFE_DEFLATE_RATIO)
        .max(BOMB_RATIO_MIN_BYTES);
    max_bytes.min(ratio_cap)
}

/// Maximum pixel count allowed for an in-memory `/Image` XObject before
/// `hayro::render` attempts to allocate a multi-GiB image buffer.
const MAX_SAFE_IMAGE_PIXELS: u64 = 256_000_000;

/// Maximum `q` (`SaveState`) nesting depth allowed before `hayro::render`
/// (ISO 32000-1 Annex C recommends 28; 4,096 is 146× headroom while stopping
/// pathological 200,000-deep unclosed `q ... W n` stacks).
const MAX_SAFE_Q_DEPTH: usize = 4_096;

fn stream_uses_flate(dict: &Dict<'_>) -> bool {
    if let Some(name) = dict.get::<Name<'_>>(keys::FILTER) {
        return name.as_ref() == b"FlateDecode" || name.as_ref() == b"Fl";
    }
    if let Some(arr) = dict.get::<Array<'_>>(keys::FILTER) {
        for n in arr.iter::<Name<'_>>() {
            if n.as_ref() == b"FlateDecode" || n.as_ref() == b"Fl" {
                return true;
            }
        }
    }
    false
}

fn check_flate_stream_budget(stream: &Stream<'_>, limit: u64) -> Result<()> {
    let raw = stream.raw_data();
    let eff_limit = effective_flate_stream_limit(raw.len(), limit);
    // RFC 1951 maximum theoretical Deflate expansion ratio is ~1032:1.
    // Any compressed stream under `eff_limit / 1033` (~253 KiB for 256 MiB)
    // cannot mathematically exceed `eff_limit`, so skip decompression entirely.
    if (raw.len() as u64).saturating_mul(1033) <= eff_limit {
        return Ok(());
    }
    if !stream_uses_flate(stream.dict()) {
        return Ok(());
    }
    use std::io::Read;
    let mut dec = flate2::read::ZlibDecoder::new(raw.as_ref());
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        match dec.read(&mut buf) {
            Ok(0) => return Ok(()),
            Ok(n) => {
                total = total.saturating_add(n as u64);
                if total > eff_limit {
                    return Err(ReaderError::Pdf(
                        "compressed stream exceeds safe decompressed size limit".into(),
                    ));
                }
            }
            // Malformed/truncated Flate streams will be handled cleanly downstream.
            Err(_) => return Ok(()),
        }
    }
}

fn check_single_xobject_safety(
    stream: &hayro::hayro_syntax::object::Stream<'_>,
    depth: usize,
    visited: &mut HashSet<usize>,
    known_safe: Option<&mut HashSet<usize>>,
) -> Result<()> {
    let dict = stream.dict();
    let ptr = dict.data().as_ptr() as usize;
    if known_safe.as_deref().is_some_and(|s| s.contains(&ptr)) {
        return Ok(());
    }
    if !visited.insert(ptr) {
        return Ok(());
    }
    let subtype = dict.get::<Name<'_>>(keys::SUBTYPE);
    match subtype.as_ref().map(|n| n.as_ref()) {
        Some(b"Image") => {
            let w = dict
                .get::<i64>(keys::WIDTH)
                .or_else(|| dict.get::<i64>(keys::W))
                .unwrap_or(0);
            let h = dict
                .get::<i64>(keys::HEIGHT)
                .or_else(|| dict.get::<i64>(keys::H))
                .unwrap_or(0);
            if w <= 0
                || h <= 0
                || (w as u64)
                    .checked_mul(h as u64)
                    .map_or(true, |px| px > MAX_SAFE_IMAGE_PIXELS)
            {
                return Err(ReaderError::Pdf(format!(
                    "image XObject dimensions ({w}x{h}) exceed safe limit"
                )));
            }
            if let Some(ks) = known_safe {
                ks.insert(ptr);
            }
        }
        Some(b"Form") => {
            check_flate_stream_budget(stream, MAX_SAFE_CONTENT_STREAM_BYTES)?;
            if let Some(child_res) = dict.get::<Dict<'_>>(keys::RESOURCES) {
                let child_rptr = child_res.data().as_ptr() as usize;
                // Avoid re-walking a giant shared book-wide `/Resources` dict referenced
                // back by a Form XObject; if large, filter by names used in this Form's stream.
                let child_large = child_res
                    .get::<Dict<'_>>(keys::XOBJECT)
                    .is_some_and(|xd| xd.keys().nth(24).is_some());
                if !visited.contains(&child_rptr) {
                    visited.insert(child_rptr);
                    if child_large {
                        let decoded_opt = stream.decoded().ok();
                        let names_opt = decoded_opt.as_deref().and_then(collect_stream_names);
                        if let Some(ks) = known_safe {
                            check_xobjects_safety_filtered(
                                &child_res,
                                names_opt.as_ref(),
                                depth + 1,
                                visited,
                                Some(ks),
                            )?;
                            ks.insert(ptr);
                        } else {
                            check_xobjects_safety_filtered(
                                &child_res,
                                names_opt.as_ref(),
                                depth + 1,
                                visited,
                                None,
                            )?;
                        }
                    } else if let Some(ks) = known_safe {
                        check_xobjects_safety_filtered(
                            &child_res,
                            None,
                            depth + 1,
                            visited,
                            Some(ks),
                        )?;
                        ks.insert(ptr);
                    } else {
                        check_xobjects_safety_filtered(
                            &child_res,
                            None,
                            depth + 1,
                            visited,
                            None,
                        )?;
                    }
                } else if let Some(ks) = known_safe {
                    ks.insert(ptr);
                }
            } else if let Some(ks) = known_safe {
                ks.insert(ptr);
            }
        }
        _ => {}
    }
    Ok(())
}

fn check_xobjects_safety_filtered(
    res_dict: &Dict<'_>,
    only_names: Option<&HashSet<&[u8]>>,
    depth: usize,
    visited: &mut HashSet<usize>,
    mut known_safe: Option<&mut HashSet<usize>>,
) -> Result<()> {
    if depth > 16 {
        return Ok(());
    }
    let Some(xobjs) = res_dict.get::<Dict<'_>>(keys::XOBJECT) else {
        return Ok(());
    };
    if let Some(names) = only_names {
        for &name in names {
            let Some(Object::Stream(stream)) = xobjs.get::<Object<'_>>(name) else {
                continue;
            };
            check_single_xobject_safety(&stream, depth, visited, known_safe.as_deref_mut())?;
        }
        return Ok(());
    }
    for key in xobjs.keys() {
        let Some(Object::Stream(stream)) = xobjs.get::<Object<'_>>(key.as_ref()) else {
            continue;
        };
        check_single_xobject_safety(&stream, depth, visited, known_safe.as_deref_mut())?;
    }
    Ok(())
}

/// Pre-flight safety checks run before `hayro::render` or fast-path decoding to
/// reject decompression bombs, giant >256 MP image XObjects, and pathological
/// `q`/`W` nesting stacks in O(1) memory instead of OOMing.
pub(crate) fn preflight_page_safety(
    page: &Page<'_>,
    xref: &hayro::hayro_syntax::xref::XRef,
) -> Result<()> {
    preflight_page_safety_with_cache(page, xref)?;
    Ok(())
}

/// Like [`preflight_page_safety`], but when a single large compressed `/Contents`
/// stream (`>= 16 MiB` raw, safely under `MAX_SAFE_CONTENT_STREAM_BYTES`) is
/// decoded during the budget check, returns the decoded bytes so
/// `try_render_large_true_coverage` never decompresses a 500 MiB stream twice.
fn preflight_page_safety_with_cache(
    page: &Page<'_>,
    xref: &hayro::hayro_syntax::xref::XRef,
) -> Result<Option<Vec<u8>>> {
    preflight_page_safety_with_session(page, xref, None, None)
}

fn preflight_page_safety_with_session(
    page: &Page<'_>,
    _xref: &hayro::hayro_syntax::xref::XRef,
    mut safe_res_ptrs: Option<&mut HashSet<usize>>,
    mut safe_xobj_ptrs: Option<&mut HashSet<usize>>,
) -> Result<Option<Vec<u8>>> {
    let mut predecoded: Option<Vec<u8>> = None;

    // 1. Bounded Flate check on page `/Contents` streams: a few kilobytes that
    //    inflate to gigabytes.
    if let Some(contents_obj) = page.raw().get::<Object<'_>>(keys::CONTENTS) {
        match contents_obj {
            Object::Stream(s) => {
                let raw = s.raw_data();
                let eff_limit =
                    effective_flate_stream_limit(raw.len(), MAX_SAFE_CONTENT_STREAM_BYTES);
                if raw.len() >= 16 * 1024 * 1024 && stream_uses_flate(s.dict()) {
                    use std::io::Read;
                    let mut dec = flate2::read::ZlibDecoder::new(raw.as_ref());
                    let mut out =
                        Vec::with_capacity((raw.len() * 4).min(eff_limit as usize));
                    let mut buf = [0u8; 256 * 1024];
                    loop {
                        match dec.read(&mut buf) {
                            Ok(0) => break,
                            Ok(n) => {
                                if (out.len() as u64).saturating_add(n as u64) > eff_limit {
                                    return Err(ReaderError::Pdf(
                                        "compressed stream exceeds safe decompressed size limit"
                                            .into(),
                                    ));
                                }
                                out.extend_from_slice(&buf[..n]);
                            }
                            Err(_) => {
                                out.clear();
                                break;
                            }
                        }
                    }
                    if out.len() >= MASSIVE_STREAM_BYTES {
                        predecoded = Some(out);
                    }
                } else {
                    check_flate_stream_budget(&s, MAX_SAFE_CONTENT_STREAM_BYTES)?;
                }
            }
            Object::Array(arr) => {
                for item in arr.iter::<Object<'_>>() {
                    if let Object::Stream(s) = item {
                        check_flate_stream_budget(&s, MAX_SAFE_CONTENT_STREAM_BYTES)?;
                    }
                }
            }
            _ => {}
        }
    }

    // 2. XObject image dimensions & nested Form stream checks: an image whose
    //    stated size could not be held.
    if let Some(res_dict) = page.raw().get::<Dict<'_>>(keys::RESOURCES) {
        let rptr = res_dict.data().as_ptr() as usize;
        let already_checked = safe_res_ptrs
            .as_deref()
            .is_some_and(|set| set.contains(&rptr));
        if !already_checked {
            let mut visited = HashSet::new();
            visited.insert(rptr);
            let large_xobjs = res_dict
                .get::<Dict<'_>>(keys::XOBJECT)
                .is_some_and(|xd| xd.keys().nth(24).is_some());
            if large_xobjs {
                if let Some(stream_names) = page.page_stream().and_then(collect_stream_names) {
                    check_xobjects_safety_filtered(
                        &res_dict,
                        Some(&stream_names),
                        0,
                        &mut visited,
                        safe_xobj_ptrs.as_deref_mut(),
                    )?;
                } else {
                    check_xobjects_safety_filtered(
                        &res_dict,
                        None,
                        0,
                        &mut visited,
                        safe_xobj_ptrs.as_deref_mut(),
                    )?;
                    if let Some(set) = safe_res_ptrs.as_deref_mut() {
                        set.insert(rptr);
                    }
                }
            } else {
                check_xobjects_safety_filtered(
                    &res_dict,
                    None,
                    0,
                    &mut visited,
                    safe_xobj_ptrs.as_deref_mut(),
                )?;
                if let Some(set) = safe_res_ptrs.as_deref_mut() {
                    set.insert(rptr);
                }
            }
        }
    }

    // 3. Graphics state (`q`/`Q`) nesting depth guard: saves that are never
    //    restored, each carrying a clip.
    // Fast mathematical lower bound: if the stream has fewer than `MAX_SAFE_Q_DEPTH`
    // raw `'q'` bytes in total (or < 8 KiB total), `q` nesting depth cannot
    // possibly exceed `MAX_SAFE_Q_DEPTH`, skipping `TypedIter` on ordinary pages.
    if predecoded.is_none() {
        if let Some(stream_bytes) = page.page_stream() {
            if stream_bytes.len() >= MAX_SAFE_Q_DEPTH * 2
                && stream_bytes.len() < MASSIVE_STREAM_BYTES
                && stream_bytes.iter().filter(|&&b| b == b'q').count() > MAX_SAFE_Q_DEPTH
            {
                let mut q_depth = 0usize;
                let mut iter = TypedIter::new(stream_bytes);
                while let Some(op) = iter.next() {
                    match op {
                        TypedInstruction::SaveState(_) => {
                            q_depth += 1;
                            if q_depth > MAX_SAFE_Q_DEPTH {
                                return Err(ReaderError::Pdf(
                                    "graphics state nesting depth exceeds safe limit".into(),
                                ));
                            }
                        }
                        TypedInstruction::RestoreState(_) => {
                            q_depth = q_depth.saturating_sub(1);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    Ok(predecoded)
}

pub(crate) fn sanitize_pdf_ref_comments(data: &mut [u8]) {
    let len = data.len();
    let mut i = 0usize;
    let mut dict_depth = 0usize;
    let mut arr_depth = 0usize;

    while i < len {
        let b = data[i];
        match b {
            // Literal string `(...)`: skip with balanced parentheses & backslash
            // escapes, wherever it stands. An object that is nothing but a
            // string may hold a `[` or a `<<` as well as any dictionary can.
            b'(' => {
                i += 1;
                let mut pdepth = 1usize;
                while i < len && pdepth > 0 {
                    match data[i] {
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
            }
            b'<' if i + 1 < len && data[i + 1] == b'<' => {
                dict_depth += 1;
                i += 2;
            }
            b'>' if i + 1 < len && data[i + 1] == b'>' => {
                dict_depth = dict_depth.saturating_sub(1);
                i += 2;
                // If we just closed a top-level object dictionary, check for an
                // immediately following `stream\r?\n ... endstream` binary body.
                if dict_depth == 0 && arr_depth == 0 {
                    let mut j = i;
                    while j < len && matches!(data[j], b' ' | b'\t' | b'\r' | b'\n' | 0x00 | 0x0c) {
                        j += 1;
                    }
                    if data[j..].starts_with(b"stream") {
                        // Jump past the stream body to `endstream`, whatever
                        // follows the keyword: the body is binary, and none
                        // of it may be read as dictionaries and comments.
                        i = j + 6;
                        while i + 9 <= len {
                            if &data[i..i + 9] == b"endstream" {
                                i += 9;
                                break;
                            }
                            i += 1;
                        }
                    }
                }
            }
            b'[' => {
                arr_depth += 1;
                i += 1;
            }
            b']' => {
                arr_depth = arr_depth.saturating_sub(1);
                i += 1;
            }
            b'%' if dict_depth + arr_depth > 0 => {
                // Blank comment bytes up to (but not including) CR/LF.
                while i < len && data[i] != b'\n' && data[i] != b'\r' {
                    data[i] = b' ';
                    i += 1;
                }
            }
            // Objects do not nest, so whatever was left open at `endobj` was
            // never a dictionary or an array. Starting again from nothing
            // keeps one misread object from deciding how the rest is read.
            b'e' if data[i..].starts_with(b"endobj") => {
                dict_depth = 0;
                arr_depth = 0;
                i += 6;
            }
            // A comment between objects is left as it is, and stepped over:
            // a `<<` or a `[` inside one opens nothing.
            b'%' => {
                while i < len && data[i] != b'\n' && data[i] != b'\r' {
                    i += 1;
                }
            }
            _ => {
                i += 1;
            }
        }
    }
}

/// Convert `hayro_syntax::page::Page::initial_transform(true)` + viewport scale
/// into an `f64` `kurbo::Affine` from PDF user space to top-left device pixels.
fn page_to_device_affine(page: &Page<'_>, sx: f64, sy: f64) -> Affine {
    let t = page.initial_transform(true);
    let c = t.as_coeffs();
    let initial = Affine::new([c[0], c[1], c[2], c[3], c[4], c[5]]);
    Affine::scale_non_uniform(sx, sy) * initial
}

/// Parse a 6-element PDF matrix array directly with IEEE-754 `str::parse::<f64>()`
/// so values with >19 digits (like `60000000000000000000.0` or 20-digit decimals)
/// are parsed accurately instead of overflowing `hayro-syntax`'s `u64` mantissa.
pub(crate) fn affine_from_pdf_array(arr: &Array<'_>) -> Option<Affine> {
    if let Ok(raw) = std::str::from_utf8(arr.data()) {
        let inner = raw.trim().trim_start_matches('[').trim_end_matches(']');
        let mut vals = [0.0f64; 6];
        let mut count = 0usize;
        let mut ok = true;
        for tok in inner.split(|c: char| matches!(c, ' ' | '\t' | '\r' | '\n' | '\x00' | '\x0c')) {
            if tok.is_empty() {
                continue;
            }
            if count >= 6 {
                ok = false;
                break;
            }
            match tok.parse::<f64>() {
                Ok(v) => {
                    vals[count] = v;
                    count += 1;
                }
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && count == 6 {
            return Some(Affine::new(vals));
        }
    }
    let fallback: Vec<f64> = arr.iter::<f64>().collect();
    if fallback.len() == 6 {
        Some(Affine::new([
            fallback[0],
            fallback[1],
            fallback[2],
            fallback[3],
            fallback[4],
            fallback[5],
        ]))
    } else {
        None
    }
}

fn f64_vec_from_array(arr: &Array<'_>) -> Vec<f64> {
    arr.iter::<f64>().collect()
}

pub(crate) fn max_scale_factor(a: Affine) -> f64 {
    let c = a.as_coeffs();
    let sx = c[0].hypot(c[1]);
    let sy = c[2].hypot(c[3]);
    sx.max(sy)
}

#[inline]
fn f64_to_u8(v: f64) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

// ============================================================================
// Fast-Path 1: Compiled Parallel PostScript Type 4 Function-Based Shading
// ============================================================================

pub(crate) struct ParsedPsShading {
    ctm: Affine,
    domain: [f64; 4],
    color_components: usize,
    fns: Vec<CompiledPsFn>,
}

fn try_render_ps_shading(
    page: &Page<'_>,
    base_transform: Affine,
    width: u32,
    height: u32,
) -> Result<Option<Raster>> {
    // This path writes each shading straight over the whole page, opaque and
    // unclipped. That is the page only when the page is nothing but `sh`
    // under a transform: anything painted beside it, and anything that would
    // clip, fade or mask it, belongs to a renderer that composites.
    let mut stack = vec![base_transform];
    let mut ctm = base_transform;
    let mut shadings: Vec<ParsedPsShading> = Vec::new();
    let mut has_other_drawing = false;

    let mut iter = page.typed_operations();
    while let Some(op) = iter.next() {
        match op {
            TypedInstruction::SaveState(_) => stack.push(ctm),
            TypedInstruction::RestoreState(_) => {
                if let Some(prev) = stack.pop() {
                    ctm = prev;
                }
            }
            TypedInstruction::Transform(t) => {
                let m = Affine::new([
                    t.0.as_f64(),
                    t.1.as_f64(),
                    t.2.as_f64(),
                    t.3.as_f64(),
                    t.4.as_f64(),
                    t.5.as_f64(),
                ]);
                ctm *= m;
            }
            TypedInstruction::Shading(sh) => {
                if let Some(parsed) = parse_ps_shading(page.resources(), &sh.0, ctm)? {
                    shadings.push(parsed);
                } else {
                    return Ok(None);
                }
            }
            TypedInstruction::FillPathNonZero(_)
            | TypedInstruction::FillPathNonZeroCompatibility(_)
            | TypedInstruction::FillPathEvenOdd(_)
            | TypedInstruction::StrokePath(_)
            | TypedInstruction::CloseAndStrokePath(_)
            | TypedInstruction::FillAndStrokeNonZero(_)
            | TypedInstruction::FillAndStrokeEvenOdd(_)
            | TypedInstruction::CloseFillAndStrokeNonZero(_)
            | TypedInstruction::CloseFillAndStrokeEvenOdd(_)
            | TypedInstruction::XObject(_)
            | TypedInstruction::InlineImage(_)
            | TypedInstruction::ShowText(_)
            | TypedInstruction::ShowTexts(_)
            | TypedInstruction::NextLineAndShowText(_)
            | TypedInstruction::ShowTextWithParameters(_)
            | TypedInstruction::ClipNonZero(_)
            | TypedInstruction::ClipEvenOdd(_)
            | TypedInstruction::SetGraphicsState(_) => {
                has_other_drawing = true;
            }
            _ => {}
        }
    }

    if shadings.is_empty() || has_other_drawing {
        return Ok(None);
    }

    let mut rgba = vec![255u8; (width as usize) * (height as usize) * 4];
    let w_usize = width as usize;

    for sh in &shadings {
        let inv = sh.ctm.inverse();
        let inv_c = inv.as_coeffs();
        let [dx0, dx1, dy0, dy1] = sh.domain;
        let comps = sh.color_components;
        let single_fn = sh.fns.len() == 1;

        for_each_chunk_mut(&mut rgba, w_usize * 4, |py, row| {
            let fy = py as f64 + 0.5;
            if single_fn && sh.fns[0].is_branchless {
                let f = &sh.fns[0];
                let mut px = 0usize;
                let mut batch_out = [[0.0f64; 4]; 8];
                while px + 8 <= w_usize {
                    let mut xs = [0.0f64; 8];
                    let mut ys = [0.0f64; 8];
                    let mut in_dom = [false; 8];
                    for l in 0..8 {
                        let fx = (px + l) as f64 + 0.5;
                        let ux = inv_c[0] * fx + inv_c[2] * fy + inv_c[4];
                        let uy = inv_c[1] * fx + inv_c[3] * fy + inv_c[5];
                        xs[l] = ux;
                        ys[l] = uy;
                        in_dom[l] = ux >= dx0 && ux <= dx1 && uy >= dy0 && uy <= dy1;
                    }
                    if in_dom.iter().any(|&b| b) {
                        f.eval_batch8(xs, ys, &mut batch_out, comps);
                        for l in 0..8 {
                            if in_dom[l] {
                                write_color_rgba(
                                    &mut row[(px + l) * 4..(px + l + 1) * 4],
                                    &batch_out[l][..comps],
                                );
                            }
                        }
                    }
                    px += 8;
                }
                let mut out = [0.0f64; 4];
                while px < w_usize {
                    let fx = px as f64 + 0.5;
                    let ux = inv_c[0] * fx + inv_c[2] * fy + inv_c[4];
                    let uy = inv_c[1] * fx + inv_c[3] * fy + inv_c[5];
                    if ux >= dx0 && ux <= dx1 && uy >= dy0 && uy <= dy1 {
                        f.eval_one(&[ux, uy], &mut out[..comps]);
                        write_color_rgba(&mut row[px * 4..(px + 1) * 4], &out[..comps]);
                    }
                    px += 1;
                }
            } else {
                let mut out = [0.0f64; 4];
                for px in 0..w_usize {
                    let fx = px as f64 + 0.5;
                    let ux = inv_c[0] * fx + inv_c[2] * fy + inv_c[4];
                    let uy = inv_c[1] * fx + inv_c[3] * fy + inv_c[5];
                    if ux < dx0 || ux > dx1 || uy < dy0 || uy > dy1 {
                        continue;
                    }
                    if single_fn {
                        sh.fns[0].eval_one(&[ux, uy], &mut out[..comps]);
                    } else {
                        let mut one = [0.0f64; 1];
                        for (c, f) in sh.fns.iter().enumerate().take(comps) {
                            f.eval_one(&[ux, uy], &mut one);
                            out[c] = one[0];
                        }
                    }
                    write_color_rgba(&mut row[px * 4..(px + 1) * 4], &out[..comps]);
                }
            }
        });
    }

    Ok(Some(Raster::from_rgba(width, height, rgba)))
}

pub(crate) fn parse_ps_shading(
    resources: &Resources<'_>,
    name: &Name<'_>,
    ctm: Affine,
) -> Result<Option<ParsedPsShading>> {
    let Some(obj) = resources.get_shading(name) else {
        return Ok(None);
    };
    let dict = match obj {
        Object::Dict(d) => d,
        Object::Stream(s) => s.dict().clone(),
        _ => return Ok(None),
    };
    if dict.get::<i32>(keys::SHADING_TYPE) != Some(1) {
        return Ok(None);
    }
    // `/BBox` clips the shading in its own space, and nothing here clips.
    if dict.get::<Object<'_>>(keys::BBOX).is_some() {
        return Ok(None);
    }

    let color_components = match dict.get::<Name<'_>>(keys::COLORSPACE) {
        Some(cs) if cs.as_ref() == b"DeviceRGB" => 3,
        Some(cs) if cs.as_ref() == b"DeviceGray" => 1,
        Some(cs) if cs.as_ref() == b"DeviceCMYK" => 4,
        _ => return Ok(None),
    };

    let domain = dict
        .get::<Array<'_>>(keys::DOMAIN)
        .map(|a| f64_vec_from_array(&a))
        .filter(|v| v.len() == 4)
        .map(|v| [v[0], v[1], v[2], v[3]])
        .unwrap_or([0.0, 1.0, 0.0, 1.0]);

    let matrix = dict
        .get::<Array<'_>>(keys::MATRIX)
        .and_then(|a| affine_from_pdf_array(&a))
        .unwrap_or(Affine::IDENTITY);

    let Some(fn_obj) = dict.get::<Object<'_>>(keys::FUNCTION) else {
        return Ok(None);
    };

    let mut fns = Vec::new();
    match fn_obj {
        Object::Stream(s) => {
            let Some(compiled) = compile_type4_stream(&s)? else {
                return Ok(None);
            };
            fns.push(compiled);
        }
        Object::Array(arr) => {
            for item in arr.iter::<Object<'_>>() {
                let Object::Stream(s) = item else {
                    return Ok(None);
                };
                let Some(compiled) = compile_type4_stream(&s)? else {
                    return Ok(None);
                };
                fns.push(compiled);
            }
        }
        _ => return Ok(None),
    }

    if fns.is_empty() {
        return Ok(None);
    }

    Ok(Some(ParsedPsShading {
        ctm: ctm * matrix,
        domain,
        color_components,
        fns,
    }))
}

fn compile_type4_stream(stream: &Stream<'_>) -> Result<Option<CompiledPsFn>> {
    let dict = stream.dict();
    if dict.get::<i32>(b"FunctionType") != Some(4) {
        return Ok(None);
    }
    let domain = dict
        .get::<Array<'_>>(keys::DOMAIN)
        .map(|a| f64_vec_from_array(&a))
        .unwrap_or_default();
    let range = dict
        .get::<Array<'_>>(keys::RANGE)
        .map(|a| f64_vec_from_array(&a))
        .unwrap_or_default();
    // A function this compiler cannot take is not a broken page: the general
    // renderer has an interpreter of its own, and gets the page instead.
    let Ok(decoded) = stream.decoded() else {
        return Ok(None);
    };
    Ok(CompiledPsFn::compile(&decoded, domain, range).ok())
}

#[inline]
fn write_color_rgba(dst: &mut [u8], comps: &[f64]) {
    match comps.len() {
        1 => {
            let g = f64_to_u8(comps[0]);
            dst[0] = g;
            dst[1] = g;
            dst[2] = g;
            dst[3] = 255;
        }
        3 => {
            dst[0] = f64_to_u8(comps[0]);
            dst[1] = f64_to_u8(comps[1]);
            dst[2] = f64_to_u8(comps[2]);
            dst[3] = 255;
        }
        4 => {
            let (c, m, y, k) = (comps[0], comps[1], comps[2], comps[3]);
            dst[0] = f64_to_u8((1.0 - c) * (1.0 - k));
            dst[1] = f64_to_u8((1.0 - m) * (1.0 - k));
            dst[2] = f64_to_u8((1.0 - y) * (1.0 - k));
            dst[3] = 255;
        }
        _ => {}
    }
}

// ============================================================================
// Fast-Path 2: Recursive Tiling Pattern (`PatternType 1`) f64 LOD DAG
// ============================================================================

#[derive(Debug, Clone)]
enum PatternPaint {
    Solid([f64; 3]),
    Child(usize),
}

#[derive(Debug, Clone)]
struct PatternRectOp {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    paint: PatternPaint,
}

#[derive(Debug, Clone)]
struct TilingPatternNode {
    bbox: [f64; 4],
    x_step: f64,
    y_step: f64,
    /// Original `/Matrix` parsed in exact IEEE-754 `f64` (handles >19-digit values).
    matrix: Affine,
    /// Inverse of `/Matrix` (parent user space -> this pattern's cell space).
    inv_matrix: Affine,
    /// Factor by which `inv_matrix` scales lengths (`parent -> child`).
    inv_scale: f64,
    ops: Vec<PatternRectOp>,
    /// Bottom-up memoised exact area-weighted average RGB colour of one cell.
    avg_rgb: [f64; 3],
    /// Whether the cell is painted everywhere, by a solid colour or by a
    /// pattern that is itself opaque. The sampler returns a colour for every
    /// point, so a cell with a gap in it has no place to put what shows
    /// through, and a pattern holding one is left to the general renderer.
    opaque: bool,
}

struct DeepTilingEntry {
    nodes: Vec<TilingPatternNode>,
    root_id: usize,
    /// True when `/Matrix` contains extreme (>1e14 or <1e-14) coefficients that
    /// exceed `hayro-syntax`'s default `f64` mantissa parser.
    has_extreme_matrix: bool,
}

fn affine_has_extreme_coeffs(a: Affine) -> bool {
    a.as_coeffs()
        .iter()
        .any(|&c| !c.is_finite() || c.abs() > 1e14 || (c != 0.0 && c.abs() < 1e-14))
}

/// Recursively collect every deeply nested (`depth >= 3`) rectangular
/// `PatternType 1` tiling pattern reachable from `res_dict` (including inside
/// nested Form XObjects), keyed by `hayro_syntax::object::Stream::cache_key()`.
fn collect_deep_tiling_patterns_filtered<'a>(
    res_dict: &Dict<'a>,
    resources: &Resources<'a>,
    only_names: Option<&HashSet<&[u8]>>,
    visited_res: &mut HashSet<usize>,
    out: &mut HashMap<u128, DeepTilingEntry>,
    form_depth: usize,
) {
    if form_depth > 16 {
        return;
    }
    let ptr = res_dict.data().as_ptr() as usize;
    if !visited_res.insert(ptr) {
        return;
    }

    if let Some(pat_dict) = res_dict.get::<Dict<'a>>(keys::PATTERN) {
        let mut check_pat = |key_bytes: &[u8]| {
            let Some(Object::Stream(stream)) = pat_dict.get::<Object<'a>>(key_bytes) else {
                return;
            };
            let ck = stream.cache_key();
            if out.contains_key(&ck) {
                return;
            }
            // Three levels of nesting need three levels of `/Pattern`
            // dictionaries, and those can be counted without decoding a
            // stream. A document's patterns are almost never nested at all.
            let mut depths = HashMap::new();
            if tiling_nesting_depth(stream.dict(), &mut depths) < DEEP_TILING_LEVELS {
                return;
            }
            let mut nodes = Vec::new();
            let mut cache = HashMap::new();
            let mut max_depth = 0usize;
            if let Some(root_id) = parse_tiling_pattern_dag_dict(
                Some(&pat_dict),
                resources,
                key_bytes,
                0,
                &mut max_depth,
                &mut nodes,
                &mut cache,
            ) {
                if max_depth >= DEEP_TILING_LEVELS {
                    let mut computed = vec![false; nodes.len()];
                    compute_pattern_avg(root_id, &mut nodes, &mut computed);
                    if !nodes.iter().all(|n| n.opaque) {
                        return;
                    }
                    let has_extreme_matrix = affine_has_extreme_coeffs(nodes[root_id].matrix);
                    out.insert(
                        ck,
                        DeepTilingEntry {
                            nodes,
                            root_id,
                            has_extreme_matrix,
                        },
                    );
                }
            }
        };
        if let Some(names) = only_names {
            for &n in names {
                check_pat(n);
            }
        } else {
            for key in pat_dict.keys() {
                check_pat(key.as_ref());
            }
        }
    }

    if let Some(xobjs) = res_dict.get::<Dict<'a>>(keys::XOBJECT) {
        let mut check_xobj = |key_bytes: &[u8]| {
            let Some(Object::Stream(xstream)) = xobjs.get::<Object<'a>>(key_bytes) else {
                return;
            };
            let dict = xstream.dict();
            if dict.get::<Name<'_>>(keys::SUBTYPE).as_deref() != Some(b"Form") {
                return;
            }
            if let Some(child_res_dict) = dict.get::<Dict<'a>>(keys::RESOURCES) {
                let child_ptr = child_res_dict.data().as_ptr() as usize;
                if visited_res.contains(&child_ptr) {
                    return;
                }
                let child_res = Resources::from_parent(child_res_dict.clone(), resources.clone());
                collect_deep_tiling_patterns_filtered(
                    &child_res_dict,
                    &child_res,
                    None,
                    visited_res,
                    out,
                    form_depth + 1,
                );
            }
        };
        if let Some(names) = only_names {
            for &n in names {
                check_xobj(n);
            }
        } else {
            for key in xobjs.keys() {
                check_xobj(key.as_ref());
            }
        }
    }
}

fn collect_deep_tiling_patterns<'a>(
    res_dict: &Dict<'a>,
    resources: &Resources<'a>,
    visited_res: &mut HashSet<usize>,
    out: &mut HashMap<u128, DeepTilingEntry>,
    form_depth: usize,
) {
    collect_deep_tiling_patterns_filtered(res_dict, resources, None, visited_res, out, form_depth);
}

/// Levels of tiling pattern below the one a page paints with, past which
/// drawing a cell means drawing cells of cells of cells.
const DEEP_TILING_LEVELS: usize = 3;

/// How many levels of tiling pattern are reachable below `pattern` through
/// `/Resources /Pattern`, counted up to [`DEEP_TILING_LEVELS`].
///
/// This reads dictionaries only. It is an upper bound on what the content
/// actually uses, which is all a reason to look no further needs to be.
fn tiling_nesting_depth(pattern: &Dict<'_>, known: &mut HashMap<usize, usize>) -> usize {
    let ptr = pattern.data().as_ptr() as usize;
    if let Some(&depth) = known.get(&ptr) {
        return depth;
    }
    // Entered and not yet left: a pattern that contains itself adds no level.
    known.insert(ptr, 0);
    let mut depth = 0usize;
    if let Some(children) = pattern
        .get::<Dict<'_>>(keys::RESOURCES)
        .and_then(|r| r.get::<Dict<'_>>(keys::PATTERN))
    {
        for key in children.keys() {
            let Some(Object::Stream(child)) = children.get::<Object<'_>>(key.as_ref()) else {
                continue;
            };
            depth = depth.max(1 + tiling_nesting_depth(child.dict(), known));
            if depth >= DEEP_TILING_LEVELS {
                break;
            }
        }
    }
    known.insert(ptr, depth);
    depth
}

fn try_render_nested_tiling_pattern_cached(
    page: &Page<'_>,
    xref: &hayro::hayro_syntax::xref::XRef,
    base_transform: Affine,
    width: u32,
    height: u32,
    no_deep_pat_res: Option<&mut HashSet<usize>>,
) -> Result<Option<Raster>> {
    // Fast O(1) bailout: if the page's resource dictionary has no `/Pattern`
    // and no `/XObject`, skip immediately with zero stream parsing.
    let Some(res_dict) = page.raw().get::<Dict<'_>>(keys::RESOURCES) else {
        return Ok(None);
    };
    let pat_dict = res_dict.get::<Dict<'_>>(keys::PATTERN);
    let xobj_dict = res_dict.get::<Dict<'_>>(keys::XOBJECT);
    if pat_dict.is_none() && xobj_dict.is_none() {
        return Ok(None);
    }

    let rptr = res_dict.data().as_ptr() as usize;
    if no_deep_pat_res.as_deref().is_some_and(|s| s.contains(&rptr)) {
        return Ok(None);
    }

    let large_dict = pat_dict.as_ref().is_some_and(|d| d.keys().nth(16).is_some())
        || xobj_dict.as_ref().is_some_and(|d| d.keys().nth(24).is_some());
    let stream_names = if large_dict {
        page.page_stream().and_then(collect_stream_names)
    } else {
        None
    };

    let mut deep_patterns: HashMap<u128, DeepTilingEntry> = HashMap::new();
    let mut visited_res = HashSet::new();
    collect_deep_tiling_patterns_filtered(
        &res_dict,
        page.resources(),
        stream_names.as_ref(),
        &mut visited_res,
        &mut deep_patterns,
        0,
    );
    if deep_patterns.is_empty() {
        if stream_names.is_none() {
            if let Some(set) = no_deep_pat_res {
                set.insert(rptr);
            }
        }
        return Ok(None);
    }

    let w_u16 = u16::try_from(width).map_err(|_| ReaderError::Other("width > u16".into()))?;
    let h_u16 = u16::try_from(height).map_err(|_| ReaderError::Other("height > u16".into()))?;

    // Render the ENTIRE page through `hayro_interpret::interpret_page` in exact
    // PDF painter's order so every path, CTM, clip, fill rule, stroke, glyph,
    // image, and transparency group is honoured — substituting our `f64` LOD
    // rasteriser ONLY for paths painted with a deeply nested tiling pattern.
    let mut device = DeepPatternDevice::new(w_u16, h_u16, base_transform, &deep_patterns);
    let cache = InterpreterCache::new();
    let clip_bbox = Rect::new(0.0, 0.0, width as f64, height as f64);
    let mut ctx = InterpretContext::new(
        base_transform,
        clip_bbox,
        &cache,
        xref,
        InterpreterSettings::default(),
    );

    // Apply the page's intersected CropBox clip, matching `hayro::render`.
    let crop = page.intersected_crop_box();
    let mut crop_path = Rect::new(crop.x0, crop.y0, crop.x1, crop.y1).to_path(0.1);
    crop_path.apply_affine(base_transform);
    device.push_clip_path(&ClipPath {
        path: crop_path,
        fill: FillRule::NonZero,
    });
    interpret_page(page, &mut ctx, &mut device);
    device.pop_clip_path();

    if device.used_deep_pattern && !device.hit_unsupported {
        Ok(Some(device.finish()))
    } else {
        Ok(None)
    }
}

fn to_peniko_blend(bm: BlendMode) -> PenikoBlendMode {
    let mix = match bm {
        BlendMode::Normal => PenikoMix::Normal,
        BlendMode::Multiply => PenikoMix::Multiply,
        BlendMode::Screen => PenikoMix::Screen,
        BlendMode::Overlay => PenikoMix::Overlay,
        BlendMode::Darken => PenikoMix::Darken,
        BlendMode::Lighten => PenikoMix::Lighten,
        BlendMode::ColorDodge => PenikoMix::ColorDodge,
        BlendMode::ColorBurn => PenikoMix::ColorBurn,
        BlendMode::HardLight => PenikoMix::HardLight,
        BlendMode::SoftLight => PenikoMix::SoftLight,
        BlendMode::Difference => PenikoMix::Difference,
        BlendMode::Exclusion => PenikoMix::Exclusion,
        BlendMode::Hue => PenikoMix::Hue,
        BlendMode::Saturation => PenikoMix::Saturation,
        BlendMode::Color => PenikoMix::Color,
        BlendMode::Luminosity => PenikoMix::Luminosity,
    };
    PenikoBlendMode::new(mix, PenikoCompose::SrcOver)
}

/// General-purpose `hayro_interpret::Device` that renders ordinary paths,
/// strokes, glyphs, images, clips, and transparency groups via `vello_cpu` in
/// exact PDF painter's order while evaluating deeply nested (`depth >= 3`)
/// tiling patterns with `f64` 4×4 supersampled LOD strictly inside each
/// painted path's geometry and active clip region.
struct DeepPatternDevice<'d> {
    ctx: RenderContext,
    width: u32,
    height: u32,
    base_transform: Affine,
    deep_patterns: &'d HashMap<u128, DeepTilingEntry>,
    outline_cache: HashMap<u128, Rc<BezPath>>,
    clip_depth: usize,
    used_deep_pattern: bool,
    hit_unsupported: bool,
}

impl<'d> DeepPatternDevice<'d> {
    fn new(
        width: u16,
        height: u16,
        base_transform: Affine,
        deep_patterns: &'d HashMap<u128, DeepTilingEntry>,
    ) -> Self {
        let mut ctx = RenderContext::new_with(width, height, VelloSettings::default());
        ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(255, 255, 255, 255)));
        ctx.fill_rect(&Rect::new(0.0, 0.0, width as f64, height as f64));
        Self {
            ctx,
            width: width as u32,
            height: height as u32,
            base_transform,
            deep_patterns,
            outline_cache: HashMap::new(),
            clip_depth: 0,
            used_deep_pattern: false,
            hit_unsupported: false,
        }
    }

    fn from_reusable(
        mut ctx: RenderContext,
        width: u16,
        height: u16,
        base_transform: Affine,
        deep_patterns: &'d HashMap<u128, DeepTilingEntry>,
        outline_cache: HashMap<u128, Rc<BezPath>>,
    ) -> Self {
        ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(255, 255, 255, 255)));
        ctx.fill_rect(&Rect::new(0.0, 0.0, width as f64, height as f64));
        Self {
            ctx,
            width: width as u32,
            height: height as u32,
            base_transform,
            deep_patterns,
            outline_cache,
            clip_depth: 0,
            used_deep_pattern: false,
            hit_unsupported: false,
        }
    }

    fn finish_reusable(
        mut self,
        mut res: hayro::vello_cpu::Resources,
        render: bool,
    ) -> (
        RenderContext,
        HashMap<u128, Rc<BezPath>>,
        hayro::vello_cpu::Resources,
        Option<Raster>,
    ) {
        let raster = if render {
            let mut rgba = vec![0u8; (self.width as usize) * (self.height as usize) * 4];
            self.ctx.flush();
            self.ctx.render_to_buffer(
                &mut res,
                &mut rgba,
                self.width as u16,
                self.height as u16,
                RenderMode::OptimizeSpeed,
            );
            Some(Raster::from_rgba(self.width, self.height, rgba))
        } else {
            None
        };
        (self.ctx, self.outline_cache, res, raster)
    }

    fn finish(mut self) -> Raster {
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
        Raster::from_rgba(self.width, self.height, rgba)
    }

    /// Rasterise `entry` in exact `f64` 4×4 supersampled LOD ONLY over the
    /// integer device-space pixel rectangle `[bx0..bx1) × [by0..by1)`.
    fn rasterise_deep_pattern_region(
        entry: &DeepTilingEntry,
        dev_to_root: Affine,
        bx0: u32,
        by0: u32,
        bw: u32,
        bh: u32,
    ) -> Pixmap {
        let base_pixel_step = max_scale_factor(dev_to_root);
        let dc = dev_to_root.as_coeffs();
        let w_usize = bw as usize;
        let h_usize = bh as usize;
        let mut rgba = vec![255u8; w_usize * h_usize * 4];
        const SS: usize = 4;

        for_each_chunk_mut(&mut rgba, w_usize * 4, |ly, row| {
            let py = by0 as usize + ly;
            for lx in 0..w_usize {
                let px = bx0 as usize + lx;
                let mut acc = [0.0f64; 3];
                for sy in 0..SS {
                    let fy = py as f64 + (sy as f64 + 0.5) / SS as f64;
                    for sx in 0..SS {
                        let fx = px as f64 + (sx as f64 + 0.5) / SS as f64;
                        let x = dc[0] * fx + dc[2] * fy + dc[4];
                        let y = dc[1] * fx + dc[3] * fy + dc[5];
                        let rgb = sample_tiling_dag(
                            &entry.nodes,
                            entry.root_id,
                            x,
                            y,
                            base_pixel_step,
                        );
                        acc[0] += rgb[0];
                        acc[1] += rgb[1];
                        acc[2] += rgb[2];
                    }
                }
                let inv_s = 1.0 / (SS * SS) as f64;
                row[lx * 4] = f64_to_u8(acc[0] * inv_s);
                row[lx * 4 + 1] = f64_to_u8(acc[1] * inv_s);
                row[lx * 4 + 2] = f64_to_u8(acc[2] * inv_s);
                row[lx * 4 + 3] = 255;
            }
        });

        let pixels: Vec<PremulRgba8> = rgba
            .chunks_exact(4)
            .map(|c| PremulRgba8::from_u8_array([c[0], c[1], c[2], 255]))
            .collect();
        Pixmap::from_parts(pixels, bw as u16, bh as u16)
    }

    fn apply_stroke_props(
        stroke_props: &hayro::hayro_interpret::StrokeProps,
        transform: Affine,
        is_text: bool,
    ) -> Stroke {
        let scale = max_scale_factor(transform).max(1e-12);
        let min_px = if is_text { 0.25 } else { 1.0 };
        let mut width = stroke_props.line_width as f64;
        if width * scale < min_px {
            width = min_px / scale;
        }
        let mut stroke = Stroke::new(width)
            .with_caps(stroke_props.line_cap)
            .with_join(stroke_props.line_join)
            .with_miter_limit(stroke_props.miter_limit as f64);
        if !stroke_props.dash_array.is_empty() {
            let dashes: Vec<f64> = stroke_props.dash_array.iter().map(|&v| v as f64).collect();
            stroke = stroke.with_dashes(stroke_props.dash_offset as f64, dashes);
        }
        stroke
    }

    fn set_paint_for_path<'a>(
        &mut self,
        path: &BezPath,
        transform: Affine,
        paint: &Paint<'a>,
        expand_px: f64,
    ) -> bool {
        match paint {
            Paint::Color(color) => {
                let rgba8 = color.to_rgba().to_rgba8();
                if rgba8[3] == 0 {
                    return false;
                }
                self.ctx.set_paint_transform(Affine::IDENTITY);
                self.ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(
                    rgba8[0], rgba8[1], rgba8[2], rgba8[3],
                )));
                true
            }
            Paint::Pattern(pat) => match pat.as_ref() {
                Pattern::Tiling(t) => {
                    let Some(entry) = self.deep_patterns.get(&t.cache_key()) else {
                        // Shallow pattern mixed with a deep pattern on the same
                        // page: render one cell via a child device and repeat.
                        let x_step = t.x_step.abs().max(1.0);
                        let y_step = t.y_step.abs().max(1.0);
                        let scale = max_scale_factor(t.matrix).clamp(1e-3, 256.0);
                        let pw = (x_step as f64 * scale).round().clamp(1.0, 1024.0) as u16;
                        let ph = (y_step as f64 * scale).round().clamp(1.0, 1024.0) as u16;
                        let xs = pw as f64 / x_step as f64;
                        let ys = ph as f64 / y_step as f64;
                        let cell_xform = Affine::scale_non_uniform(xs, ys)
                            * Affine::translate((-t.bbox.x0, -t.bbox.y0));
                        let mut sub = DeepPatternDevice {
                            ctx: RenderContext::new_with(pw, ph, VelloSettings::default()),
                            width: pw as u32,
                            height: ph as u32,
                            base_transform: cell_xform,
                            deep_patterns: self.deep_patterns,
                            outline_cache: HashMap::new(),
                            clip_depth: 0,
                            used_deep_pattern: false,
                            hit_unsupported: false,
                        };
                        t.interpret(&mut sub, cell_xform, false);
                        if sub.hit_unsupported {
                            self.hit_unsupported = true;
                            return false;
                        }
                        let mut pix = Pixmap::new(pw, ph);
                        let mut res = hayro::vello_cpu::Resources::new();
                        sub.ctx.flush();
                        sub.ctx.render_to_pixmap(&mut res, &mut pix);
                        let paint_transform =
                            transform.inverse() * t.matrix * cell_xform.inverse();
                        self.ctx.set_paint_transform(paint_transform);
                        self.ctx.set_paint(PaintType::Image(VelloImage {
                            image: ImageSource::Pixmap(Arc::new(pix)),
                            sampler: ImageSampler {
                                x_extend: PenikoExtend::Repeat,
                                y_extend: PenikoExtend::Repeat,
                                quality: ImageQuality::Medium,
                                alpha: 1.0,
                            },
                        }));
                        return true;
                    };

                    // Compute the exact device-space bounding box of this path
                    // intersected with the viewport so we ONLY evaluate the
                    // pattern over pixels actually covered by this path!
                    let Some(mut bbox) = TrueCoverageDevice::fast_transformed_bbox(path, transform)
                    else {
                        return false;
                    };
                    if expand_px > 0.0 {
                        bbox = bbox.inflate(expand_px, expand_px);
                    }
                    let bx0 = (bbox.x0.floor() as i64).clamp(0, self.width as i64) as u32;
                    let by0 = (bbox.y0.floor() as i64).clamp(0, self.height as i64) as u32;
                    let bx1 = (bbox.x1.ceil() as i64).clamp(0, self.width as i64) as u32;
                    let by1 = (bbox.y1.ceil() as i64).clamp(0, self.height as i64) as u32;
                    if bx1 <= bx0 || by1 <= by0 {
                        return false;
                    }
                    let bw = bx1 - bx0;
                    let bh = by1 - by0;

                    // Compute exact device -> root-pattern-cell transform in f64:
                    // `t.matrix` carries the full pattern-space -> device-space
                    // matrix (including Form XObject CTMs & CropBox/Rotate).
                    // Only when `/Matrix` has >1e14 coefficients (which exceed
                    // `hayro-syntax`'s default f64 mantissa parser) do we use
                    // our exact IEEE-754 `inv_matrix * base_transform.inverse()`.
                    let dev_to_root = if entry.has_extreme_matrix {
                        entry.nodes[entry.root_id].inv_matrix * self.base_transform.inverse()
                    } else {
                        t.matrix.inverse()
                    };

                    let pix = Self::rasterise_deep_pattern_region(
                        entry,
                        dev_to_root,
                        bx0,
                        by0,
                        bw,
                        bh,
                    );
                    self.used_deep_pattern = true;
                    // Map image pixel `(ix, iy)` -> device `(bx0 + ix, by0 + iy)`
                    // -> path local space via `transform.inverse()`.
                    let paint_transform =
                        transform.inverse() * Affine::translate((bx0 as f64, by0 as f64));
                    self.ctx.set_paint_transform(paint_transform);
                    self.ctx.set_paint(PaintType::Image(VelloImage {
                        image: ImageSource::Pixmap(Arc::new(pix)),
                        sampler: ImageSampler {
                            x_extend: PenikoExtend::Pad,
                            y_extend: PenikoExtend::Pad,
                            quality: ImageQuality::Low,
                            alpha: 1.0,
                        },
                    }));
                    true
                }
                Pattern::Shading(_) => {
                    self.hit_unsupported = true;
                    false
                }
            },
        }
    }
}

impl<'a> Device<'a> for DeepPatternDevice<'_> {
    fn set_soft_mask(&mut self, mask: Option<SoftMask<'a>>) {
        if mask.is_some() {
            self.hit_unsupported = true;
        }
    }
    fn set_blend_mode(&mut self, blend_mode: BlendMode) {
        if blend_mode != BlendMode::Normal {
            self.hit_unsupported = true;
        }
    }

    fn draw_path(
        &mut self,
        path: &BezPath,
        transform: Affine,
        paint: &Paint<'a>,
        draw_mode: &PathDrawMode,
    ) {
        if path.elements().is_empty() {
            return;
        }
        match draw_mode {
            PathDrawMode::Fill(rule) => {
                if !self.set_paint_for_path(path, transform, paint, 1.0) {
                    return;
                }
                self.ctx.set_transform(transform);
                self.ctx.set_fill_rule(match rule {
                    FillRule::NonZero => VelloFill::NonZero,
                    FillRule::EvenOdd => VelloFill::EvenOdd,
                });
                self.ctx.fill_path(path);
            }
            PathDrawMode::Stroke(stroke_props) => {
                let stroke = Self::apply_stroke_props(stroke_props, transform, false);
                let expand = stroke.width * max_scale_factor(transform) + 2.0;
                if !self.set_paint_for_path(path, transform, paint, expand) {
                    return;
                }
                self.ctx.set_transform(transform);
                self.ctx.set_stroke(stroke);
                self.ctx.stroke_path(path);
            }
        }
    }

    fn push_clip_path(&mut self, clip_path: &ClipPath) {
        self.ctx.set_transform(Affine::IDENTITY);
        self.ctx.set_fill_rule(match clip_path.fill {
            FillRule::NonZero => VelloFill::NonZero,
            FillRule::EvenOdd => VelloFill::EvenOdd,
        });
        self.ctx.push_clip_path(&clip_path.path);
        self.clip_depth += 1;
    }

    fn pop_clip_path(&mut self) {
        if self.clip_depth > 0 {
            self.ctx.pop_clip_path();
            self.clip_depth -= 1;
        }
    }

    fn push_transparency_group(
        &mut self,
        opacity: f32,
        mask: Option<SoftMask<'a>>,
        blend_mode: BlendMode,
    ) {
        if mask.is_some() {
            self.hit_unsupported = true;
        }
        self.ctx.push_layer(
            None,
            Some(to_peniko_blend(blend_mode)),
            Some(opacity),
            None,
            None,
        );
    }

    fn pop_transparency_group(&mut self) {
        self.ctx.pop_layer();
    }

    fn draw_glyph(
        &mut self,
        glyph: &Glyph<'a>,
        transform: Affine,
        glyph_transform: Affine,
        paint: &Paint<'a>,
        draw_mode: &GlyphDrawMode,
    ) {
        match glyph {
            Glyph::Outline(o) => {
                let full = transform * glyph_transform;
                let id = o.identifier().cache_key();
                let outline = self
                    .outline_cache
                    .entry(id)
                    .or_insert_with(|| Rc::new(o.outline()))
                    .clone();
                match draw_mode {
                    GlyphDrawMode::Fill => {
                        if !self.set_paint_for_path(outline.as_ref(), full, paint, 1.0) {
                            return;
                        }
                        self.ctx.set_transform(full);
                        self.ctx.set_fill_rule(VelloFill::NonZero);
                        self.ctx.fill_path(outline.as_ref());
                    }
                    GlyphDrawMode::Stroke(stroke_props) => {
                        let stroke = Self::apply_stroke_props(stroke_props, full, true);
                        let expand = stroke.width * max_scale_factor(full) + 2.0;
                        if !self.set_paint_for_path(outline.as_ref(), full, paint, expand) {
                            return;
                        }
                        self.ctx.set_transform(full);
                        self.ctx.set_stroke(stroke);
                        self.ctx.stroke_path(outline.as_ref());
                    }
                    GlyphDrawMode::Invisible => {}
                }
            }
            Glyph::Type3(t3) => {
                t3.interpret(self, transform, glyph_transform, paint);
            }
        }
    }

    fn draw_image(&mut self, image: InterpretImage<'a, '_>, transform: Affine) {
        // What the image will cover on the device. The decoder may use it to
        // hand back a reduced version, which is most of the cost of a scan.
        let target = (
            (transform * Point::new(f64::from(image.width()), 0.0))
                .to_vec2()
                .length()
                .ceil() as u32,
            (transform * Point::new(0.0, f64::from(image.height())))
                .to_vec2()
                .length()
                .ceil() as u32,
        );
        match image {
            InterpretImage::Raster(r) => {
                r.with_rgba(
                    |image, alpha| {
                        let (sx, sy) = image.scale_factors();
                        let transform =
                            transform * Affine::scale_non_uniform(f64::from(sx), f64::from(sy));
                        self.draw_samples(image, alpha, transform);
                    },
                    Some(target),
                );
            }
            InterpretImage::Stencil(s) => {
                s.with_stencil(
                    |stencil, paint| {
                        // A stencil painted with a pattern needs a mask layer.
                        let Paint::Color(color) = paint else {
                            self.hit_unsupported = true;
                            return;
                        };
                        let [r, g, b, a] = color.to_rgba().to_rgba8();
                        if a != 255 {
                            self.hit_unsupported = true;
                            return;
                        }
                        let (sx, sy) = stencil.scale_factors;
                        let transform =
                            transform * Affine::scale_non_uniform(f64::from(sx), f64::from(sy));
                        let ink = RgbData {
                            data: [r, g, b].repeat(stencil.data.len()),
                            width: stencil.width,
                            height: stencil.height,
                            interpolate: stencil.interpolate,
                            scale_factors: stencil.scale_factors,
                        };
                        self.draw_samples(ImageData::Rgb(ink), Some(stencil), transform);
                    },
                    Some(target),
                );
            }
        }
    }
}

impl DeepPatternDevice<'_> {
    /// Paint decoded samples the way `hayro::render` does: an image larger
    /// than the pixels it lands on is resampled down to them first. Sampling
    /// a scan directly at a third of its size skips two pixels in three, and
    /// halftones and small type turn to grain.
    fn draw_samples(&mut self, image: ImageData, alpha: Option<LumaData>, transform: Affine) {
        let (width, height) = (image.width(), image.height());
        let interpolate = image.interpolate();
        if let Some(a) = &alpha {
            // A mask at another resolution is composited as a layer.
            if a.width != width || a.height != height || a.interpolate != interpolate {
                self.hit_unsupported = true;
                return;
            }
        }
        if width == 0 || height == 0 {
            return;
        }

        let c = transform.as_coeffs();
        let x_scale = c[0].hypot(c[1]);
        let y_scale = c[2].hypot(c[3]);
        let shrink = x_scale < 1.0 || y_scale < 1.0;
        let limit = f64::from(u16::MAX / 2);
        let (new_w, new_h) = if shrink {
            (
                (f64::from(width) * x_scale).ceil().clamp(1.0, limit) as u32,
                (f64::from(height) * y_scale).ceil().clamp(1.0, limit) as u32,
            )
        } else {
            (width, height)
        };
        let (Ok(pix_w), Ok(pix_h)) = (u16::try_from(new_w), u16::try_from(new_h)) else {
            self.hit_unsupported = true;
            return;
        };

        let size = (width as usize, height as usize);
        let new_size = (new_w as usize, new_h as usize);
        let has_alpha = alpha.is_some();
        let resampled: Option<Vec<u8>> = match (image, alpha) {
            (ImageData::Luma(luma), None) => {
                let gray = if shrink {
                    resample::<1>(&luma.data, size, new_size, |s, a, b| {
                        s.plan_planar_resampling(a, b)
                    })
                } else {
                    Some(luma.data)
                };
                gray.map(|g| g.iter().flat_map(|&g| [g, g, g, 255]).collect())
            }
            (ImageData::Rgb(rgb), None) => {
                let rgb = if shrink {
                    resample::<3>(&rgb.data, size, new_size, |s, a, b| {
                        s.plan_rgb_resampling(a, b)
                    })
                } else {
                    Some(rgb.data)
                };
                rgb.map(|rgb| {
                    rgb.chunks_exact(3)
                        .flat_map(|p| [p[0], p[1], p[2], 255])
                        .collect()
                })
            }
            (image, Some(alpha)) => {
                let straight: Vec<u8> = match image {
                    ImageData::Rgb(rgb) => rgb
                        .data
                        .chunks_exact(3)
                        .zip(&alpha.data)
                        .flat_map(|(p, &a)| [p[0], p[1], p[2], a])
                        .collect(),
                    ImageData::Luma(luma) => luma
                        .data
                        .iter()
                        .zip(&alpha.data)
                        .flat_map(|(&g, &a)| [g, g, g, a])
                        .collect(),
                };
                let straight = if shrink {
                    resample::<4>(&straight, size, new_size, |s, a, b| {
                        s.plan_rgba_resampling(a, b, true)
                    })
                } else {
                    Some(straight)
                };
                straight.map(|mut straight| {
                    for px in straight.chunks_exact_mut(4) {
                        let a = u16::from(px[3]);
                        px[0] = ((u16::from(px[0]) * a + 127) / 255) as u8;
                        px[1] = ((u16::from(px[1]) * a + 127) / 255) as u8;
                        px[2] = ((u16::from(px[2]) * a + 127) / 255) as u8;
                    }
                    straight
                })
            }
        };
        let Some(rgba) = resampled else {
            self.hit_unsupported = true;
            return;
        };
        if rgba.len() != new_size.0 * new_size.1 * 4 {
            self.hit_unsupported = true;
            return;
        }
        let pixels: Vec<PremulRgba8> = rgba
            .chunks_exact(4)
            .map(|p| PremulRgba8::from_u8_array([p[0], p[1], p[2], p[3]]))
            .collect();
        let pixmap = Pixmap::from_parts_with_opacity(pixels, pix_w, pix_h, has_alpha);

        let fitted = transform
            * Affine::scale_non_uniform(
                f64::from(width) / f64::from(new_w),
                f64::from(height) / f64::from(new_h),
            );
        // An image's edge belongs to the image: antialiasing it leaves a
        // seam between the strips a scanned page is usually cut into.
        self.ctx.set_aliasing_threshold(Some(1));
        self.ctx.set_transform(fitted);
        self.ctx.set_paint_transform(Affine::IDENTITY);
        self.ctx.set_paint(PaintType::Image(VelloImage {
            image: ImageSource::Pixmap(Arc::new(pixmap)),
            sampler: ImageSampler {
                x_extend: PenikoExtend::Pad,
                y_extend: PenikoExtend::Pad,
                quality: if interpolate {
                    ImageQuality::Medium
                } else {
                    ImageQuality::Low
                },
                alpha: 1.0,
            },
        }));
        self.ctx
            .fill_rect(&Rect::new(0.0, 0.0, f64::from(new_w), f64::from(new_h)));
        self.ctx.set_aliasing_threshold(None);
    }
}

/// Resample `N` interleaved 8-bit channels with the filter `hayro::render`
/// uses, so a page drawn by the session device and one drawn by `hayro` hold
/// the same picture of the same image.
fn resample<const N: usize>(
    data: &[u8],
    from: (usize, usize),
    to: (usize, usize),
    plan: impl FnOnce(
        &Scaler,
        ImageSize,
        ImageSize,
    ) -> std::result::Result<Arc<Resampling<u8, N>>, PicScaleError>,
) -> Option<Vec<u8>> {
    let scaler = Scaler::new(ResamplingFunction::CatmullRom);
    let plan = plan(
        &scaler,
        ImageSize::new(from.0, from.1),
        ImageSize::new(to.0, to.1),
    )
    .ok()?;
    let mut out = vec![0u8; to.0 * to.1 * N];
    let src = ImageStore::<u8, N>::from_slice(data, from.0, from.1).ok()?;
    let mut dst = ImageStoreMut::<u8, N>::from_slice(&mut out, to.0, to.1).ok()?;
    plan.resample(&src, &mut dst).ok()?;
    Some(out)
}

fn parse_tiling_pattern_dag<'a>(
    resources: &Resources<'a>,
    pat_name: &[u8],
    depth: usize,
    max_depth: &mut usize,
    nodes: &mut Vec<TilingPatternNode>,
    cache: &mut HashMap<u64, usize>,
) -> Option<usize> {
    parse_tiling_pattern_dag_dict(None, resources, pat_name, depth, max_depth, nodes, cache)
}

fn parse_tiling_pattern_dag_dict<'a>(
    local_patterns: Option<&Dict<'a>>,
    resources: &Resources<'a>,
    pat_name: &[u8],
    depth: usize,
    max_depth: &mut usize,
    nodes: &mut Vec<TilingPatternNode>,
    cache: &mut HashMap<u64, usize>,
) -> Option<usize> {
    if depth > 128 {
        return None;
    }
    *max_depth = (*max_depth).max(depth);

    let obj = if let Some(pd) = local_patterns {
        pd.get::<Object<'a>>(pat_name)
            .or_else(|| resources.get_pattern(&Name::new(pat_name)?))
    } else {
        Name::new(pat_name).and_then(|n| resources.get_pattern(&n))
    };
    let Object::Stream(stream) = obj? else {
        return None;
    };
    let dict = stream.dict();
    if dict.get::<i32>(b"PatternType") != Some(1) {
        return None;
    }
    // An uncoloured pattern takes its colour from each use; the model holds
    // one colour per rectangle.
    if dict.get::<i32>(b"PaintType").unwrap_or(1) != 1 {
        return None;
    }

    let bbox_rect = dict.get::<PdfRect>(keys::BBOX)?;
    let bbox = [bbox_rect.x0, bbox_rect.y0, bbox_rect.x1, bbox_rect.y1];
    let (Some(xs), Some(ys)) = (dict.get::<f64>(b"XStep"), dict.get::<f64>(b"YStep")) else {
        return None;
    };
    let x_step = xs.abs();
    let y_step = ys.abs();
    if x_step <= 0.0 || y_step <= 0.0 {
        return None;
    }
    // The sampler wraps a point into one cell and looks at that cell alone.
    // That is the whole picture only when cells neither overlap nor leave
    // gaps, which is when the step is the size of the box.
    let tiles_exactly = |step: f64, size: f64| (step - size).abs() <= 1e-6 * step.max(size);
    if !tiles_exactly(x_step, (bbox[2] - bbox[0]).abs())
        || !tiles_exactly(y_step, (bbox[3] - bbox[1]).abs())
    {
        return None;
    }
    let matrix = dict
        .get::<Array<'_>>(keys::MATRIX)
        .and_then(|a| affine_from_pdf_array(&a))
        .unwrap_or(Affine::IDENTITY);

    let decoded = stream.decoded().ok()?;
    // Deduplicate pattern objects by their exact dictionary bytes + decoded
    // stream (including `/Resources` child object refs!) so diamond DAGs parse
    // in O(N) nodes without ever aliasing two levels that share a glyph stream
    // but point to different child patterns.
    let key = {
        let mut h = blake3::Hasher::new();
        h.update(dict.data());
        h.update(&decoded);
        u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap())
    };
    if let Some(&existing) = cache.get(&key) {
        return Some(existing);
    }

    let pat_dict = dict
        .get::<Dict<'a>>(keys::RESOURCES)
        .and_then(|r| r.get::<Dict<'a>>(keys::PATTERN));

    // Reserve slot before recursing (prevents cycles).
    let my_id = nodes.len();
    let inv_matrix = matrix.inverse();
    let inv_scale = max_scale_factor(inv_matrix);
    nodes.push(TilingPatternNode {
        bbox,
        x_step,
        y_step,
        matrix,
        inv_matrix,
        inv_scale,
        ops: Vec::new(),
        avg_rgb: [1.0, 1.0, 1.0],
        opaque: false,
    });
    cache.insert(key, my_id);

    // Read the cell as what this model can hold: axis-aligned rectangles,
    // filled with a device colour or a child pattern, or stroked as frames.
    // Anything else in the stream is something the sampler would not draw,
    // so the pattern is refused rather than drawn without it.
    let mut cur_paint = PatternPaint::Solid([0.0, 0.0, 0.0]);
    let mut cur_stroke = Some([0.0, 0.0, 0.0]);
    let mut line_width = 1.0f64;
    let mut ctm = Affine::IDENTITY;
    let mut ctm_stack: Vec<(Affine, PatternPaint, Option<[f64; 3]>, f64)> = Vec::new();
    // Finished subpaths of the current path: the rectangle, and whether it
    // was closed (an open one strokes as three sides, not a frame).
    let mut pending_rects: Vec<([f64; 4], bool)> = Vec::new();
    let mut poly_pts: Vec<(f64, f64)> = Vec::new();
    let mut plain_stroke = true;
    let mut ops = Vec::new();

    // Close off the polyline being built. `None` if it is not a rectangle.
    fn finish_subpath(
        poly_pts: &mut Vec<(f64, f64)>,
        pending_rects: &mut Vec<([f64; 4], bool)>,
        closed: bool,
    ) -> Option<()> {
        // A lone `m` paints nothing.
        if poly_pts.len() > 1 {
            pending_rects.push((polygon_as_rect(poly_pts)?, closed));
        }
        poly_pts.clear();
        Some(())
    }

    let mut iter = TypedIter::new(&decoded);
    while let Some(inst) = iter.next() {
        match inst {
            TypedInstruction::SaveState(_) => {
                ctm_stack.push((ctm, cur_paint.clone(), cur_stroke, line_width));
            }
            TypedInstruction::RestoreState(_) => {
                if let Some((m, p, s, lw)) = ctm_stack.pop() {
                    ctm = m;
                    cur_paint = p;
                    cur_stroke = s;
                    line_width = lw;
                }
            }
            TypedInstruction::Transform(t) => {
                ctm *= Affine::new([
                    t.0.as_f64(),
                    t.1.as_f64(),
                    t.2.as_f64(),
                    t.3.as_f64(),
                    t.4.as_f64(),
                    t.5.as_f64(),
                ]);
            }
            TypedInstruction::LineWidth(w) => {
                line_width = w.0.as_f64();
            }
            // A frame's corners are square only with a mitre join, and its
            // sides whole only without dashes.
            TypedInstruction::LineJoin(j) => {
                plain_stroke &= j.0.as_f64() == 0.0;
            }
            TypedInstruction::MiterLimit(m) => {
                plain_stroke &= m.0.as_f64() >= 1.5;
            }
            TypedInstruction::DashPattern(d) => {
                plain_stroke &= d.0.iter::<f64>().next().is_none();
            }

            TypedInstruction::ColorSpaceNonStroke(cs) => {
                if !is_device_color_space(cs.0) && cs.0.as_ref() != b"Pattern" {
                    return None;
                }
            }
            TypedInstruction::ColorSpaceStroke(cs) => {
                if !is_device_color_space(cs.0) {
                    return None;
                }
            }
            TypedInstruction::StrokeColorDeviceRgb(c) => {
                cur_stroke = Some([c.0.as_f64(), c.1.as_f64(), c.2.as_f64()]);
            }
            TypedInstruction::StrokeColorDeviceGray(c) => {
                cur_stroke = Some([c.0.as_f64(); 3]);
            }
            TypedInstruction::StrokeColorCmyk(c) => {
                cur_stroke = Some(cmyk_to_rgb(
                    c.0.as_f64(),
                    c.1.as_f64(),
                    c.2.as_f64(),
                    c.3.as_f64(),
                ));
            }
            TypedInstruction::StrokeColor(c) => {
                let comps: Vec<f64> = c.0.iter().map(|n| n.as_f64()).collect();
                cur_stroke = Some(device_components_to_rgb(&comps)?);
            }
            TypedInstruction::StrokeColorNamed(n) => {
                // A frame stroked with a pattern is not a rectangle of colour.
                if n.1.is_some() {
                    return None;
                }
                let comps: Vec<f64> = n.0.iter().map(|n| n.as_f64()).collect();
                cur_stroke = Some(device_components_to_rgb(&comps)?);
            }
            TypedInstruction::NonStrokeColorDeviceRgb(c) => {
                cur_paint = PatternPaint::Solid([c.0.as_f64(), c.1.as_f64(), c.2.as_f64()]);
            }
            TypedInstruction::NonStrokeColorDeviceGray(c) => {
                cur_paint = PatternPaint::Solid([c.0.as_f64(); 3]);
            }
            TypedInstruction::NonStrokeColorCmyk(c) => {
                cur_paint = PatternPaint::Solid(cmyk_to_rgb(
                    c.0.as_f64(),
                    c.1.as_f64(),
                    c.2.as_f64(),
                    c.3.as_f64(),
                ));
            }
            TypedInstruction::NonStrokeColor(c) => {
                let comps: Vec<f64> = c.0.iter().map(|n| n.as_f64()).collect();
                cur_paint = PatternPaint::Solid(device_components_to_rgb(&comps)?);
            }
            TypedInstruction::NonStrokeColorNamed(n) => {
                if let Some(child_name) = n.1 {
                    // Components beside the name mean an uncoloured pattern.
                    if !n.0.is_empty() {
                        return None;
                    }
                    let child_id = parse_tiling_pattern_dag_dict(
                        pat_dict.as_ref(),
                        resources,
                        child_name.as_ref(),
                        depth + 1,
                        max_depth,
                        nodes,
                        cache,
                    )?;
                    cur_paint = PatternPaint::Child(child_id);
                } else {
                    let comps: Vec<f64> = n.0.iter().map(|n| n.as_f64()).collect();
                    cur_paint = PatternPaint::Solid(device_components_to_rgb(&comps)?);
                }
            }

            TypedInstruction::RectPath(r) => {
                finish_subpath(&mut poly_pts, &mut pending_rects, false)?;
                let (x, y) = (r.0.as_f64(), r.1.as_f64());
                let (w, h) = (r.2.as_f64(), r.3.as_f64());
                let corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
                    .map(|(px, py)| ctm * Point::new(px, py))
                    .map(|p| (p.x, p.y));
                pending_rects.push((polygon_as_rect(&corners)?, true));
            }
            TypedInstruction::MoveTo(m) => {
                finish_subpath(&mut poly_pts, &mut pending_rects, false)?;
                let p = ctm * Point::new(m.0.as_f64(), m.1.as_f64());
                poly_pts.push((p.x, p.y));
            }
            TypedInstruction::LineTo(l) => {
                // A line with no current point starts nothing.
                if poly_pts.is_empty() {
                    return None;
                }
                let p = ctm * Point::new(l.0.as_f64(), l.1.as_f64());
                poly_pts.push((p.x, p.y));
            }
            TypedInstruction::ClosePath(_) => {
                finish_subpath(&mut poly_pts, &mut pending_rects, true)?;
            }
            TypedInstruction::FillPathNonZero(_)
            | TypedInstruction::FillPathNonZeroCompatibility(_)
            | TypedInstruction::FillPathEvenOdd(_) => {
                // Filling closes every subpath.
                finish_subpath(&mut poly_pts, &mut pending_rects, true)?;
                // Where two subpaths overlap, the fill rule decides between
                // paint and a hole. Apart, both rules paint them all.
                if !rects_are_disjoint(&pending_rects) {
                    return None;
                }
                for (r, _) in pending_rects.drain(..) {
                    ops.push(PatternRectOp {
                        x0: r[0],
                        y0: r[1],
                        x1: r[2],
                        y1: r[3],
                        paint: cur_paint.clone(),
                    });
                }
            }
            TypedInstruction::EndPath(_) => {
                pending_rects.clear();
                poly_pts.clear();
            }
            TypedInstruction::StrokePath(_) | TypedInstruction::CloseAndStrokePath(_) => {
                let closes = matches!(inst, TypedInstruction::CloseAndStrokePath(_));
                finish_subpath(&mut poly_pts, &mut pending_rects, closes)?;
                let color = cur_stroke?;
                if !plain_stroke || pending_rects.iter().any(|(_, closed)| !closed) {
                    return None;
                }
                let hw = 0.5 * line_width * max_scale_factor(ctm);
                for (r, _) in pending_rects.drain(..) {
                    // A stroked rectangle is its four border rectangles.
                    let [x0, y0, x1, y1] = r;
                    for [bx0, by0, bx1, by1] in [
                        [x0 - hw, y0 - hw, x1 + hw, y0 + hw],
                        [x0 - hw, y1 - hw, x1 + hw, y1 + hw],
                        [x0 - hw, y0 - hw, x0 + hw, y1 + hw],
                        [x1 - hw, y0 - hw, x1 + hw, y1 + hw],
                    ] {
                        ops.push(PatternRectOp {
                            x0: bx0,
                            y0: by0,
                            x1: bx1,
                            y1: by1,
                            paint: PatternPaint::Solid(color),
                        });
                    }
                }
            }

            // State that changes nothing a rectangle of colour shows.
            TypedInstruction::LineCap(_)
            | TypedInstruction::RenderingIntent(_)
            | TypedInstruction::FlatnessTolerance(_)
            | TypedInstruction::BeginCompatibility(_)
            | TypedInstruction::EndCompatibility(_)
            | TypedInstruction::MarkedContentPoint(_)
            | TypedInstruction::MarkedContentPointWithProperties(_)
            | TypedInstruction::BeginMarkedContent(_)
            | TypedInstruction::BeginMarkedContentWithProperties(_)
            | TypedInstruction::EndMarkedContent(_) => {}

            // Curves, clips, text, images, shadings, forms, transparency,
            // fill-and-stroke, and any operator not named above.
            _ => return None,
        }
    }

    nodes[my_id].ops = ops;
    Some(my_id)
}

/// The axis-aligned rectangle a closed polyline traces, as `[x0, y0, x1, y1]`,
/// or `None` when it traces anything else. A rectangle is four corners (a
/// fifth may repeat the first) whose sides run along the axes; a triangle, a
/// rotated square and a bow-tie all have a bounding box and none of them is it.
fn polygon_as_rect(pts: &[(f64, f64)]) -> Option<[f64; 4]> {
    let pts = match pts {
        [first, .., last] if pts.len() == 5 && first == last => &pts[..4],
        _ => pts,
    };
    let [a, b, c, d] = pts else {
        return None;
    };
    let span = pts
        .iter()
        .fold(0.0f64, |m, p| m.max(p.0.abs()).max(p.1.abs()));
    let eps = 1e-9 * span.max(1.0);
    let same = |u: f64, v: f64| (u - v).abs() <= eps;
    let horizontal_first =
        same(a.1, b.1) && same(b.0, c.0) && same(c.1, d.1) && same(d.0, a.0);
    let vertical_first = same(a.0, b.0) && same(b.1, c.1) && same(c.0, d.0) && same(d.1, a.1);
    if !horizontal_first && !vertical_first {
        return None;
    }
    let (x0, x1) = (a.0.min(c.0), a.0.max(c.0));
    let (y0, y1) = (a.1.min(c.1), a.1.max(c.1));
    (x1 - x0 > eps && y1 - y0 > eps).then_some([x0, y0, x1, y1])
}

/// Whether no two of these rectangles share interior.
fn rects_are_disjoint(rects: &[([f64; 4], bool)]) -> bool {
    // Quadratic, and a cell has a handful of pieces. A path with more than
    // this is not a cell this model was meant for.
    if rects.len() > 256 {
        return false;
    }
    rects.iter().enumerate().all(|(i, (a, _))| {
        rects[i + 1..]
            .iter()
            .all(|(b, _)| a[2] <= b[0] || b[2] <= a[0] || a[3] <= b[1] || b[3] <= a[1])
    })
}

pub(crate) fn is_device_color_space(name: &Name<'_>) -> bool {
    matches!(name.as_ref(), b"DeviceRGB" | b"DeviceGray" | b"DeviceCMYK")
}

pub(crate) fn cmyk_to_rgb(c: f64, m: f64, y: f64, k: f64) -> [f64; 3] {
    [(1.0 - c) * (1.0 - k), (1.0 - m) * (1.0 - k), (1.0 - y) * (1.0 - k)]
}

/// Components of a device colour space as RGB: one is gray, three RGB, four
/// CMYK. Any other count belongs to a colour space this is not.
pub(crate) fn device_components_to_rgb(comps: &[f64]) -> Option<[f64; 3]> {
    match *comps {
        [g] => Some([g, g, g]),
        [r, g, b] => Some([r, g, b]),
        [c, m, y, k] => Some(cmyk_to_rgb(c, m, y, k)),
        _ => None,
    }
}

/// Compute exact area-weighted average RGB colour of a pattern cell using a
/// coordinate-compressed 2D grid over its rectangles (exact for any overlap!).
fn compute_pattern_avg(id: usize, nodes: &mut [TilingPatternNode], computed: &mut [bool]) {
    if computed[id] {
        return;
    }
    computed[id] = true;

    let children: Vec<usize> = nodes[id]
        .ops
        .iter()
        .filter_map(|op| match op.paint {
            PatternPaint::Child(c) => Some(c),
            PatternPaint::Solid(_) => None,
        })
        .collect();
    for c in children {
        compute_pattern_avg(c, nodes, computed);
    }

    let node = &nodes[id];
    let [bx0, by0, bx1, by1] = node.bbox;
    let total_area = (bx1 - bx0).max(1e-9) * (by1 - by0).max(1e-9);

    // Coordinate-compress all x and y edges inside bbox for exact painter's order average.
    let mut xs = vec![bx0, bx1];
    let mut ys = vec![by0, by1];
    for op in &node.ops {
        xs.push(op.x0.clamp(bx0, bx1));
        xs.push(op.x1.clamp(bx0, bx1));
        ys.push(op.y0.clamp(by0, by1));
        ys.push(op.y1.clamp(by0, by1));
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    xs.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    ys.sort_by(|a, b| a.total_cmp(b));
    ys.dedup_by(|a, b| (*a - *b).abs() < 1e-9);

    let mut sum = [0.0f64; 3];
    let mut opaque = true;
    for yi in 0..ys.len().saturating_sub(1) {
        let cy = 0.5 * (ys[yi] + ys[yi + 1]);
        let dy = ys[yi + 1] - ys[yi];
        if dy <= 0.0 {
            continue;
        }
        for xi in 0..xs.len().saturating_sub(1) {
            let cx = 0.5 * (xs[xi] + xs[xi + 1]);
            let dx = xs[xi + 1] - xs[xi];
            if dx <= 0.0 {
                continue;
            }
            let area = dx * dy;
            let mut rgb = [1.0, 1.0, 1.0];
            let mut painted = false;
            for op in node.ops.iter().rev() {
                if cx >= op.x0 && cx <= op.x1 && cy >= op.y0 && cy <= op.y1 {
                    (rgb, painted) = match op.paint {
                        PatternPaint::Solid(c) => (c, true),
                        // A child not yet computed is its own ancestor.
                        PatternPaint::Child(c) => (nodes[c].avg_rgb, nodes[c].opaque),
                    };
                    break;
                }
            }
            opaque &= painted;
            sum[0] += rgb[0] * area;
            sum[1] += rgb[1] * area;
            sum[2] += rgb[2] * area;
        }
    }

    nodes[id].avg_rgb = [
        sum[0] / total_area,
        sum[1] / total_area,
        sum[2] / total_area,
    ];
    nodes[id].opaque = opaque;
}

#[inline]
fn sample_tiling_dag(
    nodes: &[TilingPatternNode],
    mut id: usize,
    mut x: f64,
    mut y: f64,
    mut pixel_step: f64,
) -> [f64; 3] {
    for _depth in 0..128 {
        let node = &nodes[id];
        let cell_size = node.x_step.min(node.y_step);
        if pixel_step > cell_size * 0.6 {
            return node.avg_rgb;
        }
        // Wrap `(x, y)` into one periodic tile cell anchored at `bbox[0..2]`.
        // Fast path when already inside `[bbox[0], bbox[0] + x_step)` avoids
        // catastrophic cancellation when `|x| << |bbox[0]|` (e.g. 1e-20 zoom).
        let u = if x >= node.bbox[0] && x < node.bbox[0] + node.x_step {
            x
        } else {
            let k = ((x - node.bbox[0]) / node.x_step).floor();
            x - k * node.x_step
        };
        let v = if y >= node.bbox[1] && y < node.bbox[1] + node.y_step {
            y
        } else {
            let k = ((y - node.bbox[1]) / node.y_step).floor();
            y - k * node.y_step
        };

        let mut hit_child: Option<usize> = None;
        for op in node.ops.iter().rev() {
            if u >= op.x0 && u <= op.x1 && v >= op.y0 && v <= op.y1 {
                match op.paint {
                    PatternPaint::Solid(rgb) => return rgb,
                    PatternPaint::Child(cid) => {
                        hit_child = Some(cid);
                        break;
                    }
                }
            }
        }

        let Some(cid) = hit_child else {
            return [1.0, 1.0, 1.0];
        };

        // Transform cell point `(u, v)` into child pattern cell space in f64.
        let child = &nodes[cid];
        let ic = child.inv_matrix.as_coeffs();
        x = ic[0] * u + ic[2] * v + ic[4];
        y = ic[1] * u + ic[3] * v + ic[5];
        pixel_step *= child.inv_scale;
        id = cid;
    }
    nodes[id].avg_rgb
}

// ============================================================================
// Fast-Path 3: Sub-Pixel Dash Duty-Cycle + Giant Path Analytic Rasteriser +
// Recursive Form XObject Viewport/Sub-Pixel Culling
// ============================================================================

#[derive(Debug, Clone)]
struct GState {
    ctm: Affine,
    stroke_rgb: [f32; 3],
    fill_rgb: [f32; 3],
    stroke_alpha: f32,
    fill_alpha: f32,
    line_width: f64,
    line_cap: hayro::vello_cpu::kurbo::Cap,
    line_join: hayro::vello_cpu::kurbo::Join,
    miter_limit: f64,
    dash_array: Vec<f64>,
    dash_offset: f64,
}

impl Default for GState {
    fn default() -> Self {
        Self {
            ctm: Affine::IDENTITY,
            stroke_rgb: [0.0, 0.0, 0.0],
            fill_rgb: [0.0, 0.0, 0.0],
            stroke_alpha: 1.0,
            fill_alpha: 1.0,
            line_width: 1.0,
            line_cap: hayro::vello_cpu::kurbo::Cap::Butt,
            line_join: hayro::vello_cpu::kurbo::Join::Miter,
            miter_limit: 10.0,
            dash_array: Vec::new(),
            dash_offset: 0.0,
        }
    }
}

/// Inspect whether a page triggers one of our vector fast paths:
/// - Sub-pixel dash arrays (`period_px < 0.75`)
/// - Giant filled paths (`> 40,000` segments)
/// - Deep exponential Form XObject trees (`> 20,000` expanded nodes)
fn try_render_fast_vector(
    page: &Page<'_>,
    base_transform: Affine,
    width: u32,
    height: u32,
) -> Result<Option<Raster>> {
    let mut has_subpixel_dash = false;
    let mut has_giant_path = false;
    let mut has_unsupported = false;
    let mut cur_path_ops = 0usize;
    let mut ctm = base_transform;
    let mut stack = vec![ctm];
    let mut form_names: Vec<Vec<u8>> = Vec::new();

    let mut iter = page.typed_operations();
    while let Some(op) = iter.next() {
        match op {
            TypedInstruction::SaveState(_) => stack.push(ctm),
            TypedInstruction::RestoreState(_) => {
                if let Some(prev) = stack.pop() {
                    ctm = prev;
                }
            }
            TypedInstruction::Transform(t) => {
                ctm *= Affine::new([
                    t.0.as_f64(),
                    t.1.as_f64(),
                    t.2.as_f64(),
                    t.3.as_f64(),
                    t.4.as_f64(),
                    t.5.as_f64(),
                ]);
            }
            TypedInstruction::DashPattern(d) => {
                let sum: f64 = d.0.iter::<f64>().sum();
                if sum > 0.0 && sum * max_scale_factor(ctm) < SUBPIXEL_DASH_PX {
                    has_subpixel_dash = true;
                }
            }
            TypedInstruction::MoveTo(_)
            | TypedInstruction::LineTo(_)
            | TypedInstruction::CubicTo(_)
            | TypedInstruction::CubicStartTo(_)
            | TypedInstruction::CubicEndTo(_)
            | TypedInstruction::RectPath(_) => {
                cur_path_ops += 1;
                if cur_path_ops >= GIANT_PATH_SEGMENTS {
                    has_giant_path = true;
                }
            }
            TypedInstruction::FillPathNonZero(_)
            | TypedInstruction::FillPathNonZeroCompatibility(_)
            | TypedInstruction::FillPathEvenOdd(_)
            | TypedInstruction::StrokePath(_)
            | TypedInstruction::CloseAndStrokePath(_)
            | TypedInstruction::FillAndStrokeNonZero(_)
            | TypedInstruction::FillAndStrokeEvenOdd(_)
            | TypedInstruction::CloseFillAndStrokeNonZero(_)
            | TypedInstruction::CloseFillAndStrokeEvenOdd(_)
            | TypedInstruction::EndPath(_) => {
                cur_path_ops = 0;
            }
            TypedInstruction::XObject(x) => {
                form_names.push(x.0.as_ref().to_vec());
            }
            TypedInstruction::ShowText(_)
            | TypedInstruction::ShowTexts(_)
            | TypedInstruction::NextLineAndShowText(_)
            | TypedInstruction::ShowTextWithParameters(_)
            | TypedInstruction::Shading(_)
            | TypedInstruction::InlineImage(_)
            | TypedInstruction::ClipNonZero(_)
            | TypedInstruction::ClipEvenOdd(_) => {
                has_unsupported = true;
            }
            _ => {}
        }
    }

    // Whether the XObjects fan out into an exponential graph of forms.
    let has_deep_forms =
        !form_names.is_empty() && estimate_form_fanout(page.resources(), &form_names) > 20_000;

    // The interpreter below draws paths in device colours and descends into
    // forms; it has no text, no clip and no image. A page holding one of those
    // is not its page, however many forms it also holds.
    if (!has_subpixel_dash && !has_giant_path && !has_deep_forms) || has_unsupported {
        return Ok(None);
    }

    let w_u16 = u16::try_from(width).map_err(|_| ReaderError::Other("width > u16".into()))?;
    let h_u16 = u16::try_from(height).map_err(|_| ReaderError::Other("height > u16".into()))?;

    let mut ctx = RenderContext::new_with(w_u16, h_u16, VelloSettings::default());
    // Opaque white page background (or transparent if a shading fills beneath).
    ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(255, 255, 255, 255)));
    ctx.fill_rect(&Rect::new(0.0, 0.0, width as f64, height as f64));

    let mut giant_overlays: Vec<GiantFill> = Vec::new();
    let mut declined = false;
    let mut form_cache: HashMap<(usize, Vec<u8>), Vec<u8>> = HashMap::new();
    let mut state = GState {
        ctm: base_transform,
        ..GState::default()
    };
    let mut gstack = Vec::new();
    let viewport = Rect::new(0.0, 0.0, width as f64, height as f64);

    let Some(stream_bytes) = page.page_stream() else {
        return Ok(None);
    };
    exec_fast_vector_stream(
        stream_bytes,
        page.resources(),
        &mut state,
        &mut gstack,
        &mut ctx,
        &mut giant_overlays,
        &mut declined,
        &mut form_cache,
        viewport,
        0,
    );
    // The scan above read the page's own stream. What its forms hold is only
    // known once they have been walked.
    if declined {
        return Ok(None);
    }

    let mut pixmap = Pixmap::new(w_u16, h_u16);
    let mut vello_res = hayro::vello_cpu::Resources::new();
    ctx.flush();
    ctx.render_to_pixmap(&mut vello_res, &mut pixmap);

    let mut rgba: Vec<u8> = crate::pdf::opaque_pixmap_to_rgba(&pixmap);

    // Composite any giant paths rasterised by the parallel analytic engine.
    for giant in giant_overlays {
        rasterise_giant_path_analytic(&giant, width, height, &mut rgba);
    }

    Ok(Some(Raster::from_rgba(width, height, rgba)))
}

pub(crate) fn render_shadings_into(
    shadings: &[ParsedPsShading],
    width: u32,
    height: u32,
    rgba: &mut [u8],
) {
    let w_usize = width as usize;
    let _ = height;
    for sh in shadings {
        let inv = sh.ctm.inverse();
        let inv_c = inv.as_coeffs();
        let [dx0, dx1, dy0, dy1] = sh.domain;
        let comps = sh.color_components;
        let single_fn = sh.fns.len() == 1;

        for_each_chunk_mut(rgba, w_usize * 4, |py, row| {
            let fy = py as f64 + 0.5;
            let mut out = [0.0f64; 4];
            for px in 0..w_usize {
                let fx = px as f64 + 0.5;
                let ux = inv_c[0] * fx + inv_c[2] * fy + inv_c[4];
                let uy = inv_c[1] * fx + inv_c[3] * fy + inv_c[5];
                if ux < dx0 || ux > dx1 || uy < dy0 || uy > dy1 {
                    continue;
                }
                if single_fn {
                    sh.fns[0].eval_one(&[ux, uy], &mut out[..comps]);
                } else {
                    let mut one = [0.0f64; 1];
                    for (c, f) in sh.fns.iter().enumerate().take(comps) {
                        f.eval_one(&[ux, uy], &mut one);
                        out[c] = one[0];
                    }
                }
                write_color_rgba(&mut row[px * 4..(px + 1) * 4], &out[..comps]);
            }
        });
    }
}

struct GiantFill {
    segments: Vec<(f32, f32, f32, f32)>,
    rgb: [f32; 3],
    alpha: f32,
    even_odd: bool,
}

fn estimate_form_fanout<'a>(resources: &Resources<'a>, names: &[Vec<u8>]) -> u64 {
    let mut memo: HashMap<Vec<u8>, u64> = HashMap::new();
    let mut total = 0u64;
    for name in names {
        total = total.saturating_add(count_form_nodes(resources, name, 0, &mut memo));
        if total > 100_000 {
            return total;
        }
    }
    total
}

pub(crate) fn count_form_nodes<'a>(
    resources: &Resources<'a>,
    name: &[u8],
    depth: usize,
    memo: &mut HashMap<Vec<u8>, u64>,
) -> u64 {
    if depth > 32 {
        return 1;
    }
    let key = [name, &(depth as u8).to_le_bytes()].concat();
    if let Some(&v) = memo.get(&key) {
        return v;
    }
    let Some(name_obj) = Name::new(name) else {
        return 1;
    };
    let Some(stream) = resources.get_x_object(&name_obj) else {
        return 1;
    };
    let dict = stream.dict();
    if dict.get::<Name<'_>>(keys::SUBTYPE).as_deref() != Some(b"Form") {
        return 1;
    }
    // A form that brings its own resources and lists no XObject among them
    // can invoke none, so there is nothing in its stream to count.
    if dict
        .get::<Dict<'_>>(keys::RESOURCES)
        .is_some_and(|r| r.get::<Dict<'_>>(keys::XOBJECT).is_none())
    {
        memo.insert(key, 1);
        return 1;
    }
    let Ok(decoded) = stream.decoded() else {
        return 1;
    };
    let child_res = dict
        .get::<Dict<'a>>(keys::RESOURCES)
        .map(|d| Resources::from_parent(d, resources.clone()))
        .unwrap_or_else(|| resources.clone());

    let mut count = 1u64;
    let mut iter = TypedIter::new(&decoded);
    while let Some(inst) = iter.next() {
        if let TypedInstruction::XObject(x) = inst {
            count =
                count.saturating_add(count_form_nodes(&child_res, x.0.as_ref(), depth + 1, memo));
            if count > 100_000 {
                break;
            }
        }
    }
    memo.insert(key, count);
    count
}

#[allow(clippy::too_many_arguments)]
fn exec_fast_vector_stream<'a>(
    stream: &[u8],
    resources: &Resources<'a>,
    state: &mut GState,
    gstack: &mut Vec<GState>,
    ctx: &mut RenderContext,
    giant_overlays: &mut Vec<GiantFill>,
    declined: &mut bool,
    form_cache: &mut HashMap<(usize, Vec<u8>), Vec<u8>>,
    viewport: Rect,
    depth: usize,
) {
    if depth > 32 || *declined {
        return;
    }
    let mut path = BezPath::new();
    let mut seg_count = 0usize;
    let mut cur_pt = Point::ZERO;
    let mut start_pt = Point::ZERO;

    let mut iter = TypedIter::new(stream);
    while let Some(inst) = iter.next() {
        match inst {
            TypedInstruction::SaveState(_) => gstack.push(state.clone()),
            TypedInstruction::RestoreState(_) => {
                if let Some(prev) = gstack.pop() {
                    *state = prev;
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
            TypedInstruction::LineWidth(w) => state.line_width = w.0.as_f64(),
            TypedInstruction::LineCap(c) => {
                state.line_cap = match c.0.as_f64() as i32 {
                    1 => hayro::vello_cpu::kurbo::Cap::Round,
                    2 => hayro::vello_cpu::kurbo::Cap::Square,
                    _ => hayro::vello_cpu::kurbo::Cap::Butt,
                };
            }
            TypedInstruction::LineJoin(j) => {
                state.line_join = match j.0.as_f64() as i32 {
                    1 => hayro::vello_cpu::kurbo::Join::Round,
                    2 => hayro::vello_cpu::kurbo::Join::Bevel,
                    _ => hayro::vello_cpu::kurbo::Join::Miter,
                };
            }
            TypedInstruction::MiterLimit(m) => state.miter_limit = m.0.as_f64(),
            TypedInstruction::DashPattern(d) => {
                state.dash_array = d.0.iter::<f64>().collect();
                state.dash_offset = d.1.as_f64();
            }
            TypedInstruction::SetGraphicsState(gs) => {
                let Some(dict) = resources.get_ext_g_state(&gs.0) else {
                    *declined = true;
                    return;
                };
                // Constant alpha is drawn. A mask or a blend mode is not.
                let masked = !matches!(
                    dict.get::<Object<'_>>(b"SMask"),
                    None | Some(Object::Name(_))
                );
                let blended = match dict.get::<Object<'_>>(b"BM") {
                    None => false,
                    Some(Object::Name(n)) => !matches!(n.as_ref(), b"Normal" | b"Compatible"),
                    Some(_) => true,
                };
                if masked || blended {
                    *declined = true;
                    return;
                }
                if let Some(ca) = dict.get::<f32>(b"ca") {
                    state.fill_alpha = ca.clamp(0.0, 1.0);
                }
                if let Some(ca_s) = dict.get::<f32>(b"CA") {
                    state.stroke_alpha = ca_s.clamp(0.0, 1.0);
                }
                if let Some(lw) = dict.get::<f64>(b"LW") {
                    state.line_width = lw;
                }
            }
            // Colour operands are read by their count, which is only their
            // meaning in a device colour space.
            TypedInstruction::ColorSpaceStroke(cs) if !is_device_color_space(cs.0) => {
                *declined = true;
                return;
            }
            TypedInstruction::ColorSpaceNonStroke(cs) if !is_device_color_space(cs.0) => {
                *declined = true;
                return;
            }
            TypedInstruction::StrokeColorDeviceRgb(c) => {
                state.stroke_rgb = [c.0.as_f32(), c.1.as_f32(), c.2.as_f32()];
            }
            TypedInstruction::NonStrokeColorDeviceRgb(c) => {
                state.fill_rgb = [c.0.as_f32(), c.1.as_f32(), c.2.as_f32()];
            }
            TypedInstruction::StrokeColor(c) => {
                let comps: Vec<f64> = c.0.iter().map(|n| n.as_f64()).collect();
                match device_components_to_rgb(&comps) {
                    Some(rgb) => state.stroke_rgb = rgb.map(|v| v as f32),
                    None => {
                        *declined = true;
                        return;
                    }
                }
            }
            TypedInstruction::NonStrokeColor(c) => {
                let comps: Vec<f64> = c.0.iter().map(|n| n.as_f64()).collect();
                match device_components_to_rgb(&comps) {
                    Some(rgb) => state.fill_rgb = rgb.map(|v| v as f32),
                    None => {
                        *declined = true;
                        return;
                    }
                }
            }
            TypedInstruction::StrokeColorNamed(c) => {
                let comps: Vec<f64> = c.0.iter().map(|n| n.as_f64()).collect();
                // A name here is a pattern, which is not a colour to stroke with.
                match device_components_to_rgb(&comps).filter(|_| c.1.is_none()) {
                    Some(rgb) => state.stroke_rgb = rgb.map(|v| v as f32),
                    None => {
                        *declined = true;
                        return;
                    }
                }
            }
            TypedInstruction::NonStrokeColorNamed(c) => {
                let comps: Vec<f64> = c.0.iter().map(|n| n.as_f64()).collect();
                match device_components_to_rgb(&comps).filter(|_| c.1.is_none()) {
                    Some(rgb) => state.fill_rgb = rgb.map(|v| v as f32),
                    None => {
                        *declined = true;
                        return;
                    }
                }
            }
            // Text, clips, images and shadings: nothing below draws them, at
            // any depth of form.
            TypedInstruction::Shading(_)
            | TypedInstruction::InlineImage(_)
            | TypedInstruction::ClipNonZero(_)
            | TypedInstruction::ClipEvenOdd(_)
            | TypedInstruction::ShowText(_)
            | TypedInstruction::ShowTexts(_)
            | TypedInstruction::NextLineAndShowText(_)
            | TypedInstruction::ShowTextWithParameters(_) => {
                *declined = true;
                return;
            }
            TypedInstruction::StrokeColorDeviceGray(c) => {
                let g = c.0.as_f32();
                state.stroke_rgb = [g, g, g];
            }
            TypedInstruction::NonStrokeColorDeviceGray(c) => {
                let g = c.0.as_f32();
                state.fill_rgb = [g, g, g];
            }
            TypedInstruction::StrokeColorCmyk(c) => {
                let (cc, mm, yy, kk) = (c.0.as_f32(), c.1.as_f32(), c.2.as_f32(), c.3.as_f32());
                state.stroke_rgb = [
                    (1.0 - cc) * (1.0 - kk),
                    (1.0 - mm) * (1.0 - kk),
                    (1.0 - yy) * (1.0 - kk),
                ];
            }
            TypedInstruction::NonStrokeColorCmyk(c) => {
                let (cc, mm, yy, kk) = (c.0.as_f32(), c.1.as_f32(), c.2.as_f32(), c.3.as_f32());
                state.fill_rgb = [
                    (1.0 - cc) * (1.0 - kk),
                    (1.0 - mm) * (1.0 - kk),
                    (1.0 - yy) * (1.0 - kk),
                ];
            }
            TypedInstruction::MoveTo(m) => {
                let p = Point::new(m.0.as_f64(), m.1.as_f64());
                path.move_to(p);
                cur_pt = p;
                start_pt = p;
                seg_count += 1;
            }
            TypedInstruction::LineTo(l) => {
                let p = Point::new(l.0.as_f64(), l.1.as_f64());
                path.line_to(p);
                cur_pt = p;
                seg_count += 1;
            }
            TypedInstruction::CubicTo(c) => {
                let p1 = Point::new(c.0.as_f64(), c.1.as_f64());
                let p2 = Point::new(c.2.as_f64(), c.3.as_f64());
                let p3 = Point::new(c.4.as_f64(), c.5.as_f64());
                path.curve_to(p1, p2, p3);
                cur_pt = p3;
                seg_count += 1;
            }
            TypedInstruction::CubicStartTo(c) => {
                let p2 = Point::new(c.0.as_f64(), c.1.as_f64());
                let p3 = Point::new(c.2.as_f64(), c.3.as_f64());
                path.curve_to(cur_pt, p2, p3);
                cur_pt = p3;
                seg_count += 1;
            }
            TypedInstruction::CubicEndTo(c) => {
                let p1 = Point::new(c.0.as_f64(), c.1.as_f64());
                let p3 = Point::new(c.2.as_f64(), c.3.as_f64());
                path.curve_to(p1, p3, p3);
                cur_pt = p3;
                seg_count += 1;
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
                seg_count += 4;
            }
            TypedInstruction::StrokePath(_) => {
                paint_stroke(ctx, state, &path);
                path.truncate(0);
                seg_count = 0;
            }
            TypedInstruction::CloseAndStrokePath(_) => {
                path.close_path();
                paint_stroke(ctx, state, &path);
                path.truncate(0);
                seg_count = 0;
            }
            TypedInstruction::FillPathNonZero(_)
            | TypedInstruction::FillPathNonZeroCompatibility(_) => {
                paint_fill(ctx, state, &path, seg_count, false, giant_overlays);
                path.truncate(0);
                seg_count = 0;
            }
            TypedInstruction::FillPathEvenOdd(_) => {
                paint_fill(ctx, state, &path, seg_count, true, giant_overlays);
                path.truncate(0);
                seg_count = 0;
            }
            TypedInstruction::FillAndStrokeNonZero(_) => {
                paint_fill(ctx, state, &path, seg_count, false, giant_overlays);
                paint_stroke(ctx, state, &path);
                path.truncate(0);
                seg_count = 0;
            }
            TypedInstruction::FillAndStrokeEvenOdd(_) => {
                paint_fill(ctx, state, &path, seg_count, true, giant_overlays);
                paint_stroke(ctx, state, &path);
                path.truncate(0);
                seg_count = 0;
            }
            TypedInstruction::CloseFillAndStrokeNonZero(_) => {
                path.close_path();
                paint_fill(ctx, state, &path, seg_count, false, giant_overlays);
                paint_stroke(ctx, state, &path);
                path.truncate(0);
                seg_count = 0;
            }
            TypedInstruction::CloseFillAndStrokeEvenOdd(_) => {
                path.close_path();
                paint_fill(ctx, state, &path, seg_count, true, giant_overlays);
                paint_stroke(ctx, state, &path);
                path.truncate(0);
                seg_count = 0;
            }
            TypedInstruction::EndPath(_) => {
                path.truncate(0);
                seg_count = 0;
            }
            TypedInstruction::XObject(x) => {
                let Some(xstream) = resources.get_x_object(&x.0) else {
                    continue;
                };
                let dict = xstream.dict();
                // An image, or a form that is a transparency group or an
                // optional-content layer, is drawn by a renderer that has those.
                if dict.get::<Name<'_>>(keys::SUBTYPE).as_deref() != Some(b"Form")
                    || dict.get::<Dict<'_>>(b"Group").is_some()
                    || dict.get::<Object<'_>>(b"OC").is_some()
                {
                    *declined = true;
                    return;
                }
                let form_matrix = dict
                    .get::<Array<'_>>(keys::MATRIX)
                    .and_then(|a| affine_from_pdf_array(&a))
                    .unwrap_or(Affine::IDENTITY);
                let next_ctm = state.ctm * form_matrix;

                // Viewport & sub-pixel LOD culling on Form `/BBox`!
                if let Some(bbox) = dict.get::<PdfRect>(keys::BBOX) {
                    let corners = [
                        next_ctm * Point::new(bbox.x0, bbox.y0),
                        next_ctm * Point::new(bbox.x1, bbox.y0),
                        next_ctm * Point::new(bbox.x1, bbox.y1),
                        next_ctm * Point::new(bbox.x0, bbox.y1),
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
                    // Off-screen cull.
                    if max_x < viewport.x0
                        || min_x > viewport.x1
                        || max_y < viewport.y0
                        || min_y > viewport.y1
                    {
                        continue;
                    }
                    // Sub-pixel LOD cutoff: once an entire Form XObject is
                    // smaller than ~2.0 device pixels, stop descending its
                    // exponential subtree.
                    if (max_x - min_x).max(max_y - min_y) < 2.0 {
                        continue;
                    }
                }

                let cache_key = (depth, x.0.as_ref().to_vec());
                let decoded = if let Some(cached) = form_cache.get(&cache_key) {
                    cached.clone()
                } else {
                    let Ok(bytes) = xstream.decoded() else {
                        continue;
                    };
                    let owned = bytes.into_owned();
                    form_cache.insert(cache_key, owned.clone());
                    owned
                };
                let child_res = dict
                    .get::<Dict<'a>>(keys::RESOURCES)
                    .map(|d| Resources::from_parent(d, resources.clone()))
                    .unwrap_or_else(|| resources.clone());

                let saved = state.clone();
                state.ctm = next_ctm;
                exec_fast_vector_stream(
                    &decoded,
                    &child_res,
                    state,
                    gstack,
                    ctx,
                    giant_overlays,
                    declined,
                    form_cache,
                    viewport,
                    depth + 1,
                );
                *state = saved;
            }
            _ => {}
        }
    }
}

fn paint_stroke(ctx: &mut RenderContext, state: &GState, path: &BezPath) {
    if path.elements().is_empty() {
        return;
    }
    let scale = max_scale_factor(state.ctm);
    let mut alpha = state.stroke_alpha;
    let mut dash_pattern: Vec<f64> = state.dash_array.clone();

    if !dash_pattern.is_empty() {
        let period: f64 = dash_pattern.iter().sum();
        if period > 0.0 && period * scale < SUBPIXEL_DASH_PX {
            // Exact PDF duty cycle for sub-pixel periodic dashes:
            // odd-length dash arrays repeat twice so on == off (0.5).
            let duty = if dash_pattern.len() % 2 == 1 {
                0.5
            } else {
                let on: f64 = dash_pattern.iter().step_by(2).sum();
                (on / period).clamp(0.0, 1.0)
            };
            alpha *= duty as f32;
            dash_pattern.clear();
        }
    }

    if alpha <= 0.0 {
        return;
    }

    let [r, g, b] = state.stroke_rgb;
    ctx.set_transform(state.ctm);
    ctx.set_paint(PaintType::Solid(AlphaColor::new([r, g, b, alpha])));
    let mut stroke = Stroke {
        width: state.line_width.max(0.01),
        join: state.line_join,
        miter_limit: state.miter_limit,
        start_cap: state.line_cap,
        end_cap: state.line_cap,
        dash_pattern: dash_pattern.into(),
        dash_offset: state.dash_offset,
    };
    // Keep hairline strokes visible per PDF spec when not sub-pixel dashed.
    if stroke.width * scale < 0.5 {
        stroke.width = 0.5 / scale.max(1e-9);
    }
    ctx.set_stroke(stroke);
    ctx.stroke_path(path);
}

fn paint_fill(
    ctx: &mut RenderContext,
    state: &GState,
    path: &BezPath,
    seg_count: usize,
    even_odd: bool,
    giant_overlays: &mut Vec<GiantFill>,
) {
    if path.elements().is_empty() || state.fill_alpha <= 0.0 {
        return;
    }

    if seg_count >= GIANT_PATH_SEGMENTS {
        let mut segments = Vec::with_capacity(seg_count);
        let mut cur = Point::ZERO;
        let mut start = Point::ZERO;
        let transformed = state.ctm * path;
        hayro::vello_cpu::kurbo::flatten(
            transformed.elements().iter().copied(),
            0.25,
            |el| match el {
                PathEl::MoveTo(p) => {
                    if (start.y - cur.y).abs() > 1e-7 {
                        segments.push((cur.x as f32, cur.y as f32, start.x as f32, start.y as f32));
                    }
                    cur = p;
                    start = p;
                }
                PathEl::LineTo(p) => {
                    if (p.y - cur.y).abs() > 1e-7 {
                        segments.push((cur.x as f32, cur.y as f32, p.x as f32, p.y as f32));
                    }
                    cur = p;
                }
                PathEl::ClosePath => {
                    if (start.y - cur.y).abs() > 1e-7 {
                        segments.push((cur.x as f32, cur.y as f32, start.x as f32, start.y as f32));
                    }
                    cur = start;
                }
                _ => {}
            },
        );
        if (start.y - cur.y).abs() > 1e-7 {
            segments.push((cur.x as f32, cur.y as f32, start.x as f32, start.y as f32));
        }
        giant_overlays.push(GiantFill {
            segments,
            rgb: state.fill_rgb,
            alpha: state.fill_alpha,
            even_odd,
        });
        return;
    }

    let [r, g, b] = state.fill_rgb;
    ctx.set_transform(state.ctm);
    ctx.set_paint(PaintType::Solid(AlphaColor::new([
        r,
        g,
        b,
        state.fill_alpha,
    ])));
    ctx.set_fill_rule(if even_odd {
        hayro::vello_cpu::peniko::Fill::EvenOdd
    } else {
        hayro::vello_cpu::peniko::Fill::NonZero
    });
    ctx.fill_path(path);
}

/// Multi-threaded exact analytical scanline coverage rasteriser for giant
/// filled paths across horizontal strips.
///
/// Unlike trapezoidal cell accumulation (which integrates winding across a
/// pixel before clamping and therefore over-darkens overlapping sub-pixel
/// geometry), this rasteriser evaluates exact integer winding on `SUB_Y`
/// horizontal sub-scanlines per row with continuous X interval coverage
/// (`1 / 32,768 px` resolution). Exact opposite duplicate bridge edges
/// (canonicalised by `(min_y, max_y)`) cancel to zero width automatically.
fn rasterise_giant_path_analytic(giant: &GiantFill, width: u32, height: u32, rgba: &mut [u8]) {
    rasterise_giant_path_scanline(
        &giant.segments,
        giant.rgb,
        giant.alpha,
        giant.even_odd,
        None,
        width,
        height,
        rgba,
    );
}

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

/// Fast non-rendering check: returns `true` when `page` contains a heavy PDF
/// construct (Type 4 PS shading, deeply nested tiling pattern, sub-pixel dash
/// explosion, giant path, or deep Form XObject DAG) that should stay on the
/// accelerated raster path instead of being expanded into a huge SVG DOM.
pub(crate) fn page_needs_fast_raster(page: &Page<'_>) -> bool {
    let mut path_segs = 0usize;
    let mut has_dash = false;
    let mut form_names: Vec<Vec<u8>> = Vec::new();
    let mut has_pattern = false;
    let mut iter = page.typed_operations();
    while let Some(op) = iter.next() {
        match op {
            TypedInstruction::Shading(sh) => {
                if let Some(Object::Dict(d)) = page.resources().get_shading(&sh.0) {
                    if d.get::<i32>(b"ShadingType") == Some(1) {
                        return true;
                    }
                }
            }
            TypedInstruction::DashPattern(d) => {
                if d.0.iter::<f64>().next().is_some() {
                    has_dash = true;
                }
            }
            TypedInstruction::LineTo(_)
            | TypedInstruction::CubicTo(_)
            | TypedInstruction::CubicStartTo(_)
            | TypedInstruction::CubicEndTo(_) => {
                path_segs += 1;
                if path_segs >= GIANT_PATH_SEGMENTS {
                    return true;
                }
            }
            TypedInstruction::XObject(x) => form_names.push(x.0.as_ref().to_vec()),
            TypedInstruction::NonStrokeColorNamed(n) if n.1.is_some() => has_pattern = true,
            _ => {}
        }
    }
    if has_dash {
        let (wpt, hpt) = page.render_dimensions();
        let scale = 1000.0 / f64::from(wpt.max(hpt)).max(1.0);
        let base = page_to_device_affine(page, scale, scale);
        if page_has_subpixel_dash(page, base) {
            return true;
        }
    }
    if has_pattern {
        let mut iter2 = page.typed_operations();
        while let Some(op) = iter2.next() {
            if let TypedInstruction::NonStrokeColorNamed(n) = op {
                if let Some(pat_name) = n.1 {
                    let mut nodes = Vec::new();
                    let mut cache = HashMap::new();
                    let mut max_depth = 0;
                    if parse_tiling_pattern_dag(
                        page.resources(),
                        pat_name.as_ref(),
                        0,
                        &mut max_depth,
                        &mut nodes,
                        &mut cache,
                    )
                    .is_some()
                        && max_depth >= 3
                    {
                        return true;
                    }
                }
            }
        }
    }
    if !form_names.is_empty() && estimate_form_fanout(page.resources(), &form_names) > 20_000 {
        return true;
    }
    false
}

fn page_has_subpixel_dash(page: &Page<'_>, base: Affine) -> bool {
    let mut stack = vec![base];
    let mut ctm = base;
    let mut iter = page.typed_operations();
    while let Some(op) = iter.next() {
        match op {
            TypedInstruction::SaveState(_) => stack.push(ctm),
            TypedInstruction::RestoreState(_) => {
                if let Some(m) = stack.pop() {
                    ctm = m;
                }
            }
            TypedInstruction::Transform(t) => {
                ctm *= Affine::new([
                    t.0.as_f64(),
                    t.1.as_f64(),
                    t.2.as_f64(),
                    t.3.as_f64(),
                    t.4.as_f64(),
                    t.5.as_f64(),
                ]);
            }
            TypedInstruction::DashPattern(d) => {
                let period: f64 = d.0.iter::<f64>().sum();
                if period > 0.0 && period * max_scale_factor(ctm) < SUBPIXEL_DASH_PX {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

// ============================================================================
// Fast-Path 0: True-Coverage Device for Massive Vector / Text Blueprints
// ============================================================================

/// Minimum decoded content stream length (bytes) before switching to the
/// true-coverage streaming device (avoids touching normal pages).
const MASSIVE_STREAM_BYTES: usize = 32 * 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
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
/// enforcing `MAX_SAFE_CONTENT_STREAM_BYTES` and the compression-ratio bomb
/// guard atomically on the fly.
#[cfg(not(target_arch = "wasm32"))]
fn try_render_massive_flate_pipelined(
    page: &Page<'_>,
    xref: &hayro::hayro_syntax::xref::XRef,
    base_transform: Affine,
    width: u32,
    height: u32,
) -> Result<Option<Raster>> {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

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
    match contents_obj {
        Object::Stream(s) => {
            let raw = s.raw_data();
            let is_flate = stream_uses_flate(s.dict());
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
                let raw = s.raw_data();
                let is_flate = stream_uses_flate(s.dict());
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
    let deferred_guards: std::sync::Mutex<Vec<crate::parallel_deflate::ParallelInflateGuard>> =
        std::sync::Mutex::new(Vec::new());

    rayon::scope(|s| {
        for (stream_idx, (raw_cow, is_flate)) in raw_streams.iter().enumerate() {
            let raw_slice: &[u8] = raw_cow.as_ref();
            let is_flate = *is_flate;
            let total_decompressed = &total_decompressed;
            let budget_exceeded = &budget_exceeded;
            let any_bail = &any_bail;
            let slot_mtx = &per_stream_slots[stream_idx];
            let guards_mtx = &deferred_guards;

            s.spawn(move |s2| {
                if budget_exceeded.load(Ordering::Relaxed) || any_bail.load(Ordering::Relaxed) {
                    return;
                }
                if !is_flate {
                    let prev =
                        total_decompressed.fetch_add(raw_slice.len() as u64, Ordering::Relaxed);
                    if prev.saturating_add(raw_slice.len() as u64) > MAX_SAFE_CONTENT_STREAM_BYTES {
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
                    effective_flate_stream_limit(raw_slice.len(), MAX_SAFE_CONTENT_STREAM_BYTES);

                if raw_slice.len() >= 8 * 1024 * 1024 {
                    let prev_total = total_decompressed.load(Ordering::Relaxed);
                    let eff_cap = MAX_SAFE_CONTENT_STREAM_BYTES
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
                        Ok(Some((ordered_chunks, guard))) => {
                            guards_mtx.lock().unwrap().push(guard);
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
                                    || prev.saturating_add(n as u64) > MAX_SAFE_CONTENT_STREAM_BYTES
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

    let deferred_guards = deferred_guards.into_inner().unwrap();
    if budget_exceeded.load(Ordering::Relaxed) {
        drop(deferred_guards);
        return Err(ReaderError::Pdf(
            "compressed stream exceeds safe decompressed size limit".into(),
        ));
    }
    if any_bail.load(Ordering::Relaxed) {
        drop(deferred_guards);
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
                drop(deferred_guards);
                return Ok(None);
            }
            if res.has_xform_or_clip {
                seen_xform_or_clip = true;
            }
        }
    }
    if seen_xform_or_clip && any_visible_text {
        drop(deferred_guards);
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
        if bg_has_splats || !deferred_guards.is_empty() {
            let out_splats = &mut bg_splat_rgba;
            s.spawn(move || {
                if bg_has_splats {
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
                }
                for g in deferred_guards {
                    g.drop_sequential();
                }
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
                                    let on: f64 = use_dash.iter().step_by(2).sum();
                                    alpha_f *= (on / period).clamp(0.0, 1.0);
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

fn try_render_large_true_coverage(
    page: &Page<'_>,
    xref: &hayro::hayro_syntax::xref::XRef,
    base_transform: Affine,
    width: u32,
    height: u32,
    predecoded_stream: Option<&[u8]>,
) -> Result<Option<Raster>> {
    let stream_bytes = match predecoded_stream {
        Some(b) => b,
        None => {
            let Some(b) = page.page_stream() else {
                return Ok(None);
            };
            b
        }
    };
    if stream_bytes.len() < MASSIVE_STREAM_BYTES {
        return Ok(None);
    }

    // Only activate for pure vector/text massive streams (no XObjects,
    // shadings, or patterns in page resources).
    let res = page.raw().get::<Dict<'_>>(keys::RESOURCES);
    if let Some(r) = res {
        if r.get::<Dict<'_>>(keys::XOBJECT).is_some()
            || r.get::<Dict<'_>>(keys::SHADING).is_some()
            || r.get::<Dict<'_>>(keys::PATTERN).is_some()
        {
            return Ok(None);
        }
    }

    let w_u16 = u16::try_from(width).map_err(|_| ReaderError::Other("width > u16".into()))?;
    let h_u16 = u16::try_from(height).map_err(|_| ReaderError::Other("height > u16".into()))?;

    // Fast zero-allocation streaming scanner: culls sub-pixel strokes
    // (`dev_w < 0.015`), sub-pixel text blocks (`size < 0.7 px`), and
    // sub-pixel filled polygons (`< 0.85 px` -> direct analytic splat)
    // without allocating millions of `BezPath`s or decoding microscopic glyphs,
    // while forwarding all visible text blocks (`>= 0.7 px`) to `hayro_interpret`
    // for 100% exact font fidelity.
    if let Some(raster) = try_render_massive_stream_fast(
        stream_bytes,
        page,
        xref,
        base_transform,
        w_u16,
        h_u16,
    ) {
        return Ok(Some(raster));
    }

    let mut device = TrueCoverageDevice::new(w_u16, h_u16);
    let cache = InterpreterCache::new();
    let clip_bbox = Rect::new(0.0, 0.0, width as f64, height as f64);
    let mut ctx = InterpretContext::new(
        base_transform,
        clip_bbox,
        &cache,
        xref,
        InterpreterSettings::default(),
    );

    interpret_page(page, &mut ctx, &mut device);
    Ok(Some(device.finish()))
}

const POW10_INV: [f64; 16] = [
    1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14,
    1e-15,
];

/// Single-pass fused scanner + parser for ASCII PDF numbers starting at `*pos`.
/// Advances `*pos` past the token and parses integer + fractional digits with
/// pure integer arithmetic + a single `POW10_INV` multiply (zero float division).
#[inline(always)]
fn scan_parse_f64(buf: &[u8], pos: &mut usize) -> Option<f64> {
    let n = buf.len();
    let start = *pos;
    let mut i = start;
    if i >= n {
        return None;
    }
    let neg = match buf[i] {
        b'-' => {
            i += 1;
            true
        }
        b'+' => {
            i += 1;
            false
        }
        _ => false,
    };
    let mut int_part: u64 = 0;
    let mut digits = 0u32;
    while i < n {
        let d = buf[i].wrapping_sub(b'0');
        if d < 10 {
            int_part = int_part.wrapping_mul(10).wrapping_add(u64::from(d));
            digits += 1;
            i += 1;
            if digits > 17 {
                while i < n
                    && buf[i] > b' '
                    && !matches!(buf[i], b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'/' | b'%')
                {
                    i += 1;
                }
                *pos = i;
                return std::str::from_utf8(&buf[start..i]).ok()?.parse::<f64>().ok();
            }
        } else {
            break;
        }
    }
    let mut val = int_part as f64;
    if i < n && buf[i] == b'.' {
        i += 1;
        let mut frac: u64 = 0;
        let mut fdigits = 0usize;
        while i < n {
            let d = buf[i].wrapping_sub(b'0');
            if d < 10 {
                if fdigits < 15 {
                    frac = frac.wrapping_mul(10).wrapping_add(u64::from(d));
                    fdigits += 1;
                }
                digits += 1;
                i += 1;
            } else {
                break;
            }
        }
        if fdigits > 0 {
            val += (frac as f64) * POW10_INV[fdigits];
        }
    }
    if i < n
        && buf[i] > b' '
        && !matches!(buf[i], b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'/' | b'%')
    {
        while i < n
            && buf[i] > b' '
            && !matches!(buf[i], b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'/' | b'%')
        {
            i += 1;
        }
        *pos = i;
        return std::str::from_utf8(&buf[start..i]).ok()?.parse::<f64>().ok();
    }
    *pos = i;
    if digits == 0 {
        return None;
    }
    Some(if neg { -val } else { val })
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

#[derive(Clone)]
struct MassiveGState {
    ctm: Affine,
    clip_rect: Option<Rect>,
    fill_rgb: [u8; 3],
    stroke_rgb: [u8; 3],
    line_width: f64,
    line_cap: hayro::vello_cpu::kurbo::Cap,
    line_join: hayro::vello_cpu::kurbo::Join,
    miter_limit: f64,
    dash_array: Vec<f64>,
    dash_phase: f64,
    fill_cs_comps: u8,
    stroke_cs_comps: u8,
}

fn try_render_massive_stream_fast(
    stream: &[u8],
    page: &Page<'_>,
    xref: &hayro::hayro_syntax::xref::XRef,
    base_transform: Affine,
    width: u16,
    height: u16,
) -> Option<Raster> {
    let w_f = f64::from(width);
    let h_f = f64::from(height);
    let w_u16 = width;
    let h_u16 = height;
    let mut device: Option<TrueCoverageDevice> = None;
    let mut canvas: Option<Vec<u8>> = None;
    let mut active_clip_on_device: Option<Rect> = None;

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

    let mut pending_dots: Vec<(f32, f32)> = Vec::new();
    let mut pending_dots_key: Option<([u8; 3], Affine, Option<Rect>, f64)> = None;

    let flush_pending_dots =
        |pending_dots: &mut Vec<(f32, f32)>,
         pending_dots_key: &mut Option<([u8; 3], Affine, Option<Rect>, f64)>,
         device: &mut Option<TrueCoverageDevice>,
         canvas: &mut Option<Vec<u8>>,
         active_clip: &mut Option<Rect>| {
            if let Some((rgb, ctm, clip, r_px)) = pending_dots_key.take() {
                if !pending_dots.is_empty() {
                    flush_device_to_canvas(device, canvas, active_clip);
                    let dst = canvas.get_or_insert_with(|| {
                        vec![255u8; (width as usize) * (height as usize) * 4]
                    });
                    let batch = [(pending_dots.as_slice(), ctm, clip, r_px)];
                    rasterise_zero_len_dots(&batch, rgb, u32::from(width), u32::from(height), dst);
                    pending_dots.clear();
                }
            }
        };

    let mut st = MassiveGState {
        ctm: base_transform,
        clip_rect: None,
        fill_rgb: [0, 0, 0],
        stroke_rgb: [0, 0, 0],
        line_width: 1.0,
        line_cap: hayro::vello_cpu::kurbo::Cap::Butt,
        line_join: hayro::vello_cpu::kurbo::Join::Miter,
        miter_limit: 10.0,
        dash_array: Vec::new(),
        dash_phase: 0.0,
        fill_cs_comps: 3,
        stroke_cs_comps: 3,
    };
    let mut gstack: Vec<MassiveGState> = Vec::with_capacity(16);

    let mut nums: [f64; 8] = [0.0; 8];
    let mut n_nums: usize = 0;
    let mut last_name: &[u8] = b"";
    let mut last_array: [f64; 16] = [0.0; 16];
    let mut last_array_len: usize = 0;
    let mut last_array_valid = false;

    let mut path_ops: Vec<FastPathOp> = Vec::with_capacity(256);
    let mut p_min_x = f64::INFINITY;
    let mut p_min_y = f64::INFINITY;
    let mut p_max_x = f64::NEG_INFINITY;
    let mut p_max_y = f64::NEG_INFINITY;
    let mut cur_x = 0.0f64;
    let mut cur_y = 0.0f64;
    let mut sub_x = 0.0f64;
    let mut sub_y = 0.0f64;
    let mut pending_clip = false;

    let mut in_text = false;
    let mut bt_start = 0usize;
    let mut bt_font_size = 0.0f64;
    let mut bt_tm_scale = 1.0f64;
    let mut visible_text_ops: Vec<u8> = Vec::new();

    #[inline(always)]
    fn push_pt_bbox(
        ctm: Affine,
        x: f64,
        y: f64,
        min_x: &mut f64,
        min_y: &mut f64,
        max_x: &mut f64,
        max_y: &mut f64,
    ) {
        let c = ctm.as_coeffs();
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

    let build_bez = |ops: &[FastPathOp]| -> BezPath {
        let mut p = BezPath::new();
        let mut c_pt = (0.0, 0.0);
        let mut s_pt = (0.0, 0.0);
        append_fast_path_ops(&mut p, ops, &mut c_pt, &mut s_pt);
        p
    };

    let len = stream.len();
    let mut i = 0usize;
    while i < len {
        let b = stream[i];
        // Fast whitespace skip
        if b <= b' ' {
            i += 1;
            continue;
        }
        // Comment
        if b == b'%' {
            i += 1;
            while i < len && stream[i] != b'\n' && stream[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        // Literal string `(...)`
        if b == b'(' {
            i += 1;
            let mut pdepth = 1usize;
            while i < len && pdepth > 0 {
                match stream[i] {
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
            continue;
        }
        // Hex string or dict `<...>` / `<<...>>`
        if b == b'<' {
            if i + 1 < len && stream[i + 1] == b'<' {
                i += 2;
                let mut d = 1usize;
                while i + 1 < len && d > 0 {
                    if stream[i] == b'<' && stream[i + 1] == b'<' {
                        d += 1;
                        i += 2;
                    } else if stream[i] == b'>' && stream[i + 1] == b'>' {
                        d -= 1;
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
            } else {
                i += 1;
                while i < len && stream[i] != b'>' {
                    i += 1;
                }
                i = (i + 1).min(len);
            }
            continue;
        }
        // Array `[...]`
        if b == b'[' {
            i += 1;
            if in_text {
                let mut d = 1usize;
                while i < len && d > 0 {
                    match stream[i] {
                        b'(' => {
                            i += 1;
                            let mut pd = 1usize;
                            while i < len && pd > 0 {
                                match stream[i] {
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
            } else if let Some(cnt) = parse_pdf_num_array(stream, &mut i, &mut last_array) {
                last_array_len = cnt;
                last_array_valid = true;
            } else {
                last_array_len = 0;
                last_array_valid = false;
            }
            continue;
        }
        // Name `/Foo`
        if b == b'/' {
            let start = i + 1;
            i += 1;
            while i < len
                && stream[i] > b' '
                && !matches!(
                    stream[i],
                    b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'/' | b'%'
                )
            {
                i += 1;
            }
            last_name = &stream[start..i];
            continue;
        }
        // Number
        if b.is_ascii_digit() || b == b'-' || b == b'+' || b == b'.' {
            if let Some(v) = scan_parse_f64(stream, &mut i) {
                if n_nums < 8 {
                    nums[n_nums] = v;
                    n_nums += 1;
                }
            }
            continue;
        }

        // Operator token
        let op_start = i;
        i += 1;
        while i < len
            && stream[i] > b' '
            && !matches!(
                stream[i],
                b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'/' | b'%'
            )
        {
            i += 1;
        }
        let op = &stream[op_start..i];

        if in_text {
            match op {
                b"Tf" => {
                    if n_nums >= 1 {
                        bt_font_size = nums[n_nums - 1].abs();
                    }
                }
                b"Tm" => {
                    if n_nums >= 4 {
                        let a = nums[n_nums - 6.min(n_nums)];
                        let b_ = nums[n_nums - 5.min(n_nums)];
                        let c = nums[n_nums - 4.min(n_nums)];
                        let d = nums[n_nums - 3.min(n_nums)];
                        bt_tm_scale = (a.hypot(b_)).max(c.hypot(d));
                    }
                }
                b"ET" => {
                    in_text = false;
                    let eff_px = bt_font_size * bt_tm_scale * max_scale_factor(st.ctm);
                    if eff_px >= 0.7 {
                        if st.clip_rect.is_some() {
                            return None;
                        }
                        let [a, b_, c, d, e, f] = (base_transform.inverse() * st.ctm).as_coeffs();
                        let [r, g, bl] = st.fill_rgb;
                        visible_text_ops.extend_from_slice(
                            format!(
                                "q {a} {b_} {c} {d} {e} {f} cm {:.4} {:.4} {:.4} rg ",
                                f64::from(r) / 255.0,
                                f64::from(g) / 255.0,
                                f64::from(bl) / 255.0
                            )
                            .as_bytes(),
                        );
                        visible_text_ops.extend_from_slice(&stream[bt_start..i]);
                        visible_text_ops.extend_from_slice(b" Q\n");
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
            b"m" if n_nums >= 2 => {
                let x = nums[n_nums - 2];
                let y = nums[n_nums - 1];
                cur_x = x;
                cur_y = y;
                sub_x = x;
                sub_y = y;
                push_pt_bbox(st.ctm, x, y, &mut p_min_x, &mut p_min_y, &mut p_max_x, &mut p_max_y);
                path_ops.push(FastPathOp::MoveTo(x, y));
            }
            b"l" if n_nums >= 2 => {
                let x = nums[n_nums - 2];
                let y = nums[n_nums - 1];
                cur_x = x;
                cur_y = y;
                push_pt_bbox(st.ctm, x, y, &mut p_min_x, &mut p_min_y, &mut p_max_x, &mut p_max_y);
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
                push_pt_bbox(st.ctm, x1, y1, &mut p_min_x, &mut p_min_y, &mut p_max_x, &mut p_max_y);
                push_pt_bbox(st.ctm, x2, y2, &mut p_min_x, &mut p_min_y, &mut p_max_x, &mut p_max_y);
                push_pt_bbox(st.ctm, x3, y3, &mut p_min_x, &mut p_min_y, &mut p_max_x, &mut p_max_y);
                path_ops.push(FastPathOp::CurveTo(x1, y1, x2, y2, x3, y3));
            }
            b"v" if n_nums >= 4 => {
                let (x2, y2, x3, y3) = (
                    nums[n_nums - 4],
                    nums[n_nums - 3],
                    nums[n_nums - 2],
                    nums[n_nums - 1],
                );
                let (x1, y1) = (cur_x, cur_y);
                cur_x = x3;
                cur_y = y3;
                push_pt_bbox(st.ctm, x2, y2, &mut p_min_x, &mut p_min_y, &mut p_max_x, &mut p_max_y);
                push_pt_bbox(st.ctm, x3, y3, &mut p_min_x, &mut p_min_y, &mut p_max_x, &mut p_max_y);
                path_ops.push(FastPathOp::CurveTo(x1, y1, x2, y2, x3, y3));
            }
            b"y" if n_nums >= 4 => {
                let (x1, y1, x3, y3) = (
                    nums[n_nums - 4],
                    nums[n_nums - 3],
                    nums[n_nums - 2],
                    nums[n_nums - 1],
                );
                cur_x = x3;
                cur_y = y3;
                push_pt_bbox(st.ctm, x1, y1, &mut p_min_x, &mut p_min_y, &mut p_max_x, &mut p_max_y);
                push_pt_bbox(st.ctm, x3, y3, &mut p_min_x, &mut p_min_y, &mut p_max_x, &mut p_max_y);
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
                push_pt_bbox(st.ctm, x, y, &mut p_min_x, &mut p_min_y, &mut p_max_x, &mut p_max_y);
                push_pt_bbox(st.ctm, x + rw, y + rh, &mut p_min_x, &mut p_min_y, &mut p_max_x, &mut p_max_y);
                path_ops.push(FastPathOp::Rect(x, y, rw, rh));
            }
            b"h" => {
                cur_x = sub_x;
                cur_y = sub_y;
                path_ops.push(FastPathOp::Close);
            }
            b"W" | b"W*" => {
                pending_clip = true;
            }
            b"f" | b"F" | b"f*" => {
                if pending_clip {
                    return None;
                }
                if !path_ops.is_empty()
                    && p_max_x >= 0.0
                    && p_max_y >= 0.0
                    && p_min_x <= w_f
                    && p_min_y <= h_f
                {
                    flush_pending_dots(
                        &mut pending_dots,
                        &mut pending_dots_key,
                        &mut device,
                        &mut canvas,
                        &mut active_clip_on_device,
                    );
                    let [r, g, bl] = st.fill_rgb;
                    if path_ops.len() >= GIANT_PATH_SEGMENTS {
                        flush_device_to_canvas(&mut device, &mut canvas, &mut active_clip_on_device);
                        let mut segs = Vec::with_capacity(path_ops.len());
                        flatten_fast_ops_to_segments(&path_ops, st.ctm, &mut segs);
                        let dst = canvas.get_or_insert_with(|| {
                            vec![255u8; (width as usize) * (height as usize) * 4]
                        });
                        rasterise_giant_path_scanline(
                            &segs,
                            [f32::from(r) / 255.0, f32::from(g) / 255.0, f32::from(bl) / 255.0],
                            1.0,
                            op == b"f*",
                            st.clip_rect,
                            u32::from(width),
                            u32::from(height),
                            dst,
                        );
                    } else {
                        let bbox = Rect::new(p_min_x, p_min_y, p_max_x, p_max_y);
                        ensure_device(&mut device, &canvas, &mut active_clip_on_device, st.clip_rect);
                        let dev = device.as_mut().unwrap();
                        if bbox.width() < 0.85 && bbox.height() < 0.85 && st.clip_rect.is_none() {
                            dev.splat_subpixel(bbox, [r, g, bl, 255]);
                        } else {
                            let bez = build_bez(&path_ops);
                            dev.ctx.set_transform(st.ctm);
                            dev.ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(
                                r, g, bl, 255,
                            )));
                            dev.ctx.set_fill_rule(if op == b"f*" {
                                VelloFill::EvenOdd
                            } else {
                                VelloFill::NonZero
                            });
                            dev.ctx.fill_path(&bez);
                        }
                    }
                }
                path_ops.clear();
                p_min_x = f64::INFINITY;
                p_min_y = f64::INFINITY;
                p_max_x = f64::NEG_INFINITY;
                p_max_y = f64::NEG_INFINITY;
            }
            b"S" | b"s" => {
                if pending_clip {
                    return None;
                }
                if op == b"s" && !path_ops.is_empty() {
                    path_ops.push(FastPathOp::Close);
                }
                if let Some((zx, zy)) = is_zero_len_stroke(&path_ops) {
                    // ISO 32000-1 §8.5.3.2: zero-length subpath draws a disk of
                    // diameter `line_width` ONLY for Round cap (`1 J`), nothing
                    // for Butt (`0 J`) or Square (`2 J`).
                    if st.line_cap == hayro::vello_cpu::kurbo::Cap::Round
                        && st.line_width > 0.0
                        && st.dash_array.is_empty()
                    {
                        if let Some(iso_s) = isotropic_scale(st.ctm) {
                            let r_px = 0.5 * st.line_width * iso_s;
                            if r_px > 0.0 && r_px <= 4.0 {
                                let key = (st.stroke_rgb, st.ctm, st.clip_rect, r_px);
                                if pending_dots_key != Some(key) {
                                    flush_pending_dots(
                                        &mut pending_dots,
                                        &mut pending_dots_key,
                                        &mut device,
                                        &mut canvas,
                                        &mut active_clip_on_device,
                                    );
                                    pending_dots_key = Some(key);
                                }
                                pending_dots.push((zx as f32, zy as f32));
                            } else if r_px > 4.0 {
                                flush_pending_dots(
                                    &mut pending_dots,
                                    &mut pending_dots_key,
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
                                    0.5 * st.line_width,
                                )
                                .to_path(0.1);
                                dev.ctx.set_transform(st.ctm);
                                dev.ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(
                                    r, g, bl, 255,
                                )));
                                dev.ctx.set_fill_rule(VelloFill::NonZero);
                                dev.ctx.fill_path(&circle);
                            }
                        } else {
                            return None;
                        }
                    }
                    path_ops.clear();
                    p_min_x = f64::INFINITY;
                    p_min_y = f64::INFINITY;
                    p_max_x = f64::NEG_INFINITY;
                    p_max_y = f64::NEG_INFINITY;
                    n_nums = 0;
                    continue;
                }

                let scale = max_scale_factor(st.ctm).max(1e-12);
                let dev_w = st.line_width * scale;
                if !path_ops.is_empty()
                    && dev_w >= 0.015
                    && p_max_x >= -dev_w
                    && p_max_y >= -dev_w
                    && p_min_x <= w_f + dev_w
                    && p_min_y <= h_f + dev_w
                {
                    flush_pending_dots(
                        &mut pending_dots,
                        &mut pending_dots_key,
                        &mut device,
                        &mut canvas,
                        &mut active_clip_on_device,
                    );
                    let [r, g, bl] = st.stroke_rgb;
                    let mut alpha_f = if dev_w < 1.0 { dev_w } else { 1.0 };
                    let eff_w = if dev_w < 1.0 {
                        1.0 / scale
                    } else {
                        st.line_width
                    };
                    let mut use_dash: &[f64] = &st.dash_array;
                    if !use_dash.is_empty() {
                        let period: f64 = use_dash.iter().sum();
                        if period > 0.0 && period * scale < SUBPIXEL_DASH_PX {
                            let on: f64 = use_dash.iter().step_by(2).sum();
                            alpha_f *= (on / period).clamp(0.0, 1.0);
                            use_dash = &[];
                        }
                    }
                    let alpha = (255.0 * alpha_f).round().clamp(0.0, 255.0) as u8;
                    if alpha > 0 {
                        ensure_device(&mut device, &canvas, &mut active_clip_on_device, st.clip_rect);
                        let dev = device.as_mut().unwrap();
                        let bez = build_bez(&path_ops);
                        dev.ctx.set_transform(st.ctm);
                        dev.ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(
                            r, g, bl, alpha,
                        )));
                        let mut stroke = Stroke::new(eff_w)
                            .with_caps(st.line_cap)
                            .with_join(st.line_join)
                            .with_miter_limit(st.miter_limit);
                        if !use_dash.is_empty() {
                            stroke = stroke.with_dashes(st.dash_phase, use_dash.to_vec());
                        }
                        dev.ctx.set_stroke(stroke);
                        dev.ctx.stroke_path(&bez);
                    }
                }
                path_ops.clear();
                p_min_x = f64::INFINITY;
                p_min_y = f64::INFINITY;
                p_max_x = f64::NEG_INFINITY;
                p_max_y = f64::NEG_INFINITY;
            }
            b"n" => {
                if pending_clip {
                    pending_clip = false;
                    let rect = extract_axis_aligned_clip_rect(&path_ops, st.ctm)?;
                    st.clip_rect = Some(match st.clip_rect {
                        Some(prev) => prev.intersect(rect),
                        None => rect,
                    });
                }
                path_ops.clear();
                p_min_x = f64::INFINITY;
                p_min_y = f64::INFINITY;
                p_max_x = f64::NEG_INFINITY;
                p_max_y = f64::NEG_INFINITY;
            }
            b"rg" if n_nums >= 3 => {
                st.fill_rgb = [
                    (nums[n_nums - 3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (nums[n_nums - 2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                ];
                st.fill_cs_comps = 3;
            }
            b"RG" if n_nums >= 3 => {
                st.stroke_rgb = [
                    (nums[n_nums - 3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (nums[n_nums - 2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                ];
                st.stroke_cs_comps = 3;
            }
            b"g" if n_nums >= 1 => {
                let v = (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                st.fill_rgb = [v, v, v];
                st.fill_cs_comps = 1;
            }
            b"G" if n_nums >= 1 => {
                let v = (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                st.stroke_rgb = [v, v, v];
                st.stroke_cs_comps = 1;
            }
            b"k" if n_nums >= 4 => {
                let (c, m, y, k) = (nums[n_nums - 4], nums[n_nums - 3], nums[n_nums - 2], nums[n_nums - 1]);
                st.fill_rgb = [
                    (((1.0 - c) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (((1.0 - m) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (((1.0 - y) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                ];
                st.fill_cs_comps = 4;
            }
            b"K" if n_nums >= 4 => {
                let (c, m, y, k) = (nums[n_nums - 4], nums[n_nums - 3], nums[n_nums - 2], nums[n_nums - 1]);
                st.stroke_rgb = [
                    (((1.0 - c) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (((1.0 - m) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (((1.0 - y) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                ];
                st.stroke_cs_comps = 4;
            }
            b"cs" => {
                st.fill_cs_comps = match last_name {
                    b"DeviceGray" | b"G" => 1,
                    b"DeviceRGB" | b"RGB" => 3,
                    b"DeviceCMYK" | b"CMYK" => 4,
                    _ => return None,
                };
            }
            b"CS" => {
                st.stroke_cs_comps = match last_name {
                    b"DeviceGray" | b"G" => 1,
                    b"DeviceRGB" | b"RGB" => 3,
                    b"DeviceCMYK" | b"CMYK" => 4,
                    _ => return None,
                };
            }
            b"sc" | b"scn" => {
                if st.fill_cs_comps == 1 && n_nums >= 1 {
                    let v = (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    st.fill_rgb = [v, v, v];
                } else if st.fill_cs_comps == 3 && n_nums >= 3 {
                    st.fill_rgb = [
                        (nums[n_nums - 3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (nums[n_nums - 2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    ];
                } else if st.fill_cs_comps == 4 && n_nums >= 4 {
                    let (c, m, y, k) = (nums[n_nums - 4], nums[n_nums - 3], nums[n_nums - 2], nums[n_nums - 1]);
                    st.fill_rgb = [
                        (((1.0 - c) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (((1.0 - m) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (((1.0 - y) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    ];
                }
            }
            b"SC" | b"SCN" => {
                if st.stroke_cs_comps == 1 && n_nums >= 1 {
                    let v = (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    st.stroke_rgb = [v, v, v];
                } else if st.stroke_cs_comps == 3 && n_nums >= 3 {
                    st.stroke_rgb = [
                        (nums[n_nums - 3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (nums[n_nums - 2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (nums[n_nums - 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    ];
                } else if st.stroke_cs_comps == 4 && n_nums >= 4 {
                    let (c, m, y, k) = (nums[n_nums - 4], nums[n_nums - 3], nums[n_nums - 2], nums[n_nums - 1]);
                    st.stroke_rgb = [
                        (((1.0 - c) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (((1.0 - m) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (((1.0 - y) * (1.0 - k)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    ];
                }
            }
            b"w" if n_nums >= 1 => {
                st.line_width = nums[n_nums - 1].abs();
            }
            b"J" if n_nums >= 1 => {
                st.line_cap = match nums[n_nums - 1] as i32 {
                    1 => hayro::vello_cpu::kurbo::Cap::Round,
                    2 => hayro::vello_cpu::kurbo::Cap::Square,
                    _ => hayro::vello_cpu::kurbo::Cap::Butt,
                };
            }
            b"j" if n_nums >= 1 => {
                st.line_join = match nums[n_nums - 1] as i32 {
                    1 => hayro::vello_cpu::kurbo::Join::Round,
                    2 => hayro::vello_cpu::kurbo::Join::Bevel,
                    _ => hayro::vello_cpu::kurbo::Join::Miter,
                };
            }
            b"M" if n_nums >= 1 => {
                st.miter_limit = nums[n_nums - 1].max(1.0);
            }
            b"d" if n_nums >= 1 && last_array_valid => {
                let (pat, phase) =
                    normalize_dash_pattern(&last_array[..last_array_len], nums[n_nums - 1])?;
                st.dash_array = pat;
                st.dash_phase = phase;
            }
            b"q" => {
                gstack.push(st.clone());
            }
            b"Q" => {
                if let Some(prev) = gstack.pop() {
                    st = prev;
                }
            }
            b"cm" if n_nums >= 6 => {
                st.ctm *= Affine::new([
                    nums[n_nums - 6],
                    nums[n_nums - 5],
                    nums[n_nums - 4],
                    nums[n_nums - 3],
                    nums[n_nums - 2],
                    nums[n_nums - 1],
                ]);
            }
            b"i" | b"ri" | b"BMC" | b"BDC" | b"EMC" | b"MP" | b"DP" | b"BX" | b"EX" => {}
            _ => {
                // Any unmodelled operator (fill-and-stroke, XObject, shading,
                // inline image, ExtGState, unknown op) declines cleanly to hayro.
                return None;
            }
        }
        n_nums = 0;
    }

    flush_pending_dots(
        &mut pending_dots,
        &mut pending_dots_key,
        &mut device,
        &mut canvas,
        &mut active_clip_on_device,
    );

    if !visible_text_ops.is_empty() {
        ensure_device(&mut device, &canvas, &mut active_clip_on_device, None);
        let dev = device.as_mut().unwrap();
        let cache = InterpreterCache::new();
        let clip_bbox = Rect::new(0.0, 0.0, w_f, h_f);
        let mut ctx = InterpretContext::new(
            base_transform,
            clip_bbox,
            &cache,
            xref,
            InterpreterSettings::default(),
        );
        hayro::hayro_interpret::interpret(
            TypedIter::new(&visible_text_ops),
            page.resources(),
            &mut ctx,
            dev,
        );
    }

    if let Some(mut dst) = canvas {
        if let Some(mut dev) = device {
            if active_clip_on_device.take().is_some() {
                dev.pop_clip_path();
            }
            dev.composite_onto(&mut dst);
        }
        Some(Raster::from_rgba(u32::from(width), u32::from(height), dst))
    } else if let Some(mut dev) = device {
        if active_clip_on_device.take().is_some() {
            dev.pop_clip_path();
        }
        Some(dev.finish())
    } else {
        Some(Raster::from_rgba(
            u32::from(width),
            u32::from(height),
            vec![255u8; (width as usize) * (height as usize) * 4],
        ))
    }
}

struct TrueCoverageDevice {
    ctx: RenderContext,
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
        let mut ctx = RenderContext::new_with(width, height, VelloSettings::default());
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
        let ctx = RenderContext::new_with(width, height, VelloSettings::default());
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
mod safety_tests {
    use super::*;

    #[test]
    fn deep_page_tree_detector_distinguishes_normal_vs_degenerate() {
        let normal = b"<< /Type /Catalog /Pages 2 0 R >> << /Type /Pages /Kids [3 0 R] /Count 1 >> << /Type /Page >>";
        assert!(!has_deep_page_tree(normal, 10));

        let mut degenerate = Vec::new();
        for _ in 0..50 {
            degenerate.extend_from_slice(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>\n");
        }
        assert!(has_deep_page_tree(&degenerate, 10));
        assert!(!has_deep_page_tree(&degenerate, 50));
    }

    /// Regression test for deeply nested (`>= 5` levels) tiling patterns mixed
    /// with arbitrary geometry & transforms on the same page:
    /// a 5-level tiling pattern filling a 150×150 square at `(20, 20)` under a
    /// CTM next to a solid black 100×100 square at `(220, 20)` must paint the
    /// pattern strictly inside the 150×150 square and preserve the black square
    /// and white background untouched.
    #[test]
    fn nested_tiling_pattern_respects_path_ctm_and_other_page_elements() {
        let mut out = Vec::new();
        out.extend_from_slice(b"%PDF-1.7\n");
        let mut offsets = vec![0usize; 11];

        offsets[1] = out.len();
        out.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
        offsets[2] = out.len();
        out.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Count 1 /Kids [3 0 R] >>\nendobj\n");

        // Page 400×200 pt:
        // - `q 1 0 0 1 20 20 cm /Pattern cs /P0 scn 0 0 150 150 re f Q`
        // - `0 0 0 rg 220 20 100 100 re f`
        let contents =
            b"q 1 0 0 1 20 20 cm /Pattern cs /P0 scn 0 0 150 150 re f Q\n0 0 0 rg 220 20 100 100 re f\n";
        offsets[3] = out.len();
        out.extend_from_slice(
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 200] /Resources << /Pattern << /P0 5 0 R >> >> /Contents 4 0 R >>\nendobj\n",
        );
        offsets[4] = out.len();
        out.extend_from_slice(
            format!("4 0 obj\n<< /Length {} >>\nstream\n", contents.len()).as_bytes(),
        );
        out.extend_from_slice(contents);
        out.extend_from_slice(b"\nendstream\nendobj\n");

        // 5-level nested tiling pattern chain: P0 (obj 5) -> P1 (obj 6) -> P2 (obj 7) -> P3 (obj 8) -> P4 (obj 9) -> leaf P5 (obj 10, solid blue)
        for level in 0..5usize {
            let obj_id = 5 + level;
            let child_id = obj_id + 1;
            let body = format!("/Pattern cs /P{} scn 0 0 10 10 re f", level + 1);
            offsets[obj_id] = out.len();
            out.extend_from_slice(
                format!(
                    "{obj_id} 0 obj\n<< /Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 10 10] /XStep 10 /YStep 10 /Matrix [1 0 0 1 0 0] /Resources << /Pattern << /P{} {child_id} 0 R >> >> /Length {} >>\nstream\n{body}\nendstream\nendobj\n",
                    level + 1,
                    body.len()
                )
                .as_bytes(),
            );
        }
        // Leaf pattern P5 (obj 10): solid blue (0, 0.5, 1.0)
        let leaf = b"0 0.5 1 rg 0 0 10 10 re f";
        offsets[10] = out.len();
        out.extend_from_slice(
            format!(
                "10 0 obj\n<< /Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 10 10] /XStep 10 /YStep 10 /Matrix [1 0 0 1 0 0] /Length {} >>\nstream\n",
                leaf.len()
            )
            .as_bytes(),
        );
        out.extend_from_slice(leaf);
        out.extend_from_slice(b"\nendstream\nendobj\n");

        let xref_off = out.len();
        out.extend_from_slice(b"xref\n0 11\n0000000000 65535 f \n");
        for &off in &offsets[1..] {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!("trailer\n<< /Size 11 /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n")
                .as_bytes(),
        );

        let fast = FastPdf::open(out).unwrap();
        let raster = fast.render_fit(0, 400).unwrap();
        assert_eq!((raster.width, raster.height), (400, 200));

        let px = |x: u32, y_top: u32| -> [u8; 3] {
            let off = ((y_top * raster.width + x) * 4) as usize;
            [raster.rgba[off], raster.rgba[off + 1], raster.rgba[off + 2]]
        };

        // Inside the 150×150 pattern square [20..170] × [20..170] (top-down y=105): blue (0, 128, 255)
        let p = px(95, 105);
        assert!(p[0] <= 2 && (p[1] as i32 - 128).abs() <= 2 && p[2] >= 253, "got {p:?}");
        // Inside the black square [220..320] × [20..120] (top-down y=130): pure black (0, 0, 0)
        assert_eq!(px(270, 130), [0, 0, 0]);
        // Outside both squares (top-left margin & gap between squares): pure white (255, 255, 255)
        assert_eq!(px(10, 10), [255, 255, 255]);
        assert_eq!(px(195, 100), [255, 255, 255]);
    }

    #[test]
    fn flate_bomb_guard_blocks_high_ratio_and_allows_large_normal_streams() {
        // 1 MiB compressed bomb cannot exceed 256 MiB (stops 1000x bombs early).
        assert_eq!(
            effective_flate_stream_limit(1024 * 1024, MAX_SAFE_CONTENT_STREAM_BYTES),
            256 * 1024 * 1024
        );
        // 3 MiB compressed bomb capped at 384 MiB (128x), far below 3 GiB.
        assert_eq!(
            effective_flate_stream_limit(3 * 1024 * 1024, MAX_SAFE_CONTENT_STREAM_BYTES),
            3 * 128 * 1024 * 1024
        );
        // 120 MiB compressed normal stream allowed up to the 1.5 GiB ceiling.
        assert_eq!(
            effective_flate_stream_limit(120 * 1024 * 1024, MAX_SAFE_CONTENT_STREAM_BYTES),
            MAX_SAFE_CONTENT_STREAM_BYTES
        );
    }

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
