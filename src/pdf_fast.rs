//! Accelerated hybrid PDF renderer for `reader-core`.
//!
//! Wraps `hayro` with general-purpose, specification-compliant fast paths for
//! PDF constructs that choke single-threaded CPU rasterisers:
//!
//! 1. **Function-based shadings** (`ShadingType 1`): interpolates sampled
//!    tables or runs compiled calculator functions ([`crate::ps_vm::CompiledPsFn`])
//!    across rows with lane batching for branchless programs.
//! 2. **Sub-pixel Dash Duty-Cycle Replacement**: when a stroke's dash cycle is
//!    smaller than 0.75 device pixels, replaces dash expansion with a solid
//!    stroke whose opacity is scaled by the exact PDF duty cycle — preventing
//!    multi-gigabyte OOMs on microscopic dash patterns.
//! 3. **Compound fills** evaluate the fill rule at crossings before averaging
//!    coverage and submit the result to Vello in the original paint order.
//! 4. **Recursive Tiling Pattern (`PatternType 1`) `f64` LOD Engine**: builds
//!    a bottom-up memoised area-weighted average colour DAG over nested tiling
//!    patterns and renders in `f64` with adaptive supersampling and sub-pixel LOD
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

mod bands;
mod canvas;
mod elements;
mod forms;
mod graphics;
mod identity_crypt;
mod image;
pub(crate) use image::calibrated::{changes_color_state, PageColors};
pub(crate) use image::jpx::{split_opacity, JpxSpace};
pub(crate) use image::uses_paired_grid;
mod input;
pub(crate) use input::limited_bytes;
mod labels;
#[cfg(not(target_arch = "wasm32"))]
mod parallel_stream;
mod path;
pub(crate) mod polygons;
mod prepare;
mod programs;
pub use prepare::has_deep_page_tree;
pub(crate) use prepare::prepare_document;
mod repeated_forms;
mod resources;
mod shading;
mod transfer;
use shading::try_render_ps_shading;
pub(crate) use shading::{parse_ps_shading, render_shadings_into};
mod spot;
pub(crate) use spot::appearance_colors;
mod tiling;
mod work_limits;
pub(crate) use work_limits::dash_steps;

use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::{Arc, Weak};

use hayro::hayro_interpret::font::{Glyph, GlyphRun};
use hayro::hayro_interpret::pattern::{Pattern, TilingPattern};
use hayro::hayro_interpret::{
    interpret_page, BlendMode, ClipPath, Context as InterpretContext, Device, DrawMode, DrawProps,
    FillRule, Image as InterpretImage, ImageDrawProps, InterpreterCache, InterpreterSettings,
    Paint, SoftMask,
};
use hayro::hayro_syntax::content::ops::TypedInstruction;
use hayro::hayro_syntax::content::TypedIter;
use hayro::hayro_syntax::object::dict::keys;
use hayro::hayro_syntax::object::{
    Array, Dict, Name, Object, ObjectIdentifier, Rect as PdfRect, Stream,
};
use hayro::hayro_syntax::page::{Page, Resources};
use hayro::hayro_syntax::Pdf;
use hayro::vello_cpu::color::AlphaColor;
use hayro::vello_cpu::kurbo::{Affine, BezPath, PathEl, Point, Rect, Shape, Stroke};
use hayro::vello_cpu::peniko::{
    BlendMode as PenikoBlendMode, Compose as PenikoCompose, Extend as PenikoExtend,
    Fill as VelloFill, ImageQuality, ImageSampler, Mix as PenikoMix,
};
use hayro::vello_cpu::{
    Image as VelloImage, ImageSource, PaintType, Pixmap, RenderContext,
    RenderSettings as VelloSettings,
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
use crate::pdf::PageTarget;
use crate::ps_vm::CompiledPsFn;
use crate::raster::Raster;
use crate::settled::SettledContext;

// Shared with the fast paths in the child modules and `form_cache`.
#[allow(unused_imports)]
pub(crate) use forms::{
    blend_mode, ext_gstate_is_inert, gap_cap_alpha, is_inert_entry, plain_form,
    subpixel_dash_alpha, PlainForm,
};

/// Threshold (segments in a single filled path) above which we switch to the
/// winding mask rasteriser.
const GIANT_PATH_SEGMENTS: usize = 40_000;

// A printing screen can fit many subpixel contours in a short stream.
// Do not allocate a page mask for isolated small marks.
const SCREEN_CONTOURS: usize = 64;

/// Threshold (device pixels) below which a periodic dash pattern is replaced
/// by its exact average coverage alpha instead of exploding into segments.
const SUBPIXEL_DASH_PX: f64 = 0.75;

/// A form can inherit its caller's XObject dictionary. Its name is local
/// to that dictionary and is never a unique identity for the form.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct FormIdentity {
    stream: usize,
    inherited_objects: Option<usize>,
}

impl FormIdentity {
    fn new(dict: &Dict<'_>, caller: &Resources<'_>) -> Self {
        Self {
            stream: dict.data().as_ptr() as usize,
            inherited_objects: dict
                .get::<Dict<'_>>(keys::RESOURCES)
                .is_none()
                .then(|| caller.x_objects.data().as_ptr() as usize),
        }
    }
}

#[derive(Debug)]
struct FormSummary {
    expanded_nodes: u64,
    has_deep_pattern: bool,
    scan: Option<Box<FormScan>>,
}

/// Result of a plain form at one pen setting. Form summaries
/// are document-scoped. Store at most one scan per form, even across zooms.
#[derive(Debug)]
struct FormScan {
    pen: [f64; 6],
    depth: usize,
    descendants: usize,
    unsupported_paint: bool,
}

/// `'static` persistent rendering state reusable across independent `render_fit`
/// calls on the same document (including across WebAssembly JS<->WASM calls
/// without requiring any `unsafe` self-referential borrows).
pub struct FastPersistentState {
    // Dictionary addresses are identities only within one document. A
    // weak owner also prevents reuse of its identity after the PDF drops.
    owner: Option<Weak<Pdf>>,
    outline_cache: HashMap<u128, Rc<BezPath>>,
    form_summaries: HashMap<FormIdentity, FormSummary>,
    res_xobj_summaries: HashMap<usize, (u64, bool)>,
    no_deep_pat_res: HashSet<usize>,
    form_raster_cache: repeated_forms::FormCache,
    safe_res_ptrs: HashSet<usize>,
    safe_xobj_ptrs: HashSet<usize>,
    reusable_ctx: Option<(u16, u16, SettledContext, hayro::vello_cpu::Resources)>,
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
            owner: None,
            outline_cache: HashMap::new(),
            form_summaries: HashMap::new(),
            res_xobj_summaries: HashMap::new(),
            no_deep_pat_res: HashSet::new(),
            form_raster_cache: repeated_forms::FormCache::default(),
            safe_res_ptrs: HashSet::new(),
            safe_xobj_ptrs: HashSet::new(),
            reusable_ctx: None,
            general_res: HashMap::new(),
            device_declined: HashSet::new(),
            last_path: None,
        }
    }

    /// Returns true when borrowed interpreter caches must also be reset.
    fn begin_page(&mut self, pdf: &Arc<Pdf>) -> bool {
        let switched = self
            .owner
            .as_ref()
            .is_some_and(|owner| !std::ptr::eq(owner.as_ptr(), Arc::as_ptr(pdf)));
        if switched {
            *self = Self::new();
        }
        self.owner.get_or_insert_with(|| Arc::downgrade(pdf));
        self.last_path = None;
        switched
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
    /// Bounded decoder feeding a single graphics state across large streams.
    MassiveFlate,
    /// Ordered graphics over a large plain or already decoded stream.
    TrueCoverage,
    /// Function-based shading, using sampled tables or compiled calculators.
    PsShading,
    /// Lattice-form Gouraud mesh rasteriser.
    GouraudMesh,
    /// Level-of-detail sampler for deeply nested tiling patterns.
    NestedTiling,
    /// Texture cache over a deep Form XObject graph.
    FormDag,
    /// Technical paths, cap geometry and fine dashes.
    FastVector,
    /// Plain geometry in order, with each heavy or unusual element painted
    /// by the renderer that is best at it.
    Elements,
    /// Knockout and non-isolated transparency groups.
    Groups,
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
    pub(crate) materialized: bool,
    pub(crate) form_programs_resolved: bool,
    pub(crate) layer_zoom: f64,
    pub(crate) labels: std::sync::OnceLock<crate::pdf_stream::navigation::Labels>,
    pub(crate) boxes: crate::pdf::BoxCache,
    pub(crate) settings: InterpreterSettings,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) installed: Option<InstalledFonts>,
}

/// The same document with its missing fonts taken from this computer. It is
/// made once, when a page first needs a font the document does not carry.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub(crate) struct InstalledFonts {
    asked: Arc<std::sync::atomic::AtomicBool>,
    copy: std::sync::OnceLock<Option<Box<FastPdf>>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl FastPdf {
    pub(crate) fn watch_fonts(&mut self) {
        if let Some(installed) = &mut self.installed {
            installed.copy = Default::default();
            crate::fonts::system::watch(&mut self.settings, installed.asked.clone());
        }
    }

    fn with_installed_fonts(&self, index: usize) -> Option<&Self> {
        let installed = self.installed.as_ref()?;
        if installed.copy.get().is_none()
            && !installed.asked.load(std::sync::atomic::Ordering::Relaxed)
            && !crate::fonts::system::is_missing_font(self.page(index).ok()?)
        {
            return None;
        }
        let copy = installed.copy.get_or_init(|| {
            let data = crate::fonts::system::embed(&self.pdf, &self.settings)?;
            let mut copy = Self::open_prepared(data).ok()?;
            // An unusual cross-reference table can lose the way to the rest
            // of the file. Keep the document as it was opened.
            if copy.page_count() != self.page_count() {
                return None;
            }
            copy.settings = self.settings.clone();
            copy.layer_zoom = self.layer_zoom;
            Some(Box::new(copy))
        });
        copy.as_deref()
    }
}

impl FastPdf {
    pub(crate) fn set_layer_zoom(&mut self, zoom: f64) {
        self.layer_zoom = zoom;
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(Some(copy)) = self.installed.as_mut().and_then(|i| i.copy.get_mut()) {
            copy.layer_zoom = zoom;
        }
    }

    pub fn open(mut data: Vec<u8>) -> Result<Self> {
        let prepared = prepare_document(&mut data);
        let iterative =
            || ReaderError::Pdf("deep page trees and Brotli streams require EngineDoc".into());
        if prepared.iterative {
            return Err(iterative());
        }
        let doc = Self::open_prepared(data)?;
        if prepared.needs_brotli(doc.pdf()) {
            return Err(iterative());
        }
        Ok(doc)
    }

    pub(crate) fn open_prepared(data: Vec<u8>) -> Result<Self> {
        let data = Arc::new(data);
        let pdf = match Pdf::new(data.clone()) {
            Ok(pdf) => pdf,
            // A wrong password, or the failed repair attempted after it. Only
            // a document whose pages are stored in clear opens anyway.
            Err(e) => identity_crypt::open_without_password(&data)
                .ok_or_else(|| ReaderError::Pdf(format!("{e:?}")))?,
        };
        Ok(Self {
            pdf: Arc::new(pdf),
            materialized: false,
            form_programs_resolved: false,
            layer_zoom: 1.,
            labels: Default::default(),
            boxes: Default::default(),
            settings: crate::fonts::settings(),
            #[cfg(not(target_arch = "wasm32"))]
            installed: None,
        })
    }

    /// A page already extracted by the streaming reader must never ask it
    /// to extract the same page again on an unsupported image encoding.
    pub(crate) fn open_materialized(data: Vec<u8>) -> Result<Self> {
        let mut doc = Self::open(data)?;
        doc.materialized = true;
        Ok(doc)
    }

    pub fn page_count(&self) -> usize {
        self.pdf.pages().len()
    }

    pub(crate) fn pdf(&self) -> &Pdf {
        &self.pdf
    }

    pub(crate) fn page(&self, index: usize) -> Result<&Page<'_>> {
        let pages = self.pdf.pages();
        pages.get(index).ok_or(ReaderError::PageOutOfRange {
            requested: index,
            total: pages.len(),
        })
    }

    /// Rotated, cropped paper size in points (1/72 inch).
    pub fn page_size(&self, index: usize) -> Result<(f32, f32)> {
        let page = self.page(index)?;
        let unit = crate::pdf::user_unit(page);
        let (w, h, _) = self.boxes.geometry(page);
        Ok(crate::pdf::physical_size(w, h, unit))
    }

    /// Raw JPEG bytes of the page's ISO 32000-1 §12.3.4 `/Thumb` stream when
    /// eligible for `(req_w, req_h)`.
    pub fn thumb_jpeg_bytes(&self, index: usize, req_w: u32, req_h: u32) -> Option<Vec<u8>> {
        let page = self.pdf.pages().get(index)?;
        crate::pdf_thumb::extract_thumb_jpeg_bytes(page, req_w, req_h)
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
        self.render_target(index, PageTarget::Fit(side), session)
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
        persistent.begin_page(&self.pdf);
        self.render_cached(
            index,
            PageTarget::Fit(side),
            &hayro::RenderCache::new(),
            &InterpreterCache::new(),
            persistent,
        )
    }

    /// Render a page fitted so its longest side is `side` pixels, reusing `cache`
    /// across multiple pages of the same document.
    pub fn render_fit_with_cache<'a>(
        &'a self,
        index: usize,
        side: u32,
        cache: &hayro::RenderCache<'a>,
    ) -> Result<Raster> {
        self.render_cached(
            index,
            PageTarget::Fit(side),
            cache,
            &InterpreterCache::new(),
            &mut FastPersistentState::new(),
        )
    }

    /// Render a page at `scale` pixels per point.
    pub fn render(&self, index: usize, scale: f32) -> Result<Raster> {
        let unit = crate::pdf::user_unit(self.page(index)?);
        self.render_target(
            index,
            PageTarget::Scale(scale * unit),
            &mut FastSessionCache::new(),
        )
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
        _scale: f32,
        width: u32,
        height: u32,
        cache: &hayro::RenderCache<'a>,
    ) -> Result<Raster> {
        self.render_cached(
            index,
            PageTarget::Exact(width, height),
            cache,
            &InterpreterCache::new(),
            &mut FastPersistentState::new(),
        )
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
        self.render_target(index, PageTarget::Exact(width, height), session)
    }

    pub(crate) fn render_target<'a>(
        &'a self,
        index: usize,
        target: PageTarget,
        session: &mut FastSessionCache<'a>,
    ) -> Result<Raster> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(copy) = self.with_installed_fonts(index) {
            return copy
                .render_own(index, target, session)
                .or_else(|_| self.render_own(index, target, session));
        }
        let raster = self.render_own(index, target, session)?;
        // A form or an unreadable font program can ask for a substitute that
        // the page's own resources do not announce.
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(copy) = self.with_installed_fonts(index) {
            let path = session.persistent.last_path;
            return copy.render_own(index, target, session).or_else(|_| {
                session.persistent.last_path = path;
                Ok(raster)
            });
        }
        Ok(raster)
    }

    fn render_own<'a>(
        &'a self,
        index: usize,
        target: PageTarget,
        session: &mut FastSessionCache<'a>,
    ) -> Result<Raster> {
        if session.persistent.begin_page(&self.pdf) {
            session.hayro_cache = hayro::RenderCache::new();
            session.interp_cache = InterpreterCache::new();
        }
        self.render_cached(
            index,
            target,
            &session.hayro_cache,
            &session.interp_cache,
            &mut session.persistent,
        )
    }

    fn render_cached<'a>(
        &'a self,
        index: usize,
        target: PageTarget,
        hayro_cache: &hayro::RenderCache<'a>,
        interp_cache: &InterpreterCache<'a>,
        persistent: &mut FastPersistentState,
    ) -> Result<Raster> {
        let page = self.page(index)?;

        if !self.materialized && crate::pdf_stream::optional::requires_view(page) {
            // The general parser can open documents the narrower streaming
            // reader cannot materialize. Keep normal rendering as a fallback.
            if let Ok((raster, path)) = crate::pdf_stream::StreamingPdf::render_standalone(
                self.pdf.data(),
                index,
                target,
                &self.settings,
                self.layer_zoom,
                ProgramEdits::default(),
            ) {
                persistent.last_path = path;
                return Ok(raster);
            }
        }

        let (wpt, hpt, page_transform) = self.boxes.geometry(page);
        let (width, height, scale) = target.resolve(wpt, hpt)?;
        let base_transform = scale * page_transform;
        let finish = |mut raster: Raster| {
            if page.raw().contains_key(keys::ANNOTS) {
                crate::pdf::markup::draw(page, base_transform, &mut raster);
            }
            Ok(raster)
        };

        // Inspect the stream filters once before either reader can
        // materialize the contents. A declined parallel pass has not
        // painted anything, so the same bytes can be read sequentially.
        let input = input::Input::large(page);
        if let Some(source) = input.as_ref() {
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(parts) = source.parallel_parts() {
                if let Some(raster) = parallel_stream::render(
                    page,
                    parts,
                    &self.settings,
                    base_transform,
                    width,
                    height,
                )? {
                    persistent.last_path = Some(source.render_path());
                    return finish(raster);
                }
            }
            if let Some(raster) = graphics::render(
                page,
                base_transform,
                (width, height),
                Some(source),
                &self.settings,
                true,
            )? {
                persistent.last_path = Some(source.render_path());
                return finish(raster);
            }
        }

        match preflight_page_safety_with_session(
            page,
            MAX_SAFE_CONTENT_STREAM_BYTES,
            Some(&mut persistent.safe_res_ptrs),
            Some(&mut persistent.safe_xobj_ptrs),
            (!self.form_programs_resolved).then_some(Rewrites::Paint(&self.settings)),
        ) {
            Ok(p) if !p.programs.is_empty() || (!self.materialized && p.needs_view()) => {
                // Apply resource-scoped paint, transfer curves, JPX decode
                // rules and missing Unicode maps in a private one-page view.
                if let Ok((raster, path)) = crate::pdf_stream::StreamingPdf::render_standalone(
                    self.pdf.data(),
                    index,
                    target,
                    &self.settings,
                    self.layer_zoom,
                    p.programs,
                ) {
                    persistent.last_path = path;
                    return Ok(raster);
                }
            }
            Ok(_) => {}
            // Retry once for a large scan or an unresolved program. The
            // streaming reader can distinguish a free or stale reference
            // (§7.3.10) from damage to the current object's stream.
            Err(PreflightIssue::LargeImage(_) | PreflightIssue::UnresolvedContent)
                if !self.materialized =>
            {
                let (raster, path) = crate::pdf_stream::StreamingPdf::render_standalone(
                    self.pdf.data(),
                    index,
                    target,
                    &self.settings,
                    self.layer_zoom,
                    ProgramEdits::default(),
                )?;
                persistent.last_path = path;
                // The materialized page already includes its annotations.
                return Ok(raster);
            }
            Err(issue) => return Err(issue.into_error()),
        }

        if let Some((raster, path)) = try_render_page_fast_with_session(
            page,
            self.pdf.xref(),
            base_transform,
            width,
            height,
            input.is_some(),
            &self.settings,
            Some(&mut persistent.form_summaries),
            Some(&mut persistent.res_xobj_summaries),
            Some(&mut persistent.no_deep_pat_res),
        )? {
            persistent.last_path = Some(path);
            if path == RenderPath::Elements && has_appearances(page) {
                // Its annotations are on it already.
                return Ok(raster);
            }
            return finish(raster);
        }

        // Rewritten page paint excludes annotations. Each appearance can
        // bring a different set of default color spaces to the same image.
        let tints = crate::pdf::glyph::with_clips(page, &self.settings, spot::convert(page));
        let calibration = image::calibrated::for_page(page);
        // Only the group device knows a knockout or a non-isolated group
        // from an isolated one. When the only special work is sampling a
        // masked image, prefer the session device with its calibrated color
        // conversion, transfer handling and spot-color rewrites.
        let needs = crate::groups::page_needs(page);
        let ordered = page.raw().contains_key(keys::ANNOTS)
            && (tints.is_some()
                || calibration.is_some()
                || needs.calibrated
                || crate::pdf::annotations::needs_ordered_appearances(page));
        let mut general = None;
        let mut needs_general = || {
            *general.get_or_insert_with(|| {
                page_needs_general_renderer(page, &mut persistent.general_res)
            })
        };
        let mut geometry = None;
        let mut needs_geometry =
            || *geometry.get_or_insert_with(|| page_needs_geometry_device(page, base_transform));
        let group_images = needs.paired_images && needs_general();
        let group_colors = (needs.calibrated && (calibration.is_none() || ordered))
            // A shading or non-normal blend next to a broad contour or
            // fine pattern needs both texture sampling and accurate coverage.
            || (needs_general() && (tints.is_some() || calibration.is_some() || needs_geometry()));
        if needs.groups || group_images || group_colors {
            if let Some(raster) = crate::groups::try_render(
                page,
                self.pdf.xref(),
                interp_cache,
                &self.settings,
                base_transform,
                (width, height),
                crate::groups::PagePaint {
                    ordered,
                    tints: tints.as_deref(),
                    with_colors: group_colors,
                    with_images: group_images,
                },
            ) {
                persistent.last_path = Some(RenderPath::Groups);
                return if ordered { Ok(raster) } else { finish(raster) };
            }
        }

        if let Some(raster) = transfer::render(
            page,
            self.pdf.xref(),
            &self.settings,
            tints.as_deref(),
            base_transform,
            width,
            height,
        ) {
            persistent.last_path = Some(RenderPath::Groups);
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
        // A page with dashes too fine to resolve is tried here whatever its
        // size or resources: `hayro::render` would expand every one of them.
        let mut suited = || {
            ((width as u64) * (height as u64) >= min_vello_pixels
                || needs.fonts
                || ordered
                || tints.is_some()
                || needs.paired_images
                || calibration.is_some()
                || image::jpx::needs_fallback(page))
                && !needs_general()
        };
        if (needs.paired_images || !persistent.device_declined.contains(&index))
            && (suited() || crate::pdf::needs_box_recovery(page) || needs_geometry())
        {
            if let (Ok(w_u16), Ok(h_u16)) = (u16::try_from(width), u16::try_from(height)) {
                let pixels = (width as u64) * (height as u64);
                let empty_deep = HashMap::new();
                let (ctx, vello_res) = match persistent.reusable_ctx.take() {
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
                            SettledContext::new(w_u16, h_u16, vsettings),
                            hayro::vello_cpu::Resources::new(),
                        )
                    }
                };
                let outlines = std::mem::take(&mut persistent.outline_cache);
                let mut device = DeepPatternDevice::from_reusable(
                    ctx,
                    w_u16,
                    h_u16,
                    base_transform,
                    &empty_deep,
                    outlines,
                );
                device.calibration = calibration;
                if needs.paired_images {
                    device.image_tiles = image::tiles::Tiles::for_page(page);
                }
                let clip_bbox = Rect::new(0.0, 0.0, width as f64, height as f64);
                let mut ictx = InterpretContext::new(
                    base_transform,
                    clip_bbox,
                    interp_cache,
                    self.pdf.xref(),
                    self.settings.clone(),
                );
                let pushed_crop =
                    push_crop_clip_if_needed(page, base_transform, width, height, &mut device);
                if ordered || tints.is_some() {
                    let ops = tints
                        .as_deref()
                        .map(TypedIter::new)
                        .unwrap_or_else(|| page.typed_operations());
                    hayro::hayro_interpret::interpret(
                        ops,
                        page.resources(),
                        &mut ictx,
                        &mut device,
                    );
                    // An annotation appearance is a Form with its own
                    // resources. The very same image may occur in both.
                    device.calibration = None;
                    if ordered
                        && !device.hit_unsupported
                        && crate::pdf::markup::draw_ordered(
                            page,
                            base_transform,
                            clip_bbox,
                            interp_cache,
                            &self.settings,
                            &mut device,
                        )
                        .is_none()
                    {
                        device.hit_unsupported = true;
                    }
                } else {
                    persistent
                        .form_raster_cache
                        .draw(page, &mut ictx, &self.settings, &mut device);
                }
                if pushed_crop {
                    device.pop_clip();
                }
                let ok = !device.hit_unsupported;
                let (out_ctx, out_outlines, out_res, raster) =
                    device.finish_reusable(vello_res, ok);
                persistent.outline_cache = out_outlines;
                persistent.reusable_ctx = Some((w_u16, h_u16, out_ctx, out_res));
                if persistent.outline_cache.len() > 4096 {
                    persistent.outline_cache.clear();
                }
                if let Some(r) = raster {
                    persistent.last_path = Some(RenderPath::Device);
                    return if ordered { Ok(r) } else { finish(r) };
                }
                // A paired image can need separate layers at full size
                // and a joint footprint at thumbnail size. A decline at
                // one zoom cannot disqualify the other.
                if !needs.paired_images {
                    persistent.device_declined.insert(index);
                }
            }
        }

        // Render directly into the requested dimensions. Rounding the scale
        // to f32 and multiplying it back by the page width can lose a pixel.
        let w = u16::try_from(width).map_err(|_| ReaderError::EmptyRegion)?;
        let h = u16::try_from(height).map_err(|_| ReaderError::EmptyRegion)?;
        use hayro::hayro_interpret::RenderContent;
        let render_into = |ctx: &mut RenderContext, render_content| {
            hayro::render_into(
                page,
                hayro_cache,
                &InterpreterSettings {
                    render_content,
                    ..self.settings.clone()
                },
                &hayro::RenderSettings {
                    hinting: false,
                    glyph_caching: false,
                    ..Default::default()
                },
                ctx,
                base_transform,
            );
        };
        if ordered {
            // Shadings or masks on the page may require Hayro even when
            // the annotation artwork can use the ordinary session device.
            let empty = HashMap::new();
            let mut device = DeepPatternDevice::new(w, h, base_transform, &empty);
            render_into(&mut device.ctx, RenderContent::PAGE);
            let viewport = Rect::new(0., 0., width.into(), height.into());
            if crate::pdf::markup::draw_ordered(
                page,
                base_transform,
                viewport,
                interp_cache,
                &self.settings,
                &mut device,
            )
            .is_some()
                && !device.hit_unsupported
            {
                persistent.last_path = Some(RenderPath::Hayro);
                return Ok(device.finish());
            }
            drop(device);
            if let Some(raster) = crate::groups::over_page(
                page,
                interp_cache,
                &self.settings,
                base_transform,
                (w, h),
                |ctx| render_into(ctx, RenderContent::PAGE),
            ) {
                persistent.last_path = Some(RenderPath::Groups);
                return Ok(raster);
            }
            // The stock annotation pass does not know about hidden layers.
            if crate::pdf::annotations::has_filtered_appearances(page) {
                return Err(ReaderError::Pdf(
                    "unsupported appearance on a page with hidden annotations".into(),
                ));
            }
        }
        let mut ctx = RenderContext::new(w, h);
        render_into(&mut ctx, RenderContent::all());
        ctx.flush();
        let mut rgba = vec![0; usize::from(w) * usize::from(h) * 4];
        ctx.render_with(
            hayro::vello_cpu::PixmapMut::new(w, h, &mut rgba).unwrap(),
            &mut hayro::vello_cpu::Resources::new(),
            hayro::vello_cpu::RasterizerSettings {
                target_init: hayro::vello_cpu::TargetInit::Clear(AlphaColor::WHITE),
                ..Default::default()
            },
        );
        persistent.last_path = Some(RenderPath::Hayro);
        finish(Raster::from_rgba(
            width,
            height,
            crate::pdf::finish_page(rgba),
        ))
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
    let Some(res) = crate::pdf::inherited::<Dict<'_>>(page, keys::RESOURCES) else {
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
pub(crate) fn push_crop_clip_if_needed<'a, D: Device<'a>>(
    page: &Page<'a>,
    base_transform: Affine,
    width: u32,
    height: u32,
    device: &mut D,
) -> bool {
    let crop = crate::pdf::crop_box(page);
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
    let axis_aligned =
        (c[1].abs() < 1e-6 && c[2].abs() < 1e-6) || (c[0].abs() < 1e-6 && c[3].abs() < 1e-6);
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

/// Try rendering a `hayro_syntax::page::Page` via all accelerated fast paths.
/// Returns `Ok(None)` for ordinary pages that should go straight to `hayro::render`.
pub(crate) fn try_render_page_fast(
    page: &Page<'_>,
    xref: &hayro::hayro_syntax::xref::XRef,
    base_transform: Affine,
    width: u32,
    height: u32,
) -> Result<Option<Raster>> {
    let drawn = try_render_page_fast_with_session(
        page,
        xref,
        base_transform,
        width,
        height,
        false,
        &crate::fonts::settings(),
        None,
        None,
        None,
    )?;
    Ok(drawn.map(|(raster, _)| raster))
}

/// Collect all unescaped PDF `/Name` tokens present in a decoded content stream
/// in a single O(N) byte scan. Returns `None` if any name contains a `#XX` hex
/// escape so callers fall back conservatively to full dictionary inspection.
pub(crate) fn collect_stream_names(stream: &[u8]) -> Option<HashSet<&[u8]>> {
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
            b'<' if stream.get(i + 1) == Some(&b'<') => i += 2,
            b'<' => {
                in_hex = true;
                i += 1;
            }
            // Binary inline samples can contain any delimiter. Only the
            // image decoder can reliably skip them and resume tokenising.
            b'B' if stream.get(i + 1) == Some(&b'I') => return None,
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
    cache: &mut HashMap<FormIdentity, FormSummary>,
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
    let mut memo = HashMap::new();

    let mut inspect_one = |key_bytes: &[u8]| {
        let Some(Object::Stream(xstream)) = xobjs.get::<Object<'a>>(key_bytes) else {
            return;
        };
        let dict = xstream.dict();
        if dict.get::<Name<'_>>(keys::SUBTYPE).as_deref() != Some(b"Form") {
            return;
        }
        let identity = FormIdentity::new(dict, resources);
        let summary = cache.entry(identity).or_insert_with(|| {
            let nodes = count_form_nodes(resources, key_bytes, 0, &mut memo);
            let has_deep_pattern = dict.get::<Dict<'a>>(keys::RESOURCES).is_some_and(|res| {
                visit_nested_patterns(&res, None, &mut HashSet::new(), 1, &mut |_, _, _| true)
            });
            FormSummary {
                expanded_nodes: nodes,
                has_deep_pattern,
                scan: None,
            }
        });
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

#[allow(clippy::too_many_arguments)]
fn try_render_page_fast_with_session(
    page: &Page<'_>,
    xref: &hayro::hayro_syntax::xref::XRef,
    base_transform: Affine,
    width: u32,
    height: u32,
    streamed: bool,
    settings: &InterpreterSettings,
    form_cache: Option<&mut HashMap<FormIdentity, FormSummary>>,
    res_xobj_cache: Option<&mut HashMap<usize, (u64, bool)>>,
    no_deep_pat_res: Option<&mut HashSet<usize>>,
) -> Result<Option<(Raster, RenderPath)>> {
    // A comparatively small compressed stream can still hold a dense page.
    // Use exactly the same graphics reader on the already-decoded bytes.
    let dense = page
        .page_stream()
        .is_some_and(|s| s.len() >= MASSIVE_STREAM_BYTES);
    if dense && !streamed {
        if let Some(raster) =
            graphics::render(page, base_transform, (width, height), None, settings, true)?
        {
            return Ok(Some((raster, RenderPath::TrueCoverage)));
        }
    }

    // O(1) resource-dictionary gating: avoid scanning content streams with
    // `TypedIter` for constructs whose resource dictionaries are absent or empty!
    let res_dict = crate::pdf::inherited::<Dict<'_>>(page, keys::RESOURCES);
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

    let mut local_cache = HashMap::new();
    let form_cache = form_cache.unwrap_or(&mut local_cache);
    let (max_form_nodes, any_form_deep_pat) = if has_xobject {
        if let Some(rd) = res_dict.as_ref() {
            inspect_page_xobjects_cached(page, rd, page.resources(), form_cache, res_xobj_cache)
        } else {
            (0, false)
        }
    } else {
        (0, false)
    };

    // Fast-Path 1: function-based shading (ShadingType 1),
    // painted by the page itself or by a plain form it consists of.
    // Content-only accelerators cannot paint annotation appearances.
    let ordered = crate::pdf::annotations::needs_ordered_appearances(page);
    let appearances = ordered || crate::pdf::normal_appearances(page).next().is_some();
    if !appearances && (has_shading || has_xobject) {
        if let Some(raster) = try_render_ps_shading(page, base_transform, width, height)? {
            return Ok(Some((raster, RenderPath::PsShading)));
        }
    }

    if has_shading && !appearances {
        // Fast-Path 1b: Streaming Type 5 Lattice-Form Gouraud triangle meshes.
        if let Some(raster) =
            crate::gouraud_mesh::try_render_gouraud_mesh_page(page, base_transform, width, height)?
        {
            return Ok(Some((raster, RenderPath::GouraudMesh)));
        }
    }

    if (has_pattern || any_form_deep_pat) && !ordered {
        // Fast-Path 2: Recursive Tiling Pattern (`PatternType 1`) f64 LOD DAG.
        if let Some(raster) = try_render_nested_tiling_pattern_cached(
            page,
            xref,
            base_transform,
            width,
            height,
            settings,
            no_deep_pat_res,
        )? {
            return Ok(Some((raster, RenderPath::NestedTiling)));
        }
    }

    if max_form_nodes >= 200 && !appearances {
        // Fast-Path 2.5: Hierarchical Form XObject Texture Cache for deep Form DAGs
        // (>= 500 expanded nodes, e.g. recursive fractal/motif trees with blend modes
        // and soft masks, preserving page text and labels via `hayro_interpret`).
        if let Some(raster) = crate::form_cache::try_render_form_dag(
            page,
            xref,
            base_transform,
            width,
            height,
            settings,
        )? {
            return Ok(Some((raster, RenderPath::FormDag)));
        }
    }

    // What is heavy may be one element among others: a plot with its title
    // and legend, or a map in its frame. Draw the page in order and give each
    // element to the renderer that is best at it.
    if !streamed
        && !dense
        && (max_form_nodes >= crate::form_cache::FORM_DAG_FANOUT_THRESHOLD
            || ((has_shading || has_pattern || has_xobject)
                && elements::page_holds_heavy_paint(page.resources())))
    {
        if let Some(raster) =
            graphics::render_content(page, base_transform, (width, height), None, settings, true)?
        {
            let raster = if appearances {
                annotate(page, base_transform, raster, settings)
            } else {
                Some(raster)
            };
            if let Some(raster) = raster {
                return Ok(Some((raster, RenderPath::Elements)));
            }
        }
    }

    // Fast-Path 3: Sub-pixel dash duty-cycle OR giant path (>40k segments)
    // OR deep recursive Form XObject LOD culling.
    let maybe_fast_vector = max_form_nodes > 20_000
        || page.page_stream().is_some_and(|s| {
            // The drawing may all be in a form.
            let invokes = || s.windows(2).any(|op| op == b"Do");
            // The graphics reader has already declined these pages. Check
            // for unbounded work before falling through to the interpreter.
            if streamed || dense {
                return (!dense && invokes()) || work_limits::may_expand(s);
            }
            // A rectangle can describe four edges with as little as ten
            // bytes. Short pages can still contain tiny strokes or glyphs.
            s.len() >= 2 * GIANT_PATH_SEGMENTS || has_vector_operator(s) || invokes()
        });
    if maybe_fast_vector {
        if let Some(raster) = try_render_fast_vector(
            page,
            base_transform,
            width,
            height,
            !streamed && !dense,
            settings,
            form_cache,
        )? {
            return Ok(Some((raster, RenderPath::FastVector)));
        }
    }

    Ok(None)
}

/// Whether annotations bring artwork that has to be painted with the page.
/// Marks that the reader makes up itself go on top of any raster.
fn has_appearances(page: &Page<'_>) -> bool {
    page.raw().contains_key(keys::ANNOTS)
        && (crate::pdf::annotations::needs_ordered_appearances(page)
            || crate::pdf::normal_appearances(page).next().is_some())
}

/// Paint the annotations of a page over a picture of its content.
fn annotate(
    page: &Page<'_>,
    base: Affine,
    raster: Raster,
    settings: &InterpreterSettings,
) -> Option<Raster> {
    let size = (
        u16::try_from(raster.width).ok()?,
        u16::try_from(raster.height).ok()?,
    );
    let mut content = Pixmap::new(size.0, size.1);
    content.data_as_u8_slice_mut().copy_from_slice(&raster.rgba);
    let cache = InterpreterCache::new();
    crate::groups::over_page(page, &cache, settings, base, size, |ctx| {
        crate::pdf::paint_patch(ctx, 0., 0., content);
    })
}

/// Filter only. Text and comments can produce false positives. Inspect
/// paint operators and font selection, since the transform may shrink them.
fn has_vector_operator(s: &[u8]) -> bool {
    let mut starts = 0;
    s.windows(2).enumerate().any(|(i, pair)| {
        if pair == b"re" || (pair[0] <= b' ' && pair[1] == b'm') {
            starts += 1;
        }
        starts >= SCREEN_CONTOURS
            || pair == b"Tf"
            || pair[0] <= b' '
                && matches!(pair[1], b'S' | b's' | b'B' | b'b' | b'v' | b'W')
                && s.get(i + 2).is_none_or(|&b| {
                    b <= b' ' || matches!(b, b'*' | b'/' | b'[' | b'(' | b'<' | b'%')
                })
    })
}

/// Convenience entry point for `PdfDoc::render(index, scale)`.
pub(crate) fn try_render_page_at_scale(
    page: &Page<'_>,
    xref: &hayro::hayro_syntax::xref::XRef,
    scale: f32,
) -> Result<Option<Raster>> {
    let (wpt, hpt) = crate::pdf::page_dimensions(page);
    let width = ((wpt * f64::from(scale)).round() as u32).max(1);
    let height = ((hpt * f64::from(scale)).round() as u32).max(1);
    let sx = width as f64 / wpt.max(f64::MIN_POSITIVE);
    let sy = height as f64 / hpt.max(f64::MIN_POSITIVE);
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

/// Budget for a page's collected contents, including /Contents arrays.
/// The bounded reader can process larger expansions incrementally.
const MAX_SAFE_CONTENT_STREAM_BYTES: u64 = 600 * 1024 * 1024;
/// Minimum decompressed size (256 MiB) before the expansion-ratio guard engages
/// against Flate bombs. Real high-density PDFs typically compress 5–60×,
/// whereas Flate bombs expand ~500–1032×.
const BOMB_RATIO_MIN_BYTES: u64 = 256 * 1024 * 1024;
const MAX_SAFE_DEFLATE_RATIO: u64 = 128;
/// Conservative upper bound on bytes produced per DEFLATE input byte.
const FLATE_EXPANSION_BOUND: u64 = 1033;

#[inline]
pub(super) fn effective_flate_stream_limit(compressed_len: usize, max_bytes: u64) -> u64 {
    let ratio_cap = (compressed_len as u64)
        .saturating_mul(MAX_SAFE_DEFLATE_RATIO)
        .max(BOMB_RATIO_MIN_BYTES);
    max_bytes.min(ratio_cap)
}

/// Maximum pixel count allowed for an in-memory `/Image` XObject before
/// `hayro::render` attempts to allocate a multi-GiB image buffer.
pub(crate) const MAX_SAFE_IMAGE_PIXELS: u64 = if cfg!(target_arch = "wasm32") {
    // Leave room for the document, conversion buffers and the final canvas.
    64_000_000
} else {
    256_000_000
};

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

pub(super) fn check_stream_budget(stream: &Stream<'_>, limit: u64, exact: bool) -> Result<u64> {
    let raw = stream.raw_data();
    let raw_len = raw.len() as u64;
    let too_large = || ReaderError::Pdf("page content exceeds safe decompressed size limit".into());
    let is_flate = stream_uses_flate(stream.dict());
    let eff_limit = if is_flate {
        effective_flate_stream_limit(raw.len(), limit)
    } else {
        limit
    };
    // A standalone stream this small cannot exceed the limit even at
    // DEFLATE's worst expansion ratio. Arrays need the actual total.
    if !exact && raw_len.saturating_mul(FLATE_EXPANSION_BOUND) <= eff_limit {
        return Ok(raw_len);
    }
    if !is_flate {
        return (raw_len <= limit).then_some(raw_len).ok_or_else(too_large);
    }
    use std::io::Read;
    let mut dec = flate2::read::ZlibDecoder::new(raw.as_ref());
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    while let Ok(n) = dec.read(&mut buf) {
        if n == 0 {
            break;
        }
        total += n as u64;
        if total > eff_limit {
            return Err(too_large());
        }
    }
    // The general decoder handles malformed streams and filter chains.
    Ok(total)
}

fn check_array_budget<'a>(
    array: &Array<'a>,
    xref: &'a hayro::hayro_syntax::xref::XRef,
    limit: u64,
) -> std::result::Result<(), PreflightIssue> {
    // Avoid inflating the typical short array twice. For a large array,
    // charge each decoded part and the separator hayro appends to it.
    let mut upper = 0u64;
    for stream in input::members(array, xref) {
        let stream = stream.ok_or(PreflightIssue::UnresolvedContent)?;
        input::check_content_filters(&stream)?;
        upper = upper.saturating_add(1 + stream.raw_data().len() as u64 * FLATE_EXPANSION_BOUND);
        if upper > limit {
            let mut remaining = limit;
            for part in input::members(array, xref) {
                let part = part.ok_or(PreflightIssue::UnresolvedContent)?;
                input::check_content_filters(&part)?;
                remaining = remaining.checked_sub(1).ok_or_else(|| {
                    ReaderError::Pdf("page content array exceeds safe size limit".into())
                })?;
                remaining -= check_stream_budget(&part, remaining, true)?;
            }
            break;
        }
    }
    Ok(())
}

enum PreflightIssue {
    UnresolvedContent,
    LargeImage(ReaderError),
    Invalid(ReaderError),
}

impl PreflightIssue {
    fn into_error(self) -> ReaderError {
        match self {
            Self::UnresolvedContent => ReaderError::Pdf("unreadable page content stream".into()),
            Self::LargeImage(e) | Self::Invalid(e) => e,
        }
    }
}

impl From<ReaderError> for PreflightIssue {
    fn from(err: ReaderError) -> Self {
        Self::Invalid(err)
    }
}

/// CCITT decodes to one byte per pixel using /Columns, independently of
/// the image dictionary's /Width. An image decode supplies its own height,
/// while a plain stream decode uses /Rows. Bound both before allocation.
pub(super) fn check_fax_decode_size(dict: &Dict<'_>, height: u32) -> Result<()> {
    let is_fax = |n: &Name<'_>| {
        matches!(
            n.as_ref(),
            keys::CCITTFAX_DECODE | keys::CCITTFAX_DECODE_ABBREVIATION
        )
    };
    let check = |params: Option<Dict<'_>>| {
        let params = params.unwrap_or_default();
        let columns = params.get::<usize>(keys::COLUMNS).unwrap_or(1728) as u32;
        let rows = params.get::<u32>(keys::ROWS).unwrap_or(0).max(height);
        if u64::from(columns) * u64::from(rows.max(1)) > MAX_SAFE_IMAGE_PIXELS {
            return Err(ReaderError::Pdf(format!(
                "CCITT decode dimensions ({columns}x{rows}) exceed safe limit"
            )));
        }
        Ok(())
    };

    // Follow Stream::filters_and_params, including abbreviation precedence
    // and null entries that hold a filter's position in a parameter array.
    if let Some(name) = dict
        .get::<Name<'_>>(keys::F)
        .or_else(|| dict.get::<Name<'_>>(keys::FILTER))
    {
        if is_fax(&name) {
            return check(
                dict.get::<Dict<'_>>(keys::DP)
                    .or_else(|| dict.get::<Dict<'_>>(keys::DECODE_PARMS)),
            );
        }
        // With conflicting aliases an unrecognized name may fall through
        // to an array. The ordinary single-name case needs no more lookups.
        if !dict.contains_key(keys::F) || !dict.contains_key(keys::FILTER) {
            return Ok(());
        }
    }
    if let Some(filters) = dict
        .get::<Array<'_>>(keys::F)
        .or_else(|| dict.get::<Array<'_>>(keys::FILTER))
    {
        let mut params = dict
            .get::<Array<'_>>(keys::DP)
            .or_else(|| dict.get::<Array<'_>>(keys::DECODE_PARMS))
            .map(|a| a.iter::<Object<'_>>());
        for name in filters.iter::<Name<'_>>() {
            let param = params.as_mut().and_then(|p| p.next());
            if is_fax(&name) {
                check(param.and_then(Object::into_dict))?;
            }
        }
    }
    Ok(())
}

fn check_image_decode_size(stream: &Stream<'_>) -> std::result::Result<bool, PreflightIssue> {
    let dict = stream.dict();
    // Use exactly the dimensions the interpreter will decode, including
    // its precedence for abbreviated names. A missing or empty image is
    // skipped before decoding, so it cannot invalidate its neighbours.
    let w = dict
        .get::<u32>(keys::W)
        .or_else(|| dict.get::<u32>(keys::WIDTH))
        .unwrap_or(0);
    let h = dict
        .get::<u32>(keys::H)
        .or_else(|| dict.get::<u32>(keys::HEIGHT))
        .unwrap_or(0);
    if w == 0 || h == 0 {
        return Ok(false);
    }
    check_fax_decode_size(dict, h)?;
    image::jpx::preflight(stream)?;
    if u64::from(w) * u64::from(h) > MAX_SAFE_IMAGE_PIXELS {
        return Err(PreflightIssue::LargeImage(ReaderError::Pdf(format!(
            "image XObject dimensions ({w}x{h}) exceed safe limit"
        ))));
    }
    Ok(true)
}

/// Walk each stream once per distinct resource scope. Keeping pending
/// Forms on the heap also bounds stack use on long or cyclic chains.
#[derive(Default)]
struct XObjectWalk<'a> {
    // Only independent XObjects (scope None) can be reused across pages.
    checked: HashSet<(usize, Option<usize>)>,
    complete: HashSet<usize>,
    pending: Vec<(Stream<'a>, Dict<'a>)>,
    nested: resources::Nested<'a>,
    functions: work_limits::Functions,
    transfer: crate::pdf_stream::transfer::Probe,
    image_edits: bool,
    programs: Option<programs::Programs<'a>>,
    #[cfg(feature = "wasm")]
    tagged_form: bool,
}

impl<'a> XObjectWalk<'a> {
    fn form(&mut self, stream: Stream<'a>, parent: &Dict<'a>, appearance: bool) -> Result<()> {
        let dict = stream.dict();
        let own = dict.get::<Dict<'_>>(keys::RESOURCES);
        let scope = (appearance || own.is_none()).then_some(parent.data().as_ptr() as usize);
        if !self.checked.insert((dict.data().as_ptr() as usize, scope)) {
            return Ok(());
        }
        self.nested.check_content(&stream)?;
        #[cfg(feature = "wasm")]
        {
            self.tagged_form |= dict.contains_key(keys::STRUCT_PARENTS);
        }
        let resources = own.map(Resources::new);
        if let Some(res) = &resources {
            self.inspect_resources(res)?;
        }
        if let Some(programs) = &mut self.programs {
            programs.inspect(&stream, resources.as_ref(), &self.nested);
        }
        let children = resources
            .map(|res| res.x_objects)
            .unwrap_or_else(|| parent.clone());
        if !children.is_empty() && !self.complete.contains(&(children.data().as_ptr() as usize)) {
            self.pending.push((stream, children));
        }
        Ok(())
    }

    fn check_scope<'b>(
        &mut self,
        xobjs: &Dict<'a>,
        content: impl FnOnce() -> Option<std::borrow::Cow<'b, [u8]>>,
        known_safe: Option<&HashSet<usize>>,
    ) -> std::result::Result<(), PreflightIssue> {
        let ptr = xobjs.data().as_ptr() as usize;
        if xobjs.is_empty() || self.complete.contains(&ptr) {
            return Ok(());
        }
        // Large book-wide dictionaries can contain thousands of unrelated
        // images. Filtering by names proves only this particular use safe.
        let bytes = (xobjs.len() > 24).then(content).flatten();
        let names = bytes.as_deref().and_then(collect_stream_names);
        if names.is_none() {
            self.complete.insert(ptr);
        }

        let mut check = |name: &[u8]| -> std::result::Result<(), PreflightIssue> {
            let Some(stream) = xobjs.get::<Stream<'a>>(name) else {
                return Ok(());
            };
            let dict = stream.dict();
            let ptr = dict.data().as_ptr() as usize;
            if known_safe.is_some_and(|s| s.contains(&ptr)) {
                return Ok(());
            }
            match dict.get::<Name<'_>>(keys::SUBTYPE).as_deref() {
                Some(b"Image") if self.checked.insert((ptr, None)) => {
                    if check_image_decode_size(&stream)? {
                        self.image_edits |= image::needs_projection(dict);
                        // The decoder uses just this mask's samples. It never
                        // follows another alpha channel, even on a cycle.
                        if let Some(mask) = dict
                            .get::<Stream<'_>>(keys::SMASK)
                            .or_else(|| dict.get::<Stream<'_>>(keys::MASK))
                        {
                            check_image_decode_size(&mask)?;
                            self.image_edits |= image::needs_projection(mask.dict());
                        }
                    }
                }
                Some(b"Form") => self.form(stream, xobjs, false)?,
                _ => {}
            }
            Ok(())
        };
        if let Some(names) = names {
            for name in names {
                check(name)?;
            }
        } else {
            for name in xobjs.keys() {
                check(name.as_ref())?;
            }
        }
        Ok(())
    }
}

/// Preflight resource and content budgets before allocating decoded images.
pub(crate) fn preflight_page_safety(
    page: &Page<'_>,
    _xref: &hayro::hayro_syntax::xref::XRef,
) -> Result<()> {
    preflight_page_safety_with_session(page, MAX_SAFE_CONTENT_STREAM_BYTES, None, None, None)
        .map(|_| ())
        .map_err(PreflightIssue::into_error)
}

#[cfg(feature = "wasm")]
impl FastPdf {
    /// A borrowed ordinary page needs no copy. For a large scan or a layer
    /// expression, extract the visible operators, excluding raster payloads.
    pub(crate) fn text_view(&self, index: usize) -> Result<Option<FastPdf>> {
        let page = self.page(index)?;
        #[cfg(feature = "unicode-fallback")]
        let mode = Some(Rewrites::Selection(&self.settings));
        #[cfg(not(feature = "unicode-fallback"))]
        let mode = None;
        let mut programs = ProgramEdits::default();
        match preflight_page_safety_with_session(page, 32 << 20, None, None, mode) {
            Ok(p) if !p.programs.is_empty() => programs = p.programs,
            Ok(p)
                if self.materialized
                    || (!p.tagged_form
                        && !p.unicode
                        && !crate::pdf_stream::optional::requires_view(page)) =>
            {
                return Ok(None)
            }
            Ok(_) => {}
            Err(PreflightIssue::LargeImage(_) | PreflightIssue::UnresolvedContent)
                if !self.materialized => {}
            Err(issue) => return Err(issue.into_error()),
        }
        self.projected_text_with(index, programs).map(Some)
    }

    pub(crate) fn projected_text(&self, index: usize) -> Result<FastPdf> {
        self.projected_text_with(index, ProgramEdits::default())
    }

    fn projected_text_with(&self, index: usize, programs: ProgramEdits) -> Result<FastPdf> {
        let view = crate::pdf_stream::StreamingPdf::text_view_from_bytes(
            self.pdf.data(),
            index,
            self.layer_zoom,
            programs,
        )?;
        preflight_page_safety_with_session(view.page(0)?, 32 << 20, None, None, None)
            .map_err(PreflightIssue::into_error)?;
        Ok(view)
    }
}

/// Selection runs in a browser worker without the renderer's form caches.
/// Check operator amplification on the page that passed preflight.
#[cfg(feature = "wasm")]
pub(crate) fn text_within_budget(page: &Page<'_>) -> bool {
    let mut fonts = work_limits::FontReads::default();
    let mut memo = HashMap::new();
    let mut calls = 0_u64;
    let mut ops = page.typed_operations();
    while let Some(op) = ops.next() {
        match op {
            TypedInstruction::TextFont(f) if !fonts.select(page.resources(), f.0) => return false,
            TypedInstruction::XObject(x) => {
                calls = calls.saturating_add(count_form_nodes(
                    page.resources(),
                    x.0.as_ref(),
                    0,
                    &mut memo,
                ));
                if calls > 20_000 {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

/// Overrides for a private single-page PDF. Joined page contents have
/// their own entry because an operator can cross a stream boundary.
#[derive(Default)]
pub(crate) struct ProgramEdits {
    pub forms: HashMap<ObjectIdentifier, Vec<u8>>,
    pub page: Option<Vec<u8>>,
}

impl ProgramEdits {
    pub fn is_empty(&self) -> bool {
        self.forms.is_empty() && self.page.is_none()
    }
}

struct Projection {
    programs: ProgramEdits,
    transfers: bool,
    unicode: bool,
    image_edits: bool,
    #[cfg(feature = "wasm")]
    tagged_form: bool,
}

impl Projection {
    fn needs_view(&self) -> bool {
        self.transfers || self.unicode || self.image_edits || !self.programs.is_empty()
    }
}

enum Rewrites<'a> {
    Paint(&'a InterpreterSettings),
    #[cfg(all(feature = "wasm", feature = "unicode-fallback"))]
    Selection(&'a InterpreterSettings),
}

/// A successful check also reports resources that need normalizing.
fn preflight_page_safety_with_session(
    page: &Page<'_>,
    limit: u64,
    safe_res_ptrs: Option<&mut HashSet<usize>>,
    safe_xobj_ptrs: Option<&mut HashSet<usize>>,
    rewrites: Option<Rewrites<'_>>,
) -> std::result::Result<Projection, PreflightIssue> {
    // If the bounded path declined, the general reader will materialize
    // these streams. Its original, smaller budget still applies.
    match page.raw().get::<Object<'_>>(keys::CONTENTS) {
        Some(Object::Stream(s)) => {
            input::check_content_filters(&s)?;
            check_stream_budget(&s, limit, false)?;
        }
        Some(Object::Array(a)) => check_array_budget(&a, page.xref(), limit)?,
        Some(Object::Null(_)) => {}
        None if page.raw().get_ref(keys::CONTENTS).is_none() => {}
        _ => return Err(PreflightIssue::UnresolvedContent),
    }

    // 2. Include inherited resources and visible annotation appearances,
    // even on otherwise empty pages or pages sharing a resource dictionary.
    let xobjs = &page.resources().x_objects;
    let rptr = xobjs.data().as_ptr() as usize;
    // Legacy Forms without resources use the *page* defaults, which
    // can differ on two pages sharing the same XObject dictionary.
    let mut walk = XObjectWalk::default();
    walk.inspect_resources(page.resources())?;
    walk.programs = rewrites.map(|mode| {
        let (settings, colors) = match mode {
            Rewrites::Paint(s) => (s, true),
            #[cfg(all(feature = "wasm", feature = "unicode-fallback"))]
            Rewrites::Selection(s) => (s, false),
        };
        programs::Programs::new(page, settings, colors, &walk.nested)
    });
    let legacy = walk
        .programs
        .as_ref()
        .is_some_and(programs::Programs::uses_page_defaults);
    let cached = xobjs.is_empty()
        || (!legacy && safe_res_ptrs.as_deref().is_some_and(|s| s.contains(&rptr)));
    let known_safe = if legacy {
        None
    } else {
        safe_xobj_ptrs.as_deref()
    };
    if cached && !xobjs.is_empty() {
        walk.complete.insert(rptr);
    } else {
        walk.check_scope(
            xobjs,
            || page.page_stream().map(std::borrow::Cow::Borrowed),
            known_safe,
        )?;
    }
    if page.raw().contains_key(keys::ANNOTS) {
        if !walk.nested.unicode {
            walk.nested.unicode = crate::pdf::appearance_fonts(page)
                .as_ref()
                .is_some_and(crate::fonts::kr::defaults_need_map);
        }
        for appearance in crate::pdf::normal_appearances(page) {
            walk.form(appearance, xobjs, true)?;
        }
    }
    loop {
        if let Some((form, children)) = walk.pending.pop() {
            walk.check_scope(&children, || form.decoded_data().ok(), known_safe)?;
        } else if let Some(scope) = walk.nested.pending.pop() {
            let res = Resources::new(scope);
            walk.inspect_resources(&res)?;
            walk.check_scope(&res.x_objects, || None, known_safe)?;
        } else {
            break;
        }
    }
    // Revisit forms needing conversion when later pages use the same
    // resources. A cached safety result alone does not carry this flag.
    let projection = Projection {
        programs: walk.programs.map(|p| p.finish(page)).unwrap_or_default(),
        transfers: walk.transfer.needed,
        unicode: walk.nested.unicode,
        image_edits: walk.image_edits,
        #[cfg(feature = "wasm")]
        tagged_form: walk.tagged_form,
    };
    if !projection.needs_view() {
        if let Some(cache) = safe_res_ptrs {
            cache.extend(walk.complete);
        }
        if let Some(cache) = safe_xobj_ptrs {
            cache.extend(
                walk.checked
                    .into_iter()
                    .filter_map(|(ptr, scope)| scope.is_none().then_some(ptr)),
            );
        }
    }

    // 3. Graphics state (`q`/`Q`) nesting depth guard: saves that are never
    //    restored, each carrying a clip.
    // Fast mathematical lower bound: if the stream has fewer than `MAX_SAFE_Q_DEPTH`
    // raw `'q'` bytes in total (or < 8 KiB total), `q` nesting depth cannot
    // possibly exceed `MAX_SAFE_Q_DEPTH`, skipping `TypedIter` on ordinary pages.
    if let Some(stream_bytes) = page.page_stream() {
        if stream_bytes.len() >= MAX_SAFE_Q_DEPTH * 2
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
                            )
                            .into());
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

    Ok(projection)
}

/// Convert `hayro_syntax::page::Page::initial_transform(true)` + viewport scale
/// into an `f64` `kurbo::Affine` from PDF user space to top-left device pixels.
fn page_to_device_affine(page: &Page<'_>, sx: f64, sy: f64) -> Affine {
    Affine::scale_non_uniform(sx, sy) * crate::pdf::page_transform(page)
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
        for tok in inner.split([' ', '\t', '\r', '\n', '\x00', '\x0c']) {
            if tok.is_empty() {
                continue;
            }
            if count >= 6 {
                ok = false;
                break;
            }
            match tok.parse::<f64>() {
                Ok(v) if v.is_finite() => {
                    vals[count] = v;
                    count += 1;
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && count == 6 {
            return Some(Affine::new(vals));
        }
    }
    Some(Affine::new(pdf_numbers(arr, 6)?.try_into().ok()?))
}

/// Resolve direct and indirect entries, retaining array positions. A wrong
/// operand type must not shift the following limits into a different channel.
pub(crate) fn pdf_numbers(arr: &Array<'_>, count: usize) -> Option<Vec<f64>> {
    let mut items = arr.iter::<Object<'_>>();
    let mut values = Vec::with_capacity(count);
    for _ in 0..count {
        let Object::Number(value) = items.next()? else {
            return None;
        };
        let value = value.as_f64();
        if !value.is_finite() {
            return None;
        }
        values.push(value);
    }
    items.next().is_none().then_some(values)
}

pub(crate) fn max_scale_factor(a: Affine) -> f64 {
    let c = a.as_coeffs();
    let sx = c[0].hypot(c[1]);
    let sy = c[2].hypot(c[3]);
    sx.max(sy)
}

#[inline]
pub(crate) fn f64_to_u8(v: f64) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// How far the scans below look into forms, and how many they open.
///
/// Hidden inside a form or two, a page is still one the fast paths can draw.
/// A page built out of hundreds is not one of theirs, and opening each of
/// those only to find that out would be paid by every such page.
const MAX_PLAIN_FORM_DEPTH: usize = 8;
const MAX_PLAIN_FORMS: usize = 64;

/// A [`PlainForm`] with what it takes to read it.
struct OpenForm<'a> {
    form: PlainForm,
    stream: Stream<'a>,
    resources: Resources<'a>,
}

impl<'a> OpenForm<'a> {
    // A caller can rule out a shading by the box alone, or reuse the
    // preflight of a previously decoded form.
    fn content(&self) -> Option<std::borrow::Cow<'a, [u8]>> {
        check_stream_budget(&self.stream, MAX_SAFE_CONTENT_STREAM_BYTES, false).ok()?;
        self.stream.decoded().ok()
    }
}

fn open_plain_form<'a>(resources: &Resources<'a>, name: &Name<'_>) -> Option<OpenForm<'a>> {
    let stream = resources.get_x_object(name)?;
    let form = plain_form(stream.dict())?;
    let resources = match stream.dict().get::<Dict<'a>>(keys::RESOURCES) {
        Some(own) => Resources::new(own),
        None => resources.clone(),
    };
    Some(OpenForm {
        form,
        stream,
        resources,
    })
}

/// Whether a `BDC` only labels its content. A property list named in the
/// resources may be an optional-content group, whatever the tag says, and an
/// inline one may refer to it.
pub(crate) fn is_plain_marked_content(tag: &Name<'_>, properties: &Object<'_>) -> bool {
    tag.as_ref() != b"OC"
        && matches!(properties, Object::Dict(inline) if !inline.contains_key(b"OC"))
}

fn compile_type4_stream(
    stream: &Stream<'_>,
    inputs: usize,
    outputs: usize,
) -> Result<Option<CompiledPsFn>> {
    let dict = stream.dict();
    if dict.get::<i32>(b"FunctionType") != Some(4) {
        return Ok(None);
    }
    let limits = |key, count| pdf_numbers(&dict.get::<Array<'_>>(key)?, count * 2);
    let (Some(domain), Some(range)) = (limits(keys::DOMAIN, inputs), limits(keys::RANGE, outputs))
    else {
        return Ok(None);
    };

    // Bound both the decoded bytes and the size of the compiler input.
    // A function outside the supported syntax goes to the general interpreter.
    const MAX_PROGRAM: u64 = 16 << 20;
    check_stream_budget(stream, MAX_PROGRAM, false)?;
    let Ok(decoded) = stream.decoded() else {
        return Ok(None);
    };
    if decoded.len() as u64 > MAX_PROGRAM {
        return Err(ReaderError::Pdf(
            "calculator stream exceeds size limit".into(),
        ));
    }
    Ok(CompiledPsFn::compile(&decoded, domain, range).ok())
}

// ============================================================================
// Fast-Path 2: Recursive Tiling Pattern (`PatternType 1`) f64 LOD DAG
// ============================================================================

pub(crate) use tiling::DeepTilingEntry;

/// A form may own the pattern. While inspecting forms, merely ask whether
/// one is present. During a render, compile the reachable cells once.
fn visit_nested_patterns<'a>(
    res: &Dict<'a>,
    only_names: Option<&HashSet<&[u8]>>,
    visited: &mut HashSet<usize>,
    depth: usize,
    visit: &mut impl FnMut(&Dict<'a>, &[u8], &Stream<'a>) -> bool,
) -> bool {
    if depth > 16 || !visited.insert(res.data().as_ptr() as usize) {
        return false;
    }

    if let Some(patterns) = res.get::<Dict<'a>>(keys::PATTERN) {
        let mut seen = HashSet::new();
        let mut check = |name: &[u8]| {
            patterns.get::<Stream<'a>>(name).is_some_and(|stream| {
                seen.insert(stream.obj_id())
                    && tiling::nested(stream.dict())
                    && visit(&patterns, name, &stream)
            })
        };
        if match only_names {
            Some(names) => names.iter().any(|&name| check(name)),
            None => patterns.keys().any(|name| check(name.as_ref())),
        } {
            return true;
        }
    }

    let Some(objects) = res.get::<Dict<'a>>(keys::XOBJECT) else {
        return false;
    };
    let mut check = |name: &[u8]| {
        let Some(form) = objects.get::<Stream<'a>>(name) else {
            return false;
        };
        let dict = form.dict();
        dict.get::<Name<'_>>(keys::SUBTYPE).as_deref() == Some(b"Form")
            && dict
                .get::<Dict<'a>>(keys::RESOURCES)
                .is_some_and(|child| visit_nested_patterns(&child, None, visited, depth + 1, visit))
    };
    match only_names {
        Some(names) => names.iter().any(|&name| check(name)),
        None => objects.keys().any(|name| check(name.as_ref())),
    }
}

fn try_render_nested_tiling_pattern_cached(
    page: &Page<'_>,
    xref: &hayro::hayro_syntax::xref::XRef,
    base_transform: Affine,
    width: u32,
    height: u32,
    settings: &InterpreterSettings,
    no_deep_pat_res: Option<&mut HashSet<usize>>,
) -> Result<Option<Raster>> {
    // Fast O(1) bailout: if the page's resource dictionary has no `/Pattern`
    // and no `/XObject`, skip immediately with zero stream parsing.
    let Some(res_dict) = crate::pdf::inherited::<Dict<'_>>(page, keys::RESOURCES) else {
        return Ok(None);
    };
    let pat_dict = res_dict.get::<Dict<'_>>(keys::PATTERN);
    let xobj_dict = res_dict.get::<Dict<'_>>(keys::XOBJECT);
    if pat_dict.is_none() && xobj_dict.is_none() {
        return Ok(None);
    }

    let rptr = res_dict.data().as_ptr() as usize;
    if no_deep_pat_res
        .as_deref()
        .is_some_and(|s| s.contains(&rptr))
    {
        return Ok(None);
    }

    let large_dict = pat_dict
        .as_ref()
        .is_some_and(|d| d.keys().nth(16).is_some())
        || xobj_dict
            .as_ref()
            .is_some_and(|d| d.keys().nth(24).is_some());
    let stream_names = if large_dict {
        page.page_stream().and_then(collect_stream_names)
    } else {
        None
    };

    let mut deep_patterns: HashMap<u128, DeepTilingEntry> = HashMap::new();
    let mut sources = HashSet::new();
    visit_nested_patterns(
        &res_dict,
        stream_names.as_ref(),
        &mut HashSet::new(),
        0,
        &mut |patterns, name, stream| {
            if sources.insert(stream.obj_id()) {
                if let Some(entry) = DeepTilingEntry::compile(stream) {
                    if let Some(key) = tiling::resolve_cell_key(patterns, name, xref) {
                        deep_patterns.insert(key, entry);
                    }
                }
            }
            false
        },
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
    let mut ctx = InterpretContext::new(base_transform, clip_bbox, &cache, xref, settings.clone());

    // Apply the page's intersected CropBox clip, matching `hayro::render`.
    let crop = crate::pdf::crop_box(page);
    let mut crop_path = Rect::new(crop.x0, crop.y0, crop.x1, crop.y1).to_path(0.1);
    crop_path.apply_affine(base_transform);
    device.push_clip_path(&ClipPath {
        path: crop_path,
        fill: FillRule::NonZero,
    });
    interpret_page(page, &mut ctx, &mut device);
    device.pop_clip();

    if device.used_deep_pattern && !device.hit_unsupported {
        Ok(Some(device.finish()))
    } else {
        device.ctx.flush();
        Ok(None)
    }
}

/// Paint content over `pixels`, sampling the cells of the nested patterns in
/// its own resources. `false` if it uses none, or anything unsupported.
fn paint_nested_tiling<'a>(
    content: &[u8],
    resources: &Resources<'a>,
    xref: &'a hayro::hayro_syntax::xref::XRef,
    origin: Affine,
    settings: &InterpreterSettings,
    pixels: &mut Pixmap,
) -> Result<bool> {
    let patterns = &resources.patterns;
    let mut compiled = HashMap::new();
    let mut names = HashSet::new();
    let mut ops = TypedIter::new(content);
    while let Some(op) = ops.next() {
        let TypedInstruction::NonStrokeColorNamed(color) = op else {
            continue;
        };
        let Some(name) = color.1 else { continue };
        if !names.insert(name.as_ref().to_vec()) {
            continue;
        }
        let cell = patterns.get::<Stream<'_>>(name.as_ref());
        if let Some(entry) = cell.as_ref().and_then(DeepTilingEntry::compile) {
            if let Some(key) = tiling::resolve_cell_key(patterns, name.as_ref(), xref) {
                compiled.insert(key, entry);
            }
        }
    }
    if compiled.is_empty() {
        return Ok(false);
    }
    let (w, h) = (pixels.width(), pixels.height());
    let mut device = DeepPatternDevice::new(w, h, origin, &compiled);
    crate::pdf::paint_patch(&mut device.ctx, 0., 0., pixels.clone());
    let cache = InterpreterCache::new();
    let bounds = Rect::new(0., 0., w.into(), h.into());
    let mut ctx = InterpretContext::new(origin, bounds, &cache, xref, settings.clone());
    hayro::hayro_interpret::interpret(TypedIter::new(content), resources, &mut ctx, &mut device);
    device.ctx.flush();
    if !device.used_deep_pattern || device.hit_unsupported {
        return Ok(false);
    }
    device
        .ctx
        .render(pixels, &mut hayro::vello_cpu::Resources::new());
    Ok(true)
}

pub(crate) fn to_peniko_blend(bm: BlendMode) -> PenikoBlendMode {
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
/// tiling patterns with `f64` adaptive supersampling strictly inside each
/// painted path's geometry and active clip region.
pub(crate) struct DeepPatternDevice<'d> {
    pub(crate) ctx: SettledContext,
    width: u32,
    height: u32,
    base_transform: Affine,
    deep_patterns: &'d HashMap<u128, DeepTilingEntry>,
    outline_cache: HashMap<u128, Rc<BezPath>>,
    clip_depth: usize,
    #[cfg(feature = "unicode-fallback")]
    text_clip: crate::pdf::glyph::clip::Live,
    jpx_budget: usize,
    image_tiles: Option<image::tiles::Tiles>,
    calibration: Option<image::calibrated::PageColors<'d>>,
    calibration_budget: usize,
    used_deep_pattern: bool,
    pub(crate) hit_unsupported: bool,
}

impl<'d> DeepPatternDevice<'d> {
    fn bounds(&self) -> Rect {
        Rect::new(0., 0., self.width.into(), self.height.into())
    }

    fn compiled_cell(&self, t: &TilingPattern<'_>) -> Option<&'d DeepTilingEntry> {
        if self.deep_patterns.is_empty() {
            return None;
        }
        self.deep_patterns.get(&tiling::cell_key(t))
    }

    /// A sparse tile may be the only drawing on a page. Draw that cell at
    /// device resolution instead of shrinking it to leave room in an image
    /// for a large transparent gap. Opacity applies to the cell as a whole.
    fn fill_single_cell(
        &mut self,
        path: &BezPath,
        transform: Affine,
        paint: &Paint<'_>,
        rule: FillRule,
    ) -> bool {
        let Paint::Pattern(pattern) = paint else {
            return false;
        };
        let Pattern::Tiling(t) = pattern.as_ref() else {
            return false;
        };
        let viewport = Rect::new(0., 0., self.width as f64, self.height as f64);
        let visible = transform
            .transform_rect_bbox(path.control_box())
            .intersect(viewport);
        let Some(matrix) = tiling::single_cell(t, visible) else {
            return false;
        };
        if self.compiled_cell(t).is_some() {
            return false;
        }
        self.push_clip_path(&ClipPath {
            path: transform * path,
            fill: rule,
        });
        if t.opacity < 1. {
            self.ctx.push_layer(None, None, Some(t.opacity), None, None);
        }
        let painted = t.interpret(self, matrix);
        if t.opacity < 1. {
            self.ctx.pop_layer();
        }
        self.pop_clip();
        self.hit_unsupported |= painted.is_none();
        true
    }

    /// A device over nothing, for a caller that composites the result. It
    /// draws on the calling thread.
    pub(crate) fn transparent(
        width: u16,
        height: u16,
        base_transform: Affine,
        deep_patterns: &'d HashMap<u128, DeepTilingEntry>,
    ) -> Self {
        let settings = VelloSettings {
            num_threads: 0,
            ..VelloSettings::default()
        };
        Self {
            ctx: SettledContext::new(width, height, settings),
            width: width as u32,
            height: height as u32,
            base_transform,
            deep_patterns,
            outline_cache: HashMap::new(),
            clip_depth: 0,
            #[cfg(feature = "unicode-fallback")]
            text_clip: Default::default(),
            jpx_budget: image::jpx::BUDGET,
            image_tiles: None,
            calibration: None,
            calibration_budget: 128 << 20,
            used_deep_pattern: false,
            hit_unsupported: false,
        }
    }

    fn new(
        width: u16,
        height: u16,
        base_transform: Affine,
        deep_patterns: &'d HashMap<u128, DeepTilingEntry>,
    ) -> Self {
        let mut ctx = SettledContext::new(width, height, VelloSettings::default());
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
            #[cfg(feature = "unicode-fallback")]
            text_clip: Default::default(),
            jpx_budget: image::jpx::BUDGET,
            image_tiles: None,
            calibration: None,
            calibration_budget: 128 << 20,
            used_deep_pattern: false,
            hit_unsupported: false,
        }
    }

    fn from_reusable(
        mut ctx: SettledContext,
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
            #[cfg(feature = "unicode-fallback")]
            text_clip: Default::default(),
            jpx_budget: image::jpx::BUDGET,
            image_tiles: None,
            calibration: None,
            calibration_budget: 128 << 20,
            used_deep_pattern: false,
            hit_unsupported: false,
        }
    }

    fn finish_reusable(
        mut self,
        mut res: hayro::vello_cpu::Resources,
        render: bool,
    ) -> (
        SettledContext,
        HashMap<u128, Rc<BezPath>>,
        hayro::vello_cpu::Resources,
        Option<Raster>,
    ) {
        // An abandoned page can still have batches on Vello's workers.
        // Wait before returning the context for reuse, even on refusal.
        self.ctx.flush();
        let raster = if render {
            let mut rgba = vec![0u8; (self.width as usize) * (self.height as usize) * 4];
            self.ctx.render(
                hayro::vello_cpu::PixmapMut::new(self.width as u16, self.height as u16, &mut rgba)
                    .unwrap(),
                &mut res,
            );
            Some(Raster::from_rgba(
                self.width,
                self.height,
                crate::pdf::finish_page(rgba),
            ))
        } else {
            None
        };
        (self.ctx, self.outline_cache, res, raster)
    }

    fn finish(mut self) -> Raster {
        let mut rgba = vec![0u8; (self.width as usize) * (self.height as usize) * 4];
        let mut res = hayro::vello_cpu::Resources::new();
        self.ctx.flush();
        self.ctx.render(
            hayro::vello_cpu::PixmapMut::new(self.width as u16, self.height as u16, &mut rgba)
                .unwrap(),
            &mut res,
        );
        Raster::from_rgba(self.width, self.height, crate::pdf::finish_page(rgba))
    }

    /// The stroke to draw, and the opacity to draw it with.
    ///
    /// A dash cycle too fine to resolve becomes a solid line at the pattern's
    /// average ink, as in [`paint_stroke`]: `kurbo` expands every dash into a
    /// path of its own, and a pattern can ask for more of them than there is
    /// memory.
    fn apply_stroke_props(
        stroke_props: &hayro::hayro_interpret::StrokeProps,
        transform: Affine,
    ) -> (Stroke, f32) {
        let scale = max_scale_factor(transform).max(1e-12);
        let width = if stroke_props.line_width == 0. {
            1. / scale
        } else {
            f64::from(stroke_props.line_width).abs()
        };
        let stroke = Stroke::new(width)
            .with_caps(stroke_props.line_cap)
            .with_join(stroke_props.line_join)
            .with_miter_limit(stroke_props.miter_limit as f64);
        let dashes: Vec<f64> = stroke_props.dash_array.iter().map(|&v| v as f64).collect();
        if let Some(duty) = subpixel_dash_alpha(&dashes, scale) {
            let caps = gap_cap_alpha(&dashes, stroke_props.line_cap, width);
            return (stroke, (duty + caps).min(1.) as f32);
        }
        if dashes.is_empty() {
            return (stroke, 1.);
        }
        (
            stroke.with_dashes(stroke_props.dash_offset as f64, dashes),
            1.,
        )
    }

    /// Positive widths belong to the document and retain fractional
    /// coverage. A zero width requests a one-pixel pen, even under shear
    /// or non-uniform scaling. Measure dash lengths before mapping to pixels.
    pub(crate) fn stroke_geometry<'a>(
        path: &'a BezPath,
        transform: Affine,
        props: &hayro::hayro_interpret::StrokeProps,
        bounds: Rect,
    ) -> (std::borrow::Cow<'a, BezPath>, Affine, Stroke, f32) {
        let (mut stroke, mut opacity) = Self::apply_stroke_props(props, transform);
        // Dashes far off the page are as much work as those on it.
        let mut path = std::borrow::Cow::Borrowed(path);
        if !stroke.dash_pattern.is_empty() {
            let style = GState {
                ctm: transform,
                line_width: stroke.width,
                miter_limit: stroke.miter_limit,
                dash_array: stroke.dash_pattern.to_vec(),
                ..GState::default()
            };
            let visible = work_limits::bounded_stroke(&path, &style, bounds)
                .map(|(visible, _)| visible.into_owned());
            if let Some(visible) = visible {
                path = std::borrow::Cow::Owned(visible);
            } else {
                // More than can be drawn one by one, even here.
                let cycle: f64 = stroke.dash_pattern.iter().sum();
                let ink: f64 = stroke.dash_pattern.iter().step_by(2).sum();
                opacity *= (ink / cycle) as f32;
                stroke.dash_pattern.clear();
            }
        }
        if props.line_width != 0. {
            return (path, transform, stroke, opacity);
        }
        let device_path = hairline_path(&path, transform, stroke.dash_offset, &stroke.dash_pattern);
        stroke.width = 1.;
        stroke.dash_pattern.clear();
        (
            std::borrow::Cow::Owned(device_path),
            Affine::IDENTITY,
            stroke,
            opacity,
        )
    }

    fn stroke(
        &mut self,
        path: &BezPath,
        transform: Affine,
        paint: &Paint<'_>,
        stroke_props: &hayro::hayro_interpret::StrokeProps,
    ) {
        let (shape, transform, stroke, opacity) =
            Self::stroke_geometry(path, transform, stroke_props, self.bounds());
        let path = shape.as_ref();
        let expand = stroke.width * max_scale_factor(transform) + 2.0;
        if !self.set_paint_for_path(path, transform, paint, opacity, expand) {
            return;
        }
        self.ctx.set_transform(transform);
        self.ctx.set_stroke(stroke);
        // `vello_cpu` cannot fade an image paint.
        if opacity < 1. && matches!(paint, Paint::Pattern(_)) {
            let blend = self.ctx.blend_mode();
            self.ctx
                .push_layer(None, Some(blend), Some(opacity), None, None);
            self.ctx.set_blend_mode(PenikoBlendMode::default());
            polygons::stroke(&mut self.ctx, path);
            self.ctx.set_blend_mode(blend);
            self.ctx.pop_layer();
        } else {
            polygons::stroke(&mut self.ctx, path);
        }
    }

    /// `opacity` thins a plain colour. A pattern is painted whole, and
    /// [`Self::stroke`] fades it as a layer.
    fn set_paint_for_path<'a>(
        &mut self,
        path: &BezPath,
        transform: Affine,
        paint: &Paint<'a>,
        opacity: f32,
        expand_px: f64,
    ) -> bool {
        if opacity <= 0. {
            return false;
        }
        match paint {
            Paint::Color(color) => {
                let rgba8 = color.to_rgba().to_rgba8();
                if rgba8[3] == 0 {
                    return false;
                }
                self.ctx.set_paint_transform(Affine::IDENTITY);
                self.ctx.set_paint(PaintType::Solid(
                    AlphaColor::from_rgba8(rgba8[0], rgba8[1], rgba8[2], rgba8[3])
                        .multiply_alpha(opacity),
                ));
                true
            }
            Paint::Pattern(pat) => match pat.as_ref() {
                Pattern::Tiling(t) => {
                    let Some(entry) = self.compiled_cell(t) else {
                        let Some((pix, to_pattern)) = tiling::render_cell(t, self.deep_patterns)
                        else {
                            self.hit_unsupported = true;
                            return false;
                        };
                        self.ctx
                            .set_paint_transform(transform.inverse() * t.matrix * to_pattern);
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
                    let mut bbox = transform.transform_rect_bbox(path.control_box());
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

                    let dev_to_root = entry.device_to_root(t.matrix, self.base_transform);
                    let mut pix = entry.rasterise(dev_to_root, bx0, by0, bw, bh);
                    if t.opacity < 1. {
                        pix.multiply_alpha(f64_to_u8(f64::from(t.opacity)));
                    }
                    let extend = |texture: u16, span: u32| {
                        if u32::from(texture) < span {
                            PenikoExtend::Repeat
                        } else {
                            PenikoExtend::Pad
                        }
                    };
                    let x_extend = extend(pix.width(), bw);
                    let y_extend = extend(pix.height(), bh);
                    self.used_deep_pattern = true;
                    // Map image pixel `(ix, iy)` -> device `(bx0 + ix, by0 + iy)`
                    // -> path local space via `transform.inverse()`.
                    let paint_transform =
                        transform.inverse() * Affine::translate((bx0 as f64, by0 as f64));
                    self.ctx.set_paint_transform(paint_transform);
                    self.ctx.set_paint(PaintType::Image(VelloImage {
                        image: ImageSource::Pixmap(Arc::new(pix)),
                        sampler: ImageSampler {
                            x_extend,
                            y_extend,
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
    fn draw_path(&mut self, path: &BezPath, props: DrawProps<'a>, draw_mode: &DrawMode) {
        self.hit_unsupported |= props.soft_mask.is_some() || props.blend_mode != BlendMode::Normal;
        let transform = props.transform;
        let paint = &props.paint;
        if path.elements().is_empty() {
            return;
        }
        match draw_mode {
            DrawMode::Fill(rule) => {
                if self.fill_single_cell(path, transform, paint, *rule) {
                    return;
                }
                if !self.set_paint_for_path(path, transform, paint, 1.0, 1.0) {
                    return;
                }
                self.ctx.set_transform(transform);
                self.ctx.set_fill_rule(match rule {
                    FillRule::NonZero => VelloFill::NonZero,
                    FillRule::EvenOdd => VelloFill::EvenOdd,
                });
                let solid = matches!(paint, Paint::Color(_));
                let even_odd = matches!(rule, FillRule::EvenOdd);
                if solid && path.elements().len() >= GIANT_PATH_SEGMENTS {
                    self.hit_unsupported |=
                        !crate::winding::fill(&mut self.ctx, path.iter(), transform, even_odd);
                } else if !solid || !fine_fill(&mut self.ctx, path, transform, even_odd) {
                    self.ctx.fill_path(path);
                }
            }
            DrawMode::Stroke(stroke_props) => {
                self.stroke(path, transform, paint, stroke_props);
            }
            DrawMode::Invisible => {}
            DrawMode::FillAndStroke(..) => self.hit_unsupported = true,
        }
    }

    #[cfg(feature = "unicode-fallback")]
    fn begin_marked_content(&mut self, tag: &[u8], _: Option<&Dict<'_>>) {
        self.text_clip.begin(tag);
    }
    #[cfg(feature = "unicode-fallback")]
    fn end_marked_content(&mut self) {
        self.text_clip.end();
    }

    fn push_clip_path(&mut self, clip_path: &ClipPath) {
        #[cfg(feature = "unicode-fallback")]
        let updated = self.text_clip.take();
        #[cfg(feature = "unicode-fallback")]
        let clip_path = updated.as_ref().unwrap_or(clip_path);
        self.ctx.set_transform(Affine::IDENTITY);
        self.ctx.set_fill_rule(match clip_path.fill {
            FillRule::NonZero => VelloFill::NonZero,
            FillRule::EvenOdd => VelloFill::EvenOdd,
        });
        self.ctx.push_clip_path(&clip_path.path);
        self.clip_depth += 1;
    }

    fn pop_clip(&mut self) {
        if self.clip_depth > 0 {
            self.ctx.pop_clip();
            self.clip_depth -= 1;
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

    fn draw_glyph_run(
        &mut self,
        run: &GlyphRun<'_, 'a>,
        props: DrawProps<'a>,
        draw_mode: &DrawMode,
    ) {
        #[cfg(feature = "unicode-fallback")]
        self.text_clip.glyphs(run, props.transform, draw_mode);
        // The interpreter has already advanced the text position. Running
        // an invisible Type 3 CharProc here would still paint its shapes.
        if matches!(draw_mode, DrawMode::Invisible) {
            return;
        }
        self.hit_unsupported |= props.soft_mask.is_some() || props.blend_mode != BlendMode::Normal;
        let transform = props.transform;
        let paint = &props.paint;
        let selector = crate::pdf::glyph::Selector::new(run);
        for positioned in run.glyphs() {
            let glyph_transform = positioned.transform();
            let glyph: &Glyph<'a> = positioned;

            match glyph {
                Glyph::Outline(o) => {
                    let full = transform * glyph_transform;
                    let selected = selector.select(o);
                    let id = selected.key();
                    let outline = self
                        .outline_cache
                        .entry(id)
                        .or_insert_with(|| Rc::new(selected.outline()))
                        .clone();
                    match draw_mode {
                        DrawMode::Fill(_) => {
                            if !self.set_paint_for_path(outline.as_ref(), full, paint, 1.0, 1.0) {
                                continue;
                            }
                            self.ctx.set_transform(full);
                            self.ctx.set_fill_rule(VelloFill::NonZero);
                            self.ctx.fill_path(outline.as_ref());
                        }
                        DrawMode::Stroke(stroke_props) => {
                            // The pen and its dashes are measured in user space,
                            // not in the glyph's own units.
                            let outline = glyph_transform * outline.as_ref();
                            self.stroke(&outline, transform, paint, stroke_props);
                        }
                        DrawMode::Invisible => {}
                        DrawMode::FillAndStroke(..) => self.hit_unsupported = true,
                    }
                }
                Glyph::Type3(t3) => {
                    t3.interpret(self, transform, glyph_transform, paint);
                }
            }
        }
    }

    fn draw_image(&mut self, image: InterpretImage<'a, '_>, props: ImageDrawProps<'a>) {
        if props.soft_mask.is_some() || props.blend_mode != BlendMode::Normal {
            self.hit_unsupported = true;
            return;
        }
        self.paint_image(image, props.transform, None);
    }
}

pub(crate) fn is_device_color_space(name: &Name<'_>) -> bool {
    matches!(name.as_ref(), b"DeviceRGB" | b"DeviceGray" | b"DeviceCMYK")
}

pub(crate) fn cmyk_to_rgb(c: f64, m: f64, y: f64, k: f64) -> [f64; 3] {
    // ISO 32000-1 §10.3.5 for an uncalibrated device colour. Clip
    // components before combining them so negative tints cannot erase K.
    let k = k.clamp(0.0, 1.0);
    [c, m, y].map(|ink| 1.0 - (ink.clamp(0.0, 1.0) + k).min(1.0))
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

/// The part of the graphics state that decides whether a stroke or a glyph
/// needs the ordered graphics reader.
#[derive(Clone)]
struct Pen {
    ctm: Affine,
    width: f64,
    dashes: Rc<[f64]>,
    font_size: f64,
}

impl Pen {
    fn new(ctm: Affine) -> Self {
        Self {
            ctm,
            width: 1.,
            dashes: Rc::new([]),
            font_size: 0.,
        }
    }

    // A graphics state dictionary changes only the entries it supplies
    // (§8.4.5). Both the work estimate and the renderer selection must
    // see the same width and dash array as the painter, including in Forms.
    fn apply_state(&mut self, dict: &Dict<'_>) {
        if let Some(width) = dict.get::<f64>(b"LW") {
            self.width = width;
        }
        if let Some(dash) = dict.get::<Array<'_>>(b"D") {
            let mut parts = dash.flex_iter();
            if let (Some(lengths), Some(_)) = (parts.next::<Array<'_>>(), parts.next::<f64>()) {
                self.dashes = lengths
                    .iter::<f64>()
                    .take(work_limits::MAX_DASH_STEPS + 1)
                    .collect();
            }
        }
    }
}

/// What a page holds that one of the vector fast paths is for:
/// - sub-pixel dash arrays (a cycle under `SUBPIXEL_DASH_PX`),
/// - giant filled paths (`GIANT_PATH_SEGMENTS` or more),
/// - strokes, glyphs and clips whose geometry the general renderer rounds,
/// - and the forms it invokes, for [`estimate_form_fanout`].
///
/// Plain forms are read as part of the page. Whatever the graphics reader
/// certainly declines sets `declined`, which saves drawing half of the page
/// to find out.
struct VectorScan<'a> {
    summaries: &'a mut HashMap<FormIdentity, FormSummary>,
    subpixel_dash: bool,
    font_reads: work_limits::FontReads,
    bounded: bool,
    giant_path: bool,
    needs_geometry: bool,
    paint_and_clip: bool,
    clip_count: usize,
    declined: bool,
    /// The graphics reader cannot replay colour changes inside text,
    /// text rendering modes, the double quote operator, or CMYK colours.
    /// Keep walking later forms to account for unsafe work even then.
    unsupported_paint: bool,
    /// The page's own stream holds something [`exec_fast_vector_stream`]
    /// does not draw.
    page_unsupported: bool,
    /// The forms the page's own stream invokes.
    form_names: Vec<Vec<u8>>,
    forms_left: usize,
}

impl<'a> VectorScan<'a> {
    fn new(summaries: &'a mut HashMap<FormIdentity, FormSummary>) -> Self {
        Self {
            summaries,
            subpixel_dash: false,
            font_reads: work_limits::FontReads::default(),
            bounded: false,
            giant_path: false,
            needs_geometry: false,
            paint_and_clip: false,
            clip_count: 0,
            declined: false,
            unsupported_paint: false,
            page_unsupported: false,
            form_names: Vec::new(),
            forms_left: MAX_PLAIN_FORMS,
        }
    }

    fn wants_graphics(&self) -> bool {
        !self.declined && !self.unsupported_paint && self.has_fine_geometry()
    }

    fn has_fine_geometry(&self) -> bool {
        self.needs_geometry
            || self.bounded
            || self.paint_and_clip
            || self.clip_count >= canvas::CLIP_RUN
            || self.giant_path
            || self.subpixel_dash
    }

    fn read(&mut self, ops: TypedIter<'_>, resources: &Resources<'_>, pen: Pen, depth: usize) {
        let mut ops = ops;
        let mut pen = pen;
        let mut stack = Vec::new();
        let mut in_text = false;
        let mut text_matrix = Affine::IDENTITY;
        let mut path_ops = 0usize;
        let mut contours = 0usize;
        let mut length = work_limits::Length::default();
        let mut pending_clip = false;
        let mut unsupported = false;
        // States already found to change nothing, by name.
        let mut inert: HashSet<Vec<u8>> = HashSet::new();

        while let Some(op) = ops.next() {
            if self.bounded {
                break;
            }
            if pending_clip {
                self.paint_and_clip |= !matches!(op, TypedInstruction::EndPath(_));
                pending_clip = false;
            }
            match op {
                TypedInstruction::LineCap(c) => self.needs_geometry |= c.0.as_f64() != 0.,
                TypedInstruction::LineWidth(w) => pen.width = w.0.as_f64(),
                TypedInstruction::ClipNonZero(_) | TypedInstruction::ClipEvenOdd(_) => {
                    self.clip_count += 1;
                    pending_clip = true;
                    unsupported = true;
                }
                TypedInstruction::SaveState(_) => stack.push(pen.clone()),
                TypedInstruction::RestoreState(_) => {
                    if let Some(prev) = stack.pop() {
                        pen = prev;
                    }
                }
                TypedInstruction::Transform(t) => {
                    pen.ctm *= Affine::new([
                        t.0.as_f64(),
                        t.1.as_f64(),
                        t.2.as_f64(),
                        t.3.as_f64(),
                        t.4.as_f64(),
                        t.5.as_f64(),
                    ]);
                }
                TypedInstruction::DashPattern(d) => pen.dashes = d.0.iter::<f64>().collect(),
                TypedInstruction::ClosePath(_) => length.close(),
                TypedInstruction::MoveTo(_)
                | TypedInstruction::LineTo(_)
                | TypedInstruction::CubicTo(_)
                | TypedInstruction::CubicStartTo(_)
                | TypedInstruction::CubicEndTo(_)
                | TypedInstruction::RectPath(_) => {
                    length.read(&op);
                    // The first control of v is the current point, including
                    // the point restored by closing a rectangle.
                    self.needs_geometry |= matches!(op, TypedInstruction::CubicStartTo(_));
                    contours += usize::from(matches!(
                        op,
                        TypedInstruction::MoveTo(_) | TypedInstruction::RectPath(_)
                    ));
                    path_ops += if matches!(op, TypedInstruction::RectPath(_)) {
                        4
                    } else {
                        1
                    };
                    self.giant_path |= path_ops >= GIANT_PATH_SEGMENTS;
                }
                TypedInstruction::FillPathNonZero(_)
                | TypedInstruction::FillPathNonZeroCompatibility(_)
                | TypedInstruction::FillPathEvenOdd(_)
                | TypedInstruction::EndPath(_) => {
                    self.needs_geometry |=
                        contours >= SCREEN_CONTOURS && !matches!(op, TypedInstruction::EndPath(_));
                    contours = 0;
                    path_ops = 0;
                    length = work_limits::Length::default();
                }
                TypedInstruction::StrokePath(_)
                | TypedInstruction::CloseAndStrokePath(_)
                | TypedInstruction::FillAndStrokeNonZero(_)
                | TypedInstruction::FillAndStrokeEvenOdd(_)
                | TypedInstruction::CloseFillAndStrokeNonZero(_)
                | TypedInstruction::CloseFillAndStrokeEvenOdd(_) => {
                    self.needs_geometry |= contours >= SCREEN_CONTOURS
                        && !matches!(
                            op,
                            TypedInstruction::StrokePath(_)
                                | TypedInstruction::CloseAndStrokePath(_)
                        );
                    contours = 0;
                    // The pen and dash lengths are in user space. A transform
                    // between w/d and the stroke changes both device lengths.
                    let scale = max_scale_factor(pen.ctm);
                    self.needs_geometry |= pen.width * scale < 1.;
                    if subpixel_dash_alpha(&pen.dashes, scale).is_some() {
                        self.subpixel_dash = true;
                    } else if !pen.dashes.is_empty() {
                        if matches!(
                            op,
                            TypedInstruction::CloseAndStrokePath(_)
                                | TypedInstruction::CloseFillAndStrokeNonZero(_)
                                | TypedInstruction::CloseFillAndStrokeEvenOdd(_)
                        ) {
                            length.close();
                        }
                        self.bounded = length.steps(&pen.dashes) > work_limits::MAX_DASH_STEPS;
                    }
                    path_ops = 0;
                    length = work_limits::Length::default();
                }
                TypedInstruction::XObject(x) => {
                    if depth == 0 {
                        self.form_names.push(x.0.as_ref().to_vec());
                    }
                    self.read_form(resources, x.0, &pen, depth);
                }
                TypedInstruction::SetGraphicsState(gs) => {
                    if !inert.contains(gs.0.as_ref()) {
                        let Some(dict) = resources.get_ext_g_state(gs.0) else {
                            self.declined = true;
                            continue;
                        };
                        if ext_gstate_is_inert(&dict) {
                            inert.insert(gs.0.as_ref().to_vec());
                        } else {
                            self.declined = true;
                            pen.apply_state(&dict);
                            self.bounded = pen.dashes.len() > work_limits::MAX_DASH_STEPS;
                        }
                    }
                }
                TypedInstruction::BeginMarkedContentWithProperties(bdc) => {
                    self.declined |= !is_plain_marked_content(bdc.0, bdc.1);
                }
                TypedInstruction::BeginText(_) => {
                    in_text = true;
                    text_matrix = Affine::IDENTITY;
                }
                TypedInstruction::EndText(_) => in_text = false,
                TypedInstruction::TextRenderingMode(_)
                | TypedInstruction::NonStrokeColorCmyk(_)
                | TypedInstruction::StrokeColorCmyk(_) => self.unsupported_paint = true,
                TypedInstruction::ColorSpaceNonStroke(_)
                | TypedInstruction::ColorSpaceStroke(_)
                | TypedInstruction::NonStrokeColorDeviceGray(_)
                | TypedInstruction::StrokeColorDeviceGray(_)
                | TypedInstruction::NonStrokeColorDeviceRgb(_)
                | TypedInstruction::StrokeColorDeviceRgb(_)
                | TypedInstruction::NonStrokeColor(_)
                | TypedInstruction::StrokeColor(_)
                | TypedInstruction::NonStrokeColorNamed(_)
                | TypedInstruction::StrokeColorNamed(_) => self.unsupported_paint |= in_text,
                TypedInstruction::TextFont(f) => {
                    pen.font_size = f.1.as_f64().abs();
                    self.bounded = !self.font_reads.select(resources, f.0);
                }
                TypedInstruction::SetTextMatrix(t) => {
                    text_matrix = Affine::new([
                        t.0.as_f64(),
                        t.1.as_f64(),
                        t.2.as_f64(),
                        t.3.as_f64(),
                        0.,
                        0.,
                    ]);
                }
                TypedInstruction::ShowText(_)
                | TypedInstruction::ShowTexts(_)
                | TypedInstruction::NextLineAndShowText(_)
                | TypedInstruction::ShowTextWithParameters(_) => {
                    self.unsupported_paint |=
                        matches!(op, TypedInstruction::ShowTextWithParameters(_));
                    self.needs_geometry |= pen.font_size > 0.
                        && pen.font_size * max_scale_factor(pen.ctm * text_matrix) <= 0.5;
                    unsupported = true;
                }
                TypedInstruction::Shading(_) | TypedInstruction::InlineImage(_) => {
                    unsupported = true;
                }
                _ => {}
            }
        }
        if depth == 0 {
            self.page_unsupported = unsupported;
        }
    }

    fn read_form(&mut self, resources: &Resources<'_>, name: &Name<'_>, pen: &Pen, depth: usize) {
        if self.declined {
            return;
        }
        let open = if depth < MAX_PLAIN_FORM_DEPTH && self.forms_left > 0 {
            self.forms_left -= 1;
            open_plain_form(resources, name)
        } else {
            None
        };
        let Some(open) = open else {
            self.declined = true;
            return;
        };
        // This scan considers stroke widths, dash lengths and glyph scales,
        // never absolute positions. Repeating a stamp at another translation
        // can reuse its scan. Its pixels are still drawn at each placement.
        // Without local resources /Font and /ExtGState can change per caller.
        let identity = FormIdentity::new(open.stream.dict(), resources);
        let [a, b, c, d, _, _] = pen.ctm.as_coeffs();
        let signature = [a, b, c, d, pen.width, pen.font_size];
        let eligible = pen.dashes.is_empty();
        self.font_reads.change_scope();
        if eligible {
            if let Some(scan) = self
                .summaries
                .get(&identity)
                .and_then(|s| s.scan.as_deref())
            {
                // A wrapper can invoke more forms. A scan from another
                // depth or with more work left cannot waive either limit.
                if scan.pen == signature
                    && scan.depth == depth
                    && scan.descendants <= self.forms_left
                {
                    self.forms_left -= scan.descendants;
                    self.unsupported_paint |= scan.unsupported_paint;
                    return;
                }
            }
        }
        let Some(content) = open.content() else {
            self.declined = true;
            return;
        };
        let available = self.forms_left;
        let clips = self.clip_count;
        let bytes = self.font_reads.charged_bytes();
        // Keep any unsupported paint from earlier siblings out of this result.
        let outer_paint = std::mem::take(&mut self.unsupported_paint);
        let mut inner = pen.clone();
        inner.ctm *= open.form.matrix;
        self.read(TypedIter::new(&content), &open.resources, inner, depth + 1);
        self.font_reads.change_scope();
        // A legacy Form can inherit a different /Font or /ExtGState with
        // the same /XObject dictionary. Without a slash there is no name
        // operand at all, so this scan cannot consult those dictionaries.
        // A slash in a string or comment merely prevents reuse.
        if eligible
            && !self.declined
            && !self.has_fine_geometry()
            && clips == self.clip_count
            && bytes == self.font_reads.charged_bytes()
            && (identity.inherited_objects.is_none() || !content.contains(&b'/'))
        {
            if let Some(summary) = self.summaries.get_mut(&identity) {
                summary.scan = Some(Box::new(FormScan {
                    pen: signature,
                    depth,
                    descendants: available - self.forms_left,
                    unsupported_paint: self.unsupported_paint,
                }));
            }
        }
        self.unsupported_paint |= outer_paint;
    }
}

/// Draw a page that triggers one of the vector fast paths. See [`VectorScan`].
fn try_render_fast_vector(
    page: &Page<'_>,
    base_transform: Affine,
    width: u32,
    height: u32,
    try_graphics: bool,
    settings: &InterpreterSettings,
    summaries: &mut HashMap<FormIdentity, FormSummary>,
) -> Result<Option<Raster>> {
    let mut scan = VectorScan::new(summaries);
    scan.read(
        page.typed_operations(),
        page.resources(),
        Pen::new(base_transform),
        0,
    );

    // Use one path model for compact and streamed geometry. A form or
    // extended graphics state can still require the interpreter below.
    if try_graphics && scan.wants_graphics() {
        if let Some(raster) =
            graphics::render(page, base_transform, (width, height), None, settings, false)?
        {
            return Ok(Some(raster));
        }
    }

    // Do not retry an unsafe expansion on an interpreter without a bound.
    if scan.bounded {
        return Err(ReaderError::Pdf(
            "font lookup or dashed stroke exceeds safe work limit".into(),
        ));
    }

    // The recursive interpreter is only for large graphs of forms. A
    // declined graphics page may depend on an optional layer, an annotation
    // or a graphics state which that interpreter does not implement either.
    if scan.page_unsupported
        || scan.form_names.is_empty()
        || crate::pdf::annotations::needs_ordered_appearances(page)
        || crate::pdf::normal_appearances(page).next().is_some()
        || estimate_form_fanout(page.resources(), &scan.form_names, scan.summaries) <= 20_000
    {
        return Ok(None);
    }

    // Thousands of stamps are still a page to read in order. Only a graph
    // too large for that needs the reader below, which leaves out what is
    // too small to see.
    if let Some(raster) =
        graphics::render(page, base_transform, (width, height), None, settings, true)?
    {
        return Ok(Some(raster));
    }

    let w_u16 = u16::try_from(width).map_err(|_| ReaderError::Other("width > u16".into()))?;
    let h_u16 = u16::try_from(height).map_err(|_| ReaderError::Other("height > u16".into()))?;

    let mut ctx = SettledContext::new(w_u16, h_u16, VelloSettings::default());
    // Opaque white page background (or transparent if a shading fills beneath).
    ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(255, 255, 255, 255)));
    ctx.fill_rect(&Rect::new(0.0, 0.0, width as f64, height as f64));

    let mut declined = false;
    let mut form_cache = HashMap::new();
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
        &mut declined,
        &mut form_cache,
        viewport,
        0,
    );
    // The scan above read the page's own stream. What its forms hold is only
    // known once they have been walked. Settle queued work on both exits.
    ctx.flush();
    if declined {
        return Ok(None);
    }

    let mut pixmap = Pixmap::new(w_u16, h_u16);
    let mut vello_res = hayro::vello_cpu::Resources::new();
    ctx.render(&mut pixmap, &mut vello_res);

    let rgba = crate::pdf::opaque_pixmap_to_rgba(&pixmap);
    Ok(Some(Raster::from_rgba(width, height, rgba)))
}

fn estimate_form_fanout(
    resources: &Resources<'_>,
    names: &[Vec<u8>],
    summaries: &HashMap<FormIdentity, FormSummary>,
) -> u64 {
    let mut memo = HashMap::new();
    let mut total = 0u64;
    for name in names {
        // The resource walk already counted each top-level Form at
        // depth zero. Charge every invocation, including repeated names.
        let nodes = resources
            .get_x_object(&Name::new_unescaped(name))
            .and_then(|s| summaries.get(&FormIdentity::new(s.dict(), resources)))
            .map(|summary| summary.expanded_nodes)
            .unwrap_or_else(|| count_form_nodes(resources, name, 0, &mut memo));
        total = total.saturating_add(nodes);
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
    memo: &mut HashMap<(FormIdentity, usize), u64>,
) -> u64 {
    if depth > 32 {
        return 1;
    }
    // Dictionary keys and typed operands are already unescaped.
    let Some(stream) = resources.get_x_object(&Name::new_unescaped(name)) else {
        return 1;
    };
    let dict = stream.dict();
    let key = (FormIdentity::new(dict, resources), depth);
    if let Some(&v) = memo.get(&key) {
        return v;
    }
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
        .map(Resources::new)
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
    declined: &mut bool,
    form_cache: &mut HashMap<usize, Rc<[u8]>>,
    viewport: Rect,
    depth: usize,
) {
    if depth > 32 || *declined {
        *declined = true;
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
                let Some(dict) = resources.get_ext_g_state(gs.0) else {
                    *declined = true;
                    return;
                };
                // Hand unmodelled settings (e.g. a dash or cap) back
                // rather than applying just the width from a state.
                // A state that is inert throughout still resets the alphas.
                if !ext_gstate_is_inert(&dict)
                    && dict.keys().any(|k| {
                        !matches!(
                            k.as_ref(),
                            b"Type" | b"ca" | b"CA" | b"LW" | b"SMask" | b"BM"
                        )
                    })
                {
                    *declined = true;
                    return;
                }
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
            // A marked-content property can hide an optional layer.
            TypedInstruction::BeginMarkedContentWithProperties(bdc)
                if is_plain_marked_content(bdc.0, bdc.1) => {}
            TypedInstruction::BeginMarkedContentWithProperties(_)
            | TypedInstruction::Shading(_)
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
                state.stroke_rgb =
                    cmyk_to_rgb(c.0.as_f64(), c.1.as_f64(), c.2.as_f64(), c.3.as_f64())
                        .map(|v| v as f32);
            }
            TypedInstruction::NonStrokeColorCmyk(c) => {
                state.fill_rgb =
                    cmyk_to_rgb(c.0.as_f64(), c.1.as_f64(), c.2.as_f64(), c.3.as_f64())
                        .map(|v| v as f32);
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
                let (x, y) = (r.0.as_f64(), r.1.as_f64());
                let (w, h) = (r.2.as_f64(), r.3.as_f64());
                // Normalizing the rectangle would change its winding.
                start_pt = Point::new(x, y);
                cur_pt = start_pt;
                path.move_to(start_pt);
                path.line_to((x + w, y));
                path.line_to((x + w, y + h));
                path.line_to((x, y + h));
                path.close_path();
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
                paint_fill(ctx, state, &path, seg_count, false, declined);
                path.truncate(0);
                seg_count = 0;
            }
            TypedInstruction::FillPathEvenOdd(_) => {
                paint_fill(ctx, state, &path, seg_count, true, declined);
                path.truncate(0);
                seg_count = 0;
            }
            TypedInstruction::FillAndStrokeNonZero(_) => {
                paint_fill(ctx, state, &path, seg_count, false, declined);
                paint_stroke(ctx, state, &path);
                path.truncate(0);
                seg_count = 0;
            }
            TypedInstruction::FillAndStrokeEvenOdd(_) => {
                paint_fill(ctx, state, &path, seg_count, true, declined);
                paint_stroke(ctx, state, &path);
                path.truncate(0);
                seg_count = 0;
            }
            TypedInstruction::CloseFillAndStrokeNonZero(_) => {
                path.close_path();
                paint_fill(ctx, state, &path, seg_count, false, declined);
                paint_stroke(ctx, state, &path);
                path.truncate(0);
                seg_count = 0;
            }
            TypedInstruction::CloseFillAndStrokeEvenOdd(_) => {
                path.close_path();
                paint_fill(ctx, state, &path, seg_count, true, declined);
                paint_stroke(ctx, state, &path);
                path.truncate(0);
                seg_count = 0;
            }
            TypedInstruction::EndPath(_) => {
                path.truncate(0);
                seg_count = 0;
            }
            TypedInstruction::XObject(x) => {
                let Some(xstream) = resources.get_x_object(x.0) else {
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
                let mut clipped = false;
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
                    // What it draws beyond its box does not show (§8.10.2).
                    let mut outline = BezPath::new();
                    outline.move_to(corners[0]);
                    corners[1..].iter().for_each(|&p| outline.line_to(p));
                    outline.close_path();
                    ctx.reset_transform();
                    ctx.set_fill_rule(VelloFill::NonZero);
                    ctx.push_clip_path(&outline);
                    clipped = true;
                }

                // Only the decoded bytes are cached. Resolve their names
                // in this invocation's resources every time.
                let cache_key = dict.data().as_ptr() as usize;
                let decoded = if let Some(cached) = form_cache.get(&cache_key) {
                    Rc::clone(cached)
                } else {
                    let Ok(bytes) = xstream.decoded() else {
                        *declined = true;
                        return;
                    };
                    let owned: Rc<[u8]> = Rc::from(bytes);
                    form_cache.insert(cache_key, Rc::clone(&owned));
                    owned
                };
                let child_res = dict
                    .get::<Dict<'a>>(keys::RESOURCES)
                    .map(Resources::new)
                    .unwrap_or_else(|| resources.clone());

                let saved = state.clone();
                state.ctm = next_ctm;
                exec_fast_vector_stream(
                    &decoded,
                    &child_res,
                    state,
                    gstack,
                    ctx,
                    declined,
                    form_cache,
                    viewport,
                    depth + 1,
                );
                if clipped {
                    ctx.pop_clip();
                }
                *state = saved;
            }
            _ => {}
        }
    }
}

fn hairline_path(path: &BezPath, transform: Affine, offset: f64, dashes: &[f64]) -> BezPath {
    if dashes.is_empty() {
        transform * path
    } else {
        hayro::vello_cpu::kurbo::dash(path.iter(), offset, dashes)
            .map(|el| transform * el)
            .collect()
    }
}

fn paint_stroke(ctx: &mut RenderContext, state: &GState, path: &BezPath) {
    if path.elements().is_empty() {
        return;
    }
    let scale = max_scale_factor(state.ctm);
    let mut alpha = state.stroke_alpha;
    let mut dash_pattern: Vec<f64> = state.dash_array.clone();

    if let Some(duty) = forms::subpixel_dash_alpha(&dash_pattern, scale) {
        // A hairline is one device pixel wide, whatever its user space is.
        let width = if state.line_width == 0. {
            1. / scale.max(1e-9)
        } else {
            state.line_width
        };
        let caps = forms::gap_cap_alpha(&dash_pattern, state.line_cap, width);
        alpha *= (duty + caps).min(1.) as f32;
        dash_pattern.clear();
    }

    if alpha <= 0.0 {
        return;
    }

    let [r, g, b] = state.stroke_rgb;
    ctx.set_paint(PaintType::Solid(AlphaColor::new([r, g, b, alpha])));
    // A hairline has device-space width even under skew or unequal axis
    // scales. Dash distances, including the phase, remain in user space.
    let device_path;
    let hairline = state.line_width == 0.;
    let path = if hairline {
        ctx.reset_transform();
        device_path = hairline_path(path, state.ctm, state.dash_offset, &dash_pattern);
        dash_pattern.clear();
        &device_path
    } else {
        ctx.set_transform(state.ctm);
        path
    };
    let stroke = Stroke {
        width: if hairline { 1. } else { state.line_width },
        join: state.line_join,
        miter_limit: state.miter_limit,
        start_cap: state.line_cap,
        end_cap: state.line_cap,
        dash_pattern: dash_pattern.into(),
        dash_offset: state.dash_offset,
    };
    ctx.set_stroke(stroke);
    polygons::stroke(ctx, path);
}

fn set_fill_paint(ctx: &mut RenderContext, state: &GState, even_odd: bool) {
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
}

// A pixel can contain several disjoint contours of either orientation.
// Averaging their signed area before applying the fill rule loses gaps
// and can cancel all ink. Use the same point-wise winding as for large
// paths if the result fits the space already charged for the geometry.
fn fine_fill(ctx: &mut RenderContext, path: &BezPath, transform: Affine, even_odd: bool) -> bool {
    path.elements().len() >= 3 * SCREEN_CONTOURS
        && fine_contours(path.iter(), transform)
        && crate::winding::bounded_fill(
            ctx,
            path.iter(),
            transform,
            even_odd,
            size_of_val(path.elements()),
        )
}

fn fine_contours(path: impl Iterator<Item = PathEl>, transform: Affine) -> bool {
    let mut thin = 0;
    let mut last = Point::ZERO;
    let mut first = Point::ZERO;
    let mut counted = false;
    for el in path {
        match transform * el {
            PathEl::MoveTo(p) => {
                counted = false;
                first = p;
                last = p;
            }
            PathEl::QuadTo(_, p) | PathEl::CurveTo(_, _, p) => last = p,
            op => {
                let p = if let PathEl::LineTo(p) = op { p } else { first };
                if !counted && p != last && (p - last).hypot2() < 1. {
                    thin += 1;
                    if thin == SCREEN_CONTOURS {
                        return true;
                    }
                    counted = true;
                }
                last = p;
            }
        }
    }
    false
}

fn paint_fill(
    ctx: &mut RenderContext,
    state: &GState,
    path: &BezPath,
    seg_count: usize,
    even_odd: bool,
    declined: &mut bool,
) {
    if path.is_empty() || state.fill_alpha <= 0.0 {
        return;
    }

    set_fill_paint(ctx, state, even_odd);
    if seg_count >= GIANT_PATH_SEGMENTS {
        *declined |= !crate::winding::fill(ctx, path.iter(), state.ctm, even_odd);
    } else if !fine_fill(ctx, path, state.ctm, even_odd) {
        ctx.fill_path(path);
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
                if let Some(Object::Dict(d)) = page.resources().get_shading(sh.0) {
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
            TypedInstruction::SetGraphicsState(gs) => {
                has_dash |= page
                    .resources()
                    .get_ext_g_state(gs.0)
                    .is_some_and(|dict| dict.contains_key(b"D"));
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
        if page_needs_geometry_device(page, base) {
            return true;
        }
    }
    if has_pattern {
        let mut iter2 = page.typed_operations();
        while let Some(op) = iter2.next() {
            if let TypedInstruction::NonStrokeColorNamed(n) = op {
                if let Some(pat_name) = n.1 {
                    if let Some(Object::Stream(stream)) = page.resources().get_pattern(pat_name) {
                        if tiling::nested(stream.dict()) {
                            return true;
                        }
                    }
                }
            }
        }
    }
    if !form_names.is_empty()
        && estimate_form_fanout(page.resources(), &form_names, &HashMap::new()) > 20_000
    {
        return true;
    }
    false
}

/// Check group and layer Forms too. Fine fills, dashes and broad strokes
/// require the same geometry device at every raster size.
fn page_needs_geometry_device(page: &Page<'_>, base: Affine) -> bool {
    page.page_stream().is_some_and(|stream| {
        let mut forms_left = MAX_PLAIN_FORMS;
        needs_geometry_device(stream, page.resources(), Pen::new(base), 0, &mut forms_left)
    })
}

fn needs_geometry_device(
    stream: &[u8],
    resources: &Resources<'_>,
    pen: Pen,
    depth: usize,
    forms_left: &mut usize,
) -> bool {
    // Reject pages without strokes, compound screens, or a possible Form call.
    // String data can cause a false positive, never a paint decision.
    if !memchr::memchr3_iter(b'S', b's', b'D', stream)
        .chain(memchr::memchr2_iter(b'b', b'B', stream))
        .any(|i| {
            let len = match (stream[i], stream.get(i + 1)) {
                (b'B' | b'b', Some(b'*')) | (b'D', Some(b'o')) => 2,
                (b'D', _) => return false,
                _ => 1,
            };
            stream
                .get(i + len)
                .is_none_or(|b| *b <= b' ' || b"()<>[]{}/%".contains(b))
        })
        && memchr::memchr2_iter(b'm', b'r', stream)
            .nth(SCREEN_CONTOURS - 1)
            .is_none()
    {
        return false;
    }
    let mut length = work_limits::Length::default();
    let mut pen = pen;
    let mut stack = Vec::new();
    let mut ops = TypedIter::new(stream);
    while let Some(op) = ops.next() {
        match op {
            TypedInstruction::SaveState(_) => stack.push(pen.clone()),
            TypedInstruction::RestoreState(_) => {
                if let Some(prev) = stack.pop() {
                    pen = prev;
                }
            }
            TypedInstruction::Transform(t) => {
                pen.ctm *= Affine::new([
                    t.0.as_f64(),
                    t.1.as_f64(),
                    t.2.as_f64(),
                    t.3.as_f64(),
                    t.4.as_f64(),
                    t.5.as_f64(),
                ]);
            }
            TypedInstruction::LineWidth(w) => pen.width = w.0.as_f64(),
            TypedInstruction::SetGraphicsState(gs) => {
                if let Some(dict) = resources.get_ext_g_state(gs.0) {
                    pen.apply_state(&dict);
                }
            }
            TypedInstruction::ClosePath(_) => length.close(),
            TypedInstruction::MoveTo(_)
            | TypedInstruction::LineTo(_)
            | TypedInstruction::RectPath(_)
            | TypedInstruction::CubicTo(_)
            | TypedInstruction::CubicEndTo(_)
            | TypedInstruction::CubicStartTo(_) => length.read(&op),
            TypedInstruction::FillPathNonZero(_)
            | TypedInstruction::FillPathNonZeroCompatibility(_)
            | TypedInstruction::FillPathEvenOdd(_)
            | TypedInstruction::EndPath(_) => {
                if !matches!(op, TypedInstruction::EndPath(_)) && length.many_contours() {
                    return true;
                }
                length = work_limits::Length::default();
            }
            TypedInstruction::DashPattern(d) => pen.dashes = d.0.iter::<f64>().collect(),
            TypedInstruction::StrokePath(_)
            | TypedInstruction::CloseAndStrokePath(_)
            | TypedInstruction::FillAndStrokeNonZero(_)
            | TypedInstruction::FillAndStrokeEvenOdd(_)
            | TypedInstruction::CloseFillAndStrokeNonZero(_)
            | TypedInstruction::CloseFillAndStrokeEvenOdd(_) => {
                let close = matches!(
                    op,
                    TypedInstruction::CloseAndStrokePath(_)
                        | TypedInstruction::CloseFillAndStrokeNonZero(_)
                        | TypedInstruction::CloseFillAndStrokeEvenOdd(_)
                );
                if subpixel_dash_alpha(&pen.dashes, max_scale_factor(pen.ctm)).is_some()
                    || (pen.dashes.is_empty() && length.broad(pen.width, close))
                    || length.steps(&pen.dashes) > work_limits::MAX_DASH_STEPS
                    || (length.many_contours()
                        && !matches!(
                            op,
                            TypedInstruction::StrokePath(_)
                                | TypedInstruction::CloseAndStrokePath(_)
                        ))
                {
                    return true;
                }
                length = work_limits::Length::default();
            }
            TypedInstruction::XObject(x) if depth < MAX_PLAIN_FORM_DEPTH && *forms_left > 0 => {
                let Some(form) = resources.get_x_object(x.0) else {
                    continue;
                };
                let dict = form.dict();
                if dict.get::<Name<'_>>(keys::SUBTYPE).as_deref() != Some(b"Form") {
                    continue;
                }
                *forms_left -= 1;
                let Ok(content) = form.decoded() else {
                    continue;
                };
                let mut inner = pen.clone();
                if let Some(matrix) = dict.get::<[f64; 6]>(keys::MATRIX) {
                    inner.ctm *= Affine::new(matrix);
                }
                let own = dict.get::<Dict<'_>>(keys::RESOURCES).unwrap_or_default();
                let child = Resources::new(own);
                if needs_geometry_device(&content, &child, inner, depth + 1, forms_left) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Minimum decoded content length for the large-page graphics reader.
const MASSIVE_STREAM_BYTES: usize = 32 * 1024 * 1024;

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
    // Check the length once per operand, not once per digit. Both
    // accumulators are discarded on the long-number path, so wrapping
    // never changes a coordinate that reaches the renderer.
    let integer_start = i;
    let mut int_part: u64 = 0;
    while i < n {
        let d = buf[i].wrapping_sub(b'0');
        if d >= 10 {
            break;
        }
        int_part = int_part.wrapping_mul(10).wrapping_add(u64::from(d));
        i += 1;
    }
    let digits = i - integer_start;
    let mut frac: u64 = 0;
    let mut fdigits = 0;
    if i < n && buf[i] == b'.' {
        i += 1;
        let fraction_start = i;
        while i < n {
            let d = buf[i].wrapping_sub(b'0');
            if d >= 10 {
                break;
            }
            frac = frac.wrapping_mul(10).wrapping_add(u64::from(d));
            i += 1;
        }
        fdigits = i - fraction_start;
    }
    let numeric_end = i;
    while i < n
        && buf[i] > b' '
        && !matches!(
            buf[i],
            b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'/' | b'%'
        )
    {
        i += 1;
    }
    *pos = i;
    if digits > 17 || fdigits >= POW10_INV.len() || i != numeric_end {
        return std::str::from_utf8(&buf[start..i])
            .ok()?
            .parse::<f64>()
            .ok();
    }
    if digits == 0 && fdigits == 0 {
        return None;
    }
    let mut val = int_part as f64;
    if fdigits != 0 {
        val += (frac as f64) * POW10_INV[fdigits];
    }
    Some(if neg { -val } else { val })
}

#[test]
fn decimal_scanner_preserves_long_coordinates_and_token_boundaries() {
    for token in [
        "+.125",
        "-0.",
        "99999999999999999",
        "-184467440737095516160000000000.5",
        ".00000000000000000000000000000001",
        "0.01234567890123456789",
    ] {
        let data = format!("x{token}/Next");
        let mut at = 1;
        let value = scan_parse_f64(data.as_bytes(), &mut at).unwrap();
        assert_eq!(value.to_bits(), token.parse::<f64>().unwrap().to_bits());
        assert_eq!(&data[at..], "/Next");
    }
    for token in [".", "-.", "+", "1.2.3", ".00000000000000001bad"] {
        assert!(fast_parse_f64(token.as_bytes()).is_none());
    }
}

#[inline(always)]
fn fast_parse_f64(bytes: &[u8]) -> Option<f64> {
    let mut i = 0usize;
    let v = scan_parse_f64(bytes, &mut i)?;
    (i == bytes.len()).then_some(v)
}

/// PDFs written by hand, for the tests of this crate.
#[cfg(test)]
pub(crate) mod test_pdf {
    pub(crate) fn stream(entries: &str, data: &str) -> String {
        format!(
            "<< {entries} /Length {} >>\nstream\n{data}\nendstream",
            data.len()
        )
    }

    /// Objects 1 onwards, of which the first is the catalogue.
    pub(crate) fn document(objects: &[String]) -> Vec<u8> {
        let mut out = "%PDF-1.7\n".to_owned();
        let mut xref = format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1);
        for (i, object) in objects.iter().enumerate() {
            xref += &format!("{:010} 00000 n \n", out.len());
            out += &format!("{} 0 obj\n{object}\nendobj\n", i + 1);
        }
        let start = out.len();
        out += &xref;
        out += &format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n",
            objects.len() + 1
        );
        out.into_bytes()
    }

    /// A 100 by 100 page: objects 1 to 4, then `extra`.
    pub(crate) fn page(resources: &str, content: &str, extra: &[String]) -> Vec<u8> {
        let mut objects = vec![
            "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".to_owned(),
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
                 /Resources << {resources} >> >>"
            ),
            stream("", content),
        ];
        objects.extend_from_slice(extra);
        document(&objects)
    }
}

#[cfg(test)]
mod plain_form_tests {
    use super::test_pdf::{page, stream};
    use super::*;
    use hayro::hayro_interpret::StrokeProps;

    fn draw(pdf: Vec<u8>) -> (Raster, Option<RenderPath>) {
        let doc = FastPdf::open(pdf).unwrap();
        let mut session = FastSessionCache::new();
        let raster = doc.render_fit_with_session(0, 100, &mut session).unwrap();
        (raster, session.last_path())
    }

    fn pixel(raster: &Raster, x: u32, y_down: u32) -> [u8; 3] {
        let i = ((y_down * raster.width + x) * 4) as usize;
        raster.rgba[i..i + 3].try_into().unwrap()
    }

    #[track_caller]
    fn assert_near(actual: [u8; 3], expected: [u8; 3]) {
        let near = actual
            .iter()
            .zip(expected)
            .all(|(&a, e)| a.abs_diff(e) <= 1);
        assert!(near, "{actual:?} is not {expected:?}");
    }

    fn dashed(dashes: &[f32], cap: hayro::vello_cpu::kurbo::Cap) -> StrokeProps {
        StrokeProps {
            line_width: 2.,
            line_cap: cap,
            dash_array: dashes.iter().copied().collect(),
            ..StrokeProps::default()
        }
    }

    #[test]
    fn the_device_never_expands_a_dash_it_cannot_resolve() {
        use hayro::vello_cpu::kurbo::Cap;
        for (dashes, cap, ink) in [
            (&[1e-12, 3e-12][..], Cap::Butt, 0.25),
            (&[1e-12], Cap::Butt, 0.5),
            // The caps are wider than the gap, and close it.
            (&[1e-12, 3e-12], Cap::Square, 1.),
        ] {
            let props = dashed(dashes, cap);
            let (stroke, opacity) = DeepPatternDevice::apply_stroke_props(&props, Affine::IDENTITY);
            assert!(stroke.dash_pattern.is_empty());
            assert!((opacity - ink).abs() < 1e-6, "{opacity} is not {ink}");
        }
        // Half a pixel on and half a pixel off is a cycle of a whole one.
        let props = dashed(&[0.5], Cap::Butt);
        let (stroke, opacity) = DeepPatternDevice::apply_stroke_props(&props, Affine::IDENTITY);
        assert_eq!((stroke.dash_pattern.len(), opacity), (1, 1.));
    }

    #[test]
    fn fine_dashes_beside_translucent_paint_stay_off_hayro() {
        // The alpha keeps the page from the graphics reader, and its size
        // would normally send it to `hayro::render`.
        let form = stream(
            "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency >>",
            "[.0001] 0 d 20 w 1 0 0 RG 0 50 m 100 50 l S",
        );
        let (raster, path) = draw(page(
            "/ExtGState << /G << /ca .5 >> >> /XObject << /F 5 0 R >>",
            "q /G gs 0 0 1 rg 0 0 100 20 re f Q /F Do",
            &[form],
        ));
        assert_eq!(path, Some(RenderPath::Device));
        assert_near(pixel(&raster, 50, 50), [255, 128, 128]);
        assert_near(pixel(&raster, 50, 90), [128, 128, 255]);
    }

    #[test]
    fn a_pattern_fades_with_the_ink_of_its_dashes() {
        let tile = stream(
            "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 10 10] \
             /XStep 10 /YStep 10 /Resources << >>",
            "1 0 0 rg 0 0 10 10 re f",
        );
        let (raster, path) = draw(page(
            "/Pattern << /P 5 0 R >>",
            "/Pattern CS /P SCN [.0001] 0 d 20 w 0 50 m 100 50 l S",
            &[tile],
        ));
        assert_eq!(path, Some(RenderPath::Device));
        assert_near(pixel(&raster, 50, 50), [255, 128, 128]);
    }

    const PS_RESOURCES: &str = "/ExtGState << /N << /OP true /op true /OPM 1 /ca 1 >> \
         /Faint << /ca .5 >> >> /Shading << /S << /ShadingType 1 /ColorSpace /DeviceRGB \
         /Domain [0 100 0 100] /Function 5 0 R >> >> /XObject << /A 6 0 R /B 7 0 R >>";

    /// `A` invokes `B`, which paints the shading.
    fn wrapped(content: &str, a: &str, b: &str, inner: &str) -> (Raster, Option<RenderPath>) {
        let function = stream(
            "/FunctionType 4 /Domain [0 100 0 100] /Range [0 1 0 1 0 1]",
            "{ 100 div exch 100 div exch 2 copy mul }",
        );
        let form = "/Type /XObject /Subtype /Form";
        draw(page(
            PS_RESOURCES,
            content,
            &[
                function,
                stream(&format!("{form} {a}"), "q /B Do Q"),
                stream(&format!("{form} {b}"), inner),
            ],
        ))
    }

    #[test]
    fn shading_functions_have_to_cover_the_domain_and_all_components() {
        let scalar = stream("/FunctionType 4 /Domain [0 1 0 1] /Range [0 1]", "{ pop }");
        let smaller = stream("/FunctionType 4 /Domain [0 .5 0 1] /Range [0 1]", "{ pop }");
        let missing = stream("/FunctionType 4 /Domain [0 1 0 1]", "{ pop }");
        let rgb = stream(
            "/FunctionType 4 /Domain [-1 2 -1 2] /Range [0 1 0 1 0 1]",
            "{ .25 }",
        );
        for (spec, valid) in [
            ("5 0 R", true),
            ("[6 0 R 6 0 R 6 0 R]", true),
            ("6 0 R", false),
            ("[6 0 R 6 0 R 7 0 R]", false),
            ("[6 0 R 6 0 R 8 0 R]", false),
            ("[6 0 R 6 0 R]", false),
            ("[6 0 R 6 0 R 6 0 R 6 0 R]", false),
            ("[5 0 R]", false),
            ("[6 0 R 5 0 R 6 0 R]", false),
        ] {
            let resources = format!(
                "/Shading << /S << /ShadingType 1 /ColorSpace /DeviceRGB \
                 /Matrix [100 0 0 100 0 0] /Function {spec} >> >>"
            );
            let doc = FastPdf::open(page(
                &resources,
                "/S sh",
                &[
                    rgb.clone(),
                    scalar.clone(),
                    smaller.clone(),
                    missing.clone(),
                ],
            ))
            .unwrap();
            let p = &doc.pdf().pages()[0];
            let parsed =
                parse_ps_shading(p.resources(), &Name::new_unescaped(b"S"), Affine::IDENTITY)
                    .unwrap();
            assert_eq!(parsed.is_some(), valid, "{spec}");
        }
    }

    #[test]
    fn a_calculator_shading_preserves_boolean_types_across_branches() {
        // An integer channel mask and a condition can have the same value.
        // In the left half, 0 not yields -1. On the right, false not is true.
        let f = stream(
            "/FunctionType 4 /Domain [0 100 0 100] /Range [0 1 0 1 0 1]",
            "{ pop 50 lt { 0 } { false } ifelse not true eq \
              { 1 0 0 } { 0 1 0 } ifelse }",
        );
        let (raster, path) = draw(page(PS_RESOURCES, "/S sh", &[f]));
        assert_eq!(path, Some(RenderPath::PsShading));
        assert_eq!(pixel(&raster, 49, 50), [0, 255, 0]);
        assert_eq!(pixel(&raster, 50, 50), [255, 0, 0]);
    }

    #[test]
    fn device_cmyk_combines_black_before_complementing_each_component() {
        let (raster, path) = draw(page(
            "/Shading << /S << /ShadingType 1 /ColorSpace /DeviceCMYK \
              /Matrix [100 0 % scale\n 0 100 0 0] /Function 5 0 R >> >>",
            "/S sh",
            &[stream(
                "/FunctionType 4 /Domain [0 1 0 1] /Range [-1 1 0 1 0 1 0 2]",
                "{ pop pop -.5 .25 .9 .25 }",
            )],
        ));
        assert_eq!(path, Some(RenderPath::PsShading));
        assert_near(pixel(&raster, 50, 50), [191, 128, 0]);
        assert_eq!(cmyk_to_rgb(0., 0.25, 0.75, 0.25), [0.75, 0.5, 0.]);
    }

    #[test]
    fn a_shading_is_found_inside_plain_forms() {
        let whole = "/BBox [0 0 100 100]";
        let (bare, path) = wrapped("/S sh", whole, whole, "");
        assert_eq!(path, Some(RenderPath::PsShading));
        // `A` halves and `B` doubles, about the centre.
        let half = "/Matrix [.5 0 0 .5 25 25] /BBox [-50 -50 150 150]";
        let double = "/Matrix [2 0 0 2 -50 -50] /BBox [0 0 100 100]";
        let inner = "/N gs /Perceptual ri /Span << /MCID 0 >> BDC /T BMC q /S sh Q EMC EMC";
        for (a, b) in [(whole, whole), (half, double)] {
            let (raster, path) = wrapped("/N gs q /A Do Q", a, b, inner);
            assert_eq!(path, Some(RenderPath::PsShading));
            assert_eq!(raster.rgba, bare.rgba);
        }
    }

    #[test]
    fn a_form_that_does_more_than_place_a_shading_is_declined() {
        let whole = "/BBox [0 0 100 100]";
        // A rotated box whose bounds cover the page but whose corners do not.
        let turned = "/Matrix [.7071 .7071 -.7071 .7071 50 -20.71] /BBox [0 0 100 100]";
        for (content, a, inner) in [
            ("/A Do", "/BBox [0 0 100 60]", "/S sh"),
            ("/A Do", turned, "/S sh"),
            (
                "/A Do",
                "/BBox [0 0 100 100] /Group << /S /Transparency >>",
                "/S sh",
            ),
            ("/A Do", whole, "/Faint gs /S sh"),
            ("/A Do", whole, "/OC /Layer BDC /S sh EMC"),
            ("/A Do", whole, "/Span /Layer BDC /S sh EMC"),
            ("/A Do", whole, "/S sh 0 0 10 10 re f"),
            ("/A Do 0 0 10 10 re f", whole, "/S sh"),
        ] {
            let (_, path) = wrapped(content, a, whole, inner);
            assert_ne!(path, Some(RenderPath::PsShading), "{content} {a} {inner}");
        }
    }

    fn preflight<'a>(
        page: &Page<'_>,
        summaries: &'a mut HashMap<FormIdentity, FormSummary>,
    ) -> VectorScan<'a> {
        let rd = page.raw().get::<Dict<'_>>(keys::RESOURCES).unwrap();
        inspect_page_xobjects_cached(page, &rd, page.resources(), summaries, None);
        let mut scan = VectorScan::new(summaries);
        let pen = Pen::new(Affine::IDENTITY);
        scan.read(page.typed_operations(), page.resources(), pen, 0);
        scan
    }

    fn scan(resources: &str, content: &str, extra: &[String]) -> (bool, bool) {
        let doc = FastPdf::open(page(resources, content, extra)).unwrap();
        let page = &doc.pdf().pages()[0];
        let mut summaries = HashMap::new();
        let scan = preflight(page, &mut summaries);
        let dash = page_needs_geometry_device(page, Affine::IDENTITY);
        (scan.wants_graphics(), dash)
    }

    #[test]
    fn a_reused_form_is_scanned_with_the_current_pen() {
        let form = "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << >>";
        for (content, drawing) in [
            ("2 w /F Do .1 w /F Do", "0 0 m 8 8 l S"),
            ("2 w /F Do .1 0 0 .1 0 0 cm /F Do", "0 0 m 8 8 l S"),
            ("2 w /F Do [.1 .1] 0 d /F Do", "0 0 m 8 8 l S"),
            ("BT /A 11 Tf ET /F Do BT /A .1 Tf ET /F Do", "BT (M) Tj ET"),
        ] {
            let (graphics, _) = scan("/XObject << /F 5 0 R >>", content, &[stream(form, drawing)]);
            assert!(graphics, "{content}");
        }
    }

    #[test]
    fn compact_subpixel_contours_preserve_gaps_of_either_orientation() {
        // Each screen covers one quarter of the paper. Their intersection
        // (1/16) is removed for opposite winding and for even-odd fills.
        for (op, reversed, ink) in [("f", false, 112), ("f", true, 96), ("f*", false, 96)] {
            let mut data = String::from(".0078125 0 0 .0078125 0 0 cm ");
            for i in 0..512 {
                let pos = i * 4;
                data += &format!("{pos} 0 1 2048 re ");
                let (x, w) = if reversed { (2048, -2048) } else { (0, 2048) };
                data += &format!("{x} {pos} {w} 1 re ");
            }
            data += op;
            let (image, _) = draw(page("", &data, &[]));
            for row in image.rgba.chunks_exact(400).skip(84) {
                assert!(
                    row[..64]
                        .chunks_exact(4)
                        .all(|p| p[0].abs_diff(255 - ink) <= 1),
                    "{op} {reversed} got gray {}",
                    row[0]
                );
                assert_eq!(row[64], 255);
            }
        }
    }

    #[test]
    fn a_small_print_screen_survives_large_page_margins() {
        // Sixteen device pixels square on a much larger page. Clip the
        // outer columns, then paint a mark outside the restored clip.
        let mut art = String::from(
            ".5 g 0 0 100 100 re f q /Ink gs 0 0 1 rg 20.4 40 .6 1.6 re W n \
             .003125 0 0 .003125 20 40 cm ",
        );
        for i in 0..128 {
            let p = i * 4;
            art += &format!("{p} 0 1 512 re 512 {p} -512 1 re ");
        }
        art += "f Q 1 0 0 rg 30 30 1 1 re f";
        for (blend, expected) in [("Normal", [104, 104, 152]), ("Multiply", [104, 104, 128])] {
            let resources = format!("/ExtGState << /Ink << /BM /{blend} /ca .5 >> >>");
            let doc = FastPdf::open(page(&resources, &art, &[])).unwrap();
            let image = doc.render_fit(0, 1000).unwrap();
            // Two 1/4-duty screens of opposite winding cover 3/8. A
            // half-opaque blue layer covers 3/16 of the gray background.
            assert_near(pixel(&image, 206, 595), expected);
            assert_near(pixel(&image, 201, 595), [128; 3]);
            assert_near(pixel(&image, 213, 595), [128; 3]);
            assert_eq!(pixel(&image, 305, 695), [255, 0, 0]);
        }
    }

    #[test]
    fn only_plain_forms_without_geometry_or_font_charges_are_reused() {
        let ordinary = "/Resources << >>";
        let large = format!(
            "/Resources << /Font << /Map << /Private [{}] >> >> >>",
            "123 ".repeat(2048)
        );
        for (entries, drawing, reusable) in [
            (ordinary, "0 0 8 8 re f", true),
            (ordinary, "0 0 8 8 re W n", false),
            (ordinary, ".1 w 0 0 8 8 re S", false),
            (ordinary, "BT 1 Tr (A) Tj ET", true),
            ("", "0 0 8 8 re f", true),
            ("", "/Local gs 0 0 8 8 re S", false),
            (&large, "BT /Map 12 Tf (A) Tj ET", false),
            (
                "/Resources << /XObject << /Child 6 0 R >> >>",
                "/Child Do",
                true,
            ),
        ] {
            let form = "/Type /XObject /Subtype /Form /BBox [0 0 100 100]";
            let doc = FastPdf::open(page(
                "/XObject << /F 5 0 R >> /ExtGState << /Local << /CA 1 >> >>",
                "/F Do 1 0 0 1 32 0 cm /F Do",
                &[
                    stream(&format!("{form} {entries}"), drawing),
                    stream(form, "0 0 8 8 re f"),
                ],
            ))
            .unwrap();
            let page = &doc.pdf().pages()[0];
            let mut cache = HashMap::new();
            let scan = preflight(page, &mut cache);
            let calls = if drawing == "/Child Do" { 4 } else { 2 };
            assert_eq!(scan.forms_left, MAX_PLAIN_FORMS - calls);
            if drawing.ends_with("W n") {
                assert_eq!(scan.clip_count, 2);
            }
            assert_eq!(
                cache.values().next().unwrap().scan.is_some(),
                reusable,
                "{drawing}"
            );
        }
    }

    #[test]
    fn a_cached_wrapper_cannot_bypass_the_depth_or_form_limit() {
        let form = "/Type /XObject /Subtype /Form /BBox [0 0 100 100]";
        let wrapper = format!("{form} /Resources << /XObject << /Child 6 0 R >> >>");
        let doc = FastPdf::open(page(
            "/XObject << /F 5 0 R >>",
            "/F Do",
            &[stream(&wrapper, "/Child Do"), stream(form, "0 0 5 5 re f")],
        ))
        .unwrap();
        let page = &doc.pdf().pages()[0];
        let mut summaries = HashMap::new();
        assert!(!preflight(page, &mut summaries).declined);
        for (left, depth, declined) in [
            (2, 0, false),
            (1, 0, true),
            (2, MAX_PLAIN_FORM_DEPTH - 1, true),
        ] {
            let mut scan = VectorScan::new(&mut summaries);
            scan.forms_left = left;
            scan.read(
                page.typed_operations(),
                page.resources(),
                Pen::new(Affine::IDENTITY),
                depth,
            );
            assert_eq!(scan.declined, declined);
            if depth == 0 {
                assert_eq!(scan.forms_left, 0);
            }
        }
    }

    #[test]
    fn a_cached_leaf_replays_only_its_own_unsupported_paint() {
        let form = "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << >>";
        let doc = FastPdf::open(page(
            "/XObject << /A 5 0 R /B 6 0 R >>",
            "/A Do /B Do",
            &[
                stream(form, "BT .5 g (A) Tj ET"),
                stream(form, "0 0 8 8 re f"),
            ],
        ))
        .unwrap();
        let page = &doc.pdf().pages()[0];
        let mut summaries = HashMap::new();
        assert!(preflight(page, &mut summaries).unsupported_paint);
        for (name, graphics) in [("B", true), ("A", false)] {
            let content = format!("/{name} Do .2 w 1 1 m 9 1 l S");
            let mut scan = VectorScan::new(&mut summaries);
            scan.read(
                TypedIter::new(content.as_bytes()),
                page.resources(),
                Pen::new(Affine::IDENTITY),
                0,
            );
            assert_eq!(scan.wants_graphics(), graphics);
        }

        let many = "/B Do ".repeat(MAX_PLAIN_FORMS + 1);
        let mut scan = VectorScan::new(&mut summaries);
        scan.read(
            TypedIter::new(many.as_bytes()),
            page.resources(),
            Pen::new(Affine::IDENTITY),
            0,
        );
        assert!(scan.declined);
        assert_eq!(scan.forms_left, 0);
    }

    #[test]
    fn vector_preflight_recognizes_unsupported_paint_without_skipping_work_limits() {
        let line = ".1 w 1 1 m 9 1 l S";
        for paint in [
            "BT .5 g (A) Tj ET",
            "BT .2 .4 .6 rg (A) Tj ET",
            "BT 1 Tr (A) Tj ET",
            "BT 1 2 (A) \" ET",
            "0 1 0 0 K",
        ] {
            let content = format!("{line} {paint}");
            assert!(!scan("", &content, &[]).0, "{paint}");
            let form = stream("/Type /XObject /Subtype /Form /BBox [0 0 100 100]", paint);
            assert!(!scan("/XObject << /F 5 0 R >>", &format!("{line} /F Do"), &[form]).0);
        }
        // Colour outside text can still use the ordered graphics reader.
        assert!(scan("", &format!("{line} BT (A) Tj ET .5 g"), &[]).0);

        let form = stream(
            "/Type /XObject /Subtype /Form /BBox [0 0 100 100]",
            "[1 1] 0 d 0 0 m 999999999 1 l S",
        );
        let doc =
            FastPdf::open(page("/XObject << /F 5 0 R >>", "BT 1 Tr ET /F Do", &[form])).unwrap();
        let page = &doc.pdf().pages()[0];
        assert!(preflight(page, &mut HashMap::new()).bounded);
    }

    #[test]
    fn named_line_styles_share_the_inline_dash_budget_and_respect_resets() {
        let res = "/ExtGState << /Fine << /D [[.1 .2] 0] >> /Plain << /D [[] 0] >> /Coarse << /D [[1 1] 0] >> >>";
        for (content, fine, bounded) in [
            ("/Fine gs 2 w 0 0 m 9 0 l S", true, false),
            ("/Fine gs /Plain gs 2 w 0 0 m 9 0 l S", false, false),
            ("/Plain gs q /Fine gs Q 2 w 0 0 m 9 0 l S", false, false),
            ("/Coarse gs 2 w 0 0 m 500000 0 l S", false, true),
        ] {
            let doc = FastPdf::open(page(res, content, &[])).unwrap();
            let p = &doc.pdf().pages()[0];
            let mut summaries = HashMap::new();
            let check = preflight(p, &mut summaries);
            assert_eq!(check.subpixel_dash, fine, "{content}");
            assert_eq!(check.bounded, bounded, "{content}");
            assert_eq!(
                page_needs_geometry_device(p, Affine::IDENTITY),
                fine || bounded,
                "{content}"
            );
        }
    }

    #[test]
    fn both_scans_agree_on_what_a_fine_dash_is() {
        for (content, fine) in [
            ("[.1 .1] 0 d 2 w 0 0 m 9 0 l S", true),
            // An odd array takes two passes to repeat.
            ("[.5] 0 d 2 w 0 0 m 9 0 l S", false),
            ("[.3] 0 d 2 w 0 0 m 9 0 l S", true),
            // The transform at the stroke counts, not the one at `d`.
            ("[.1 .1] 0 d 2 w 9 0 0 9 0 0 cm 0 0 m 9 0 l S", false),
            ("q [.1 .1] 0 d Q 2 w 0 0 m 9 0 l S", false),
        ] {
            assert_eq!(scan("", content, &[]), (fine, fine), "{content}");
        }
    }

    #[test]
    fn the_scan_reads_plain_forms_as_part_of_the_page() {
        let states = "/ExtGState << /N << /SA true >> /Faint << /CA .5 >> >>";
        let resources = format!("{states} /XObject << /F 5 0 R >>");
        let line = "/N gs 2 w 0 0 m 9 0 l S";
        for (page, entries, inner, graphics) in [
            ("[.1 .1] 0 d /F Do", "", line, true),
            ("[1 1] 0 d /F Do", "/Matrix [.1 0 0 .1 0 0]", line, true),
            ("[9 9] 0 d /F Do", "", line, false),
            (
                "[.1 .1] 0 d /F Do",
                "/Group << /S /Transparency >>",
                line,
                false,
            ),
            (
                "[.1 .1] 0 d /F Do",
                "/OC << /Type /OCG /Name (L) >>",
                line,
                false,
            ),
            (
                "[.1 .1] 0 d /F Do",
                "",
                "/Faint gs 2 w 0 0 m 9 0 l S",
                false,
            ),
            (
                "[.1 .1] 0 d /F Do",
                "",
                "/OC /L BDC 2 w 0 0 m 9 0 l S EMC",
                false,
            ),
            // It invokes itself for ever.
            ("[.1 .1] 0 d /F Do", "", "2 w 0 0 m 9 0 l S /F Do", false),
        ] {
            let form = format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] {entries} \
                 /Resources << {states} /XObject << /F 5 0 R >> >>"
            );
            let (wants, _) = scan(&resources, page, &[stream(&form, inner)]);
            assert_eq!(wants, graphics, "{page} {entries} {inner}");
        }
    }
}

#[cfg(test)]
mod safety_tests {
    use super::*;

    #[test]
    fn binary_streams_and_strings_cannot_add_page_nodes_or_comments() {
        let payload = b"header\nendstream\nendobj\n<< /Type /Pages /Test 3 %payload\n0 R >>";
        let mut data = format!("<< /Length {} >>\nstream\n", payload.len()).into_bytes();
        data.extend_from_slice(payload);
        data.extend_from_slice(
            b"\nendstream\nendobj\n(escaped \\( /Type /Pages \\))\n% /Type /Pages\n",
        );
        let prefix = data.clone();
        data.extend_from_slice(b"<< /Value 2 %note\n0 R >>");
        assert!(!prepare_document(&mut data).iterative);
        assert_eq!(&data[..prefix.len()], &prefix);
        assert!(data.ends_with(b"<< /Value 2      \n0 R >>"));
        assert!(!has_deep_page_tree(&data, 0));
    }

    #[test]
    fn page_tree_detection_respects_name_escapes_and_comment_whitespace() {
        assert!(has_deep_page_tree(b"<</Type %gap\n/Pages>>", 0));
        assert!(has_deep_page_tree(b"<</Ty#70e /P#61ges>>", 0));
        assert!(!has_deep_page_tree(b"<</Type /Pages-Index>>", 0));
        assert!(!has_deep_page_tree(b"<< /Other /Type /More /Pages >>", 0));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn in_memory_documents_can_use_the_iterative_page_tree_reader() {
        let mut objects = vec!["<< /Type /Catalog /Pages 2 0 R >>".into()];
        for id in 2..=2003 {
            objects.push(format!(
                "<< /Type /Pages /Count 1 /Kids [{} 0 R] >>",
                id + 1
            ));
        }
        objects.push(
            "<< /Type /Page /Parent 2003 0 R /MediaBox [0 0 60 80] /Contents 2005 0 R >>".into(),
        );
        objects.push(test_pdf::stream("", "1 0 0 rg 0 0 60 80 re f"));
        let mut doc = crate::EngineDoc::from_bytes(test_pdf::document(&objects)).unwrap();
        assert_eq!(doc.page_size(0).unwrap(), (60., 80.));
        let raster = doc.render_fit(0, 160).unwrap();
        assert_eq!(&raster.rgba[..4], &[255, 0, 0, 255]);
    }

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
        let mut offsets = [0usize; 11];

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
        assert!(
            p[0] <= 2 && (p[1] as i32 - 128).abs() <= 2 && p[2] >= 253,
            "got {p:?}"
        );
        // Inside the black square [220..320] × [20..120] (top-down y=130): pure black (0, 0, 0)
        assert_eq!(px(270, 130), [0, 0, 0]);
        // Outside both squares (top-left margin & gap between squares): pure white (255, 255, 255)
        assert_eq!(px(10, 10), [255, 255, 255]);
        assert_eq!(px(195, 100), [255, 255, 255]);
    }
}
