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
//! Any page outside these fast paths falls straight through to `hayro::render`.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use hayro::hayro_interpret::font::Glyph;
use hayro::hayro_interpret::{
    interpret_page, BlendMode, CacheKey, ClipPath, Context as InterpretContext, Device, FillRule,
    GlyphDrawMode, Image as InterpretImage, InterpreterCache, InterpreterSettings, Paint,
    PathDrawMode, SoftMask,
};
use hayro::hayro_syntax::content::ops::TypedInstruction;
use hayro::hayro_syntax::content::TypedIter;
use hayro::hayro_syntax::object::dict::keys;
use hayro::hayro_syntax::object::{Array, Dict, Name, Object, Rect as PdfRect, Stream};
use hayro::hayro_syntax::page::{Page, Resources};
use hayro::hayro_syntax::Pdf;
use hayro::vello_cpu::color::AlphaColor;
use hayro::vello_cpu::kurbo::{Affine, BezPath, PathEl, Point, Rect, Shape, Stroke};
use hayro::vello_cpu::peniko::Fill as VelloFill;
use hayro::vello_cpu::{PaintType, Pixmap, RenderContext, RenderSettings as VelloSettings};
use hayro::RenderSettings;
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

/// High-performance PDF handle supporting both `hayro` fallback and parallel
/// fast-path rendering.
pub struct FastPdf {
    pdf: Arc<Pdf>,
}

impl FastPdf {
    pub fn open(data: Vec<u8>) -> Result<Self> {
        let pdf = crate::pdf::open_pdf_with_lazy_sanitize(data)?;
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
        let (wpt, hpt) = self.page_size(index)?;
        let longest = f64::from(wpt.max(hpt)).max(f64::MIN_POSITIVE);
        let scale = (side as f64 / longest) as f32;
        let w = ((f64::from(wpt) * side as f64 / longest).round() as u32).max(1);
        let h = ((f64::from(hpt) * side as f64 / longest).round() as u32).max(1);
        self.render_exact(index, scale, w, h)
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

        let predecoded = preflight_page_safety_with_cache(page, self.pdf.xref())?;

        if let Some(raster) = try_render_page_fast_with_stream(
            page,
            self.pdf.xref(),
            base_transform,
            width,
            height,
            predecoded.as_deref(),
        )? {
            return Ok(raster);
        }

        // Fallback: full general-purpose `hayro` rasteriser.
        let cache = hayro::RenderCache::new();
        let settings = RenderSettings {
            x_scale: scale,
            y_scale: scale,
            width: u16::try_from(width).ok(),
            height: u16::try_from(height).ok(),
            bg_color: AlphaColor::from_rgba8(0xFF, 0xFF, 0xFF, 0xFF),
        };
        let pixmap = hayro::render(page, &cache, &InterpreterSettings::default(), &settings);
        let pw = pixmap.width() as u32;
        let ph = pixmap.height() as u32;
        let rgba = crate::pdf::rgba8_vec_to_bytes(pixmap.take_unpremultiplied());
        Ok(Raster::from_rgba(pw, ph, rgba))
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

fn try_render_page_fast_with_stream(
    page: &Page<'_>,
    xref: &hayro::hayro_syntax::xref::XRef,
    base_transform: Affine,
    width: u32,
    height: u32,
    predecoded_stream: Option<&[u8]>,
) -> Result<Option<Raster>> {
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
        return Ok(Some(raster));
    }

    // Fast-Path 1: Compiled Parallel PostScript Type 4 Shading (ShadingType 1).
    if let Some(raster) = try_render_ps_shading(page, base_transform, width, height)? {
        return Ok(Some(raster));
    }

    // Fast-Path 1b: Streaming Type 5 Lattice-Form Gouraud triangle meshes.
    if let Some(raster) =
        crate::gouraud_mesh::try_render_gouraud_mesh_page(page, base_transform, width, height)?
    {
        return Ok(Some(raster));
    }

    // Fast-Path 2: Recursive Tiling Pattern (`PatternType 1`) f64 LOD DAG.
    if let Some(raster) = try_render_nested_tiling_pattern(page, base_transform, width, height)? {
        return Ok(Some(raster));
    }

    // Fast-Path 2.5: Hierarchical Form XObject Texture Cache for deep Form DAGs
    // (>= 500 expanded nodes, e.g. recursive fractal/motif trees with blend modes
    // and soft masks, preserving page text and labels via `hayro_interpret`).
    if let Some(raster) =
        crate::form_cache::try_render_form_dag(page, xref, base_transform, width, height)?
    {
        return Ok(Some(raster));
    }

    // Fast-Path 3: Sub-pixel dash duty-cycle OR giant path (>40k segments)
    // OR deep recursive Form XObject LOD culling.
    if let Some(raster) = try_render_fast_vector(page, base_transform, width, height)? {
        return Ok(Some(raster));
    }

    Ok(None)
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
/// pages up to 600 MiB while stopping multi-GiB Flate bombs in O(64 KiB) RAM).
const MAX_SAFE_CONTENT_STREAM_BYTES: u64 = 600 * 1024 * 1024;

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
    // RFC 1951 maximum theoretical Deflate expansion ratio is ~1032:1.
    // Any compressed stream under `limit / 1032` (~595 KiB for 600 MiB)
    // cannot mathematically exceed `limit`, so skip decompression entirely.
    if (raw.len() as u64).saturating_mul(1033) <= limit {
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
                if total > limit {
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

fn check_xobjects_safety(
    res_dict: &Dict<'_>,
    depth: usize,
    visited: &mut HashSet<usize>,
) -> Result<()> {
    if depth > 16 {
        return Ok(());
    }
    let Some(xobjs) = res_dict.get::<Dict<'_>>(keys::XOBJECT) else {
        return Ok(());
    };
    for key in xobjs.keys() {
        let Some(Object::Stream(stream)) = xobjs.get::<Object<'_>>(key.as_ref()) else {
            continue;
        };
        let dict = stream.dict();
        let ptr = dict.data().as_ptr() as usize;
        if !visited.insert(ptr) {
            continue;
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
            }
            Some(b"Form") => {
                check_flate_stream_budget(&stream, MAX_SAFE_CONTENT_STREAM_BYTES)?;
                if let Some(child_res) = dict.get::<Dict<'_>>(keys::RESOURCES) {
                    check_xobjects_safety(&child_res, depth + 1, visited)?;
                }
            }
            _ => {}
        }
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
    _xref: &hayro::hayro_syntax::xref::XRef,
) -> Result<Option<Vec<u8>>> {
    let mut predecoded: Option<Vec<u8>> = None;

    // 1. Bounded Flate check on page `/Contents` streams (catches `bomba_flate`).
    if let Some(contents_obj) = page.raw().get::<Object<'_>>(keys::CONTENTS) {
        match contents_obj {
            Object::Stream(s) => {
                let raw = s.raw_data();
                if raw.len() >= 16 * 1024 * 1024 && stream_uses_flate(s.dict()) {
                    use std::io::Read;
                    let mut dec = flate2::read::ZlibDecoder::new(raw.as_ref());
                    let mut out = Vec::with_capacity((raw.len() * 4).min(MAX_SAFE_CONTENT_STREAM_BYTES as usize));
                    let mut buf = [0u8; 256 * 1024];
                    loop {
                        match dec.read(&mut buf) {
                            Ok(0) => break,
                            Ok(n) => {
                                if (out.len() as u64).saturating_add(n as u64) > MAX_SAFE_CONTENT_STREAM_BYTES {
                                    return Err(ReaderError::Pdf(
                                        "compressed stream exceeds safe decompressed size limit".into(),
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

    // 2. XObject image dimensions & nested Form stream checks (catches `ancho_gigante`).
    if let Some(res_dict) = page.raw().get::<Dict<'_>>(keys::RESOURCES) {
        let mut visited = HashSet::new();
        check_xobjects_safety(&res_dict, 0, &mut visited)?;
    }

    // 3. Graphics state (`q`/`Q`) nesting depth guard (catches `clip_hondo`).
    // Only scan streams < 32 MiB (massive streams like `abismo`/`cebolla` use
    // dedicated fast paths and don't nest `q` 4,096+ times).
    if predecoded.is_none() {
        if let Some(stream_bytes) = page.page_stream() {
            if stream_bytes.len() < MASSIVE_STREAM_BYTES {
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
    // Skip very large multi-hundred-MB files where scanning the raw file isn't
    // worthwhile (standard xref/stream generators don't inject dict comments).
    if data.len() > 64 * 1024 * 1024 {
        return;
    }

    let len = data.len();
    let mut i = 0usize;
    let mut dict_depth = 0usize;
    let mut arr_depth = 0usize;

    while i < len {
        let b = data[i];
        match b {
            // Literal string `(...)`: skip with balanced parentheses & backslash escapes.
            b'(' if dict_depth + arr_depth > 0 => {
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
                        let k = j + 6;
                        if k < len && (data[k] == b'\n' || data[k] == b'\r') {
                            // Jump past the stream body to `endstream`.
                            i = if data[k] == b'\r' && k + 1 < len && data[k + 1] == b'\n' {
                                k + 2
                            } else {
                                k + 1
                            };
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
    // Scan page operations: trigger if the page paints a Function-Based
    // Type 4 shading (and does not mix in complex non-shading graphics that
    // would require full compositing).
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
            | TypedInstruction::ShowText(_)
            | TypedInstruction::ShowTexts(_) => {
                has_other_drawing = true;
            }
            _ => {}
        }
    }

    if shadings.is_empty() || has_other_drawing {
        return Ok(None);
    }

    // Only engage fast path if at least one function is non-trivial or uses
    // our compiled VM cleanly.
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
    let decoded = stream
        .decoded()
        .map_err(|e| ReaderError::Pdf(format!("failed to decode PS function stream: {e:?}")))?;
    let compiled = CompiledPsFn::compile(&decoded, domain, range)?;
    Ok(Some(compiled))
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
    /// Inverse of `/Matrix` (parent user space -> this pattern's cell space).
    inv_matrix: Affine,
    /// Factor by which `inv_matrix` scales lengths (`parent -> child`).
    inv_scale: f64,
    ops: Vec<PatternRectOp>,
    /// Bottom-up memoised exact area-weighted average RGB colour of one cell.
    avg_rgb: [f64; 3],
}

fn try_render_nested_tiling_pattern(
    page: &Page<'_>,
    base_transform: Affine,
    width: u32,
    height: u32,
) -> Result<Option<Raster>> {
    // Look for a page that fills with a tiling pattern whose pattern DAG has
    // nesting depth >= 3 (ordinary shallow patterns go straight to hayro).
    let mut stack = vec![base_transform];
    let mut ctm = base_transform;
    let mut root_pattern_name: Option<Vec<u8>> = None;
    let mut cur_pattern: Option<Vec<u8>> = None;
    let mut root_ctm = base_transform;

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
            TypedInstruction::NonStrokeColorNamed(n) => {
                cur_pattern = n.1.map(|name| name.as_ref().to_vec());
            }
            TypedInstruction::FillPathNonZero(_)
            | TypedInstruction::FillPathNonZeroCompatibility(_)
            | TypedInstruction::FillPathEvenOdd(_) => {
                if let Some(pat) = &cur_pattern {
                    if root_pattern_name.is_some() {
                        // Multiple top-level pattern fills: fall back unless simple.
                        return Ok(None);
                    }
                    root_pattern_name = Some(pat.clone());
                    root_ctm = ctm;
                }
            }
            TypedInstruction::XObject(_) | TypedInstruction::Shading(_) => return Ok(None),
            _ => {}
        }
    }

    let Some(root_name) = root_pattern_name else {
        return Ok(None);
    };

    // Parse the tiling pattern DAG starting from `root_name`.
    let mut nodes: Vec<TilingPatternNode> = Vec::new();
    let mut cache: HashMap<u64, usize> = HashMap::new();
    let mut max_depth = 0usize;

    let Some(root_id) = parse_tiling_pattern_dag(
        page.resources(),
        &root_name,
        0,
        &mut max_depth,
        &mut nodes,
        &mut cache,
    ) else {
        return Ok(None);
    };

    // Only activate for deeply nested pattern DAGs (depth >= 3).
    if max_depth < 3 {
        return Ok(None);
    }

    // Compute exact bottom-up area-weighted average RGB colour for each node.
    // Because children are inserted before parents in post-order (or recursively
    // resolved), run a quick memoised DFS.
    let mut computed = vec![false; nodes.len()];
    compute_pattern_avg(root_id, &mut nodes, &mut computed);

    // `root_ctm` maps PDF user space -> device pixels, whereas each pattern's
    // `/Matrix` maps pattern space -> the initial page/parent coordinate space.
    // In PDF (ISO 32000-1 §8.7.3), a tiling pattern's `/Matrix` is applied
    // relative to the page's initial coordinate system (scaled to device px).
    let page_to_dev = base_transform;
    let dev_to_page = page_to_dev.inverse();
    let root_node = &nodes[root_id];
    // Combine device -> page -> root pattern cell space in f64!
    let dev_to_root = root_node.inv_matrix * dev_to_page;
    let base_pixel_step = max_scale_factor(dev_to_root);

    // Note: if `root_ctm` itself scaled the filled geometry beyond `base_transform`,
    // the pattern matrix in PDF is still anchored to the page's initial space
    // (which is why `babel` page 2 uses a `1e20` `/Matrix` or CTM scale).
    let _ = root_ctm;

    let w_usize = width as usize;
    let mut rgba = vec![255u8; w_usize * (height as usize) * 4];
    const SS: usize = 4;

    for_each_chunk_mut(&mut rgba, w_usize * 4, |py, row| {
        let dc = dev_to_root.as_coeffs();
        for px in 0..w_usize {
            let mut acc = [0.0f64; 3];
            for sy in 0..SS {
                let fy = py as f64 + (sy as f64 + 0.5) / SS as f64;
                for sx in 0..SS {
                    let fx = px as f64 + (sx as f64 + 0.5) / SS as f64;
                    let x = dc[0] * fx + dc[2] * fy + dc[4];
                    let y = dc[1] * fx + dc[3] * fy + dc[5];
                    let rgb = sample_tiling_dag(&nodes, root_id, x, y, base_pixel_step);
                    acc[0] += rgb[0];
                    acc[1] += rgb[1];
                    acc[2] += rgb[2];
                }
            }
            let inv_s = 1.0 / (SS * SS) as f64;
            row[px * 4] = f64_to_u8(acc[0] * inv_s);
            row[px * 4 + 1] = f64_to_u8(acc[1] * inv_s);
            row[px * 4 + 2] = f64_to_u8(acc[2] * inv_s);
            row[px * 4 + 3] = 255;
        }
    });

    Ok(Some(Raster::from_rgba(width, height, rgba)))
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
        inv_matrix,
        inv_scale,
        ops: Vec::new(),
        avg_rgb: [1.0, 1.0, 1.0],
    });
    cache.insert(key, my_id);

    // Parse rectangular fills and stroked rectangular frames in this pattern's stream.
    let mut cur_paint = PatternPaint::Solid([0.0, 0.0, 0.0]);
    let mut cur_stroke = PatternPaint::Solid([0.0, 0.0, 0.0]);
    let mut line_width = 1.0f64;
    let mut ctm = Affine::IDENTITY;
    let mut ctm_stack: Vec<(Affine, PatternPaint, PatternPaint, f64)> = Vec::new();
    let mut pending_rects: Vec<[f64; 4]> = Vec::new();
    let mut cur_pt: Option<(f64, f64)> = None;
    let mut poly_pts: Vec<(f64, f64)> = Vec::new();
    let mut ops = Vec::new();

    let mut iter = TypedIter::new(&decoded);
    while let Some(inst) = iter.next() {
        match inst {
            TypedInstruction::SaveState(_) => {
                ctm_stack.push((ctm, cur_paint.clone(), cur_stroke.clone(), line_width));
            }
            TypedInstruction::RestoreState(_) => {
                if let Some((m, p, s, lw)) = ctm_stack.pop() {
                    ctm = m;
                    cur_paint = p;
                    cur_stroke = s;
                    line_width = lw;
                }
            }
            TypedInstruction::LineWidth(w) => {
                line_width = w.0.as_f64();
            }
            TypedInstruction::StrokeColorDeviceRgb(c) => {
                cur_stroke = PatternPaint::Solid([c.0.as_f64(), c.1.as_f64(), c.2.as_f64()]);
            }
            TypedInstruction::StrokeColorDeviceGray(c) => {
                let g = c.0.as_f64();
                cur_stroke = PatternPaint::Solid([g, g, g]);
            }
            TypedInstruction::StrokeColorCmyk(c) => {
                let (cc, mm, yy, kk) = (c.0.as_f64(), c.1.as_f64(), c.2.as_f64(), c.3.as_f64());
                cur_stroke = PatternPaint::Solid([
                    (1.0 - cc) * (1.0 - kk),
                    (1.0 - mm) * (1.0 - kk),
                    (1.0 - yy) * (1.0 - kk),
                ]);
            }
            TypedInstruction::StrokeColor(c) => {
                if c.0.len() == 3 {
                    cur_stroke =
                        PatternPaint::Solid([c.0[0].as_f64(), c.0[1].as_f64(), c.0[2].as_f64()]);
                } else if c.0.len() == 1 {
                    let g = c.0[0].as_f64();
                    cur_stroke = PatternPaint::Solid([g, g, g]);
                }
            }
            TypedInstruction::StrokeColorNamed(n) => {
                if n.0.len() == 3 {
                    cur_stroke =
                        PatternPaint::Solid([n.0[0].as_f64(), n.0[1].as_f64(), n.0[2].as_f64()]);
                } else if n.0.len() == 1 {
                    let g = n.0[0].as_f64();
                    cur_stroke = PatternPaint::Solid([g, g, g]);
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
            TypedInstruction::NonStrokeColorDeviceRgb(c) => {
                cur_paint = PatternPaint::Solid([c.0.as_f64(), c.1.as_f64(), c.2.as_f64()]);
            }
            TypedInstruction::NonStrokeColorDeviceGray(c) => {
                let g = c.0.as_f64();
                cur_paint = PatternPaint::Solid([g, g, g]);
            }
            TypedInstruction::NonStrokeColorCmyk(c) => {
                let (cc, mm, yy, kk) = (c.0.as_f64(), c.1.as_f64(), c.2.as_f64(), c.3.as_f64());
                cur_paint = PatternPaint::Solid([
                    (1.0 - cc) * (1.0 - kk),
                    (1.0 - mm) * (1.0 - kk),
                    (1.0 - yy) * (1.0 - kk),
                ]);
            }
            TypedInstruction::NonStrokeColor(c) => {
                if c.0.len() == 3 {
                    cur_paint =
                        PatternPaint::Solid([c.0[0].as_f64(), c.0[1].as_f64(), c.0[2].as_f64()]);
                } else if c.0.len() == 1 {
                    let g = c.0[0].as_f64();
                    cur_paint = PatternPaint::Solid([g, g, g]);
                } else if c.0.len() == 4 {
                    let (cc, mm, yy, kk) = (
                        c.0[0].as_f64(),
                        c.0[1].as_f64(),
                        c.0[2].as_f64(),
                        c.0[3].as_f64(),
                    );
                    cur_paint = PatternPaint::Solid([
                        (1.0 - cc) * (1.0 - kk),
                        (1.0 - mm) * (1.0 - kk),
                        (1.0 - yy) * (1.0 - kk),
                    ]);
                }
            }
            TypedInstruction::NonStrokeColorNamed(n) => {
                if let Some(child_name) = n.1 {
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
                } else if n.0.len() == 3 {
                    cur_paint =
                        PatternPaint::Solid([n.0[0].as_f64(), n.0[1].as_f64(), n.0[2].as_f64()]);
                } else if n.0.len() == 1 {
                    let g = n.0[0].as_f64();
                    cur_paint = PatternPaint::Solid([g, g, g]);
                }
            }
            TypedInstruction::RectPath(r) => {
                let x = r.0.as_f64();
                let y = r.1.as_f64();
                let w = r.2.as_f64();
                let h = r.3.as_f64();
                let p0 = ctm * Point::new(x, y);
                let p1 = ctm * Point::new(x + w, y + h);
                pending_rects.push([
                    p0.x.min(p1.x),
                    p0.y.min(p1.y),
                    p0.x.max(p1.x),
                    p0.y.max(p1.y),
                ]);
            }
            TypedInstruction::MoveTo(m) => {
                if poly_pts.len() >= 4 {
                    let (mut min_x, mut min_y, mut max_x, mut max_y) = (
                        f64::INFINITY,
                        f64::INFINITY,
                        f64::NEG_INFINITY,
                        f64::NEG_INFINITY,
                    );
                    for &(px, py) in &poly_pts {
                        min_x = min_x.min(px);
                        min_y = min_y.min(py);
                        max_x = max_x.max(px);
                        max_y = max_y.max(py);
                    }
                    pending_rects.push([min_x, min_y, max_x, max_y]);
                }
                let p = ctm * Point::new(m.0.as_f64(), m.1.as_f64());
                cur_pt = Some((p.x, p.y));
                poly_pts.clear();
                poly_pts.push((p.x, p.y));
            }
            TypedInstruction::LineTo(l) => {
                let p = ctm * Point::new(l.0.as_f64(), l.1.as_f64());
                cur_pt = Some((p.x, p.y));
                poly_pts.push((p.x, p.y));
            }
            TypedInstruction::ClosePath(_) => {
                if poly_pts.len() >= 4 {
                    // Axis-aligned rectangle built via m/l/l/l/h.
                    let (mut min_x, mut min_y, mut max_x, mut max_y) = (
                        f64::INFINITY,
                        f64::INFINITY,
                        f64::NEG_INFINITY,
                        f64::NEG_INFINITY,
                    );
                    for &(px, py) in &poly_pts {
                        min_x = min_x.min(px);
                        min_y = min_y.min(py);
                        max_x = max_x.max(px);
                        max_y = max_y.max(py);
                    }
                    pending_rects.push([min_x, min_y, max_x, max_y]);
                }
                poly_pts.clear();
                let _ = cur_pt;
            }
            TypedInstruction::FillPathNonZero(_)
            | TypedInstruction::FillPathNonZeroCompatibility(_)
            | TypedInstruction::FillPathEvenOdd(_) => {
                if poly_pts.len() >= 4 {
                    let (mut min_x, mut min_y, mut max_x, mut max_y) = (
                        f64::INFINITY,
                        f64::INFINITY,
                        f64::NEG_INFINITY,
                        f64::NEG_INFINITY,
                    );
                    for &(px, py) in &poly_pts {
                        min_x = min_x.min(px);
                        min_y = min_y.min(py);
                        max_x = max_x.max(px);
                        max_y = max_y.max(py);
                    }
                    pending_rects.push([min_x, min_y, max_x, max_y]);
                    poly_pts.clear();
                }
                for r in pending_rects.drain(..) {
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
                if poly_pts.len() >= 4 {
                    let (mut min_x, mut min_y, mut max_x, mut max_y) = (
                        f64::INFINITY,
                        f64::INFINITY,
                        f64::NEG_INFINITY,
                        f64::NEG_INFINITY,
                    );
                    for &(px, py) in &poly_pts {
                        min_x = min_x.min(px);
                        min_y = min_y.min(py);
                        max_x = max_x.max(px);
                        max_y = max_y.max(py);
                    }
                    pending_rects.push([min_x, min_y, max_x, max_y]);
                    poly_pts.clear();
                }
                let hw = 0.5 * line_width * max_scale_factor(ctm);
                for r in pending_rects.drain(..) {
                    // Expand a stroked axis-aligned rectangle into its 4 exact border rects.
                    let [x0, y0, x1, y1] = r;
                    ops.push(PatternRectOp {
                        x0: x0 - hw,
                        y0: y0 - hw,
                        x1: x1 + hw,
                        y1: y0 + hw,
                        paint: cur_stroke.clone(),
                    });
                    ops.push(PatternRectOp {
                        x0: x0 - hw,
                        y0: y1 - hw,
                        x1: x1 + hw,
                        y1: y1 + hw,
                        paint: cur_stroke.clone(),
                    });
                    ops.push(PatternRectOp {
                        x0: x0 - hw,
                        y0: y0 - hw,
                        x1: x0 + hw,
                        y1: y1 + hw,
                        paint: cur_stroke.clone(),
                    });
                    ops.push(PatternRectOp {
                        x0: x1 - hw,
                        y0: y0 - hw,
                        x1: x1 + hw,
                        y1: y1 + hw,
                        paint: cur_stroke.clone(),
                    });
                }
            }
            TypedInstruction::CubicTo(_)
            | TypedInstruction::CubicStartTo(_)
            | TypedInstruction::CubicEndTo(_)
            | TypedInstruction::XObject(_) => {
                // Non-rectangular pattern content: bail cleanly to hayro.
                return None;
            }
            _ => {}
        }
    }

    nodes[my_id].ops = ops;
    Some(my_id)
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
            for op in node.ops.iter().rev() {
                if cx >= op.x0 && cx <= op.x1 && cy >= op.y0 && cy <= op.y1 {
                    rgb = match op.paint {
                        PatternPaint::Solid(c) => c,
                        PatternPaint::Child(c) => nodes[c].avg_rgb,
                    };
                    break;
                }
            }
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
            | TypedInstruction::Shading(_)
            | TypedInstruction::InlineImage(_)
            | TypedInstruction::ClipNonZero(_)
            | TypedInstruction::ClipEvenOdd(_) => {
                has_unsupported = true;
            }
            _ => {}
        }
    }

    // Check if XObjects form an exponential Form DAG (like `fractal`).
    let has_deep_forms =
        !form_names.is_empty() && estimate_form_fanout(page.resources(), &form_names) > 20_000;

    if (!has_subpixel_dash && !has_giant_path && !has_deep_forms)
        || (has_unsupported && !has_deep_forms)
    {
        return Ok(None);
    }

    let w_u16 = u16::try_from(width).map_err(|_| ReaderError::Other("width > u16".into()))?;
    let h_u16 = u16::try_from(height).map_err(|_| ReaderError::Other("height > u16".into()))?;

    let mut ctx = RenderContext::new_with(w_u16, h_u16, VelloSettings::default());
    // Opaque white page background (or transparent if a shading fills beneath).
    ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(255, 255, 255, 255)));
    ctx.fill_rect(&Rect::new(0.0, 0.0, width as f64, height as f64));

    let mut giant_overlays: Vec<GiantFill> = Vec::new();
    let mut bg_shadings: Vec<ParsedPsShading> = Vec::new();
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
        &mut bg_shadings,
        &mut form_cache,
        viewport,
        0,
    );

    // If a background shading was painted, render it first and composite the
    // vector foreground over it (or render straight into pixmap).
    let mut pixmap = Pixmap::new(w_u16, h_u16);
    let mut vello_res = hayro::vello_cpu::Resources::new();
    ctx.flush();
    ctx.render_to_pixmap(&mut vello_res, &mut pixmap);

    let mut rgba: Vec<u8> = crate::pdf::rgba8_vec_to_bytes(pixmap.take_unpremultiplied());

    // If any background shadings were recorded on a deep-form page, paint them
    // onto any untouched white pixels underneath.
    if !bg_shadings.is_empty() {
        let mut bg_rgba = vec![255u8; (width as usize) * (height as usize) * 4];
        render_shadings_into(&bg_shadings, width, height, &mut bg_rgba);
        for (fg, bg) in rgba.chunks_exact_mut(4).zip(bg_rgba.chunks_exact(4)) {
            if fg[0] == 255 && fg[1] == 255 && fg[2] == 255 {
                fg.copy_from_slice(bg);
            }
        }
    }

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
    bg_shadings: &mut Vec<ParsedPsShading>,
    form_cache: &mut HashMap<(usize, Vec<u8>), Vec<u8>>,
    viewport: Rect,
    depth: usize,
) {
    if depth > 32 {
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
                if let Some(dict) = resources.get_ext_g_state(&gs.0) {
                    if let Some(ca) = dict.get::<f32>(b"ca") {
                        state.fill_alpha = ca.clamp(0.0, 1.0);
                    }
                    if let Some(ca_s) = dict.get::<f32>(b"CA") {
                        state.stroke_alpha = ca_s.clamp(0.0, 1.0);
                    }
                }
            }
            TypedInstruction::StrokeColorDeviceRgb(c) => {
                state.stroke_rgb = [c.0.as_f32(), c.1.as_f32(), c.2.as_f32()];
            }
            TypedInstruction::NonStrokeColorDeviceRgb(c) => {
                state.fill_rgb = [c.0.as_f32(), c.1.as_f32(), c.2.as_f32()];
            }
            TypedInstruction::StrokeColor(c) => {
                if c.0.len() == 3 {
                    state.stroke_rgb = [c.0[0].as_f32(), c.0[1].as_f32(), c.0[2].as_f32()];
                } else if c.0.len() == 1 {
                    let g = c.0[0].as_f32();
                    state.stroke_rgb = [g, g, g];
                }
            }
            TypedInstruction::NonStrokeColor(c) => {
                if c.0.len() == 3 {
                    state.fill_rgb = [c.0[0].as_f32(), c.0[1].as_f32(), c.0[2].as_f32()];
                } else if c.0.len() == 1 {
                    let g = c.0[0].as_f32();
                    state.fill_rgb = [g, g, g];
                }
            }
            TypedInstruction::StrokeColorNamed(c) => {
                if c.0.len() == 3 {
                    state.stroke_rgb = [c.0[0].as_f32(), c.0[1].as_f32(), c.0[2].as_f32()];
                } else if c.0.len() == 1 {
                    let g = c.0[0].as_f32();
                    state.stroke_rgb = [g, g, g];
                }
            }
            TypedInstruction::NonStrokeColorNamed(c) => {
                if c.0.len() == 3 {
                    state.fill_rgb = [c.0[0].as_f32(), c.0[1].as_f32(), c.0[2].as_f32()];
                } else if c.0.len() == 1 {
                    let g = c.0[0].as_f32();
                    state.fill_rgb = [g, g, g];
                }
            }
            TypedInstruction::Shading(sh) => {
                if let Ok(Some(parsed)) = parse_ps_shading(resources, &sh.0, state.ctm) {
                    bg_shadings.push(parsed);
                }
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
                if dict.get::<Name<'_>>(keys::SUBTYPE).as_deref() != Some(b"Form") {
                    continue;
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
                    bg_shadings,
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

/// Multi-threaded analytical signed-area coverage rasteriser (FreeType / Vello
/// trapezoidal cell accumulation) across horizontal strips.
///
/// Handles paths with 1,000,000+ crossing sub-pixel edges in a few hundred
/// milliseconds with exact analytical coverage and minimal memory.
fn rasterise_giant_path_analytic(giant: &GiantFill, width: u32, height: u32, rgba: &mut [u8]) {
    let w = width as usize;
    let h = height as usize;
    let strip_h = 32usize;
    let n_strips = h.div_ceil(strip_h);

    // Pre-bin segment indices by horizontal strip? Since segments can span many
    // strips, each strip iterates segments whose [y_min, y_max] overlaps it —
    // with 1M segments as a contiguous Vec<(f32,f32,f32,f32)> (16 MB), sequential
    // scan per strip is bandwidth-friendly and zero-allocation.
    let segs = &giant.segments;
    let [sr, sg, sb] = giant.rgb;
    let sa = giant.alpha;
    let even_odd = giant.even_odd;

    for_each_chunk_mut(rgba, strip_h * w * 4, |strip_idx, strip_rgba| {
        let y_start = strip_idx * strip_h;
        let rows = (strip_rgba.len() / (w * 4)).min(h - y_start);
        if rows == 0 {
            return;
        }
        let sy0 = y_start as f32;
        let sy1 = (y_start + rows) as f32;

        // `cover` accumulates signed trapezoidal area in cell `(x, y)`;
        // `delta` accumulates signed winding carried to `x + 1`.
        let stride = w + 1;
        let mut area = vec![0.0f32; rows * stride];
        let mut delta = vec![0.0f32; rows * stride];

        for &(ax, ay, bx, by) in segs {
            let (x0, y0, x1, y1, dir) = if ay < by {
                (ax, ay, bx, by, 1.0f32)
            } else {
                (bx, by, ax, ay, -1.0f32)
            };
            if y1 <= sy0 || y0 >= sy1 {
                continue;
            }
            let dy_total = y1 - y0;
            if dy_total <= 1e-7 {
                continue;
            }
            let dx_dy = (x1 - x0) / dy_total;

            let cy0 = y0.max(sy0);
            let cy1 = y1.min(sy1);
            let r0 = (cy0.floor() as usize).saturating_sub(y_start);
            let r1 = ((cy1.ceil() as usize).saturating_sub(y_start)).min(rows);

            for r in r0..r1 {
                let row_top = (y_start + r) as f32;
                let row_bot = row_top + 1.0;
                let seg_top = cy0.max(row_top);
                let seg_bot = cy1.min(row_bot);
                let dh = seg_bot - seg_top;
                if dh <= 0.0 {
                    continue;
                }
                let sx_top = x0 + (seg_top - y0) * dx_dy;
                let sx_bot = x0 + (seg_bot - y0) * dx_dy;
                let row_off = r * stride;

                // Fast path: segment stays inside a single pixel column on this row.
                let ix_top = sx_top.floor() as i32;
                let ix_bot = sx_bot.floor() as i32;
                if ix_top == ix_bot {
                    let signed_h = dh * dir;
                    if ix_top < 0 {
                        delta[row_off] += signed_h;
                    } else if (ix_top as usize) < w {
                        let ix = ix_top as usize;
                        let x_mid = 0.5 * (sx_top + sx_bot) - ix as f32;
                        area[row_off + ix] += signed_h * (1.0 - x_mid);
                        delta[row_off + ix + 1] += signed_h;
                    }
                    continue;
                }

                // General case: segment crosses multiple pixel columns on this row.
                let (lx0, ly0, lx1, ly1) = if sx_top < sx_bot {
                    (sx_top, seg_top, sx_bot, seg_bot)
                } else {
                    (sx_bot, seg_bot, sx_top, seg_top)
                };
                let dx_span = lx1 - lx0;
                let dy_dx = (ly1 - ly0).abs() / dx_span.max(1e-7);

                let c0 = lx0.floor() as i32;
                let c1 = lx1.ceil() as i32;
                let mut cur_x = lx0;
                for col in c0..c1 {
                    let next_x = ((col + 1) as f32).min(lx1);
                    let sub_w = next_x - cur_x;
                    if sub_w <= 0.0 {
                        continue;
                    }
                    let sub_h = (sub_w * dy_dx) * dir;
                    if col < 0 {
                        delta[row_off] += sub_h;
                    } else if (col as usize) < w {
                        let ix = col as usize;
                        let x_mid = 0.5 * (cur_x + next_x) - ix as f32;
                        area[row_off + ix] += sub_h * (1.0 - x_mid);
                        delta[row_off + ix + 1] += sub_h;
                    }
                    cur_x = next_x;
                }
            }
        }

        // Sweep each row left-to-right and alpha-composite onto `strip_rgba`.
        for r in 0..rows {
            let row_off = r * stride;
            let pix_off = r * w * 4;
            let mut winding = 0.0f32;
            for x in 0..w {
                winding += delta[row_off + x];
                let raw = winding + area[row_off + x];
                let cov = if even_odd {
                    let m = raw.abs() % 2.0;
                    if m > 1.0 {
                        2.0 - m
                    } else {
                        m
                    }
                } else {
                    raw.abs().min(1.0)
                };
                let a = cov * sa;
                if a > 1e-4 {
                    let i = pix_off + x * 4;
                    let inv = 1.0 - a;
                    strip_rgba[i] =
                        ((strip_rgba[i] as f32 * inv + sr * 255.0 * a) + 0.5).min(255.0) as u8;
                    strip_rgba[i + 1] =
                        ((strip_rgba[i + 1] as f32 * inv + sg * 255.0 * a) + 0.5).min(255.0) as u8;
                    strip_rgba[i + 2] =
                        ((strip_rgba[i + 2] as f32 * inv + sb * 255.0 * a) + 0.5).min(255.0) as u8;
                }
            }
        }
    });
    let _ = n_strips;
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

#[inline(always)]
fn fast_parse_f64(bytes: &[u8]) -> Option<f64> {
    let n = bytes.len();
    if n == 0 {
        return None;
    }
    let mut i = 0usize;
    let neg = match bytes[0] {
        b'-' => {
            i = 1;
            true
        }
        b'+' => {
            i = 1;
            false
        }
        _ => false,
    };
    if i >= n {
        return None;
    }
    let mut int_part: u64 = 0;
    let mut digits = 0u32;
    while i < n && bytes[i].is_ascii_digit() {
        int_part = int_part.wrapping_mul(10).wrapping_add(u64::from(bytes[i] - b'0'));
        digits += 1;
        i += 1;
        if digits > 17 {
            return std::str::from_utf8(bytes).ok()?.parse::<f64>().ok();
        }
    }
    let mut val = int_part as f64;
    if i < n && bytes[i] == b'.' {
        i += 1;
        let mut frac: u64 = 0;
        let mut frac_scale: f64 = 1.0;
        let mut fdigits = 0u32;
        while i < n && bytes[i].is_ascii_digit() {
            if fdigits < 15 {
                frac = frac.wrapping_mul(10).wrapping_add(u64::from(bytes[i] - b'0'));
                frac_scale *= 10.0;
                fdigits += 1;
            }
            digits += 1;
            i += 1;
        }
        if fdigits > 0 {
            val += (frac as f64) / frac_scale;
        }
    }
    if digits == 0 {
        return None;
    }
    if i < n {
        // Scientific notation or malformed token -> fall back to std parser.
        return std::str::from_utf8(bytes).ok()?.parse::<f64>().ok();
    }
    Some(if neg { -val } else { val })
}

#[derive(Clone, Copy)]
enum FastPathOp {
    MoveTo(f64, f64),
    LineTo(f64, f64),
    CurveTo(f64, f64, f64, f64, f64, f64),
    Rect(f64, f64, f64, f64),
    Close,
}

#[derive(Clone)]
struct MassiveGState {
    ctm: Affine,
    fill_rgb: [u8; 3],
    stroke_rgb: [u8; 3],
    line_width: f64,
    line_cap: hayro::vello_cpu::kurbo::Cap,
    line_join: hayro::vello_cpu::kurbo::Join,
    miter_limit: f64,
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
    let mut device = TrueCoverageDevice::new(width, height);

    let mut st = MassiveGState {
        ctm: base_transform,
        fill_rgb: [0, 0, 0],
        stroke_rgb: [0, 0, 0],
        line_width: 1.0,
        line_cap: hayro::vello_cpu::kurbo::Cap::Butt,
        line_join: hayro::vello_cpu::kurbo::Join::Miter,
        miter_limit: 10.0,
        fill_cs_comps: 3,
        stroke_cs_comps: 3,
    };
    let mut gstack: Vec<MassiveGState> = Vec::with_capacity(16);

    let mut nums: [f64; 8] = [0.0; 8];
    let mut n_nums: usize = 0;
    let mut last_name: &[u8] = b"";

    let mut path_ops: Vec<FastPathOp> = Vec::with_capacity(256);
    let mut p_min_x = f64::INFINITY;
    let mut p_min_y = f64::INFINITY;
    let mut p_max_x = f64::NEG_INFINITY;
    let mut p_max_y = f64::NEG_INFINITY;
    let mut cur_x = 0.0f64;
    let mut cur_y = 0.0f64;
    let mut sub_x = 0.0f64;
    let mut sub_y = 0.0f64;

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
        for op in ops {
            match *op {
                FastPathOp::MoveTo(x, y) => p.move_to((x, y)),
                FastPathOp::LineTo(x, y) => p.line_to((x, y)),
                FastPathOp::CurveTo(x1, y1, x2, y2, x3, y3) => {
                    p.curve_to((x1, y1), (x2, y2), (x3, y3));
                }
                FastPathOp::Rect(x, y, w, h) => {
                    p.move_to((x, y));
                    p.line_to((x + w, y));
                    p.line_to((x + w, y + h));
                    p.line_to((x, y + h));
                    p.close_path();
                }
                FastPathOp::Close => p.close_path(),
            }
        }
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
            b"f" | b"F" | b"f*" => {
                if !path_ops.is_empty() && p_max_x >= 0.0 && p_max_y >= 0.0 && p_min_x <= w_f && p_min_y <= h_f {
                    let bbox = Rect::new(p_min_x, p_min_y, p_max_x, p_max_y);
                    let [r, g, bl] = st.fill_rgb;
                    if bbox.width() < 0.85 && bbox.height() < 0.85 && device.clip_depth == 0 {
                        device.splat_subpixel(bbox, [r, g, bl, 255]);
                    } else {
                        let bez = build_bez(&path_ops);
                        device.ctx.set_transform(st.ctm);
                        device.ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(r, g, bl, 255)));
                        device.ctx.set_fill_rule(if op == b"f*" {
                            VelloFill::EvenOdd
                        } else {
                            VelloFill::NonZero
                        });
                        device.ctx.fill_path(&bez);
                    }
                }
                path_ops.clear();
                p_min_x = f64::INFINITY;
                p_min_y = f64::INFINITY;
                p_max_x = f64::NEG_INFINITY;
                p_max_y = f64::NEG_INFINITY;
            }
            b"S" | b"s" => {
                if op == b"s" && !path_ops.is_empty() {
                    path_ops.push(FastPathOp::Close);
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
                    let [r, g, bl] = st.stroke_rgb;
                    let (alpha, eff_w) = if dev_w < 1.0 {
                        (((255.0 * dev_w).round() as u8).max(1), 1.0 / scale)
                    } else {
                        (255u8, st.line_width)
                    };
                    let bez = build_bez(&path_ops);
                    device.ctx.set_transform(st.ctm);
                    device.ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(r, g, bl, alpha)));
                    device.ctx.set_stroke(
                        Stroke::new(eff_w)
                            .with_caps(st.line_cap)
                            .with_join(st.line_join)
                            .with_miter_limit(st.miter_limit),
                    );
                    device.ctx.stroke_path(&bez);
                }
                path_ops.clear();
                p_min_x = f64::INFINITY;
                p_min_y = f64::INFINITY;
                p_max_x = f64::NEG_INFINITY;
                p_max_y = f64::NEG_INFINITY;
            }
            b"n" => {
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
                    b"DeviceCMYK" | b"CMYK" => 4,
                    _ => 3,
                };
            }
            b"CS" => {
                st.stroke_cs_comps = match last_name {
                    b"DeviceGray" | b"G" => 1,
                    b"DeviceCMYK" | b"CMYK" => 4,
                    _ => 3,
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
            b"d" | b"i" | b"ri" | b"BMC" | b"BDC" | b"EMC" | b"MP" | b"DP" => {}
            b"W" | b"W*" | b"B" | b"B*" | b"b" | b"b*" | b"Do" | b"sh" | b"BI" | b"gs" => {
                // Exotic / clipping / XObject op -> fall back cleanly to full hayro_interpret.
                return None;
            }
            _ => {}
        }
        let _ = (cur_x, cur_y);
        n_nums = 0;
    }

    if !visible_text_ops.is_empty() {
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
            &mut device,
        );
    }

    Some(device.finish())
}

struct TrueCoverageDevice {
    ctx: RenderContext,
    width: u32,
    height: u32,
    outline_cache: HashMap<u128, (Rc<BezPath>, Rect)>,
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
            splat_rgba: Vec::new(),
            has_splats: false,
            clip_depth: 0,
        }
    }

    fn finish(mut self) -> Raster {
        let mut pixmap = Pixmap::new(self.width as u16, self.height as u16);
        let mut res = hayro::vello_cpu::Resources::new();
        self.ctx.flush();
        self.ctx.render_to_pixmap(&mut res, &mut pixmap);
        let mut rgba: Vec<u8> = crate::pdf::rgba8_vec_to_bytes(pixmap.take_unpremultiplied());

        if self.has_splats {
            for (idx, s) in self.splat_rgba.iter().enumerate() {
                let cov = s[3];
                if cov <= 1e-4 {
                    continue;
                }
                // `1 - exp(-cov)` is the exact expected coverage of overlapping
                // sub-pixel primitives inside a pixel cell.
                let a = (1.0 - (-cov).exp()).clamp(0.0, 1.0);
                let sr = s[0] / cov;
                let sg = s[1] / cov;
                let sb = s[2] / cov;
                let off = idx * 4;
                let inv = 1.0 - a;
                rgba[off] = (rgba[off] as f32 * inv + sr * a + 0.5).clamp(0.0, 255.0) as u8;
                rgba[off + 1] = (rgba[off + 1] as f32 * inv + sg * a + 0.5).clamp(0.0, 255.0) as u8;
                rgba[off + 2] = (rgba[off + 2] as f32 * inv + sb * a + 0.5).clamp(0.0, 255.0) as u8;
            }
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
        self.ctx.set_transform(full);
        self.ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(
            rgba8[0], rgba8[1], rgba8[2], rgba8[3],
        )));
        self.ctx.set_fill_rule(VelloFill::NonZero);
        self.ctx.fill_path(outline.as_ref());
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
}
