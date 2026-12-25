#![forbid(unsafe_code)]

//! `reader-core` — Standalone high-performance pure-Rust PDF rendering engine.
//!
//! Combines:
//! - Hardened `hayro` + `vello_cpu` ISO 32000-1/2 rendering with lazy comment sanitization
//!   and strict resource/recursion guards (`pdf_fast`, `pdf`).
//! - Streaming random-access PDF parser for multi-gigabyte / degenerate page-tree documents
//!   (`pdf_stream`, from disk on native or from memory on either target).
//! - Native PostScript Type 4 shading function VM (`ps_vm`).
//! - Form XObject DAG memoizer & offscreen tile/texture cache (`form_cache`).
//! - Multi-threaded Type 5 (lattice-form Gouraud) mesh rasterizer (`gouraud_mesh`).
//!   Free-form, Coons and tensor-product meshes are drawn by `hayro`.

mod clip_runs;
pub mod error;
mod fonts;
mod form_cache;
mod gouraud_mesh;
mod groups;
#[cfg(not(target_arch = "wasm32"))]
mod parallel_deflate;
pub(crate) mod pdf;
#[allow(dead_code)]
pub mod pdf_fast;
pub mod pdf_stream;
pub mod pdf_thumb;
pub mod ps_vm;
pub mod raster;
mod round_marks;
pub(crate) mod settled;
#[cfg(feature = "wasm")]
pub mod wasm;
mod winding;

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

pub use crate::error::{ReaderError, Result};
pub use crate::fonts::CjkFont;
pub use crate::pdf_fast::{FastPdf, RenderPath};
pub use crate::pdf_stream::StreamingPdf;
pub use crate::raster::Raster;

/// Files larger than this are read from disk a page at a time.
#[cfg(not(target_arch = "wasm32"))]
const STREAMING_ABOVE_BYTES: u64 = 128 * 1024 * 1024;

/// The largest file read whole into memory after the streaming reader has
/// refused it. Past this the refusal stands: holding the file would cost more
/// than the page is worth.
#[cfg(not(target_arch = "wasm32"))]
const IN_MEMORY_FALLBACK_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Unified PDF document handle that automatically chooses between the in-memory
/// fast path (`FastPdf`) and the low-RAM streaming reader (`StreamingPdf`) on
/// oversized native files or unusually deep `/Pages` trees.
#[allow(
    clippy::large_enum_variant,
    reason = "The public variants accept document handles by value"
)]
pub enum EngineDoc {
    InMemory(FastPdf),
    Streaming(StreamingPdf),
}

impl EngineDoc {
    /// Open a PDF from disk, automatically selecting in-memory or streaming mode.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let len = std::fs::metadata(path)
            .map_err(|e| ReaderError::Pdf(e.to_string()))?
            .len();
        if len > STREAMING_ABOVE_BYTES {
            // The streaming reader has its own, narrower parser. A large file
            // it cannot read (encrypted, or a cross-reference layout it does
            // not follow) is still a file the in-memory reader may open, so
            // its refusal is not the document's.
            let refused = match StreamingPdf::open(path) {
                Ok(doc) => return Ok(Self::Streaming(doc)),
                Err(e) => e,
            };
            if len > IN_MEMORY_FALLBACK_BYTES {
                return Err(refused);
            }
            let data = std::fs::read(path).map_err(|e| ReaderError::Pdf(e.to_string()))?;
            return FastPdf::open(data).map(Self::InMemory).map_err(|_| refused);
        }
        Self::from_bytes(std::fs::read(path).map_err(|e| ReaderError::Pdf(e.to_string()))?)
    }

    /// Open an owned buffer. Both native and WebAssembly get iterative page-tree
    /// traversal for unusually deep documents, without a temporary file.
    pub fn from_bytes(mut data: Vec<u8>) -> Result<Self> {
        let prepared = pdf_fast::prepare_document(&mut data);
        if prepared.iterative {
            return StreamingPdf::from_bytes(data).map(Self::Streaming);
        }
        let fast = FastPdf::open_prepared(data)?;
        if prepared.needs_brotli(fast.pdf()) {
            return StreamingPdf::from_bytes(fast.pdf().data().clone()).map(Self::Streaming);
        }
        Ok(Self::InMemory(fast))
    }

    /// Use this local face to substitute missing CJK CID fonts.
    /// Embedded fonts and the standard 14 PDF fonts keep their own programs.
    /// A font can be shared by several documents without copying its bytes.
    pub fn with_cjk_font(mut self, font: &CjkFont) -> Self {
        match &mut self {
            Self::InMemory(doc) => {
                doc.settings = font.settings();
                #[cfg(not(target_arch = "wasm32"))]
                doc.watch_fonts();
            }
            Self::Streaming(doc) => doc.settings = font.settings(),
        }
        self
    }

    /// Draw fonts that the document names but does not carry with the faces of
    /// that very name installed on this computer. Without this the result is
    /// the same everywhere. The standard 14 fonts always keep the bundled
    /// programs. Encrypted documents and those read a page at a time, or over
    /// 64 MiB, keep the usual substitutes.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn with_system_fonts(mut self) -> Self {
        if let Self::InMemory(doc) = &mut self {
            doc.installed = Some(Default::default());
            doc.watch_fonts();
        }
        self
    }

    /// Set the viewer magnification used by optional layer rules. A value
    /// of 1.0 is actual size. Rendering at more pixels for a high-density
    /// display does not change the selected layers.
    pub fn set_layer_zoom(&mut self, zoom: f64) -> Result<()> {
        if !zoom.is_finite() || zoom <= 0. {
            return Err(ReaderError::Other(
                "magnification must be positive and finite".into(),
            ));
        }
        match self {
            Self::InMemory(d) => d.set_layer_zoom(zoom),
            Self::Streaming(d) => d.layer_zoom = zoom,
        }
        Ok(())
    }

    /// Total number of pages in the document.
    pub fn page_count(&self) -> usize {
        match self {
            Self::InMemory(d) => d.page_count(),
            Self::Streaming(d) => d.page_count(),
        }
    }

    /// Page size `(width_pt, height_pt)` in PDF points (0-based `index`).
    pub fn page_size(&mut self, index: usize) -> Result<(f32, f32)> {
        match self {
            Self::InMemory(d) => d.page_size(index),
            Self::Streaming(d) => d.page_size(index),
        }
    }

    /// Declared base specification version, taking the active catalog
    /// into account. This is not a validation of all features in the file.
    pub fn pdf_version(&mut self) -> Option<&'static str> {
        match self {
            Self::InMemory(d) => d.pdf_version(),
            Self::Streaming(d) => d.pdf_version(),
        }
    }

    /// Display label for a zero-based page, preserving empty labels, prefixes
    /// and alternate numbering. Without labels, return its physical number.
    pub fn page_label(&mut self, index: usize) -> Result<String> {
        match self {
            Self::InMemory(d) => d.page_label(index),
            Self::Streaming(d) => d.page_label(index),
        }
    }

    /// Render 0-based page `index` fitted so its longest edge equals `max_side_px`.
    pub fn render_fit(&mut self, index: usize, max_side_px: u32) -> Result<Raster> {
        match self {
            Self::InMemory(d) => d.render_fit(index, max_side_px),
            Self::Streaming(d) => d.render_fit(index, max_side_px),
        }
    }

    /// Create a reusable rendering session that persists parsed fonts, glyph
    /// outlines, XObject caches, and rasteriser buffers across multiple pages.
    pub fn session(&mut self) -> EngineSession<'_> {
        match self {
            Self::InMemory(d) => EngineSession::InMemory(d, pdf_fast::FastSessionCache::new()),
            Self::Streaming(d) => EngineSession::Streaming(d),
        }
    }
}

/// Reusable multi-page rendering session holding persistent `hayro::RenderCache`
/// and `vello_cpu` buffers across pages (eliminates redundant font/outline/XObject
/// reparsing and buffer reallocations when scrolling through a document).
#[allow(
    clippy::large_enum_variant,
    reason = "Keep the public cache argument and avoid allocating for each session"
)]
pub enum EngineSession<'a> {
    InMemory(&'a FastPdf, pdf_fast::FastSessionCache<'a>),
    Streaming(&'a mut StreamingPdf),
}

impl<'a> EngineSession<'a> {
    /// Display label for a zero-based page. See [EngineDoc::page_label].
    pub fn page_label(&mut self, index: usize) -> Result<String> {
        match self {
            Self::InMemory(d, _) => d.page_label(index),
            Self::Streaming(d) => d.page_label(index),
        }
    }

    /// Page size `(width_pt, height_pt)` in PDF points (0-based `index`).
    pub fn page_size(&mut self, index: usize) -> Result<(f32, f32)> {
        match self {
            Self::InMemory(d, _) => d.page_size(index),
            Self::Streaming(d) => d.page_size(index),
        }
    }

    /// Render 0-based page `index` fitted so its longest edge equals `max_side_px`,
    /// reusing cached document resources across calls.
    pub fn render_fit(&mut self, index: usize, max_side_px: u32) -> Result<Raster> {
        match self {
            Self::InMemory(d, cache) => d.render_fit_with_session(index, max_side_px, cache),
            Self::Streaming(d) => d.render_fit(index, max_side_px),
        }
    }

    /// Which renderer drew the last page this session rendered.
    pub fn last_path(&self) -> Option<RenderPath> {
        match self {
            Self::InMemory(_, cache) => cache.last_path(),
            Self::Streaming(d) => d.last_path(),
        }
    }
}
