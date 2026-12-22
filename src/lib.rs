#![forbid(unsafe_code)]

//! `reader-core` — Standalone high-performance pure-Rust PDF rendering engine.
//!
//! Combines:
//! - Hardened `hayro` + `vello_cpu` ISO 32000-1/2 rendering with lazy comment sanitization
//!   and strict resource/recursion guards (`pdf_fast`, `pdf`).
//! - Streaming random-access PDF parser for multi-gigabyte / degenerate page-tree documents
//!   (`pdf_stream`, native targets).
//! - Native PostScript Type 4 shading function VM (`ps_vm`).
//! - Form XObject DAG memoizer & offscreen tile/texture cache (`form_cache`).
//! - Multi-threaded Type 5 (lattice-form Gouraud) mesh rasterizer (`gouraud_mesh`).
//!   Free-form, Coons and tensor-product meshes are drawn by `hayro`.

mod clip_runs;
pub mod error;
mod form_cache;
mod gouraud_mesh;
mod groups;
#[cfg(not(target_arch = "wasm32"))]
mod parallel_deflate;
pub(crate) mod pdf;
#[allow(dead_code)]
pub mod pdf_fast;
#[cfg(not(target_arch = "wasm32"))]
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
pub use crate::pdf_fast::{FastPdf, RenderPath};
#[cfg(not(target_arch = "wasm32"))]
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
/// native targets for oversized files or deep/degenerate `/Pages` trees.
pub enum EngineDoc {
    InMemory(FastPdf),
    #[cfg(not(target_arch = "wasm32"))]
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
        let data = std::fs::read(path).map_err(|e| ReaderError::Pdf(e.to_string()))?;
        if pdf_fast::has_deep_page_tree(&data, 2_000) {
            Ok(Self::Streaming(StreamingPdf::open(path)?))
        } else {
            Ok(Self::InMemory(FastPdf::open(data)?))
        }
    }

    /// Open a PDF directly from an owned byte buffer.
    pub fn from_bytes(data: Vec<u8>) -> Result<Self> {
        Ok(Self::InMemory(FastPdf::open(data)?))
    }

    /// Total number of pages in the document.
    pub fn page_count(&self) -> usize {
        match self {
            Self::InMemory(d) => d.page_count(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Streaming(d) => d.page_count(),
        }
    }

    /// Page size `(width_pt, height_pt)` in PDF points (0-based `index`).
    pub fn page_size(&mut self, index: usize) -> Result<(f32, f32)> {
        match self {
            Self::InMemory(d) => d.page_size(index),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Streaming(d) => d.page_size(index),
        }
    }

    /// Render 0-based page `index` fitted so its longest edge equals `max_side_px`.
    pub fn render_fit(&mut self, index: usize, max_side_px: u32) -> Result<Raster> {
        match self {
            Self::InMemory(d) => d.render_fit(index, max_side_px),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Streaming(d) => d.render_fit(index, max_side_px),
        }
    }

    /// Create a reusable rendering session that persists parsed fonts, glyph
    /// outlines, XObject caches, and rasteriser buffers across multiple pages.
    pub fn session(&mut self) -> EngineSession<'_> {
        match self {
            Self::InMemory(d) => EngineSession::InMemory(d, pdf_fast::FastSessionCache::new()),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Streaming(d) => EngineSession::Streaming(d),
        }
    }
}

/// Reusable multi-page rendering session holding persistent `hayro::RenderCache`
/// and `vello_cpu` buffers across pages (eliminates redundant font/outline/XObject
/// reparsing and buffer reallocations when scrolling through a document).
pub enum EngineSession<'a> {
    InMemory(&'a FastPdf, pdf_fast::FastSessionCache<'a>),
    #[cfg(not(target_arch = "wasm32"))]
    Streaming(&'a mut StreamingPdf),
}

impl<'a> EngineSession<'a> {
    /// Page size `(width_pt, height_pt)` in PDF points (0-based `index`).
    pub fn page_size(&mut self, index: usize) -> Result<(f32, f32)> {
        match self {
            Self::InMemory(d, _) => d.page_size(index),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Streaming(d) => d.page_size(index),
        }
    }

    /// Render 0-based page `index` fitted so its longest edge equals `max_side_px`,
    /// reusing cached document resources across calls.
    pub fn render_fit(&mut self, index: usize, max_side_px: u32) -> Result<Raster> {
        match self {
            Self::InMemory(d, cache) => d.render_fit_with_session(index, max_side_px, cache),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Streaming(d) => d.render_fit(index, max_side_px),
        }
    }

    /// Which renderer drew the last page this session rendered.
    pub fn last_path(&self) -> Option<RenderPath> {
        match self {
            Self::InMemory(_, cache) => cache.last_path(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Streaming(d) => d.last_path(),
        }
    }
}
