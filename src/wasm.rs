//! Minimal optional `wasm-bindgen` bindings for the static browser Grid demo.
//!
//! Enabled strictly via `--features wasm` so default native builds carry zero
//! WebAssembly dependencies.

use wasm_bindgen::prelude::*;

use crate::{pdf_fast::FastPersistentState, CjkFont, EngineDoc};
use std::cell::RefCell;

#[cfg(test)]
mod tests;
mod text;
pub(crate) use text::reverse::split_arrays;

const MAX_RENDER_EDGE: u32 = 6400;
const MAX_RENDER_PIXELS: u32 = 32_000_000;

fn render_edge(requested: u32, w: f64, h: f64) -> u32 {
    let mut edge = requested.clamp(32, MAX_RENDER_EDGE);
    if edge * edge <= MAX_RENDER_PIXELS {
        return edge;
    }
    // Fit rounds the shorter edge. Budget the actual canvas, since
    // rounding up by even a fraction of a pixel can add a whole row.
    let mut low = 32;
    while low < edge {
        let mid = (low + edge).div_ceil(2);
        if crate::pdf::PageTarget::Fit(mid)
            .resolve(w, h)
            .is_ok_and(|(width, height, _)| width * height <= MAX_RENDER_PIXELS)
        {
            low = mid;
        } else {
            edge = mid - 1;
        }
    }
    low
}

/// RGBA bitmap returned to JavaScript from `WasmDoc::renderPage`.
#[wasm_bindgen]
pub struct RenderedPage {
    width: u32,
    height: u32,
    data: Vec<u8>,
}

#[wasm_bindgen]
impl RenderedPage {
    #[wasm_bindgen(getter)]
    pub fn width(&self) -> u32 {
        self.width
    }

    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Consume and return raw RGBA bytes as a `Uint8Array`.
    #[wasm_bindgen(js_name = takeData)]
    pub fn take_data(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.data)
    }
}

#[wasm_bindgen]
impl CjkFont {
    /// Load a reusable local face. Use index zero for standalone fonts.
    #[wasm_bindgen(constructor)]
    pub fn from_bytes(bytes: &[u8], face_index: u32) -> std::result::Result<CjkFont, JsError> {
        if bytes.len() > 64 << 20 {
            return Err(JsError::new("substitute font exceeds 64 MiB"));
        }
        Ok(CjkFont::new(bytes.to_vec(), face_index)?)
    }
}

/// Minimal PDF document handle exposed to browser Web Workers.
#[wasm_bindgen]
pub struct WasmDoc {
    // Existing read-only JS accessors can populate the sparse page index.
    inner: RefCell<EngineDoc>,
    persistent: FastPersistentState,
}

#[wasm_bindgen]
impl WasmDoc {
    /// Open a PDF from raw bytes in memory.
    #[wasm_bindgen(constructor)]
    pub fn open(bytes: &[u8]) -> std::result::Result<WasmDoc, JsError> {
        let inner =
            EngineDoc::from_bytes(bytes.to_vec()).map_err(|e| JsError::new(&e.to_string()))?;
        Ok(Self {
            inner: RefCell::new(inner),
            persistent: FastPersistentState::new(),
        })
    }

    /// Attach a local substitute for unembedded Chinese, Japanese and Korean CID fonts.
    #[wasm_bindgen(js_name = openWithCjkFont)]
    pub fn open_with_cjk_font(
        bytes: &[u8],
        font: &CjkFont,
    ) -> std::result::Result<WasmDoc, JsError> {
        let inner = EngineDoc::from_bytes(bytes.to_vec())?.with_cjk_font(font);
        Ok(Self {
            inner: RefCell::new(inner),
            persistent: FastPersistentState::new(),
        })
    }

    /// Viewer magnification for zoom-dependent layers, default 1.0.
    #[wasm_bindgen(js_name = setLayerZoom)]
    pub fn set_layer_zoom(&mut self, zoom: f64) -> std::result::Result<(), JsError> {
        Ok(self.inner.get_mut().set_layer_zoom(zoom)?)
    }

    /// Total number of pages in the opened PDF.
    #[wasm_bindgen(js_name = pageCount)]
    pub fn page_count(&self) -> usize {
        self.inner.borrow().page_count()
    }

    /// Header version, upgraded if the document's catalog specifies a later version.
    #[wasm_bindgen(js_name = pdfVersion)]
    pub fn pdf_version(&self) -> Option<String> {
        self.inner.borrow_mut().pdf_version().map(str::to_owned)
    }

    /// Page label to display for the 0-based index. This can be empty.
    #[wasm_bindgen(js_name = pageLabel)]
    pub fn page_label(&self, page: usize) -> std::result::Result<String, JsError> {
        Ok(self.inner.borrow_mut().page_label(page)?)
    }

    /// Page width in PDF points (0-based index).
    #[wasm_bindgen(js_name = pageWidth)]
    pub fn page_width(&self, page: usize) -> f32 {
        self.inner
            .borrow_mut()
            .page_size(page)
            .map(|(w, _)| w)
            .unwrap_or(612.0)
    }

    /// Page height in PDF points (0-based index).
    #[wasm_bindgen(js_name = pageHeight)]
    pub fn page_height(&self, page: usize) -> f32 {
        self.inner
            .borrow_mut()
            .page_size(page)
            .map(|(_, h)| h)
            .unwrap_or(792.0)
    }

    /// Raw JPEG bytes of the page's ISO 32000-1 §12.3.4 `/Thumb` stream when
    /// eligible for `(req_w, req_h)`, for off-thread `createImageBitmap` decoding.
    #[wasm_bindgen(js_name = pageThumbBlob)]
    pub fn page_thumb_blob(&self, page: usize, req_w: u32, req_h: u32) -> Option<Vec<u8>> {
        match &*self.inner.borrow() {
            EngineDoc::InMemory(doc) => doc.thumb_jpeg_bytes(page, req_w, req_h),
            EngineDoc::Streaming(_) => None,
        }
    }

    /// Render 0-based `page` fitted so its longest edge is `maxEdge` pixels
    /// (32–6400 px, reduced as needed for the 32-megapixel budget).
    #[wasm_bindgen(js_name = renderPage)]
    pub fn render_page(
        &mut self,
        page: usize,
        max_edge: u32,
    ) -> std::result::Result<RenderedPage, JsError> {
        let doc = self.inner.get_mut();
        let (w, h) = match doc {
            EngineDoc::InMemory(fast) => fast.page(page).map(|p| {
                let (w, h, _) = fast.boxes.geometry(p);
                (w, h)
            }),
            EngineDoc::Streaming(stream) => stream.page_dimensions(page),
        }
        .map_err(|e| JsError::new(&e.to_string()))?;
        let clamped = render_edge(max_edge, w, h);
        let raster = match doc {
            EngineDoc::InMemory(fast) => {
                fast.render_fit_with_persistent(page, clamped, &mut self.persistent)
            }
            EngineDoc::Streaming(stream) => stream.render_fit(page, clamped),
        }
        .map_err(|e| JsError::new(&e.to_string()))?;
        Ok(RenderedPage {
            width: raster.width,
            height: raster.height,
            data: raster.rgba,
        })
    }

    /// Extract positioned text lines on 0-based `page` as a JSON array of
    /// `{ "text": string, "x": number, "y": number, "w": number, "h": number }`
    /// with coordinates normalized to `[0..1]` top-left page space.
    #[wasm_bindgen(js_name = pageText)]
    pub fn page_text(&self, page: usize) -> String {
        text::lines(&mut self.inner.borrow_mut(), page, None)
    }

    /// Extract selection rectangles in the normalized coordinates of
    /// `renderPage(page, maxEdge)`, including fixed-size annotations.
    #[wasm_bindgen(js_name = pageTextAtSize)]
    pub fn page_text_at_size(&self, page: usize, max_edge: u32) -> String {
        text::lines(&mut self.inner.borrow_mut(), page, Some(max_edge))
    }
}
