//! Minimal optional `wasm-bindgen` bindings for the static browser Grid demo.
//!
//! Enabled strictly via `--features wasm` so default native builds carry zero
//! WebAssembly dependencies.

use hayro::hayro_interpret::font::Glyph;
use hayro::hayro_interpret::{
    interpret_page, BlendMode, ClipPath, Context, Device, GlyphDrawMode, Image, InterpreterCache,
    InterpreterSettings, Paint, PathDrawMode, SoftMask, TransformExt,
};
use hayro::vello_cpu::kurbo::{Affine, BezPath, Rect};
use wasm_bindgen::prelude::*;

use crate::pdf_fast::{FastPdf, FastPersistentState};

const MAX_RENDER_EDGE: u32 = 3600;
const MAX_RENDER_PIXELS: f64 = 16_000_000.0;
const UNITS_PER_EM: f64 = 1000.0;
const LINE_BREAK_EM: f32 = 0.5;
const WORD_GAP_EM: f32 = 0.7;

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

/// Minimal PDF document handle exposed to browser Web Workers.
#[wasm_bindgen]
pub struct WasmDoc {
    inner: FastPdf,
    persistent: FastPersistentState,
}

#[wasm_bindgen]
impl WasmDoc {
    /// Open a PDF from raw bytes in memory.
    #[wasm_bindgen(constructor)]
    pub fn open(bytes: &[u8]) -> std::result::Result<WasmDoc, JsError> {
        let inner = FastPdf::open(bytes.to_vec()).map_err(|e| JsError::new(&e.to_string()))?;
        Ok(Self {
            inner,
            persistent: FastPersistentState::new(),
        })
    }

    /// Total number of pages in the opened PDF.
    #[wasm_bindgen(js_name = pageCount)]
    pub fn page_count(&self) -> usize {
        self.inner.page_count()
    }

    /// Page width in PDF points (0-based index).
    #[wasm_bindgen(js_name = pageWidth)]
    pub fn page_width(&self, page: usize) -> f32 {
        self.inner.page_size(page).map(|(w, _)| w).unwrap_or(612.0)
    }

    /// Page height in PDF points (0-based index).
    #[wasm_bindgen(js_name = pageHeight)]
    pub fn page_height(&self, page: usize) -> f32 {
        self.inner.page_size(page).map(|(_, h)| h).unwrap_or(792.0)
    }

    /// Raw JPEG bytes of the page's ISO 32000-1 §12.3.4 `/Thumb` stream when
    /// eligible for `(req_w, req_h)`, for off-thread `createImageBitmap` decoding.
    #[wasm_bindgen(js_name = pageThumbBlob)]
    pub fn page_thumb_blob(&self, page: usize, req_w: u32, req_h: u32) -> Option<Vec<u8>> {
        self.inner.thumb_jpeg_bytes(page, req_w, req_h)
    }

    /// Render 0-based `page` fitted so its longest edge is `maxEdge` pixels
    /// (up to 3600 px, safely capped at <= 16 MP total pixels).
    #[wasm_bindgen(js_name = renderPage)]
    pub fn render_page(
        &mut self,
        page: usize,
        max_edge: u32,
    ) -> std::result::Result<RenderedPage, JsError> {
        let mut clamped = max_edge.clamp(32, MAX_RENDER_EDGE);
        if let Ok((wpt, hpt)) = self.inner.page_size(page) {
            let w = f64::from(wpt).max(1.0);
            let h = f64::from(hpt).max(1.0);
            let longest = w.max(h);
            let est_w = w * f64::from(clamped) / longest;
            let est_h = h * f64::from(clamped) / longest;
            let area = est_w * est_h;
            if area > MAX_RENDER_PIXELS {
                let shrink = (MAX_RENDER_PIXELS / area).sqrt();
                clamped = ((f64::from(clamped) * shrink).floor() as u32).max(32);
            }
        }
        let raster = self
            .inner
            .render_fit_with_persistent(page, clamped, &mut self.persistent)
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
        let Some(pdf_page) = self.inner.pdf().pages().get(page) else {
            return String::from("[]");
        };
        let (pw, ph) = pdf_page.render_dimensions();
        let inv_w = 1.0 / pw.max(1.0);
        let inv_h = 1.0 / ph.max(1.0);

        let cache = InterpreterCache::new();
        let settings = InterpreterSettings::default();
        let mut context = Context::new(
            pdf_page.initial_transform(true).to_kurbo(),
            Rect::new(0.0, 0.0, pw as f64, ph as f64),
            &cache,
            pdf_page.xref(),
            settings,
        );
        let mut collector = TextCollector::default();
        interpret_page(pdf_page, &mut context, &mut collector);
        let lines = collector.into_lines();

        let mut out = String::with_capacity(lines.len() * 64 + 2);
        out.push('[');
        for (i, line) in lines.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let nx = (line.x * inv_w).clamp(0.0, 1.0);
            let ny = (line.y * inv_h).clamp(0.0, 1.0);
            let nw = (line.w * inv_w).clamp(0.001, 1.0);
            let nh = (line.h * inv_h).clamp(0.001, 1.0);
            out.push_str("{\"text\":");
            push_json_str(&mut out, &line.text);
            out.push_str(&format!(
                ",\"x\":{nx:.5},\"y\":{ny:.5},\"w\":{nw:.5},\"h\":{nh:.5}}}"
            ));
        }
        out.push(']');
        out
    }
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

struct PositionedGlyph {
    x: f32,
    y: f32,
    em: f32,
    text: String,
}

struct ExtractedLine {
    text: String,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

struct LineBuilder {
    baseline: f32,
    text: String,
    min_x: f32,
    max_x: f32,
    max_em: f32,
    prev_x: f32,
    prev_em: f32,
}

impl LineBuilder {
    fn new(g: &PositionedGlyph) -> Self {
        Self {
            baseline: g.y,
            text: g.text.clone(),
            min_x: g.x,
            max_x: g.x + g.em * 0.6,
            max_em: g.em,
            prev_x: g.x,
            prev_em: g.em,
        }
    }

    fn push(&mut self, g: &PositionedGlyph) {
        let adv = g.x - self.prev_x;
        if adv > self.prev_em * WORD_GAP_EM && !self.text.ends_with(' ') {
            self.text.push(' ');
        }
        self.text.push_str(&g.text);
        self.min_x = self.min_x.min(g.x);
        self.max_x = self.max_x.max(g.x + g.em * 0.6);
        self.max_em = self.max_em.max(g.em);
        self.prev_x = g.x;
        self.prev_em = g.em;
        self.baseline = g.y;
    }

    fn finish(self) -> Option<ExtractedLine> {
        let text = self.text.trim().to_string();
        if text.is_empty() {
            return None;
        }
        Some(ExtractedLine {
            text,
            x: self.min_x,
            y: self.baseline - self.max_em * 0.8,
            w: (self.max_x - self.min_x).max(1.0),
            h: self.max_em.max(1.0),
        })
    }
}

#[derive(Default)]
struct TextCollector {
    glyphs: Vec<PositionedGlyph>,
}

impl TextCollector {
    fn into_lines(mut self) -> Vec<ExtractedLine> {
        if self.glyphs.is_empty() {
            return Vec::new();
        }
        let mut sizes: Vec<f32> = self.glyphs.iter().map(|g| g.em).collect();
        sizes.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median_em = sizes[sizes.len() / 2].max(1.0);
        let tol = median_em * LINE_BREAK_EM;

        self.glyphs.sort_by(|a, b| {
            let ra = (a.y / tol).round();
            let rb = (b.y / tol).round();
            ra.partial_cmp(&rb)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.x.partial_cmp(&b.x).unwrap_or(std::cmp::Ordering::Equal))
        });

        let mut lines = Vec::new();
        let mut cur: Option<LineBuilder> = None;
        for g in &self.glyphs {
            match cur.as_mut() {
                Some(line) if (g.y - line.baseline).abs() <= tol => line.push(g),
                _ => {
                    if let Some(done) = cur.take().and_then(LineBuilder::finish) {
                        lines.push(done);
                    }
                    cur = Some(LineBuilder::new(g));
                }
            }
        }
        if let Some(done) = cur.and_then(LineBuilder::finish) {
            lines.push(done);
        }
        lines
    }
}

impl<'a> Device<'a> for TextCollector {
    fn draw_glyph(
        &mut self,
        glyph: &Glyph<'a>,
        transform: Affine,
        glyph_transform: Affine,
        _paint: &Paint<'a>,
        _draw_mode: &GlyphDrawMode,
    ) {
        let Some(unicode) = glyph.as_unicode() else {
            return;
        };
        let text = match unicode {
            hayro::hayro_interpret::hayro_cmap::BfString::Char(c) => c.to_string(),
            hayro::hayro_interpret::hayro_cmap::BfString::String(s) => s,
        };
        if text.chars().all(char::is_whitespace) {
            return;
        }
        let c = (transform * glyph_transform).as_coeffs();
        let y_scale = (c[1] * c[1] + c[3] * c[3]).sqrt();
        let em = (y_scale * UNITS_PER_EM) as f32;
        self.glyphs.push(PositionedGlyph {
            x: c[4] as f32,
            y: c[5] as f32,
            em: if em.is_finite() && em > 0.0 { em } else { 1.0 },
            text,
        });
    }

    fn set_soft_mask(&mut self, _: Option<SoftMask<'a>>) {}
    fn set_blend_mode(&mut self, _: BlendMode) {}
    fn draw_path(&mut self, _: &BezPath, _: Affine, _: &Paint<'a>, _: &PathDrawMode) {}
    fn push_clip_path(&mut self, _: &ClipPath) {}
    fn push_transparency_group(&mut self, _: f32, _: Option<SoftMask<'a>>, _: BlendMode) {}
    fn draw_image(&mut self, _: Image<'a, '_>, _: Affine) {}
    fn pop_clip_path(&mut self) {}
    fn pop_transparency_group(&mut self) {}
    fn draw_rect(&mut self, _: &Rect, _: Affine, _: &Paint<'a>, _: &PathDrawMode) {}
}
