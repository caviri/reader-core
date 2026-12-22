//! A simple PDF font maps one byte to one glyph. Learn this mapping from
//! actual text drawn by the interpreter. Once all bytes in a small label
//! have been seen, positioning needs only the measured advances and areas.
//! Font substitution, encodings and PDF widths still belong to hayro.

use hayro::hayro_syntax::content::{ops::TypedInstruction, TypedIter};
use hayro::hayro_syntax::object::{Name, Object};
use hayro::hayro_syntax::page::Resources;
use hayro::vello_cpu::kurbo::{Affine, Rect};

use super::canvas::Canvas;

#[derive(Clone, Copy)]
pub(super) struct Metric {
    pub bbox: Rect,
    pub area: f64,
    pub advance: f64,
}

pub(super) struct Labels {
    // One resource at a time keeps the cache independent of page length.
    name: Vec<u8>,
    simple: bool,
    glyphs: Box<[Option<Metric>; 256]>,
    codes: Vec<u8>,
    matrix: Option<Affine>,
    show: Option<std::ops::Range<usize>>,
}

impl Labels {
    pub(super) fn new() -> Self {
        Self {
            name: Vec::new(),
            simple: false,
            glyphs: Box::new([None; 256]),
            codes: Vec::new(),
            matrix: None,
            show: None,
        }
    }

    /// Names may stand for other fonts from here on: the resources changed.
    pub(super) fn forget(&mut self) {
        self.name.clear();
        self.simple = false;
    }

    pub(super) fn begin(&mut self) {
        self.matrix = Some(Affine::IDENTITY);
        self.show = None;
    }

    pub(super) fn observe(&mut self, op: &[u8], args: &[f64], raw: std::ops::Range<usize>) {
        let Some(matrix) = self.matrix else { return };
        // A single show, placed by a matrix. Leave multi-show text, line
        // breaks and adjustments to hayro.
        if self.show.is_some() {
            self.matrix = None;
            return;
        }
        match (op, args) {
            // The caller does not ask for a label to be drawn unless the
            // spacing, scale and rise in force have their initial values.
            (b"Tf" | b"TL" | b"Tc" | b"Tw" | b"Tz" | b"Ts", _) => {}
            (b"Td" | b"TD", &[x, y]) => self.matrix = Some(matrix * Affine::translate((x, y))),
            (b"Tm", &[a, b, c, d, e, f]) => self.matrix = Some(Affine::new([a, b, c, d, e, f])),
            (b"Tj" | b"TJ", _) if raw.len() <= 4096 => self.show = Some(raw),
            _ => self.matrix = None,
        }
    }

    fn read_codes(&mut self, show: &[u8]) -> Option<()> {
        self.codes.clear();
        let mut iter = TypedIter::new(show);
        match iter.next()? {
            TypedInstruction::ShowText(text) => self.codes.extend_from_slice(text.0.as_bytes()),
            TypedInstruction::ShowTexts(text) => {
                for item in text.0.iter::<Object<'_>>() {
                    let Object::String(s) = item else { return None };
                    self.codes.extend_from_slice(s.as_bytes());
                }
            }
            _ => return None,
        }
        Some(())
    }

    /// Advances are the font's own, so this is only for text without
    /// character or word spacing, horizontal scaling or rise.
    pub(super) fn draw(
        &mut self,
        resources: &Resources<'_>,
        canvas: &mut Canvas,
        ctm: Affine,
        name: &[u8],
        size: f64,
        text: &[u8],
    ) -> bool {
        let (Some(matrix), Some(show)) = (self.matrix, self.show.take()) else {
            return false;
        };
        let transform = ctm * matrix * Affine::scale(size / 1000.);
        if !transform.is_finite()
            || super::max_scale_factor(transform) > 0.0005
            || !canvas.can_accumulate_type()
        {
            return false;
        }
        if self.name != name {
            self.name.clear();
            self.name.extend_from_slice(name);
            self.glyphs.fill(None);
            self.simple = Name::new(name)
                .and_then(|n| resources.get_font(&n))
                .and_then(|d| d.get::<Name<'_>>(b"Subtype"))
                .is_some_and(|kind| matches!(kind.as_ref(), b"Type1" | b"MMType1" | b"TrueType"));
        }
        if !self.simple || self.read_codes(&text[show]).is_none() {
            return false;
        }
        // Check all bounds before depositing any ink. An unusually tall
        // glyph can still be visible at a very small nominal point size.
        let [a, b, c, d, _, _] = transform.as_coeffs();
        for &byte in &self.codes {
            let Some(g) = self.glyphs[byte as usize] else {
                canvas.measuring = Some(Vec::with_capacity(self.codes.len()));
                return false;
            };
            let (w, h) = (g.bbox.width(), g.bbox.height());
            if a.abs() * w + c.abs() * h >= 0.5 || b.abs() * w + d.abs() * h >= 0.5 {
                return false;
            }
        }
        let scale = transform.determinant().abs();
        let mut cursor = transform;
        for &byte in &self.codes {
            let g = self.glyphs[byte as usize].unwrap();
            canvas.deposit(cursor.transform_rect_bbox(g.bbox), scale * g.area);
            cursor = cursor.pre_translate((g.advance, 0.).into());
        }
        true
    }

    pub(super) fn remember(&mut self, metrics: Vec<Metric>) {
        if metrics.len() != self.codes.len() {
            self.simple = false;
            return;
        }
        for (&byte, metric) in self.codes.iter().zip(metrics) {
            self.glyphs[byte as usize] = Some(metric);
        }
    }
}
