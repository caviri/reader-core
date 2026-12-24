//! Unhinted application outlines in the 1000-unit PDF text space.
use harfrust::Font;
use hayro::kurbo::BezPath;
use skrifa::{DrawMemory, GlyphId, PathSink, ScalerFont};

pub(super) fn path(font: &Font, id: GlyphId) -> Option<BezPath> {
    let scaler = ScalerFont::unhinted(font.clone(), Some(1000.));
    let mut pen = Pen(BezPath::new());
    scaler
        .outline(id)?
        .draw(DrawMemory::Scratch, &mut pen)
        .ok()?;
    (!pen.0.is_empty()).then_some(pen.0)
}

struct Pen(BezPath);

impl PathSink for Pen {
    fn move_to(&mut self, x: f32, y: f32) {
        self.0.move_to((x, y))
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.0.line_to((x, y))
    }
    fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        self.0.quad_to((cx, cy), (x, y))
    }
    fn curve_to(&mut self, u: f32, v: f32, s: f32, t: f32, x: f32, y: f32) {
        self.0.curve_to((u, v), (s, t), (x, y))
    }
    fn close(&mut self) {
        self.0.close_path()
    }
}
