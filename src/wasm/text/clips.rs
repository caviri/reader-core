//! Selection uses device-space clipping, including a Form's implicit BBox.
//! A bounding box alone cannot exclude the hole of an even-odd clip.
use hayro::hayro_interpret::{ClipPath, FillRule};
use hayro::kurbo::{BezPath, Line, ParamCurve, ParamCurveExtrema, PathEl, Point, Rect, Shape};

const MAX_ELEMENTS: usize = 65536;
const MAX_TESTS: usize = 8 << 20;

#[derive(Default)]
pub(super) struct Clips {
    boxes: Vec<Rect>,
    shapes: Vec<(usize, BezPath, FillRule)>,
    elements: usize,
    tests: usize,
}

impl Clips {
    pub fn push_rect(&mut self, rect: Rect) {
        self.boxes.push(
            self.boxes
                .last()
                .map_or(rect, |outer| outer.intersect(rect)),
        );
    }

    pub fn push(&mut self, clip: &ClipPath) {
        // The interpreter dispatches ordinary rectangles to push_rect.
        // Close each open contour for winding tests, as PDF does for fills.
        if clip.path.elements().len() > MAX_ELEMENTS - self.elements || !clip.path.is_finite() {
            self.push_rect(Rect::ZERO);
            return;
        }
        let mut path = BezPath::new();
        let mut open = false;
        for &el in clip.path.elements() {
            if open && matches!(el, PathEl::MoveTo(_)) {
                path.close_path();
            }
            path.push(el);
            open = !matches!(el, PathEl::ClosePath);
        }
        if open {
            path.close_path();
        }
        if path.elements().len() > MAX_ELEMENTS - self.elements {
            self.push_rect(Rect::ZERO);
            return;
        }
        self.push_rect(path.bounding_box());
        self.elements += path.elements().len();
        self.shapes.push((self.boxes.len(), path, clip.fill));
    }

    pub fn pop(&mut self) {
        if self
            .shapes
            .last()
            .is_some_and(|(depth, _, _)| *depth == self.boxes.len())
        {
            if let Some((_, path, _)) = self.shapes.pop() {
                self.elements -= path.elements().len();
            }
        }
        self.boxes.pop();
    }

    pub fn visible(&mut self, rect: Rect) -> Option<Rect> {
        let rect = self
            .boxes
            .last()
            .map_or(rect, |outer| outer.intersect(rect));
        if !rect.is_finite() || rect.is_zero_area() {
            return None;
        }
        // Never infer visibility from the bounding box if testing the
        // actual clip would exceed the page's work allowance.
        if self.elements > MAX_TESTS - self.tests {
            return None;
        }
        self.tests += self.elements;
        self.shapes
            .iter()
            .all(|(_, p, rule)| overlaps(p, *rule, rect))
            .then_some(rect)
    }
}

/// If no boundary meets the box, winding is constant throughout. Otherwise
/// retain partially clipped glyphs, even when their centre is outside.
fn overlaps(path: &BezPath, rule: FillRule, rect: Rect) -> bool {
    let winding = path.winding(rect.center());
    if match rule {
        FillRule::NonZero => winding != 0,
        FillRule::EvenOdd => winding % 2 != 0,
    } {
        return true;
    }
    let p = Point::new(rect.x0, rect.y0);
    let q = Point::new(rect.x1, rect.y0);
    let r = Point::new(rect.x1, rect.y1);
    let s = Point::new(rect.x0, rect.y1);
    let sides = [
        Line::new(p, q),
        Line::new(q, r),
        Line::new(r, s),
        Line::new(s, p),
    ];
    path.segments().any(|seg| {
        let b = ParamCurveExtrema::bounding_box(&seg);
        b.x1 > rect.x0
            && b.y1 > rect.y0
            && b.x0 < rect.x1
            && b.y0 < rect.y1
            && (rect.contains(seg.start())
                || sides
                    .iter()
                    .any(|edge| !seg.intersect_line(*edge).is_empty()))
    })
}
