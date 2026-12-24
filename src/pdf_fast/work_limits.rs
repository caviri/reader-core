//! Account for work which need not be proportional to the page stream.

use std::borrow::Cow;
use std::collections::HashMap;

use hayro::hayro_syntax::content::{ops::TypedInstruction, TypedIter};
use hayro::hayro_syntax::object::Name;
use hayro::hayro_syntax::page::Resources;
use hayro::vello_cpu::kurbo::{Affine, BezPath, PathEl, Point, Rect, Vec2};

use super::{max_scale_factor, subpixel_dash_alpha, GState};

pub(super) fn may_expand(stream: &[u8]) -> bool {
    stream
        .windows(2)
        .any(|w| w == b"Tf" || w == b"gs" || (w[0] <= b' ' && w[1] == b'd'))
}

// Hayro caches the parsed face, but each Tf still hashes the dictionary.
// Account for *amplification* beyond the normal fixed work of showing text.
// A simple font can carry all 256 widths and its descriptor inline. Repeated
// use of such a font on a large map must not exhaust the budget. A large
// inline CID widths table, on the other hand, can cost megabytes per Tf.
const ORDINARY_FONT_BYTES: usize = 4 * 1024;
const MAX_FONT_BYTES: usize = 256 * 1024 * 1024;
const MAX_NAME_BYTES: usize = 64 * 1024;

#[derive(Default)]
pub(super) struct FontReads {
    bytes: usize,
    name_bytes: usize,
    costs: HashMap<Vec<u8>, usize>,
}

impl FontReads {
    pub(super) fn charged_bytes(&self) -> usize {
        self.bytes
    }

    /// The next operation can resolve names in a different resource scope.
    pub(super) fn change_scope(&mut self) {
        self.costs.clear();
        self.name_bytes = 0;
    }

    pub(super) fn select(&mut self, resources: &Resources<'_>, name: &Name<'_>) -> bool {
        if self.bytes > MAX_FONT_BYTES {
            return false;
        }
        // Alternating fonts should be as cheap to estimate as a single
        // repeated font. Evicting names never resets the page's budget.
        let cost = if let Some(&cost) = self.costs.get(name.as_ref()) {
            cost
        } else {
            let cost = resources
                .get_font(name)
                .map_or(0, |d| d.data().len().saturating_sub(ORDINARY_FONT_BYTES));
            let size = name.len() + size_of::<(Vec<u8>, usize)>();
            if self.name_bytes + size > MAX_NAME_BYTES {
                self.change_scope();
            }
            if size <= MAX_NAME_BYTES {
                self.costs.insert(name.as_ref().to_vec(), cost);
                self.name_bytes += size;
            }
            cost
        };
        self.bytes = self.bytes.saturating_add(cost);
        self.bytes <= MAX_FONT_BYTES
    }

    pub(super) fn accepts(&mut self, resources: &Resources<'_>, text: &[u8]) -> bool {
        let mut iter = TypedIter::new(text);
        while let Some(op) = iter.next() {
            if let TypedInstruction::TextFont(f) = op {
                if !self.select(resources, f.0) {
                    return false;
                }
            }
        }
        true
    }
}

// kurbo turns each dash into a separate stroked contour *before*
// rasterization clips the ink. Bound that intermediate geometry.
pub(super) const MAX_DASH_STEPS: usize = 256 * 1024;

#[derive(Default)]
pub(super) struct Length {
    first: Point,
    current: Point,
    upper: f64,
    subpaths: usize,
    closed: bool,
}

impl Length {
    pub(super) fn start(&mut self, point: Point) {
        self.current = point;
        self.first = point;
        self.subpaths += 1;
    }

    // The rectilinear length of the control polygon bounds the arc length
    // of a Bézier as well as the length of a line.
    pub(super) fn to(&mut self, point: Point) {
        let delta = point - self.current;
        self.upper += delta.x.abs() + delta.y.abs();
        self.current = point;
    }

    pub(super) fn close(&mut self) {
        self.closed = true;
        self.to(self.first);
    }

    pub(super) fn rect(&mut self, p: Point, w: f64, h: f64) {
        self.start(p);
        self.closed = true;
        self.upper += 2. * (w.abs() + h.abs());
    }

    pub(super) fn read(&mut self, op: &TypedInstruction<'_, '_>) {
        use TypedInstruction::*;
        match op {
            MoveTo(v) => self.start(Point::new(v.0.as_f64(), v.1.as_f64())),
            LineTo(v) => self.to(Point::new(v.0.as_f64(), v.1.as_f64())),
            CubicTo(v) => {
                self.to(Point::new(v.0.as_f64(), v.1.as_f64()));
                self.to(Point::new(v.2.as_f64(), v.3.as_f64()));
                self.to(Point::new(v.4.as_f64(), v.5.as_f64()));
            }
            CubicStartTo(v) => {
                self.to(Point::new(v.0.as_f64(), v.1.as_f64()));
                self.to(Point::new(v.2.as_f64(), v.3.as_f64()));
            }
            CubicEndTo(v) => {
                self.to(Point::new(v.0.as_f64(), v.1.as_f64()));
                self.to(Point::new(v.2.as_f64(), v.3.as_f64()));
            }
            RectPath(v) => self.rect(
                Point::new(v.0.as_f64(), v.1.as_f64()),
                v.2.as_f64(),
                v.3.as_f64(),
            ),
            _ => {}
        }
    }

    fn of(path: &BezPath) -> Self {
        let mut length = Self::default();
        for el in path.iter() {
            match el {
                PathEl::MoveTo(p) => length.start(p),
                PathEl::LineTo(p) => length.to(p),
                PathEl::QuadTo(a, p) => {
                    length.to(a);
                    length.to(p);
                }
                PathEl::CurveTo(a, b, p) => {
                    length.to(a);
                    length.to(b);
                    length.to(p);
                }
                PathEl::ClosePath => length.close(),
            }
        }
        length
    }

    pub(super) fn many_contours(&self) -> bool {
        self.subpaths >= super::SCREEN_CONTOURS
    }

    // A closed convex contour that fits within a pen width has a
    // rectilinear perimeter of at most four widths. Allow extra bends.
    pub(super) fn broad(&self, width: f64, close: bool) -> bool {
        (self.closed || close) && self.upper > 0. && self.upper <= 8. * width * self.subpaths as f64
    }

    pub(super) fn steps(&self, dashes: &[f64]) -> usize {
        let sum: f64 = dashes.iter().map(|d| d.max(0.)).sum();
        if sum <= 0. {
            return 0;
        }
        // A subpath may consume one partial pass through the pattern in
        // addition to its complete passes (odd patterns alternate roles).
        ((self.upper / sum + self.subpaths as f64) * dashes.len() as f64).ceil() as usize
    }
}

/// Include the cost of expanding a generated annotation's border in
/// the same units as PDF content strokes.
pub(crate) fn dash_steps(path: &BezPath, dashes: &[f64]) -> usize {
    if dashes.is_empty() {
        0
    } else {
        Length::of(path).steps(dashes)
    }
}

/// Clip a line in device space, retaining the parameters in user space.
fn visible(a: Point, b: Point, bounds: Rect) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for (p, d, min, max) in [
        (a.x, b.x - a.x, bounds.x0, bounds.x1),
        (a.y, b.y - a.y, bounds.y0, bounds.y1),
    ] {
        if d == 0. {
            if p < min || p > max {
                return None;
            }
        } else {
            let (s, t) = ((min - p) / d, (max - p) / d);
            lo = lo.max(s.min(t));
            hi = hi.min(s.max(t));
        }
    }
    (lo <= hi).then_some((lo, hi))
}

// A closed contour can begin *inside* the view. Starting a new subpath
// after an excursion outside it would break the join at the initial point.
// Instead follow the edges of the padded viewport between the two cuts.
// A short out-and-back on the last edge makes this detour congruent to
// the original hidden distance modulo the dash cycle.
fn bridge(
    path: &mut BezPath,
    mut from: Point,
    to: Point,
    mut distance: f64,
    ctm: Affine,
    bounds: Rect,
    cycle: f64,
) -> Option<()> {
    let inverse = ctm.inverse();
    if !inverse.is_finite() {
        return None;
    }
    let edge = |point| {
        let p: Point = ctm * point;
        let distances = [
            (p.x - bounds.x0).abs(),
            (p.y - bounds.y0).abs(),
            (p.x - bounds.x1).abs(),
            (p.y - bounds.y1).abs(),
        ];
        (0..4)
            .min_by(|&a, &b| distances[a].total_cmp(&distances[b]))
            .unwrap()
    };
    let corners = [
        Point::new(bounds.x0, bounds.y0),
        Point::new(bounds.x1, bounds.y0),
        Point::new(bounds.x1, bounds.y1),
        Point::new(bounds.x0, bounds.y1),
    ];
    let (mut side, end) = (edge(from), edge(to));
    while side != end {
        let p = inverse * corners[side];
        distance -= from.distance(p) % cycle;
        path.line_to(p);
        from = p;
        side = (side + 1) % 4;
    }
    let extra = (distance - from.distance(to) % cycle).rem_euclid(cycle);
    path.line_to(to);
    if extra > 0. {
        let [a, b, c, d, _, _] = inverse.as_coeffs();
        let tangent = if end % 2 == 0 {
            Vec2::new(c, d)
        } else {
            Vec2::new(a, b)
        };
        path.line_to(to + tangent.normalize() * (extra * 0.5));
        path.line_to(to);
    }
    Some(())
}

/// Only remove geometry beyond the reach of the stroke (including square
/// caps, mitres and antialiasing). A cut starts a new subpath, which would
/// reset the dash phase. Give it just enough invisible lead-in to account
/// for the distance skipped, modulo a whole cycle in *user* space.
fn clip_lines(path: &BezPath, ctm: Affine, bounds: Rect, cycle: f64) -> Option<BezPath> {
    let mut result = BezPath::new();
    for contour in path.subpaths() {
        let [PathEl::MoveTo(origin), tail @ ..] = contour else {
            return None;
        };
        let mut a = *origin;
        let mut distance = 0.;
        let mut connected = false;
        let keep_join =
            matches!(tail.last(), Some(PathEl::ClosePath)) && bounds.contains(ctm * *origin);
        let mut exit = None;
        for el in tail {
            if result.elements().len() > MAX_DASH_STEPS {
                return None;
            }
            let b = match el {
                PathEl::LineTo(b) => *b,
                PathEl::ClosePath => *origin,
                _ => return None,
            };
            let length = a.distance(b);
            let (u, v) = (ctm * a, ctm * b);
            if !u.is_finite() || !v.is_finite() || !length.is_finite() {
                return None;
            }
            if let Some((lo, hi)) = visible(u, v, bounds) {
                if !connected || lo > 0. {
                    let phase = (distance + (lo * length) % cycle) % cycle;
                    if let Some((point, at_exit)) = exit.take() {
                        bridge(
                            &mut result,
                            point,
                            a.lerp(b, lo),
                            phase - at_exit,
                            ctm,
                            bounds,
                            cycle,
                        )?;
                    } else {
                        let t = if length == 0. {
                            0.
                        } else {
                            lo - phase / length
                        };
                        result.move_to(a.lerp(b, t));
                    }
                }
                if matches!(el, PathEl::ClosePath) && keep_join {
                    result.close_path();
                } else {
                    let end = if hi == 1. { b } else { a.lerp(b, hi) };
                    result.line_to(end);
                    if keep_join && hi < 1. {
                        exit = Some((end, distance + (hi * length) % cycle));
                    }
                }
                connected = hi == 1.;
            } else {
                connected = false;
            }
            distance = (distance + length % cycle) % cycle;
            a = b;
        }
    }
    Some(result)
}

pub(super) fn bounded_stroke<'a>(
    path: &'a BezPath,
    state: &GState,
    bounds: Rect,
) -> Option<(Cow<'a, BezPath>, usize)> {
    let dashes = &state.dash_array;
    if dashes.is_empty() {
        return Some((Cow::Borrowed(path), 0));
    }
    let scale = max_scale_factor(state.ctm);
    if subpixel_dash_alpha(dashes, scale).is_some() {
        return Some((Cow::Borrowed(path), 0));
    }
    let steps = Length::of(path).steps(dashes);
    if steps <= MAX_DASH_STEPS {
        return Some((Cow::Borrowed(path), steps));
    }
    let pad = (state.line_width * scale).max(1.) * state.miter_limit.max(1.) + 2.;
    let cycle = dashes.iter().sum::<f64>() * (1 + dashes.len() % 2) as f64;
    let clipped = clip_lines(path, state.ctm, bounds.inflate(pad, pad), cycle)?;
    let steps = Length::of(&clipped).steps(dashes);
    (steps <= MAX_DASH_STEPS).then_some((Cow::Owned(clipped), steps))
}

#[cfg(test)]
mod tests {
    use super::super::{
        test_pdf::{page, stream},
        FastPdf, FastSessionCache, Raster, RenderPath,
    };
    use super::*;

    fn render(resources: &str, content: &str) -> (Raster, Option<RenderPath>) {
        let doc = FastPdf::open(page(resources, content, &[])).unwrap();
        let mut session = FastSessionCache::new();
        let raster = doc.render_fit_with_session(0, 200, &mut session).unwrap();
        (raster, session.last_path())
    }

    #[test]
    fn only_the_font_in_force_at_each_show_is_needed() {
        // Two very different font sizes and a text object inheriting the
        // font from the preceding one. Include escaped names and a comment.
        let resources = format!(
            "/Font << /Body << /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
             /Private [ {} ] >> /Title << /Type /Font /Subtype /Type1 /BaseFont /Courier >> >>",
            "12 ".repeat(8192)
        );
        let settings = "/B#6fdy 7 Tf /Title 8 Tf /Body % size\n 14 Tf ".repeat(7000);
        let text = |font: &str| {
            format!(
                "BT /Title 17 Tf 5 80 Td (Hi) Tj {font} 0 -30 Td (Body) Tj ET \
                 BT 5 10 Td (end) Tj ET"
            )
        };
        let (actual, path) = render(&resources, &text(&settings));
        let expected = render(&resources, &text("/Body 14 Tf")).0;
        assert_eq!(path, Some(RenderPath::FastVector));
        assert!(expected.rgba.chunks_exact(4).any(|p| p[0] == 0));
        assert!(actual.rgba == expected.rgba);
    }

    #[test]
    fn an_off_page_dash_keeps_its_phase_through_the_viewport() {
        // The removed length is an integral number of cycles. An odd dash
        // array takes two passes to repeat. A new subpath resets the phase.
        let draw = |extra: i32| {
            let left = -27 - extra;
            let right = 150 + extra;
            render(
                "",
                &format!(
                    "q 1 .25 0 1 5 10 cm [3 2 1] 1 d 2 w \
                     {left} 10 m {right} 10 l {right} 35 m {left} 35 l S Q \
                     0 0 1 rg 10 90 60 5 re f"
                ),
            )
        };
        let (actual, path) = draw(1_200_000);
        let expected = draw(0).0;
        assert_eq!(path, Some(RenderPath::FastVector));
        assert!(actual
            .rgba
            .iter()
            .zip(&expected.rgba)
            .all(|(a, b)| a.abs_diff(*b) <= 3));
    }

    #[test]
    fn a_clipped_contour_rejoins_at_its_original_corner() {
        for phase in [0, 2, 6] {
            for (w, h) in [(1_000_160, 60), (40, 1_000_160), (1_000_160, 1_000_160)] {
                let draw = |w, h| render("", &format!("[7 3] {phase} d 4 w 15 25 {w} {h} re S"));
                let (actual, path) = draw(w, h);
                assert_eq!(path, Some(RenderPath::FastVector));
                let expected = draw(w.min(160), h.min(160)).0;
                assert!(
                    actual.rgba == expected.rgba,
                    "mismatch for {w} x {h} with phase {phase}"
                );
            }
        }
    }

    #[test]
    fn phase_follows_hidden_legs_inside_a_form() {
        // A hairline leaving one edge and entering another. The sum of the
        // removed distances is divisible by the (doubled) dash period.
        let draw = |far: i32| {
            let form = stream(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100]",
                &format!("0 w 10 20 m {far} 20 l {far} {far} l 60 {far} l 60 5 l S"),
            );
            let bytes = page(
                "/XObject << /Chart 5 0 R >>",
                "q 1 0 0 .75 0 10 cm [4 2 3] 13 d /Chart Do Q",
                &[form],
            );
            FastPdf::open(bytes).unwrap().render_fit(0, 200).unwrap()
        };
        assert!(draw(1_800_151).rgba == draw(151).rgba);
    }

    #[test]
    fn ordinary_widths_do_not_exhaust_the_amplification_budget() {
        let resources = format!(
            "/Font << /Map << /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
             /FirstChar 0 /LastChar 255 /Widths [ {} ] >> >>",
            "556 ".repeat(256)
        );
        let pdf = FastPdf::open(page(&resources, "", &[])).unwrap();
        let mut reads = FontReads::default();
        let resources = pdf.pdf().pages()[0].resources();
        let name = Name::new(b"Map").unwrap();
        assert!(resources.get_font(&name).unwrap().data().len() > 1024);
        for _ in 0..100 {
            assert!(reads.select(resources, &name));
        }
        assert_eq!(reads.bytes, 0);
    }

    #[test]
    fn the_budget_cannot_be_reset_by_evicting_aliases() {
        let resources = format!(
            "/Font << /Large << /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
             /Private [ {} ] >> >>",
            "12 ".repeat(8192)
        );
        let pdf = FastPdf::open(page(&resources, "", &[])).unwrap();
        let resources = pdf.pdf().pages()[0].resources();
        let mut reads = FontReads::default();
        let name = Name::new(b"Large").unwrap();
        let cost = resources.get_font(&name).unwrap().data().len() - ORDINARY_FONT_BYTES;
        reads.bytes = MAX_FONT_BYTES - cost;
        assert!(reads.select(resources, &name));
        for i in 0..5000 {
            let key = format!("unused-{i}");
            assert!(reads.select(resources, &Name::new(key.as_bytes()).unwrap()));
            assert!(reads.name_bytes <= MAX_NAME_BYTES);
        }
        assert!(!reads.select(resources, &name));
        reads.change_scope();
        assert!(!reads.select(resources, &name));
    }

    #[test]
    fn unbounded_visible_work_does_not_retry_the_default_stroker() {
        // The cycle can be resolved along x, but viewed edge-on along y.
        let bytes = page(
            "",
            "1 0 0 .000001 0 0 cm [3 1] 0 d 12 0 m 12 90000000 l S",
            &[],
        );
        let doc = FastPdf::open(bytes).unwrap();
        let err = doc.render_fit(0, 100).err().unwrap();
        assert!(err.to_string().contains("work limit"));
    }
}
