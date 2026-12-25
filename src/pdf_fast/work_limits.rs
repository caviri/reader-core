//! Account for work which need not be proportional to the page stream.

use std::borrow::Cow;
use std::collections::HashMap;

use hayro::hayro_syntax::content::{ops::TypedInstruction, TypedIter};
use hayro::hayro_syntax::object::{dict::keys, Array, Dict, Name, Object};
use hayro::hayro_syntax::page::Resources;
use hayro::vello_cpu::kurbo::{Affine, BezPath, PathEl, Point, Rect, Vec2};

use super::{max_scale_factor, subpixel_dash_alpha, GState};
use crate::{ReaderError, Result};

pub(super) fn may_expand(stream: &[u8]) -> bool {
    stream
        .windows(2)
        .any(|w| w == b"Tf" || w == b"gs" || (w[0] <= b' ' && w[1] == b'd'))
}

/// Functions in the trees that stitching functions make (§7.10.4). A function
/// used in several places is loaded once for each, so a few levels of shared
/// ones can stand for millions.
#[derive(Default)]
pub(super) struct Functions {
    costs: HashMap<usize, usize>,
}

impl Functions {
    const MAX_NODES: usize = 1 << 17;
    const MAX_DEPTH: usize = 64;

    /// The functions of every shading and tint in these resources.
    pub(super) fn check(&mut self, resources: &Resources<'_>) -> Result<()> {
        let mut fits = true;
        for key in resources.shadings.keys() {
            if let Some(shading) = resources.shadings.get::<Object<'_>>(key.as_ref()) {
                fits &= self.shading(&shading);
            }
        }
        for key in resources.patterns.keys() {
            let shading = resources
                .patterns
                .get::<Dict<'_>>(key.as_ref())
                .and_then(|pattern| pattern.get::<Object<'_>>(keys::SHADING));
            if let Some(shading) = shading {
                fits &= self.shading(&shading);
            }
        }
        for key in resources.color_spaces.keys() {
            if let Some(space) = resources.color_spaces.get::<Object<'_>>(key.as_ref()) {
                fits &= self.space(&space, 0);
            }
        }
        if fits {
            Ok(())
        } else {
            Err(ReaderError::Pdf(
                "stitching functions exceed safe work limit".into(),
            ))
        }
    }

    fn shading(&mut self, shading: &Object<'_>) -> bool {
        let dict = match shading {
            Object::Dict(dict) => dict,
            Object::Stream(stream) => stream.dict(),
            _ => return true,
        };
        let space = dict.get::<Object<'_>>(keys::COLORSPACE);
        let function = dict.get::<Object<'_>>(keys::FUNCTION);
        space.is_none_or(|space| self.space(&space, 0))
            && function.is_none_or(|function| self.cost(&function, 0) <= Self::MAX_NODES)
    }

    /// A tint transform is the only function in a colour space.
    fn space(&mut self, space: &Object<'_>, depth: usize) -> bool {
        let Object::Array(parts) = space else {
            return true;
        };
        depth > 4
            || parts.iter::<Object<'_>>().take(8).all(|part| match &part {
                Object::Array(_) => self.space(&part, depth + 1),
                Object::Dict(_) => self.cost(&part, 0) <= Self::MAX_NODES,
                _ => true,
            })
    }

    fn cost(&mut self, function: &Object<'_>, depth: usize) -> usize {
        let dict = match function {
            Object::Dict(dict) => dict,
            Object::Array(list) => {
                return list
                    .iter::<Object<'_>>()
                    .take(256)
                    .fold(0, |sum, f| sum.saturating_add(self.cost(&f, depth + 1)))
            }
            // A sampled function or a program is a leaf.
            _ => return 1,
        };
        if dict.get::<i32>(keys::FUNCTION_TYPE) != Some(3) {
            return 1;
        }
        if depth > Self::MAX_DEPTH {
            return usize::MAX;
        }
        let id = dict.data().as_ptr() as usize;
        if let Some(&known) = self.costs.get(&id) {
            return known;
        }
        // Until it is known, one that contains itself is without end.
        self.costs.insert(id, usize::MAX);
        let mut sum = 1usize;
        for part in dict
            .get::<Array<'_>>(keys::FUNCTIONS)
            .iter()
            .flat_map(|parts| parts.iter::<Object<'_>>())
        {
            sum = sum.saturating_add(self.cost(&part, depth + 1));
            if sum > Self::MAX_NODES {
                break;
            }
        }
        self.costs.insert(id, sum);
        sum
    }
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
    fn shared_stitching_functions_are_counted_where_they_are_used() {
        let leaf = "<< /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [1] /N 1 >>";
        let stitch = |child: usize, parts: usize| {
            let bounds: Vec<_> = (1..parts)
                .map(|i| format!("{:.4}", i as f64 / parts as f64))
                .collect();
            format!(
                "<< /FunctionType 3 /Domain [0 1] /Functions [{}] /Bounds [{}] /Encode [{}] >>",
                format!("{child} 0 R ").repeat(parts),
                bounds.join(" "),
                "0 1 ".repeat(parts)
            )
        };
        let draw = |parts: usize| {
            FastPdf::open(page(
                "/Shading << /S << /ShadingType 2 /ColorSpace /DeviceGray /Coords [0 0 100 0] \
                 /Function 5 0 R >> >>",
                "/S sh",
                &[
                    stitch(6, parts),
                    stitch(7, parts),
                    stitch(8, parts),
                    stitch(9, parts),
                    leaf.into(),
                ],
            ))
            .unwrap()
            .render_fit(0, 100)
        };
        // Sixteen ramps from black to white, and a million.
        let image = draw(2).unwrap();
        let level = |x: usize| image.rgba[4 * x];
        assert!(level(1) < level(4) && level(7) < level(4), "a new ramp");
        assert!(draw(32).is_err());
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
    fn a_translucent_form_cannot_hide_an_endless_dash() {
        let draw = |length: i64| {
            let form = format!("0 G 1 w [3 2] 0 d 20 40 m {length} 60 l S");
            let doc = FastPdf::open(page(
                "/ExtGState << /G << /ca .5 /CA .5 >> >> /XObject << /X 5 0 R >>",
                "/G gs /X Do",
                &[stream(
                    "/Type /XObject /Subtype /Form /BBox [0 0 500 500] /Resources << >>",
                    &form,
                )],
            ))
            .unwrap();
            [120, 600].map(|side| doc.render_fit(0, side).unwrap())
        };
        for image in draw(1_000_000_000) {
            // A grey line: neither missing nor painted over itself.
            let darkest = image.rgba.chunks_exact(4).map(|p| p[0]).min().unwrap();
            assert!((100..200).contains(&darkest), "{darkest}");
        }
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
