//! Sampling nested coloured tiling patterns.
//!
//! A cell's paths are expressed in its own coordinates. At a point, the
//! last shape covering it supplies either a colour or the next cell to
//! visit. That is one descent per sample even when the same pattern
//! occurs in hundreds of places. Clear areas stay clear. A translucent
//! child over earlier ink would need more than one descent, so those
//! pages stay with the interpreter.

use std::collections::{HashMap, HashSet};

use hayro::hayro_interpret::font::GlyphRun;
use hayro::hayro_interpret::pattern::{Pattern, TilingPattern};
use hayro::hayro_interpret::{
    interpret, BlendMode, CacheKey, ClipPath, Context, Device, DrawMode, DrawProps, FillRule,
    Image, ImageDrawProps, InterpreterCache, InterpreterSettings, Paint, SoftMask,
};
use hayro::hayro_syntax::content::{ops::TypedInstruction, TypedIter};
use hayro::hayro_syntax::object::{
    dict::keys, Array, Dict, ObjectIdentifier, Rect as PdfRect, Stream,
};
use hayro::hayro_syntax::page::Resources;
use hayro::hayro_syntax::xref::XRef;
use hayro::vello_cpu::kurbo::{Affine, BezPath, PathEl, Point, Rect, Shape};
use hayro::vello_cpu::Pixmap;

use super::{
    affine_from_pdf_array, cmyk_to_rgb, device_components_to_rgb, f64_to_u8, for_each_chunk_mut,
    is_device_color_space, MAX_SAFE_Q_DEPTH,
};

/// The compiled cell is independent of where and how opaquely it is
/// painted. Hayro includes both in its paint key. Leave the stream and
/// any stencil colour in the key, so unrelated cells cannot alias.
pub(super) fn cell_key(t: &TilingPattern<'_>) -> u128 {
    let mut cell = t.clone();
    cell.matrix = Affine::IDENTITY;
    cell.opacity = 1.;
    cell.cache_key()
}

/// Ask Hayro to resolve the named paint in the scope that owns it.
/// TilingPattern does not expose its stream ID, and a stream cache key
/// is not a paint key. Capturing a single fill avoids depending on the
/// private representation of either key. No pattern cells are drawn.
pub(super) fn resolve_cell_key<'a>(
    patterns: &Dict<'a>,
    name: &[u8],
    xref: &'a XRef,
) -> Option<u128> {
    use std::fmt::Write;

    struct Capture(Option<u128>);
    impl<'a> Device<'a> for Capture {
        fn draw_path(&mut self, _: &BezPath, props: DrawProps<'a>, _: &DrawMode) {
            if let Paint::Pattern(pattern) = props.paint {
                if let Pattern::Tiling(t) = *pattern {
                    self.0 = Some(cell_key(&t));
                }
            }
        }
        fn push_clip_path(&mut self, _: &ClipPath) {}
        fn pop_clip(&mut self) {}
        fn push_transparency_group(
            &mut self,
            _: f32,
            _: Option<SoftMask<'a>>,
            _: BlendMode,
            _: bool,
            _: bool,
        ) {
        }
        fn pop_transparency_group(&mut self) {}
        fn draw_glyph_run(&mut self, _: &GlyphRun<'_, 'a>, _: DrawProps<'a>, _: &DrawMode) {}
        fn draw_image(&mut self, _: Image<'a, '_>, _: ImageDrawProps<'a>) {}
    }

    // Names in a resource dictionary have already been unescaped.
    let mut op = String::from("/Pattern cs /");
    for byte in name {
        write!(op, "#{byte:02X}").ok()?;
    }
    op.push_str(" scn 0 0 1 1 re f");
    let mut resources = Resources::new(Dict::empty());
    resources.patterns = patterns.clone();
    let mut ctx = Context::new(
        Affine::IDENTITY,
        Rect::new(0., 0., 1., 1.),
        &InterpreterCache::new(),
        xref,
        InterpreterSettings::default(),
    );
    let mut capture = Capture(None);
    interpret(
        TypedIter::new(op.as_bytes()),
        &resources,
        &mut ctx,
        &mut capture,
    );
    capture.0
}

/// Matrix for the only cell whose box intersects the visible part of
/// the fill, if there is exactly one. PDF permits the step to exceed the
/// cell size, to have either sign and to run in rotated pattern space.
pub(super) fn single_cell(t: &TilingPattern<'_>, visible: Rect) -> Option<Affine> {
    fn offset(x0: f64, x1: f64, lo: f64, hi: f64, step: f32) -> Option<f64> {
        let step = f64::from(step).abs();
        // The open interval of indices i where [lo,hi] + i*step and
        // [x0,x1] have nonzero overlap must contain exactly one integer.
        let first = ((x0 - hi) / step).floor() + 1.;
        let last = ((x1 - lo) / step).ceil() - 1.;
        (first == last && first.abs() < (1u64 << 52) as f64).then_some(first * step)
    }

    let pattern = t.matrix.inverse().transform_rect_bbox(visible);
    let b = t.bbox;
    let x = offset(pattern.x0, pattern.x1, b.x0, b.x1, t.x_step)?;
    let y = offset(pattern.y0, pattern.y1, b.y0, b.y1, t.y_step)?;
    let matrix = t.matrix * Affine::translate((x, y));
    matrix.is_finite().then_some(matrix)
}

/// Rasterise the whole cell once, including any part past the first
/// period. ISO 32000-1 8.7.3.1, Table 75 permits either sign of step,
/// fractional pattern coordinates and boxes wider than the spacing.
pub(super) fn render_cell(
    t: &TilingPattern<'_>,
    patterns: &HashMap<u128, DeepTilingEntry>,
) -> Option<(Pixmap, Affine)> {
    fn axis(extent: f64, step: f32, scale: f64) -> (u16, u16, f64) {
        const LIMIT: f64 = 1024.;
        let step = f64::from(step.abs());
        let periods = (extent / step).max(1.);
        let limit = (LIMIT / periods).floor().max(1.);
        let period = (step * scale).round().clamp(1., limit);
        let size = (period * periods).ceil().min(LIMIT);
        // Very many overlapping cells may leave less than a sample per
        // period. Keep the full box within the same bounded surface.
        let resolution = (period / step).min(LIMIT / extent);
        (period as u16, size as u16, resolution)
    }
    let bbox = t.bbox.abs();
    if !bbox.is_finite() || !t.matrix.is_finite() || !t.x_step.is_finite() || !t.y_step.is_finite()
    {
        return None;
    }
    let scale = super::max_scale_factor(t.matrix);
    let (pw, w, sx) = axis(bbox.width(), t.x_step, scale);
    let (ph, h, sy) = axis(bbox.height(), t.y_step, scale);
    let to_tex = Affine::scale_non_uniform(sx, sy) * Affine::translate((-bbox.x0, -bbox.y0));
    let mut sub = super::DeepPatternDevice::transparent(w, h, to_tex, patterns);
    t.interpret(&mut sub, to_tex)?;
    sub.ctx.flush();
    if sub.hit_unsupported {
        return None;
    }
    let mut pix = Pixmap::new(w, h);
    sub.ctx
        .render(&mut pix, &mut hayro::vello_cpu::Resources::new());

    if (w, h) != (pw, ph) {
        // Folding premultiplied pixels avoids interpreting the pattern
        // recursively for every neighbour touching the first period.
        // Visit tile indices in ascending order, ending at the origin.
        // The standard leaves the order of overlapping marks unspecified.
        let mut tile = Pixmap::new(pw, ph);
        let dst = tile.data_as_u8_slice_mut();
        for (y, row) in pix
            .data_as_u8_slice()
            .chunks_exact(usize::from(w) * 4)
            .enumerate()
            .rev()
        {
            let row_start = y % usize::from(ph) * usize::from(pw);
            for (x, src) in row.chunks_exact(4).enumerate().rev() {
                if src[3] == 0 {
                    continue;
                }
                let at = (row_start + x % usize::from(pw)) * 4;
                let inv = 255 - u16::from(src[3]);
                for (d, &s) in dst[at..at + 4].iter_mut().zip(src) {
                    *d = s.saturating_add(((u16::from(*d) * inv + 127) / 255) as u8);
                }
            }
        }
        pix = tile;
    }
    if t.opacity < 1. {
        pix.multiply_alpha(f64_to_u8(f64::from(t.opacity)));
    }
    let to_period = Affine::scale_non_uniform(
        f64::from(pw) / f64::from(t.x_step.abs()),
        f64::from(ph) / f64::from(t.y_step.abs()),
    ) * Affine::translate((-bbox.x0, -bbox.y0));
    Some((pix, to_period.inverse()))
}

/// The ordinary texture renderer is preferable for a few levels.
const DEEP_LEVELS: usize = 3;

/// An upper bound from the resource dictionaries alone. Stop on the way
/// down rather than recursing to the leaf of a possibly enormous tree.
pub(super) fn nested(dict: &Dict<'_>) -> bool {
    fn visit(dict: &Dict<'_>, ancestors: &mut Vec<usize>) -> bool {
        let id = dict.data().as_ptr() as usize;
        if ancestors.contains(&id) {
            return false;
        }
        if ancestors.len() >= DEEP_LEVELS {
            return true;
        }
        let Some(children) = dict
            .get::<Dict<'_>>(keys::RESOURCES)
            .and_then(|r| r.get::<Dict<'_>>(keys::PATTERN))
        else {
            return false;
        };
        ancestors.push(id);
        // Producers may list the same pattern under many resource names.
        // Visit each stream once here, not once per combination of aliases.
        let mut seen = HashSet::new();
        let found = children.keys().any(|name| {
            children
                .get::<Stream<'_>>(name.as_ref())
                .is_some_and(|s| seen.insert(s.obj_id()) && visit(s.dict(), ancestors))
        });
        ancestors.pop();
        found
    }
    visit(dict, &mut Vec::new())
}

/// Premultiplied RGBA in 0..1. An unpainted part of a tile contributes
/// neither colour nor opacity to an antialiased page pixel.
type Sample = [f64; 4];

#[derive(Clone, Copy)]
enum Ink {
    Solid([f64; 3]),
    Child(usize),
}

impl Ink {
    /// Reuse a child's mean only when the paint covers whole periods.
    /// An arbitrary rectangular fragment can hide all of one colour.
    fn exact_mean(self, nodes: &[Cell], piece: Rect) -> Option<Sample> {
        match self {
            Self::Solid([r, g, b]) => Some([r, g, b, 1.]),
            Self::Child(index) => {
                let cell = &nodes[index];
                let [a, b, c, d, ..] = cell.inverse.as_coeffs();
                if !((a == 0. && d == 0.) || (b == 0. && c == 0.)) {
                    return None;
                }
                let area = cell.inverse.transform_rect_bbox(piece);
                let whole = |n: f64| n.round() >= 1. && (n - n.round()).abs() < 1e-9;
                (whole(area.width() / cell.x_step) && whole(area.height() / cell.y_step))
                    .then_some(cell.mean)
            }
        }
    }

    fn sample(self, nodes: &[Cell], point: Point, spacing: f64) -> Sample {
        match self {
            Self::Solid([r, g, b]) => [r, g, b, 1.],
            Self::Child(id) => {
                let cell = &nodes[id];
                DeepTilingEntry::sample(nodes, id, cell.inverse * point, spacing * cell.shrink)
            }
        }
    }
}

struct Region {
    bounds: Rect,
    // Rectangles need no winding test. For every other contour, the
    // bounding box is only a quick rejection.
    mask: Option<(BezPath, FillRule)>,
    ink: Ink,
}

impl Region {
    fn contains(&self, point: Point) -> bool {
        self.bounds.contains(point)
            && self.mask.as_ref().is_none_or(|(path, rule)| {
                let winding = path.winding(point);
                match rule {
                    FillRule::EvenOdd => winding % 2 != 0,
                    FillRule::NonZero => winding != 0,
                }
            })
    }
}

/// Keep contours separate until painting. A fill implicitly closes each
/// contour. A stroke only closes those actually ended by h, s or re.
#[derive(Default)]
struct CellPath(Vec<BezPath>);

impl CellPath {
    fn move_to(&mut self, p: Point) {
        let mut path = BezPath::new();
        path.move_to(p);
        self.0.push(path);
    }

    fn close(&mut self) {
        if let Some(path) = self.0.last_mut() {
            if !matches!(path.elements().last(), Some(PathEl::ClosePath)) {
                path.close_path();
            }
        }
    }

    fn fill(&mut self, ops: &mut Vec<Region>, ink: Ink, rule: FillRule) -> Option<()> {
        self.0.retain(|p| !p.is_empty());
        if self.0.is_empty() {
            return Some(());
        }
        if self.0.len() > MAX_REGIONS {
            return None;
        }
        for sub in &mut self.0 {
            if !matches!(sub.elements().last(), Some(PathEl::ClosePath)) {
                sub.close_path();
            }
            if !sub.is_finite() {
                return None;
            }
        }

        // A hole or an overlap belongs to the compound path. Contours
        // whose boxes are disjoint can be tested (and averaged) alone.
        let boxes: Vec<_> = self.0.iter().map(BezPath::control_box).collect();
        if boxes
            .iter()
            .enumerate()
            .any(|(i, a)| boxes[..i].iter().any(|b| a.intersect(*b).area() > 0.))
        {
            let path: BezPath = self.0.drain(..).flatten().collect();
            ops.push(Region {
                bounds: path.control_box(),
                mask: Some((path, rule)),
                ink,
            });
        } else {
            for (path, bounds) in self.0.drain(..).zip(boxes) {
                ops.push(Region {
                    bounds,
                    mask: (!is_rectangle(&path)).then_some((path, rule)),
                    ink,
                });
            }
        }
        Some(())
    }

    fn stroke(
        &mut self,
        ops: &mut Vec<Region>,
        rgb: [f64; 3],
        width: f64,
        ctm: Affine,
    ) -> Option<()> {
        let [a, b, c, d, ..] = ctm.as_coeffs();
        if width <= 0. || !((a == 0. && d == 0.) || (b == 0. && c == 0.)) {
            return None;
        }
        let hx = width * 0.5 * a.hypot(c);
        let hy = width * 0.5 * b.hypot(d);
        for path in self.0.drain(..) {
            if !is_rectangle(&path) {
                return None;
            }
            let Rect { x0, y0, x1, y1 } = path.control_box();
            for bounds in [
                Rect::new(x0 - hx, y0 - hy, x1 + hx, y0 + hy),
                Rect::new(x0 - hx, y1 - hy, x1 + hx, y1 + hy),
                Rect::new(x0 - hx, y0 - hy, x0 + hx, y1 + hy),
                Rect::new(x1 - hx, y0 - hy, x1 + hx, y1 + hy),
            ] {
                ops.push(Region {
                    bounds,
                    mask: None,
                    ink: Ink::Solid(rgb),
                });
            }
        }
        Some(())
    }
}

fn is_rectangle(path: &BezPath) -> bool {
    use PathEl::{ClosePath, LineTo, MoveTo};
    let (a, b, c, d) = match path.elements() {
        [MoveTo(a), LineTo(b), LineTo(c), LineTo(d), ClosePath] => (a, b, c, d),
        [MoveTo(a), LineTo(b), LineTo(c), LineTo(d), LineTo(e), ClosePath] if a == e => {
            (a, b, c, d)
        }
        _ => return false,
    };
    (a.y == b.y && b.x == c.x && c.y == d.y && d.x == a.x)
        || (a.x == b.x && b.y == c.y && c.x == d.x && d.y == a.y)
}

struct Cell {
    bbox: Rect,
    x_step: f64,
    y_step: f64,
    inverse: Affine,
    shrink: f64,
    ops: Vec<Region>,
    mean: Sample,
    opaque: bool,
}

/// When a period lands on an integer number of device pixels, each repeat
/// has the same sample phase. Vello can repeat that one strip losslessly.
/// For fractional periods even a small rounding error can accumulate into
/// a visible drift, so test it across the entire extent.
fn repeat_length(extent: u32, step: f64, advance: f64) -> u32 {
    let period = step / advance.abs();
    let n = period.round();
    let drift = (period - n).abs() * extent as f64 / n;
    if n >= 1. && n < extent as f64 && drift < 1. / 4096. {
        n as u32
    } else {
        extent
    }
}

#[inline]
fn wrap(x: f64, origin: f64, step: f64) -> f64 {
    // Do not lose an arbitrarily small displacement from zero by
    // subtracting and then adding a large bounding-box origin.
    if x >= origin && x < origin + step {
        x
    } else {
        x - ((x - origin) / step).floor() * step
    }
}

pub(crate) struct DeepTilingEntry {
    nodes: Vec<Cell>,
    root: usize,
    // The syntax reader can lose significant digits on long real tokens.
    // Retain the original matrix to undo only that loss of precision.
    matrix: Affine,
    parsed_matrix: Affine,
}

// Parsing is an optimisation for small repeating vector cells, not an
// invitation to subdivide an entire drawing into a quadratic grid.
const MAX_REGIONS: usize = 128;
const MAX_CELLS: usize = 1024;
const MAX_DEPTH: usize = 128;

#[derive(Default)]
struct Builder {
    nodes: Vec<Cell>,
    // None while visiting. A back edge is a cycle, not a transparent cell.
    cache: HashMap<ObjectIdentifier, Option<usize>>,
    depth: usize,
}

impl Builder {
    fn parse(&mut self, stream: &Stream<'_>, depth: usize) -> Option<usize> {
        self.depth = self.depth.max(depth);
        if let Some(&cached) = self.cache.get(&stream.obj_id()) {
            return cached;
        }
        if depth > MAX_DEPTH || self.cache.len() >= MAX_CELLS {
            return None;
        }
        let dict = stream.dict();
        if dict.get::<i32>(b"PatternType") != Some(1) || dict.get::<i32>(b"PaintType") != Some(1) {
            return None;
        }
        let b = dict.get::<PdfRect>(keys::BBOX)?;
        let bbox = Rect::new(b.x0, b.y0, b.x1, b.y1).abs();
        let x_step = dict.get::<f64>(b"XStep")?.abs();
        let y_step = dict.get::<f64>(b"YStep")?.abs();
        // More than one tile could paint a point if the cells overlap.
        if !bbox.is_finite()
            || bbox.area() <= 0.
            || !x_step.is_finite()
            || !y_step.is_finite()
            || x_step < bbox.width()
            || y_step < bbox.height()
        {
            return None;
        }
        let inverse = pattern_matrix(dict)?.inverse();
        if !inverse.is_finite() {
            return None;
        }
        self.cache.insert(stream.obj_id(), None);
        let patterns = dict
            .get::<Dict<'_>>(keys::RESOURCES)
            .and_then(|r| r.get::<Dict<'_>>(keys::PATTERN));
        let decoded = stream.decoded().ok()?;
        let ops = read_cell(&decoded, |name| {
            let child = patterns.as_ref()?.get::<Stream<'_>>(name)?;
            self.parse(&child, depth + 1)
        })?;
        let (mean, opaque) = cell_mean(bbox, x_step, y_step, &ops, &self.nodes)?;
        let id = self.nodes.len();
        self.nodes.push(Cell {
            bbox,
            x_step,
            y_step,
            inverse,
            shrink: sample_scale(inverse),
            ops,
            mean,
            opaque,
        });
        self.cache.insert(stream.obj_id(), Some(id));
        Some(id)
    }
}

fn pattern_matrix(dict: &Dict<'_>) -> Option<Affine> {
    match dict.get::<Array<'_>>(keys::MATRIX) {
        Some(a) => affine_from_pdf_array(&a),
        None => Some(Affine::IDENTITY),
    }
}

/// Least stretch of an affine transform. A pattern compressed in one
/// direction may still have visible detail along the other.
fn sample_scale(matrix: Affine) -> f64 {
    let [a, b, c, d, ..] = matrix.as_coeffs();
    let largest = 0.5 * ((a + d).hypot(b - c) + (a - d).hypot(b + c));
    matrix.determinant().abs() / largest
}

#[derive(Clone, Copy)]
struct Pen {
    ctm: Affine,
    fill: Ink,
    stroke: Option<[f64; 3]>,
    width: f64,
    plain_stroke: bool,
}

/// Decode a coloured pattern cell. A child pattern is anchored in the
/// parent's original cell coordinates, independent of cm in this stream.
/// Only geometry is transformed at the time it is added to the path.
fn read_cell(data: &[u8], mut child: impl FnMut(&[u8]) -> Option<usize>) -> Option<Vec<Region>> {
    let mut pen = Pen {
        ctm: Affine::IDENTITY,
        fill: Ink::Solid([0.; 3]),
        stroke: Some([0.; 3]),
        width: 1.,
        plain_stroke: true,
    };
    let mut stack = Vec::new();
    let mut path = CellPath::default();
    let mut ops = Vec::new();
    let mut iter = TypedIter::new(data);
    let mut remaining = 4096usize;
    while let Some(inst) = iter.next() {
        remaining = remaining.checked_sub(1)?;
        let point = |x, y| pen.ctm * Point::new(x, y);
        match inst {
            TypedInstruction::SaveState(_) => {
                if stack.len() >= MAX_SAFE_Q_DEPTH {
                    return None;
                }
                stack.push(pen);
            }
            TypedInstruction::RestoreState(_) => pen = stack.pop()?,
            TypedInstruction::Transform(t) => {
                pen.ctm *= Affine::new([
                    t.0.as_f64(),
                    t.1.as_f64(),
                    t.2.as_f64(),
                    t.3.as_f64(),
                    t.4.as_f64(),
                    t.5.as_f64(),
                ]);
            }
            TypedInstruction::LineWidth(w) => pen.width = w.0.as_f64(),
            TypedInstruction::LineJoin(j) => pen.plain_stroke &= j.0.as_f64() == 0.,
            TypedInstruction::MiterLimit(m) => pen.plain_stroke &= m.0.as_f64() >= 1.5,
            TypedInstruction::DashPattern(d) => {
                pen.plain_stroke &= d.0.iter::<f64>().next().is_none()
            }
            TypedInstruction::ColorSpaceNonStroke(cs) => {
                pen.fill = Ink::Solid([0.; 3]);
                if !is_device_color_space(cs.0) && cs.0.as_ref() != b"Pattern" {
                    return None;
                }
            }
            TypedInstruction::ColorSpaceStroke(cs) => {
                pen.stroke = Some([0.; 3]);
                if !is_device_color_space(cs.0) {
                    return None;
                }
            }
            TypedInstruction::StrokeColorDeviceRgb(c) => {
                pen.stroke = Some([c.0.as_f64(), c.1.as_f64(), c.2.as_f64()]);
            }
            TypedInstruction::StrokeColorDeviceGray(c) => {
                pen.stroke = Some([c.0.as_f64(); 3]);
            }
            TypedInstruction::StrokeColorCmyk(c) => {
                pen.stroke = Some(cmyk_to_rgb(
                    c.0.as_f64(),
                    c.1.as_f64(),
                    c.2.as_f64(),
                    c.3.as_f64(),
                ));
            }
            TypedInstruction::StrokeColor(c) => {
                let comps: Vec<f64> = c.0.iter().map(|n| n.as_f64()).collect();
                pen.stroke = Some(device_components_to_rgb(&comps)?);
            }
            TypedInstruction::StrokeColorNamed(n) => {
                // A frame stroked with a pattern is not a rectangle of colour.
                if n.1.is_some() {
                    return None;
                }
                let comps: Vec<f64> = n.0.iter().map(|n| n.as_f64()).collect();
                pen.stroke = Some(device_components_to_rgb(&comps)?);
            }
            TypedInstruction::NonStrokeColorDeviceRgb(c) => {
                pen.fill = Ink::Solid([c.0.as_f64(), c.1.as_f64(), c.2.as_f64()]);
            }
            TypedInstruction::NonStrokeColorDeviceGray(c) => {
                pen.fill = Ink::Solid([c.0.as_f64(); 3]);
            }
            TypedInstruction::NonStrokeColorCmyk(c) => {
                pen.fill = Ink::Solid(cmyk_to_rgb(
                    c.0.as_f64(),
                    c.1.as_f64(),
                    c.2.as_f64(),
                    c.3.as_f64(),
                ));
            }
            TypedInstruction::NonStrokeColor(c) => {
                let comps: Vec<f64> = c.0.iter().map(|n| n.as_f64()).collect();
                pen.fill = Ink::Solid(device_components_to_rgb(&comps)?);
            }
            TypedInstruction::NonStrokeColorNamed(n) => {
                if let Some(child_name) = n.1 {
                    // Components beside the name mean an uncoloured pattern.
                    if !n.0.is_empty() {
                        return None;
                    }
                    let child_id = child(child_name.as_ref())?;
                    pen.fill = Ink::Child(child_id);
                } else {
                    let comps: Vec<f64> = n.0.iter().map(|n| n.as_f64()).collect();
                    pen.fill = Ink::Solid(device_components_to_rgb(&comps)?);
                }
            }

            TypedInstruction::RectPath(r) => {
                let (x, y) = (r.0.as_f64(), r.1.as_f64());
                let (w, h) = (r.2.as_f64(), r.3.as_f64());
                path.move_to(point(x, y));
                let p = path.0.last_mut()?;
                p.line_to(point(x + w, y));
                p.line_to(point(x + w, y + h));
                p.line_to(point(x, y + h));
                p.close_path();
            }
            TypedInstruction::MoveTo(m) => path.move_to(point(m.0.as_f64(), m.1.as_f64())),
            TypedInstruction::LineTo(l) => path
                .0
                .last_mut()?
                .line_to(point(l.0.as_f64(), l.1.as_f64())),
            TypedInstruction::CubicTo(c) => path.0.last_mut()?.curve_to(
                point(c.0.as_f64(), c.1.as_f64()),
                point(c.2.as_f64(), c.3.as_f64()),
                point(c.4.as_f64(), c.5.as_f64()),
            ),
            TypedInstruction::CubicStartTo(c) => {
                let p = path.0.last_mut()?;
                p.curve_to(
                    p.current_position()?,
                    point(c.0.as_f64(), c.1.as_f64()),
                    point(c.2.as_f64(), c.3.as_f64()),
                );
            }
            TypedInstruction::CubicEndTo(c) => {
                let end = point(c.2.as_f64(), c.3.as_f64());
                path.0
                    .last_mut()?
                    .curve_to(point(c.0.as_f64(), c.1.as_f64()), end, end);
            }
            TypedInstruction::ClosePath(_) => path.close(),
            TypedInstruction::EndPath(_) => path.0.clear(),
            TypedInstruction::FillPathNonZero(_)
            | TypedInstruction::FillPathNonZeroCompatibility(_) => {
                path.fill(&mut ops, pen.fill, FillRule::NonZero)?;
            }
            TypedInstruction::FillPathEvenOdd(_) => {
                path.fill(&mut ops, pen.fill, FillRule::EvenOdd)?;
            }
            TypedInstruction::StrokePath(_) | TypedInstruction::CloseAndStrokePath(_) => {
                if !pen.plain_stroke {
                    return None;
                }
                if matches!(inst, TypedInstruction::CloseAndStrokePath(_)) {
                    path.close();
                }
                path.stroke(&mut ops, pen.stroke?, pen.width, pen.ctm)?;
            }
            TypedInstruction::LineCap(_)
            | TypedInstruction::RenderingIntent(_)
            | TypedInstruction::FlatnessTolerance(_)
            | TypedInstruction::BeginCompatibility(_)
            | TypedInstruction::EndCompatibility(_)
            | TypedInstruction::MarkedContentPoint(_)
            | TypedInstruction::MarkedContentPointWithProperties(_)
            | TypedInstruction::BeginMarkedContent(_)
            | TypedInstruction::EndMarkedContent(_) => {}
            // A clip, optional-content property, image, transparency or
            // other unsupported operation changes the cell. Hand it back.
            _ => return None,
        }
        if ops.len() > MAX_REGIONS {
            return None;
        }
    }
    Some(ops)
}

/// The parts of a tile too small to resolve are represented by their mean
/// colour. Divide at all bounding-box edges. Only nonrectangular coverage
/// and partial periods of a visible child need numerical integration;
/// the integration spacing is relative to the cell, not the page zoom.
fn cell_mean(
    bbox: Rect,
    x_step: f64,
    y_step: f64,
    ops: &[Region],
    nodes: &[Cell],
) -> Option<(Sample, bool)> {
    let mut xs = vec![bbox.x0, bbox.x1];
    let mut ys = vec![bbox.y0, bbox.y1];
    for (i, op) in ops.iter().enumerate() {
        if !op.bounds.is_finite() {
            return None;
        }
        let b = op.bounds.intersect(bbox);
        if b.area() == 0. {
            continue;
        }
        if let Ink::Child(id) = op.ink {
            if !nodes[id].opaque && ops[..i].iter().any(|p| p.bounds.intersect(b).area() > 0.) {
                return None;
            }
        }
        xs.extend([b.x0, b.x1]);
        ys.extend([b.y0, b.y1]);
    }
    xs.sort_by(f64::total_cmp);
    xs.dedup();
    ys.sort_by(f64::total_cmp);
    ys.dedup();

    let mut sum = [0.; 4];
    let mut opaque = x_step == bbox.width() && y_step == bbox.height();
    for y in ys.windows(2) {
        for x in xs.windows(2) {
            let piece = Rect::new(x[0], y[0], x[1], y[1]);
            let mid = piece.center();
            let mut partial = false;
            let mut full = None;
            for op in ops.iter().rev().filter(|op| op.bounds.contains(mid)) {
                if op.mask.is_none() {
                    full = Some(op.ink);
                    break;
                }
                partial = true;
            }
            // Opacity is a proof about the entire region. A grid of samples
            // alone could miss a narrow gap.
            opaque &= match full {
                Some(Ink::Solid(_)) => true,
                Some(Ink::Child(id)) => nodes[id].opaque,
                None => false,
            };
            let area = (piece.width() / x_step) * (piece.height() / y_step);
            if !partial {
                let Some(ink) = full else {
                    continue;
                };
                if let Some(mean) = ink.exact_mean(nodes, piece) {
                    add_sample(&mut sum, mean, area);
                    continue;
                }
            }

            const DENSITY: f64 = 128.;
            let samples = |fraction: f64| (fraction * DENSITY).ceil().clamp(1., DENSITY) as usize;
            let nx = samples(piece.width() / bbox.width());
            let ny = samples(piece.height() / bbox.height());
            let dx = piece.width() / nx as f64;
            let dy = piece.height() / ny as f64;
            let spacing = dx.min(dy);
            let weight = area / (nx * ny) as f64;
            for j in 0..ny {
                let py = piece.y0 + (j as f64 + 0.5) * dy;
                for i in 0..nx {
                    let px = piece.x0 + (i as f64 + 0.5) * dx;
                    let point = Point::new(px, py);
                    let ink = if partial {
                        ops.iter()
                            .rev()
                            .find(|op| op.contains(point))
                            .map(|op| op.ink)
                    } else {
                        full
                    };
                    if let Some(ink) = ink {
                        add_sample(&mut sum, ink.sample(nodes, point, spacing), weight);
                    }
                }
            }
        }
    }
    Some((sum, opaque))
}

#[inline]
fn add_sample(total: &mut Sample, sample: Sample, weight: f64) {
    for (dest, value) in total.iter_mut().zip(sample) {
        *dest += value * weight;
    }
}

impl DeepTilingEntry {
    pub(super) fn compile(stream: &Stream<'_>) -> Option<Self> {
        let mut builder = Builder::default();
        let root = builder.parse(stream, 0)?;
        if builder.depth < DEEP_LEVELS {
            return None;
        }
        let matrix = pattern_matrix(stream.dict())?;
        let parsed_matrix = stream
            .dict()
            .get::<[f64; 6]>(keys::MATRIX)
            .map(Affine::new)
            .unwrap_or(Affine::IDENTITY);
        Some(Self {
            nodes: builder.nodes,
            root,
            matrix,
            parsed_matrix,
        })
    }

    pub(super) fn device_to_root(&self, interpreted: Affine, base: Affine) -> Affine {
        // The interpreter concatenates the form/page transform with its
        // parsed pattern matrix. Correct a lossy numeric conversion without
        // discarding that form's transform.
        let inverse = interpreted.inverse();
        if self.parsed_matrix == self.matrix {
            inverse
        } else if inverse.is_finite() {
            self.nodes[self.root].inverse * self.parsed_matrix * inverse
        } else {
            self.nodes[self.root].inverse * base.inverse()
        }
    }

    /// At high zoom the entire viewport may lie inside a single child.
    /// Collapse only unambiguous, unwrapped rectangular covers. If any
    /// curve, boundary or later paint intersects the view, sample normally.
    fn visible_root(&self, mut transform: Affine, viewport: Rect) -> (usize, Affine) {
        let mut id = self.root;
        loop {
            let node = &self.nodes[id];
            let region = transform.transform_rect_bbox(viewport);
            if !region.is_finite() || !node.bbox.contains_rect(region) {
                break;
            }
            let Some(op) = node.ops.iter().rev().find(|op| op.bounds.overlaps(region)) else {
                break;
            };
            let Ink::Child(child) = op.ink else { break };
            if op.mask.is_some() || !op.bounds.contains_rect(region) {
                break;
            }
            id = child;
            transform = self.nodes[id].inverse * transform;
        }
        (id, transform)
    }

    #[inline]
    fn sample(nodes: &[Cell], mut id: usize, mut p: Point, mut spacing: f64) -> Sample {
        loop {
            let node = &nodes[id];
            if spacing >= node.x_step.max(node.y_step) {
                return node.mean;
            }
            p.x = wrap(p.x, node.bbox.x0, node.x_step);
            p.y = wrap(p.y, node.bbox.y0, node.y_step);
            if !node.bbox.contains(p) {
                return [0.; 4];
            }
            let Some(op) = node.ops.iter().rev().find(|op| op.contains(p)) else {
                return [0.; 4];
            };
            match op.ink {
                Ink::Solid([r, g, b]) => return [r, g, b, 1.],
                Ink::Child(child) => {
                    id = child;
                    p = nodes[id].inverse * p;
                    spacing *= nodes[id].shrink;
                }
            }
        }
    }

    /// Walk the whole pixel as far as its footprint allows. On a solid
    /// patch no supersampling is necessary; at edges the samples start
    /// at the first level where their paint might differ.
    fn pixel(&self, mut id: usize, mut local: Affine, mut spacing: f64) -> Sample {
        loop {
            let node = &self.nodes[id];
            if spacing >= node.x_step.max(node.y_step) {
                return node.mean;
            }
            let [a, b, c, d, x, y] = local.as_coeffs();
            let u = wrap(x, node.bbox.x0, node.x_step);
            let v = wrap(y, node.bbox.y0, node.y_step);
            let dx = 0.5 * (a.abs() + c.abs());
            let dy = 0.5 * (b.abs() + d.abs());
            let bounds = Rect::new(u - dx, v - dy, u + dx, v + dy);
            if !node.bbox.contains_rect(bounds) {
                break;
            }
            let Some(op) = node.ops.iter().rev().find(|op| op.bounds.overlaps(bounds)) else {
                return [0.; 4];
            };
            if op.mask.is_some() || !op.bounds.contains_rect(bounds) {
                break;
            }
            match op.ink {
                Ink::Solid([r, g, b]) => return [r, g, b, 1.],
                Ink::Child(child) => {
                    id = child;
                    local = self.nodes[id].inverse * Affine::new([a, b, c, d, u, v]);
                    spacing *= self.nodes[id].shrink;
                }
            }
        }
        let mut sum = [0.; 4];
        for j in 0..Self::SAMPLES {
            let py = (j as f64 + 0.5) / Self::SAMPLES as f64 - 0.5;
            for i in 0..Self::SAMPLES {
                let px = (i as f64 + 0.5) / Self::SAMPLES as f64 - 0.5;
                let p = local * Point::new(px, py);
                add_sample(&mut sum, Self::sample(&self.nodes, id, p, spacing), 1.);
            }
        }
        sum.map(|v| v / (Self::SAMPLES * Self::SAMPLES) as f64)
    }

    const SAMPLES: usize = 8;

    pub(super) fn rasterise(
        &self,
        transform: Affine,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Pixmap {
        let viewport = Rect::new(x as f64, y as f64, (x + width) as f64, (y + height) as f64);
        let (root, to_cell) = self.visible_root(transform, viewport);
        let node = &self.nodes[root];
        let [a, b, c, d, ..] = to_cell.as_coeffs();
        let (width, height) = if b == 0. && c == 0. {
            (
                repeat_length(width, node.x_step, a),
                repeat_length(height, node.y_step, d),
            )
        } else if a == 0. && d == 0. {
            (
                repeat_length(width, node.y_step, b),
                repeat_length(height, node.x_step, c),
            )
        } else {
            (width, height)
        };
        let spacing = sample_scale(to_cell) / Self::SAMPLES as f64;
        let mut pix = Pixmap::new(width as u16, height as u16);
        for_each_chunk_mut(
            pix.data_as_u8_slice_mut(),
            width as usize * 4,
            |row, data| {
                let py = y as f64 + row as f64 + 0.5;
                for (col, pixel) in data.chunks_exact_mut(4).enumerate() {
                    let px = x as f64 + col as f64 + 0.5;
                    let local = to_cell * Affine::translate((px, py));
                    let sample = self.pixel(root, local, spacing);
                    pixel.copy_from_slice(&sample.map(f64_to_u8));
                }
            },
        );
        pix
    }
}

#[cfg(test)]
mod tests {
    use crate::pdf_fast::{
        test_pdf::{page, stream},
        FastPdf,
    };

    fn check_grid(entries: &str, ink: &str, square: bool) {
        let tile = stream(
            &format!(
                "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 2 \
                      /Resources << >> {entries}"
            ),
            ink,
        );
        let pdf = FastPdf::open(page(
            "/Pattern << /Grid 5 0 R >>",
            "q 1 0 0 1 7 0 cm /Pattern cs /Grid scn -7 0 100 100 re f Q",
            &[tile],
        ))
        .unwrap();
        for side in [100, 500] {
            let image = pdf.render_fit(0, side).unwrap();
            for row in 0..10 {
                for col in 0..10 {
                    let x = (2 * col + 1) * side / 20;
                    let y = side - 1 - (2 * row + 1) * side / 20;
                    let i = ((y * side + x) * 4) as usize;
                    let blue = col % 2 == 0 && (!square || row % 2 == 0);
                    let expected = if blue { [0, 0, 255] } else { [255; 3] };
                    assert_eq!(&image.rgba[i..i + 3], &expected, "({col}, {row}) at {side}");
                }
            }
        }
    }

    #[test]
    fn fractional_pattern_steps_are_measured_before_the_matrix() {
        check_grid(
            "/BBox [0 0 .5 .5] /XStep -.5 /YStep .5 /Matrix [40 0 0 40 0 0]",
            "0 0 1 rg 0 0 .25 .5 re f",
            false,
        );
    }

    #[test]
    fn ink_beyond_both_steps_still_wraps_into_the_period() {
        check_grid(
            "/BBox [0 0 36 36] /XStep 20 /YStep -20",
            "0 0 1 rg 22 22 8 8 re f",
            true,
        );
    }
}
