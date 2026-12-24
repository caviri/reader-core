//! Line and polyline geometry in default user space (ISO 32000-1, Tables 175–178).

use super::{color, polyline, Mark, Name, Rgb, MAX_POINTS};
use hayro::hayro_syntax::object::{Array, Dict, Object};
use hayro::vello_cpu::kurbo::{Affine, BezPath, Circle, PathEl, Point, Rect, Shape, Vec2};

pub(super) struct Ending {
    pub path: BezPath,
    pub fill: Option<Rgb>,
}

impl Mark {
    pub(super) fn line(&mut self, annot: &Dict<'_>) -> Option<()> {
        let [x0, y0, x1, y1] = annot.get::<[f64; 4]>(b"L")?;
        let (a, b) = (Point::new(x0, y0), Point::new(x1, y1));
        let length = annot.get::<f64>(b"LL").unwrap_or_default();
        // Figure 60. /L anchors the measurements. With positive /LL
        // the leaders run clockwise from the dimension line to /L.
        let normal = if length == 0. || a == b {
            Vec2::ZERO
        } else {
            (b - a).normalize().turn_90() * length.signum()
        };
        let gap = annot.get::<f64>(b"LLO").unwrap_or_default().max(0.);
        let shift = normal * (gap + length.abs());
        self.path.move_to(a + shift);
        self.path.line_to(b + shift);
        self.add_endings(annot);
        if normal != Vec2::ZERO {
            let extension = annot.get::<f64>(b"LLE").unwrap_or_default().max(0.);
            for anchor in [a, b] {
                self.path.move_to(anchor + normal * gap);
                self.path.line_to(anchor + shift + normal * extension);
            }
        }
        Some(())
    }

    /// Table 175. Resolve the midpoint after leader displacement. Break
    /// only the shaft when the caption crosses it, preserving leader lines
    /// and both original endpoint decorations.
    pub(super) fn caption<'a>(
        &mut self,
        annot: &Dict<'a>,
        rect: Rect,
        base: Affine,
        renderer: &mut crate::pdf::fields::Renderer<'_, 'a>,
        settings: &super::InterpreterSettings,
    ) -> Option<crate::pdf::fields::Caption> {
        let [PathEl::MoveTo(a), PathEl::LineTo(b), leaders @ ..] = self.path.elements() else {
            return None;
        };
        let (a, b) = (*a, *b);
        let len = a.distance(b);
        if len == 0. {
            return None;
        }
        let unit = (b - a) / len;
        let mid = a.midpoint(b);
        let [dx, dy] = annot.get::<[f64; 2]>(b"CO").unwrap_or_default();
        let frame = Affine::new([unit.x, unit.y, -unit.y, unit.x, mid.x, mid.y])
            * Affine::translate((dx, dy));
        let top = annot.get::<Name<'_>>(b"CP").as_deref() == Some(b"Top");
        let label = renderer.caption(
            annot,
            color(annot, b"C", Some([0.; 3]))?,
            base * frame,
            base.transform_rect_bbox(rect),
            top.then_some(0.5 * self.width),
            settings,
        )?;
        let bounds = label.bounds + Vec2::new(len * 0.5 + dx, dy);
        if bounds.y0 < self.width * 0.5
            && bounds.y1 > -self.width * 0.5
            && bounds.x0 < len
            && bounds.x1 > 0.
        {
            let mut path = BezPath::new();
            if bounds.x0 > 0. {
                path.move_to(a);
                path.line_to(a + unit * bounds.x0);
            }
            if bounds.x1 < len {
                path.move_to(a + unit * bounds.x1);
                path.line_to(b);
            }
            path.extend(leaders.iter().copied());
            self.path = path;
        }
        Some(label)
    }

    pub(super) fn add_endings(&mut self, annot: &Dict<'_>) {
        let Some(styles) = annot.get::<Array<'_>>(b"LE") else {
            return;
        };
        if self.width <= 0. {
            return;
        }
        // Visit cubic controls in drawing order. The first distinct
        // point gives the tangent even with coincident controls or vertices.
        let points = self.path.elements().iter().flat_map(|e| {
            let controls = match e {
                PathEl::CurveTo(a, b, _) => Some([*a, *b]),
                _ => None,
            };
            controls.into_iter().flatten().chain(e.end_point())
        });
        let ends = [endpoint(points.clone()), endpoint(points.rev())];
        let mut styles = styles.flex_iter();
        let interior = color(annot, b"IC", None);
        for end in ends {
            let name = styles.next::<Object<'_>>().and_then(Object::into_name);
            let (Some(style), Some((tip, inward))) = (name, end) else {
                continue;
            };
            let Some(path) = ending(&style, tip, inward, self.width) else {
                continue;
            };
            let closed = matches!(path.elements().last(), Some(PathEl::ClosePath));
            let fill = if closed { interior } else { None };
            if fill.is_some() || self.stroke.is_some() {
                self.endings.push(Ending { path, fill });
            }
        }
    }
}

/// Table 174. The line is in default user space even when the text box
/// is rotated. /LE is a single name and applies to the first point.
pub(super) fn callout(
    annot: &Dict<'_>,
    bounds: Rect,
    to_local: Affine,
    width: f64,
) -> Option<(BezPath, Option<BezPath>)> {
    if annot.get::<Name<'_>>(b"IT")?.as_ref() != b"FreeTextCallout" {
        return None;
    }
    let cl = annot.get::<Array<'_>>(b"CL")?;
    let n = cl.raw_iter().take(7).count();
    if !matches!(n, 4 | 6) {
        return None;
    }
    let mut path = BezPath::new();
    polyline(&mut path, &cl)?;
    if !path.is_finite() || path.elements().len() != n / 2 {
        return None;
    }
    // Omit a malformed attachment without disturbing the text box.
    if bounds.union(path.bounding_box()) != bounds {
        return None;
    }
    path.apply_affine(to_local);
    let (tip, inward) = endpoint(path.elements().iter().filter_map(PathEl::end_point))?;
    let head = annot
        .get::<Name<'_>>(b"LE")
        .and_then(|style| ending(&style, tip, inward, width));
    Some((path, head))
}

fn ending(style: &[u8], tip: Point, inward: Vec2, width: f64) -> Option<BezPath> {
    let mut path = symbol(style)?;
    let d = inward * width;
    path.apply_affine(Affine::new([d.x, d.y, -d.y, d.x, tip.x, tip.y]));
    path.is_finite().then_some(path)
}

fn endpoint(mut points: impl Iterator<Item = Point>) -> Option<(Point, Vec2)> {
    let tip = points.next()?;
    let next = points.find(|p| *p != tip)?;
    Some((tip, (next - tip).normalize()))
}

/// Table 176 gives shapes but no dimensions. Draw in pen widths with
/// the endpoint at the origin and +x pointing into the line.
fn symbol(style: &[u8]) -> Option<BezPath> {
    let mut path = BezPath::new();
    match style {
        b"Square" => path = Rect::new(-3., -3., 3., 3.).to_path(0.1),
        b"Circle" => path = Circle::new((0., 0.), 3.).to_path(0.001),
        b"Diamond" => {
            path.move_to((-3., 0.));
            path.line_to((0., 3.));
            path.line_to((3., 0.));
            path.line_to((0., -3.));
            path.close_path();
        }
        b"OpenArrow" | b"ClosedArrow" | b"ROpenArrow" | b"RClosedArrow" => {
            let x = if style.starts_with(b"R") { -6. } else { 6. };
            path.move_to((x, -3.));
            path.line_to((0., 0.));
            path.line_to((x, 3.));
            if style.ends_with(b"ClosedArrow") {
                path.close_path();
            }
        }
        b"Butt" => {
            path.move_to((0., -3.));
            path.line_to((0., 3.));
        }
        b"Slash" => {
            // 30 degrees clockwise from the perpendicular.
            let y = 2. * 3_f64.sqrt();
            path.move_to((-2., -y));
            path.line_to((2., y));
        }
        _ => return None,
    }
    Some(path)
}

/// ISO 32000-2 Table 181, corrected by issue 444. /Path takes
/// precedence even if /Vertices is also present for older readers.
pub(super) fn polygon_path(annot: &Dict<'_>) -> Option<BezPath> {
    let mut path = BezPath::new();
    if let Some(ops) = annot
        .get::<Object<'_>>(b"Path")
        .filter(|v| !matches!(v, Object::Null(_)))
    {
        let mut remaining = MAX_POINTS;
        for op in ops.into_array()?.iter::<Object<'_>>() {
            let mut values = [0.; 6];
            let mut count = 0;
            for n in op.into_array()?.iter::<Object<'_>>() {
                *values.get_mut(count)? = n.into_number()?.as_f64();
                count += 1;
            }
            remaining = remaining.checked_sub(count / 2)?;
            match (&values[..count], path.elements().is_empty()) {
                ([x, y], true) => path.move_to((*x, *y)),
                ([x, y], false) => path.line_to((*x, *y)),
                ([x1, y1, x2, y2, x, y], false) => {
                    path.curve_to((*x1, *y1), (*x2, *y2), (*x, *y));
                }
                _ => return None,
            }
        }
    } else {
        polyline(&mut path, &annot.get::<Array<'_>>(b"Vertices")?)?;
    }
    (!path.is_empty() && path.is_finite()).then_some(path)
}
