//! Borders of generated annotation appearances (§12.5.4). A /BS
//! dictionary replaces the whole /Border array, including the radii.
use super::write_path;
use super::{Affine, Array, BezPath, Dict, Name, Point, Rect, Rgb, Shape, MAX_POINTS};
use std::fmt::Write;

#[derive(Clone, Copy, Default, PartialEq)]
enum Edge {
    #[default]
    Plain,
    Underline,
    Raised,
    Recessed,
}

#[derive(Default)]
pub(in crate::pdf) struct Border {
    pub width: f64,
    pub dashes: Vec<f64>,
    radius: [f64; 2],
    edge: Edge,
}

impl Border {
    pub fn read(annot: &Dict<'_>) -> Self {
        if let Some(bs) = annot.get::<Dict<'_>>(b"BS") {
            let style = bs.get::<Name<'_>>(b"S");
            let dashes = if style.as_deref() == Some(b"D") {
                bs.get::<Array<'_>>(b"D").map_or_else(|| vec![3.], pattern)
            } else {
                Vec::new()
            };
            return Self {
                width: bs.get::<f64>(b"W").unwrap_or(1.).max(0.),
                dashes,
                edge: match style.as_deref() {
                    Some(b"U") => Edge::Underline,
                    Some(b"B") => Edge::Raised,
                    Some(b"I") => Edge::Recessed,
                    _ => Edge::Plain,
                },
                ..Self::default()
            };
        }
        let Some(border) = annot.get::<Array<'_>>(b"Border") else {
            // Screen policy: exporters often put a bare link hit area
            // over text that is already styled on the page. Don't add
            // a black frame. A supplied color still gets the default pen.
            if annot.get::<Name<'_>>(b"Subtype").as_deref() == Some(b"Link")
                && annot.get::<Array<'_>>(b"C").is_none()
            {
                return Self::default();
            }
            return Self {
                width: 1.,
                ..Self::default()
            };
        };
        let mut items = border.flex_iter();
        let radius = std::array::from_fn(|_| items.next::<f64>().unwrap_or(0.).max(0.));
        let width = items.next::<f64>().unwrap_or(1.).max(0.);
        let dashes = items.next::<Array<'_>>().map(pattern).unwrap_or_default();
        Self {
            width,
            radius,
            dashes,
            edge: Edge::Plain,
        }
    }

    /// The centerline of a rectangular border stays half a pen width
    /// inside the rectangle. Legacy radii are independent along x and y.
    pub(super) fn rectangle(&self, rect: Rect) -> BezPath {
        let mut path = BezPath::new();
        let (x0, y0, x1, y1) = (rect.x0, rect.y0, rect.x1, rect.y1);
        if self.underlined() {
            path.move_to((x0, y0));
            path.line_to((x1, y0));
            return path;
        }
        let rx = self.radius[0].min(0.5 * rect.width());
        let ry = self.radius[1].min(0.5 * rect.height());
        if rx == 0. || ry == 0. {
            return rect.to_path(0.1);
        }
        let k = 4. * (std::f64::consts::SQRT_2 - 1.) / 3.;
        let (dx, dy) = ((1. - k) * rx, (1. - k) * ry);
        path.move_to((x0 + rx, y0));
        path.line_to((x1 - rx, y0));
        path.curve_to((x1 - dx, y0), (x1, y0 + dy), (x1, y0 + ry));
        path.line_to((x1, y1 - ry));
        path.curve_to((x1, y1 - dy), (x1 - dx, y1), (x1 - rx, y1));
        path.line_to((x0 + rx, y1));
        path.curve_to((x0 + dx, y1), (x0, y1 - dy), (x0, y1 - ry));
        path.line_to((x0, y0 + ry));
        path.curve_to((x0, y0 + dy), (x0 + dx, y0), (x0 + rx, y0));
        path.close_path();
        path
    }

    pub(super) fn link(&self, annot: &Dict<'_>, rect: Rect) -> BezPath {
        if self.underlined() {
            if let Some(lines) = self.underlines(annot, rect) {
                return lines;
            }
        }
        self.rectangle(rect.inset(-0.5 * self.width))
    }

    /// §12.5.6.5. The first two points define the bottom edge of
    /// each quadrilateral. An out-of-rect coordinate voids the array.
    fn underlines(&self, annot: &Dict<'_>, rect: Rect) -> Option<BezPath> {
        let quads = annot.get::<Array<'_>>(b"QuadPoints")?;
        let mut values = quads.flex_iter();
        let mut path = BezPath::new();
        let n = quads.raw_iter().take(MAX_POINTS * 2 + 1).count();
        if n == 0 || n > MAX_POINTS * 2 || !n.is_multiple_of(8) {
            return None;
        }
        for _ in 0..n / 8 {
            let mut point = || {
                let p = Point::new(values.next::<f64>()?, values.next::<f64>()?);
                (rect.x0 <= p.x && p.x <= rect.x1 && rect.y0 <= p.y && p.y <= rect.y1).then_some(p)
            };
            let (a, b, c, d) = (point()?, point()?, point()?, point()?);
            let u = b - a;
            let length = u.hypot();
            if length <= self.width || u.cross(c - a).min(u.cross(d - a)) < length * self.width {
                return None;
            }
            let offset = u * (self.width * 0.5 / length);
            let inward = hayro::kurbo::Vec2::new(-offset.y, offset.x);
            path.move_to(a + offset + inward);
            path.line_to(b - offset + inward);
        }
        Some(path)
    }

    pub(super) fn underlined(&self) -> bool {
        self.edge == Edge::Underline
    }

    /// Two inner bands share a diagonal seam at each corner. Work in
    /// annotation coordinates so the bevel rotates with the widget.
    pub(super) fn bevel(&self, outer: Rect, bg: Option<Rgb>) -> Option<[(BezPath, Rgb); 2]> {
        if !matches!(self.edge, Edge::Raised | Edge::Recessed) || self.width <= 0. {
            return None;
        }
        let a = outer.inset(-self.width);
        let depth = self.width.min(0.5 * a.width().min(a.height()));
        if depth <= 0. {
            return None;
        }
        let b = a.inset(-depth);
        let mut top = BezPath::new();
        top.move_to((a.x0, a.y0));
        top.line_to((a.x0, a.y1));
        top.line_to((a.x1, a.y1));
        top.line_to((b.x1, b.y1));
        top.line_to((b.x0, b.y1));
        top.line_to((b.x0, b.y0));
        top.close_path();
        let bottom = hayro::kurbo::Affine::new([-1., 0., 0., -1., a.x0 + a.x1, a.y0 + a.y1]) * &top;
        let bg = bg.unwrap_or([0.85; 3]);
        let light = bg.map(|c| c * 0.4 + 0.6);
        let dark = bg.map(|c| c * 0.55);
        let (first, second) = if self.edge == Edge::Raised {
            (light, dark)
        } else {
            (dark, light)
        };
        Some([(top, first), (bottom, second)])
    }

    fn stroke(
        &self,
        out: &mut String,
        path: &BezPath,
        scale: f64,
        steps_left: &mut usize,
    ) -> Option<()> {
        // Tiny cycles are integrated by the stroke device, not expanded
        // into separate segments. Charge resolvable cycles across widgets.
        let steps = if crate::pdf_fast::subpixel_dash_alpha(&self.dashes, scale).is_some() {
            0
        } else {
            crate::pdf_fast::dash_steps(path, &self.dashes)
        };
        if !self.dashes.is_empty() && steps <= MAX_POINTS.min(*steps_left) {
            *steps_left -= steps;
            out.push('[');
            for v in &self.dashes {
                write!(out, "{v} ").ok()?;
            }
            out.push_str("] 0 d ");
        }
        write_path(out, path)?;
        out.push_str("S ");
        Some(())
    }

    /// The callout and its box share the same pen and the same opacity
    /// group. Only the shaft carries a dash pattern.
    pub fn write_callout(
        &self,
        out: &mut String,
        annot: &Dict<'_>,
        outer: Rect,
        to_local: Affine,
        scale: f64,
        steps_left: &mut usize,
    ) -> Option<()> {
        let Some((shaft, head)) = super::lines::callout(annot, outer, to_local, self.width) else {
            return Some(());
        };
        let clip = to_local.transform_rect_bbox(outer);
        write!(
            out,
            "q {} {} {} {} re W n 0 G {} w q ",
            clip.x0,
            clip.y0,
            clip.width(),
            clip.height(),
            self.width
        )
        .ok()?;
        self.stroke(out, &shaft, scale, steps_left)?;
        out.push_str("Q ");
        if let Some(path) = head {
            write_path(out, &path)?;
            out.push_str("S ");
        }
        out.push_str("Q ");
        Some(())
    }

    /// Widget borders share the generated field's clip and opacity. Scope
    /// the pen so that a check mark or a glyph cannot inherit a dash pattern.
    pub fn write(
        &self,
        out: &mut String,
        rect: Rect,
        rgb: Rgb,
        bg: Option<Rgb>,
        scale: f64,
        steps_left: &mut usize,
    ) -> Option<f64> {
        let [r, g, b] = rgb;
        let width = self.width;
        let path = self.rectangle(rect.inset(-0.5 * width));
        write!(out, "q {r} {g} {b} RG {width} w ").ok()?;
        self.stroke(out, &path, scale, steps_left)?;
        let mut inset = width;
        if let Some(bands) = self.bevel(rect, bg) {
            inset = (2. * width).min(0.5 * rect.width().min(rect.height()));
            for (band, [r, g, b]) in bands {
                write!(out, "{r} {g} {b} rg ").ok()?;
                write_path(out, &band)?;
                out.push_str("f ");
            }
        }
        out.push_str("Q ");
        Some(inset)
    }
}

fn pattern(array: Array<'_>) -> Vec<f64> {
    let n = array.raw_iter().take(257).count();
    if n > 256 {
        return Vec::new();
    }
    let mut items = array.flex_iter();
    let mut pattern = Vec::with_capacity(n);
    for _ in 0..n {
        let Some(value) = items.next::<f64>().filter(|v| v.is_finite() && *v >= 0.) else {
            return Vec::new();
        };
        pattern.push(value);
    }
    if pattern.iter().all(|&v| v == 0.) {
        pattern.clear();
    }
    pattern
}
