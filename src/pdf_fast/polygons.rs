//! Polygon geometry in user space (ISO 32000-1 §§8.3, 8.4.3.5 and 8.5).

use hayro::kurbo::{Affine, BezPath, Circle, Join, PathEl, Point, Shape, Stroke, Vec2};
use hayro::vello_cpu::{peniko::Fill, RenderContext};

#[cfg(test)]
mod tests;

/// When a pen is wider than its contour, offsetting the two sides can
/// produce an inverted inner loop. A stroke covers the union of its
/// segments and joins (§8.5.3.2), even when they overlap. Use one
/// nonzero fill so a partially transparent stroke composites only once.
pub(crate) fn broad_outline(path: &BezPath, style: &Stroke, ctm: Affine) -> Option<BezPath> {
    let width = style.width;
    if !style.dash_pattern.is_empty()
        || width <= 0.
        || !width.is_finite()
        || !(4..=1024).contains(&path.elements().len())
    {
        return None;
    }
    if !path.subpaths().any(|part| {
        matches!(part.last(), Some(PathEl::ClosePath))
            && part.iter().flat_map(|e| e.end_point()).all(|p| {
                let Some(origin) = part[0].end_point() else {
                    return false;
                };
                (p.x - origin.x).abs().max((p.y - origin.y).abs()) <= width
            })
    }) {
        return None;
    }
    let radius = 0.5 * width;
    let mut out = BezPath::new();
    let mut vertices = Vec::new();
    for part in path.subpaths() {
        let [PathEl::MoveTo(start), edges @ .., PathEl::ClosePath] = part else {
            return None;
        };
        vertices.clear();
        vertices.push(*start);
        for el in edges {
            let PathEl::LineTo(p) = el else {
                return None;
            };
            if vertices.last() != Some(p) {
                vertices.push(*p);
            }
        }
        if vertices.last() == Some(start) {
            vertices.pop();
        }
        let n = vertices.len();
        if n < 3 {
            return None;
        }
        let mut previous = normal(vertices[n - 1], vertices[0], radius)?;
        for i in 0..n {
            let p = vertices[i];
            let q = vertices[(i + 1) % n];
            let next = normal(p, q, radius)?;
            // All strips and join wedges have positive winding, in
            // either traversal direction and before the page CTM.
            out.move_to(p + next);
            out.line_to(q + next);
            out.line_to(q - next);
            out.line_to(p - next);
            out.close_path();
            let cross = previous.cross(next);
            if style.join == Join::Round {
                let tolerance = (0.1 / super::max_scale_factor(ctm).max(1e-12)).max(radius * 1e-5);
                out.extend(Circle::new(p, radius).path_elements(tolerance));
            } else if cross != 0. {
                let (a, b) = if cross > 0. {
                    (previous, next)
                } else {
                    (-next, -previous)
                };
                out.move_to(p);
                out.line_to(p + a);
                if style.join == Join::Miter {
                    let denom = 1. + a.dot(b) / (radius * radius);
                    if denom > 0. && 2. <= denom * style.miter_limit.powi(2) {
                        out.line_to(p + (a + b) / denom);
                    }
                }
                out.line_to(p + b);
                out.close_path();
            }
            previous = next;
        }
    }
    (!out.is_empty() && out.is_finite()).then_some(out)
}

fn normal(a: Point, b: Point, r: f64) -> Option<Vec2> {
    let d = b - a;
    let n = Vec2::new(d.y, -d.x) * (r / d.hypot());
    n.is_finite().then_some(n)
}

pub(super) fn stroke(ctx: &mut RenderContext, path: &BezPath) {
    if let Some(outline) = broad_outline(path, ctx.stroke(), *ctx.transform()) {
        ctx.set_fill_rule(Fill::NonZero);
        ctx.fill_path(&outline);
    } else {
        ctx.stroke_path(path);
    }
}

/// The interpreter can replace a five-element path by its bounding box.
/// That uses a 1/256 tolerance in user space (substantial at high zoom),
/// always starts at the minimum corner, and always closes the path. Keep
/// the original edges and pen phase by subdividing one collinear segment
/// in the private page view. No edit is needed for an ordinary rectangle.
pub(super) fn preserve_quads(data: &[u8]) -> Option<Vec<u8>> {
    use hayro::hayro_syntax::content::UntypedIter;
    use hayro::hayro_syntax::object::Object;

    const LIMIT: usize = 16 << 20;
    if data.len() > LIMIT || !could_have_quad(data) {
        return None;
    }
    let mut ops = UntypedIter::new(data);
    let mut out = Vec::new();
    let mut copied = 0;
    let mut path = Quad::default();
    while let Some(op) = ops.next() {
        let name: &[u8] = op.operator;
        let after = || {
            let pos = (name.as_ptr() as usize).checked_sub(data.as_ptr() as usize)?;
            let end = pos.checked_add(name.len())?;
            (data.get(pos..end)? == name).then_some(end)
        };
        let mut operands = op.operands();
        let mut number = || match operands.next()? {
            Object::Number(n) => Some(n.as_f64()),
            _ => None,
        };
        match name {
            b"m" | b"l"
                if !path.closed && path.count < 5 && (path.count == 0) == (name == b"m") =>
            {
                if path.count == 0 {
                    path.after = after()?;
                }
                path.points[path.count] = Point::new(number()?, number()?);
                if operands.next().is_some() {
                    return None;
                }
                path.count += 1;
            }
            b"re" if path.count == 0 => {
                let (x, y, w, h) = (number()?, number()?, number()?, number()?);
                if operands.next().is_some() {
                    return None;
                }
                path.points = [
                    Point::new(x, y),
                    Point::new(x + w, y),
                    Point::new(x + w, y + h),
                    Point::new(x, y + h),
                    Point::new(x, y),
                ];
                path.count = 5;
                path.closed = true;
                path.signed_rect = w < 0. || h < 0.;
                path.after = after()?;
            }
            b"h" => path.close(),
            b"W" | b"W*" => path.clip = true,
            b"m" | b"l" | b"re" | b"c" | b"v" | b"y" => path.count = usize::MAX,
            _ => {
                if matches!(name, b"s" | b"b" | b"b*") {
                    path.close();
                }
                let stroke = matches!(name, b"S" | b"s" | b"b" | b"b*" | b"B" | b"B*");
                if (stroke || matches!(name, b"f" | b"F" | b"f*") || (path.clip && name == b"n"))
                    && path.would_change(stroke)
                {
                    out.extend_from_slice(data.get(copied..path.after)?);
                    path.subdivide(&mut out)?;
                    copied = path.after;
                    if out.len() + data.len() - copied > LIMIT {
                        return None;
                    }
                }
                path = Quad::default();
            }
        }
    }
    if copied == 0 {
        return None;
    }
    out.extend_from_slice(&data[copied..]);
    Some(out)
}

fn could_have_quad(data: &[u8]) -> bool {
    // Only a cheap rejection. UntypedIter above recognizes the actual
    // operators and handles inline images, strings and comments.
    (data.contains(&b'-') && memchr::memmem::find(data, b"re").is_some())
        || memchr::memchr_iter(b'l', data)
            .filter(|&i| {
                i > 0
                    && data[i - 1] <= b' '
                    && data
                        .get(i + 1)
                        .is_none_or(|b| *b <= b' ' || b"()<>[]{}/%".contains(b))
            })
            .nth(2)
            .is_some()
}

#[derive(Default)]
struct Quad {
    points: [Point; 5],
    count: usize,
    closed: bool,
    clip: bool,
    signed_rect: bool,
    after: usize,
}

impl Quad {
    fn close(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        if self.count == 4 {
            self.points[4] = self.points[0];
            self.count = 5;
        } else {
            self.count = usize::MAX;
        }
    }

    fn would_change(&self, stroke: bool) -> bool {
        const TOLERANCE: f64 = 1. / 256.;
        if self.count != 5 {
            return false;
        }
        let [start, next, opposite, _, end] = self.points;
        if (start.x - end.x).abs() > TOLERANCE || (start.y - end.y).abs() > TOLERANCE {
            return false;
        }
        let mut diagonal = false;
        let mut vertical = None;
        let collapsible = self.points.windows(2).all(|pair| {
            let d = pair[1] - pair[0];
            let near_x = d.x.abs() <= TOLERANCE;
            let near_y = d.y.abs() <= TOLERANCE;
            diagonal |= d.x != 0. && d.y != 0.;
            near_x != near_y && vertical.replace(near_x) != Some(near_x)
        });
        let canonical = self.closed && next.x > start.x && opposite.y > start.y;
        collapsible && (diagonal || start != end || (stroke && !canonical))
    }

    fn subdivide(&self, out: &mut Vec<u8>) -> Option<()> {
        use std::io::Write;
        let [a, b, c, d, _] = self.points;
        let mid = a.midpoint(b);
        if !mid.is_finite() || mid == a || mid == b {
            return None;
        }
        if self.signed_rect {
            // End the lone signed re without painting it. This avoids
            // replacing operands across intervening comments or images.
            write!(out, " n {} {} m", a.x, a.y).ok()?;
        }
        write!(out, " {} {} l ", mid.x, mid.y).ok()?;
        if self.signed_rect {
            write!(
                out,
                "{} {} l {} {} l {} {} l h ",
                b.x, b.y, c.x, c.y, d.x, d.y
            )
            .ok()?;
        }
        Some(())
    }
}
