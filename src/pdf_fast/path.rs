//! Keep ordinary paths ready for Vello. For unusually long paths, store
//! only the points each command uses. A line needs one point, a close none.
//! Both winding sweeps can revisit the same geometry without expanding it.

use hayro::vello_cpu::kurbo::{
    stroke, Affine, BezPath, PathEl, Point, Rect, Stroke, StrokeOpts, Vec2,
};

use super::GIANT_PATH_SEGMENTS;

pub(super) const STROKE_ELEMENTS: usize = 8192;

#[derive(Clone, Copy, PartialEq)]
enum Op {
    Move,
    Line,
    Cubic,
    Close,
}

#[derive(Default)]
pub(super) struct Path {
    head: BezPath,
    ops: Vec<Op>,
    points: Vec<Point>,
}

impl Path {
    pub(super) fn len(&self) -> usize {
        self.head.elements().len() + self.ops.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.head.elements().is_empty()
    }

    pub(super) fn clear(&mut self) {
        self.head.truncate(0);
        self.ops = Vec::new();
        self.points = Vec::new();
    }

    pub(super) fn small(&self) -> Option<&BezPath> {
        self.ops.is_empty().then_some(&self.head)
    }

    pub(super) fn move_to(&mut self, p: Point) {
        if self.head.elements().len() < GIANT_PATH_SEGMENTS {
            self.head.move_to(p);
        } else {
            self.ops.push(Op::Move);
            self.points.push(p);
        }
    }

    pub(super) fn line_to(&mut self, p: impl Into<Point>) {
        if self.head.elements().len() < GIANT_PATH_SEGMENTS {
            self.head.line_to(p);
        } else {
            self.ops.push(Op::Line);
            self.points.push(p.into());
        }
    }

    pub(super) fn curve_to(&mut self, a: Point, b: Point, c: Point) {
        if self.head.elements().len() < GIANT_PATH_SEGMENTS {
            self.head.curve_to(a, b, c);
        } else {
            self.ops.push(Op::Cubic);
            self.points.extend([a, b, c]);
        }
    }

    pub(super) fn close_path(&mut self) {
        if self.ops.last() == Some(&Op::Close)
            || (self.ops.is_empty()
                && matches!(self.head.elements().last(), Some(PathEl::ClosePath)))
        {
            return;
        }
        if self.head.elements().len() < GIANT_PATH_SEGMENTS {
            self.head.close_path();
        } else {
            self.ops.push(Op::Close);
        }
    }

    /// Bounds and presence of joins for a compound linear path. Leave
    /// point contours to the cap renderer and long unsplittable paths
    /// to the original stroker.
    pub(super) fn linear_contours(
        &self,
        transform: Affine,
        edge_limit: usize,
    ) -> Option<(Rect, bool)> {
        let mut moves = 0;
        let mut length = 0;
        let mut origin = Point::ZERO;
        let mut current = Point::ZERO;
        let mut previous = Vec2::ZERO;
        let mut edges = 0;
        let mut point = false;
        let mut bounds = Rect::new(
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        );
        for el in self.iter() {
            let p = match el {
                PathEl::MoveTo(p) => {
                    if point {
                        return None;
                    }
                    moves += 1;
                    length = 0;
                    point = true;
                    origin = p;
                    current = p;
                    previous = Vec2::ZERO;
                    // Two end caps, or one close on each side of a loop.
                    edges += 2;
                    p
                }
                PathEl::LineTo(p) => p,
                PathEl::ClosePath => origin,
                _ => return None,
            };
            // Count a lower bound before allocating the sweep. Each real
            // segment has two sides. A turn of at least 90 degrees adds
            // a join on both sides, even with the cheapest bevel. Leave
            // shallow turns and curve subdivision to the exact limit.
            if p != current {
                let direction = p - current;
                edges += 2;
                if previous != Vec2::ZERO && previous.dot(direction) <= 0. {
                    edges += 2;
                }
                previous = direction;
                current = p;
                point = false;
            }
            if matches!(el, PathEl::ClosePath) {
                previous = Vec2::ZERO;
            }
            bounds = bounds.union_pt(transform * p);
            length += 1;
            if length > STROKE_ELEMENTS || edges > edge_limit {
                return None;
            }
        }
        if moves < 2 || point {
            return None;
        }
        Some((bounds, self.len() > 2 * moves))
    }

    /// Replayable outlines for both winding sweeps. linear_contours has
    /// bounded the length of any one contour, so a batch holds at most
    /// twice STROKE_ELEMENTS without ever severing a join.
    pub(super) fn outlines(&self, style: Stroke) -> impl Iterator<Item = PathEl> + Clone + '_ {
        let mut input = self.iter().peekable();
        std::iter::from_fn(move || {
            input.peek()?;
            let mut count = 0;
            let batch = std::iter::from_fn(|| {
                let el = input
                    .next_if(|el| count < STROKE_ELEMENTS || !matches!(el, PathEl::MoveTo(_)))?;
                count += 1;
                Some(el)
            });
            Some(stroke(
                batch,
                &style,
                &StrokeOpts::default(),
                0.01 * style.width,
            ))
        })
        .flatten()
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = PathEl> + Clone + '_ {
        let mut points = self.points.iter().copied();
        self.head.iter().chain(self.ops.iter().map(move |op| {
            let mut point = || points.next().unwrap();
            match op {
                Op::Move => PathEl::MoveTo(point()),
                Op::Line => PathEl::LineTo(point()),
                Op::Cubic => PathEl::CurveTo(point(), point(), point()),
                Op::Close => PathEl::ClosePath,
            }
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outline_budget_counts_edges_and_turns_but_not_repeated_points() {
        let mut path = Path::default();
        for x in [0., 10.] {
            path.move_to(Point::new(x, 0.));
            path.line_to((x, 0.));
            path.line_to((x, 2.));
            path.line_to((x, 2.));
            path.line_to((x + 2., 2.));
        }
        // Each contour has two caps, four sides and a pair of joins.
        assert!(path.linear_contours(Affine::IDENTITY, 15).is_none());
        assert!(path.linear_contours(Affine::IDENTITY, 16).is_some());
    }

    #[test]
    fn packed_commands_continue_the_same_contour() {
        let mut path = Path::default();
        let (a, b, c) = (Point::new(2., 3.), Point::new(7., 4.), Point::new(-3., 1.));
        path.move_to(a);
        for _ in 1..GIANT_PATH_SEGMENTS {
            path.line_to(b);
        }
        path.curve_to(a, b, c);
        path.close_path();
        path.close_path();
        path.move_to(c);
        path.line_to(a);
        let tail = path.iter().skip(GIANT_PATH_SEGMENTS);
        let expected = [
            PathEl::CurveTo(a, b, c),
            PathEl::ClosePath,
            PathEl::MoveTo(c),
            PathEl::LineTo(a),
        ];
        assert!(tail.clone().eq(expected));
        assert!(tail.eq(expected));
        assert!(path.small().is_none());
        path.clear();
        assert!(path.is_empty());
        assert!(path.iter().next().is_none());
    }
}
