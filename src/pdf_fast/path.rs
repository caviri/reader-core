//! Keep ordinary paths ready for Vello. For unusually long paths, store
//! only the points each command uses. A line needs one point, a close none.
//! Both winding sweeps can revisit the same geometry without expanding it.

use hayro::vello_cpu::kurbo::{BezPath, PathEl, Point};

use super::GIANT_PATH_SEGMENTS;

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
