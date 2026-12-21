//! Filling a path whose edges crowd every pixel.
//!
//! The usual way to antialias a fill adds up, for each pixel, the signed
//! area every edge sweeps inside it. That sum is the covered area exactly
//! when the pieces of the path that meet in a pixel lie side by side, which
//! is nearly always. It is wrong when they lie on top of one another: a
//! thousand slivers through one pixel, each covering a thousandth of it and
//! most of them overlapping, are counted as a full pixel when the paint they
//! lay is the union of them — much less.
//!
//! The union can only be had by keeping what overlaps apart, so this fills
//! by scanline instead. Each pixel row is cut into a few thin bands. In a
//! band, every edge that crosses it is put down as a step in the winding
//! number at the place it crosses, the steps are sorted, and the stretches
//! where the fill rule says "inside" are measured exactly along x. Two
//! slivers that overlap on a scanline are then one stretch, not two.
//!
//! Vertically a band is a sample, with two refinements that keep it from
//! being a coarse one. An edge that starts or ends inside a band steps the
//! winding number by the share of the band it spans, so a shape's area is
//! right whatever its height. And an edge that runs far sideways within one
//! band — one nearly parallel to the scanlines, which a single sample would
//! either catch whole or miss whole — is put down as several smaller steps
//! along its run.
//!
//! A stroke much thinner than a pixel is the same problem from the other
//! side. Widened to a pixel and faded to match, as a stroker would draw it,
//! a hundred hairlines through one pixel are one pixel's worth of a faint
//! colour, when the ink they lay is a hundred times one hairline's. Filled
//! as the slivers they are ([`hairline_edges`]), they are that.
//!
//! This costs a sort per band over every edge crossing it, so it is only
//! worth doing for a path that needs it: see [`crowding`]. The more edges
//! there are the fewer bands a row is cut into, which is no loss: a pixel
//! that hundreds of edges cross is sampled hundreds of times by one band.

use hayro::vello_cpu::kurbo::{self, Affine, BezPath, PathEl, Point, Vec2};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

/// The most bands a pixel row is cut into.
const MAX_BANDS: i32 = 8;

/// Bands are halved, down to one a row, until all of them together are
/// crossed by no more edges than this.
///
/// Measured on a path of a million edges, each crossing four hundred rows,
/// against the union of its pieces worked out by brute force: eight bands
/// are within 0.61 of a level in 255 on average, four within 0.68, and one
/// within 2.6, a little dark, because with one band to a row the pieces of
/// an edge that runs along the row are added where they should be united.
/// Summing areas, which this replaces, was 21 levels out.
///
/// Natively the strips are filled on every core, and that path takes about
/// a second at four bands. A browser tab has one core, where it took eleven
/// seconds; the budget there is what brings it down to one band.
#[cfg(not(target_arch = "wasm32"))]
const STEP_BUDGET: f64 = 1.2e9;
#[cfg(target_arch = "wasm32")]
const STEP_BUDGET: f64 = 5.0e7;

/// A band's height in the units edge ends are rounded to. A step in the
/// winding number is counted in the same units, so a whole crossing is
/// `UNIT`.
const UNIT: i32 = 256;

/// An edge that runs further than this many pixels sideways inside one band
/// is put down as a step for every such run.
const RUN_PX: f64 = 1.0;

/// Curves are flattened to within this many pixels.
const FLATTEN_PX: f64 = 0.1;

/// A path is crowded when its edges cross pixel rows this many times for
/// every pixel of the box they lie in.
const CROWDED_CROSSINGS_PER_PIXEL: f64 = 4.0;

/// Pixel rows worked on together.
const STRIP_ROWS: usize = 8;

/// One straight edge, in device space.
#[derive(Clone, Copy)]
pub(crate) struct Edge {
    /// Top and bottom, in pixels.
    top: f64,
    bottom: f64,
    /// `1` when the edge was drawn downwards, `-1` when upwards.
    dir: i32,
    /// `x = at_zero + y * slope` along the edge.
    at_zero: f64,
    slope: f64,
}

/// Edges being gathered for a page; those that cannot touch it are left out.
struct Gathered {
    edges: Vec<Edge>,
    page_right: f64,
    page_bottom: f64,
}

impl Gathered {
    fn new(width: u32, height: u32, capacity: usize) -> Self {
        Self {
            edges: Vec::with_capacity(capacity),
            page_right: f64::from(width),
            page_bottom: f64::from(height),
        }
    }

    fn line(&mut self, from: Point, to: Point) {
        if from.y == to.y || !(from.x.is_finite() && to.x.is_finite()) {
            return;
        }
        let (top, bottom, dir) = if from.y < to.y {
            (from.y, to.y, 1)
        } else {
            (to.y, from.y, -1)
        };
        // Not `bottom <= 0.0`: that lets a NaN through.
        if !(bottom > 0.0 && top < self.page_bottom) {
            return;
        }
        // An edge to the right of the page changes nothing on it.
        if from.x >= self.page_right && to.x >= self.page_right {
            return;
        }
        let slope = (to.x - from.x) / (to.y - from.y);
        self.edges.push(Edge {
            top,
            bottom,
            dir,
            at_zero: from.x - from.y * slope,
            slope,
        });
    }
}

/// The edges of `path` once `transform` has taken it to device space, with
/// every subpath closed as a fill closes it. Edges that cannot touch a page
/// of `width` by `height` are left out.
pub(crate) fn edges_of(path: &BezPath, transform: Affine, width: u32, height: u32) -> Vec<Edge> {
    let mut gathered = Gathered::new(width, height, path.elements().len());
    let mut start = Point::ZERO;
    let mut at = Point::ZERO;
    kurbo::flatten(
        path.elements().iter().map(|el| transform * *el),
        FLATTEN_PX,
        |el| match el {
            PathEl::MoveTo(p) => {
                gathered.line(at, start);
                start = p;
                at = p;
            }
            PathEl::LineTo(p) => {
                gathered.line(at, p);
                at = p;
            }
            PathEl::ClosePath => {
                gathered.line(at, start);
                at = start;
            }
            PathEl::QuadTo(..) | PathEl::CurveTo(..) => {}
        },
    );
    gathered.line(at, start);
    gathered.edges
}

/// The edges of `path` stroked `device_width` pixels wide, for a width much
/// smaller than a pixel: one sliver along each segment, all wound the same
/// way so that where two lie over each other they are one.
///
/// Caps and joins are left out. Each is about the square of the width in
/// area, which at a tenth of a pixel is a hundredth of one.
pub(crate) fn hairline_edges(
    path: &BezPath,
    transform: Affine,
    device_width: f64,
    width: u32,
    height: u32,
) -> Vec<Edge> {
    let half = device_width * 0.5;
    let mut gathered = Gathered::new(width, height, path.elements().len() * 4);
    let mut sliver = |from: Point, to: Point| {
        let along = to - from;
        let length = along.hypot();
        if length.is_nan() || length <= 0.0 {
            return;
        }
        let across = Vec2::new(-along.y, along.x) * (half / length);
        let corners = [from + across, to + across, to - across, from - across];
        for i in 0..4 {
            gathered.line(corners[i], corners[(i + 1) % 4]);
        }
    };
    let mut start = Point::ZERO;
    let mut at = Point::ZERO;
    kurbo::flatten(
        path.elements().iter().map(|el| transform * *el),
        FLATTEN_PX,
        |el| match el {
            PathEl::MoveTo(p) => {
                start = p;
                at = p;
            }
            PathEl::LineTo(p) => {
                sliver(at, p);
                at = p;
            }
            PathEl::ClosePath => {
                sliver(at, start);
                at = start;
            }
            PathEl::QuadTo(..) | PathEl::CurveTo(..) => {}
        },
    );
    gathered.edges
}

/// How many times the edges cross a pixel row of the page.
pub(crate) fn rows_crossed(edges: &[Edge], height: u32) -> f64 {
    let page_bottom = f64::from(height);
    edges
        .iter()
        .map(|e| (e.bottom.min(page_bottom) - e.top.max(0.0)).max(0.0))
        .sum()
}

/// How many times the edges cross a pixel row of the page, when that is so
/// often that they must overlap inside the pixels they lie in; `None` when
/// they need not.
pub(crate) fn crowding(edges: &[Edge], width: u32, height: u32) -> Option<f64> {
    let page_bottom = f64::from(height);
    let (mut top, mut bottom) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut left, mut right) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut crossings = 0.0f64;
    for edge in edges {
        let t = edge.top.max(0.0);
        let b = edge.bottom.min(page_bottom);
        if b <= t {
            continue;
        }
        crossings += b - t;
        top = top.min(t);
        bottom = bottom.max(b);
        for y in [t, b] {
            let x = edge.at_zero + y * edge.slope;
            left = left.min(x);
            right = right.max(x);
        }
    }
    if bottom <= top {
        return None;
    }
    let rows = bottom - top;
    let columns = right.min(f64::from(width)) - left.max(0.0);
    (crossings >= CROWDED_CROSSINGS_PER_PIXEL * rows.max(1.0) * columns.max(1.0))
        .then_some(crossings)
}

/// How much of every pixel the fill covers, row by row from the top:
/// `width * height` values from 0 to 1. `crossings` is what [`crowding`]
/// or [`rows_crossed`] counted.
pub(crate) fn coverage(
    edges: &[Edge],
    crossings: f64,
    width: u32,
    height: u32,
    even_odd: bool,
) -> Vec<f32> {
    let mut bands = MAX_BANDS;
    while bands > 1 && crossings * f64::from(bands) > STEP_BUDGET {
        bands /= 2;
    }
    coverage_in_bands(edges, bands, width, height, even_odd)
}

fn coverage_in_bands(
    edges: &[Edge],
    bands: i32,
    width: u32,
    height: u32,
    even_odd: bool,
) -> Vec<f32> {
    let w = width as usize;
    let mut out = vec![0.0f32; w * height as usize];
    if edges.is_empty() || w == 0 {
        return out;
    }
    // Positions along a scanline are kept in whole numbers of
    // `1 / 2^frac` of a pixel, twenty-two bits of them at most.
    let frac = (22 - (32 - width.leading_zeros())).min(12);
    let filed = Filed::new(edges, height as usize);
    let work = |strip: usize, rows: &mut [f32]| {
        let mine = filed.in_strip(strip).iter().map(|&i| &edges[i as usize]);
        fill_strip(mine, bands, strip * STRIP_ROWS, rows, w, frac, even_odd);
    };
    #[cfg(not(target_arch = "wasm32"))]
    out.par_chunks_mut(STRIP_ROWS * w)
        .enumerate()
        .for_each(|(strip, rows)| work(strip, rows));
    #[cfg(target_arch = "wasm32")]
    for (strip, rows) in out.chunks_mut(STRIP_ROWS * w).enumerate() {
        work(strip, rows);
    }
    out
}

/// Which edges each strip of rows has to look at, so that a strip does not
/// look at all of them: a page of small shapes has millions of edges, and
/// each touches a strip or two.
struct Filed {
    /// Edge numbers, strip after strip.
    edges: Vec<u32>,
    /// Where each strip's begin in `edges`, and where the last one's end.
    starts: Vec<usize>,
}

impl Filed {
    fn new(edges: &[Edge], height: usize) -> Self {
        let strips = height.div_ceil(STRIP_ROWS).max(1);
        let rows = STRIP_ROWS as f64;
        // The strips an edge touches, first and last.
        let span = |e: &Edge| {
            let first = ((e.top.max(0.0) / rows) as usize).min(strips - 1);
            let last = (((e.bottom / rows).ceil() as usize).max(first + 1) - 1).min(strips - 1);
            (first, last)
        };
        let mut starts = vec![0usize; strips + 1];
        for e in edges {
            let (first, last) = span(e);
            for strip in first..=last {
                starts[strip + 1] += 1;
            }
        }
        for strip in 0..strips {
            starts[strip + 1] += starts[strip];
        }
        let mut next = starts.clone();
        let mut filed = vec![0u32; starts[strips]];
        for (i, e) in edges.iter().enumerate() {
            let (first, last) = span(e);
            for strip in first..=last {
                filed[next[strip]] = i as u32;
                next[strip] += 1;
            }
        }
        Self {
            edges: filed,
            starts,
        }
    }

    fn in_strip(&self, strip: usize) -> &[u32] {
        &self.edges[self.starts[strip]..self.starts[strip + 1]]
    }
}

/// A step in the winding number: where, in the high twenty-two bits, and by
/// how much, offset to be positive, in the low ten.
type Step = u32;
const STEP_BITS: u32 = 10;
const STEP_ZERO: i32 = 1 << (STEP_BITS - 1);

/// An edge within one strip of rows, its ends in `1 / UNIT` of a band
/// below the strip's top.
struct StripEdge {
    top: i32,
    bottom: i32,
    dir: i32,
    /// `x = at_top + units * slope` along the edge.
    at_top: f64,
    slope: f64,
}

fn fill_strip<'e>(
    mine: impl Iterator<Item = &'e Edge>,
    bands: i32,
    first_row: usize,
    out: &mut [f32],
    w: usize,
    frac: u32,
    even_odd: bool,
) {
    let band_units = bands * UNIT;
    let rows = out.len() / w;
    let strip_top = first_row as f64;
    let strip_bottom = (first_row + rows) as f64;
    let strip_units = rows as i32 * band_units;
    let to_units = f64::from(band_units);
    let edges: Vec<StripEdge> = mine
        .filter(|e| e.top < strip_bottom && e.bottom > strip_top)
        .filter_map(|e| {
            let top = ((e.top - strip_top) * to_units).round().max(0.0) as i32;
            let bottom = ((e.bottom - strip_top) * to_units)
                .round()
                .min(f64::from(strip_units)) as i32;
            (bottom > top).then(|| StripEdge {
                top,
                bottom,
                dir: e.dir,
                at_top: e.at_zero + strip_top * e.slope,
                slope: e.slope / to_units,
            })
        })
        .collect();
    if edges.is_empty() {
        return;
    }

    let one = f64::from(1u32 << frac);
    let right = (w as u32) << frac;
    let right_f = w as f64;
    let mut steps: Vec<Step> = Vec::with_capacity(edges.len() + 16);
    let mut spare: Vec<Step> = Vec::new();
    // Per pixel: partly covered stretches, and where runs of whole pixels
    // begin and end.
    let mut partial = vec![0i32; w + 1];
    let mut whole = vec![0i32; w + 2];
    let full = (i64::from(bands) * i64::from(UNIT)) << frac;

    for (row, out_row) in out.chunks_exact_mut(w).enumerate() {
        partial.fill(0);
        whole.fill(0);
        let mut any = false;
        for band in 0..bands {
            let band_top = (row as i32 * bands + band) * UNIT;
            let band_bottom = band_top + UNIT;
            steps.clear();
            for edge in &edges {
                let lo = edge.top.max(band_top);
                let hi = edge.bottom.min(band_bottom);
                if hi <= lo {
                    continue;
                }
                let span = hi - lo;
                let run = edge.slope.abs() * f64::from(span);
                let pieces = if run > RUN_PX {
                    ((run / RUN_PX).ceil().min(f64::from(span))) as i32
                } else {
                    1
                };
                let mut from = lo;
                for piece in 1..=pieces {
                    let to = lo + (i64::from(span) * i64::from(piece) / i64::from(pieces)) as i32;
                    let middle = f64::from(from + to) * 0.5;
                    let x = edge.at_top + middle * edge.slope;
                    if x < right_f {
                        let place = if x > 0.0 { (x * one) as u32 } else { 0 };
                        let by = (to - from) * edge.dir + STEP_ZERO;
                        steps.push((place.min(right) << STEP_BITS) | by as u32);
                    }
                    from = to;
                }
            }
            if steps.is_empty() {
                continue;
            }
            any = true;
            sort_steps(&mut steps, &mut spare);

            let mut winding = 0i32;
            let mut cover = 0i32;
            let mut from = 0u32;
            for &step in &steps {
                let at = step >> STEP_BITS;
                if cover != 0 && at > from {
                    add_stretch(&mut partial, &mut whole, from, at, cover, frac);
                }
                winding += (step & ((1 << STEP_BITS) - 1)) as i32 - STEP_ZERO;
                cover = inside(winding, even_odd);
                from = at;
            }
            if cover != 0 && right > from {
                add_stretch(&mut partial, &mut whole, from, right, cover, frac);
            }
        }
        if !any {
            continue;
        }
        let mut run = 0i64;
        for (x, px) in out_row.iter_mut().enumerate() {
            run += i64::from(whole[x]);
            let total = i64::from(partial[x]) + (run << frac);
            *px = (total as f64 / full as f64) as f32;
        }
    }
}

/// How much of a band is inside at a winding number, from 0 to `UNIT`.
#[inline]
fn inside(winding: i32, even_odd: bool) -> i32 {
    let w = winding.abs();
    if even_odd {
        let m = w % (2 * UNIT);
        if m > UNIT {
            2 * UNIT - m
        } else {
            m
        }
    } else {
        w.min(UNIT)
    }
}

/// Add a stretch of a band, covered by `cover` of `UNIT`, from `from` to
/// `to` along the scanline.
#[inline]
fn add_stretch(partial: &mut [i32], whole: &mut [i32], from: u32, to: u32, cover: i32, frac: u32) {
    let (first, last) = ((from >> frac) as usize, (to >> frac) as usize);
    if first == last {
        partial[first] += cover * (to - from) as i32;
        return;
    }
    partial[first] += cover * ((((first + 1) as u32) << frac) - from) as i32;
    partial[last] += cover * (to - ((last as u32) << frac)) as i32;
    if last > first + 1 {
        whole[first + 1] += cover;
        whole[last] -= cover;
    }
}

/// Sort steps by where they are.
fn sort_steps(steps: &mut [Step], spare: &mut Vec<Step>) {
    if steps.len() < 512 {
        steps.sort_unstable();
        return;
    }
    // Two passes of eleven bits over the twenty-two that say where.
    const DIGIT: u32 = 11;
    const BUCKETS: usize = 1 << DIGIT;
    let mut low = [0u32; BUCKETS];
    let mut high = [0u32; BUCKETS];
    for &step in steps.iter() {
        low[((step >> STEP_BITS) as usize) & (BUCKETS - 1)] += 1;
        high[(step >> (STEP_BITS + DIGIT)) as usize] += 1;
    }
    let (mut at_low, mut at_high) = (0u32, 0u32);
    for i in 0..BUCKETS {
        let (l, h) = (low[i], high[i]);
        low[i] = at_low;
        high[i] = at_high;
        at_low += l;
        at_high += h;
    }
    spare.clear();
    spare.resize(steps.len(), 0);
    for &step in steps.iter() {
        let slot = &mut low[((step >> STEP_BITS) as usize) & (BUCKETS - 1)];
        spare[*slot as usize] = step;
        *slot += 1;
    }
    for &step in spare.iter() {
        let slot = &mut high[(step >> (STEP_BITS + DIGIT)) as usize];
        steps[*slot as usize] = step;
        *slot += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hayro::vello_cpu::kurbo::{Rect, Shape};

    fn cover_of(path: &BezPath, size: u32, even_odd: bool) -> Vec<f32> {
        let edges = edges_of(path, Affine::IDENTITY, size, size);
        coverage_in_bands(&edges, MAX_BANDS, size, size, even_odd)
    }

    #[test]
    fn a_rectangle_covers_its_area() {
        let path = Rect::new(1.25, 2.5, 6.75, 5.125).to_path(0.1);
        let cover = cover_of(&path, 8, false);
        let total: f32 = cover.iter().sum();
        assert!((total - 5.5 * 2.625).abs() < 0.01, "{total}");
        // Wholly inside, on an edge, in a corner, and outside.
        assert!((cover[3 * 8 + 3] - 1.0).abs() < 1e-3);
        assert!((cover[3 * 8 + 1] - 0.75).abs() < 1e-3);
        assert!((cover[2 * 8 + 1] - 0.375).abs() < 1e-3);
        assert_eq!(cover[0], 0.0);
    }

    #[test]
    fn a_triangle_covers_its_area() {
        let mut path = BezPath::new();
        path.move_to((1.0, 1.0));
        path.line_to((14.3, 3.7));
        path.line_to((5.1, 13.9));
        path.close_path();
        let total: f32 = cover_of(&path, 16, false).iter().sum();
        let area = path.area().abs() as f32;
        assert!((total - area).abs() < 0.02 * area, "{total} against {area}");
    }

    #[test]
    fn slivers_that_overlap_are_counted_once() {
        // Two hundred slivers, each a two-hundredth of a pixel wide, all
        // through the same half pixel: the area they sum to is a whole
        // pixel column, and the paint they lay is half of one.
        let mut path = BezPath::new();
        for i in 0..200 {
            let x = 4.0 + 0.5 * (f64::from(i) * 0.618_034).fract();
            path.extend(Rect::new(x, 0.0, x + 0.005, 8.0).to_path(0.1));
        }
        let cover = cover_of(&path, 8, false);
        for row in 0..8 {
            let px = cover[row * 8 + 4];
            assert!(px > 0.3 && px < 0.52, "row {row}: {px}");
        }
    }

    #[test]
    fn a_shape_drawn_twice_is_itself_under_non_zero_and_nothing_under_even_odd() {
        let mut path = Rect::new(2.0, 2.0, 6.0, 6.0).to_path(0.1);
        path.extend(Rect::new(2.0, 2.0, 6.0, 6.0).to_path(0.1));
        let non_zero: f32 = cover_of(&path, 8, false).iter().sum();
        let even_odd: f32 = cover_of(&path, 8, true).iter().sum();
        assert!((non_zero - 16.0).abs() < 0.01, "{non_zero}");
        assert!(even_odd.abs() < 0.01, "{even_odd}");
    }

    #[test]
    fn an_edge_along_the_scanlines_ramps() {
        // A wedge one pixel tall and sixteen long: its coverage falls
        // steadily from one end to the other.
        let mut path = BezPath::new();
        path.move_to((0.0, 4.0));
        path.line_to((16.0, 4.0));
        path.line_to((0.0, 5.0));
        path.close_path();
        let cover = cover_of(&path, 16, false);
        for x in 0..16 {
            let want = 1.0 - (x as f32 + 0.5) / 16.0;
            let got = cover[4 * 16 + x];
            assert!((got - want).abs() < 0.04, "x {x}: {got} against {want}");
        }
    }

    #[test]
    fn what_lies_left_of_the_page_still_counts() {
        let path = Rect::new(-50.0, 1.0, 3.0, 3.0).to_path(0.1);
        let cover = cover_of(&path, 8, false);
        assert!((cover[8] - 1.0).abs() < 1e-3);
        assert!((cover[8 + 2] - 1.0).abs() < 1e-3);
        assert_eq!(cover[8 + 3], 0.0);
    }

    #[test]
    fn fewer_bands_cover_the_same_area() {
        let mut path = BezPath::new();
        path.move_to((1.3, 1.1));
        path.line_to((14.3, 3.7));
        path.line_to((5.1, 13.9));
        path.close_path();
        let edges = edges_of(&path, Affine::IDENTITY, 16, 16);
        let area = path.area().abs() as f32;
        for bands in [1, 2, 4, 8] {
            let total: f32 = coverage_in_bands(&edges, bands, 16, 16, false).iter().sum();
            assert!(
                (total - area).abs() < 0.02 * area,
                "{bands} bands: {total} against {area}"
            );
        }
    }

    #[test]
    fn hairlines_through_one_pixel_lay_the_ink_of_each() {
        // Ten lines a hundredth of a pixel wide, side by side down one
        // column of pixels: a tenth of the column, however a stroker would
        // have widened them.
        let mut path = BezPath::new();
        for i in 0..10 {
            let x = 4.05 + 0.1 * f64::from(i);
            path.move_to((x, 1.0));
            path.line_to((x, 7.0));
        }
        let edges = hairline_edges(&path, Affine::IDENTITY, 0.01, 8, 8);
        let cover = coverage(&edges, rows_crossed(&edges, 8), 8, 8, false);
        for row in 1..7 {
            let px = cover[row * 8 + 4];
            assert!((px - 0.1).abs() < 0.01, "row {row}: {px}");
        }
        assert_eq!(cover[4], 0.0);
        assert_eq!(cover[3 * 8 + 3], 0.0);
    }

    #[test]
    fn a_hairline_lays_its_length_times_its_width_whichever_way_it_runs() {
        for (to, length) in [
            ((14.0, 2.0), 12.0),
            ((2.0, 14.0), 12.0),
            ((11.0, 14.0), 15.0),
        ] {
            let mut path = BezPath::new();
            path.move_to((2.0, 2.0));
            path.line_to(to);
            let edges = hairline_edges(&path, Affine::IDENTITY, 0.05, 16, 16);
            let total: f32 = coverage(&edges, rows_crossed(&edges, 16), 16, 16, false)
                .iter()
                .sum();
            let ink = (length * 0.05) as f32;
            assert!(
                (total - ink).abs() < 0.05 * ink,
                "to {to:?}: {total} against {ink}"
            );
        }
    }

    #[test]
    fn hairlines_drawn_twice_are_drawn_once() {
        let mut path = BezPath::new();
        for _ in 0..2 {
            path.move_to((2.0, 2.5));
            path.line_to((2.0, 6.5));
        }
        path.move_to((2.0, 6.5));
        path.line_to((2.0, 2.5));
        let edges = hairline_edges(&path, Affine::IDENTITY, 0.1, 8, 8);
        let total: f32 = coverage(&edges, rows_crossed(&edges, 8), 8, 8, false)
            .iter()
            .sum();
        assert!((total - 0.4).abs() < 0.01, "{total}");
    }

    #[test]
    fn every_strip_is_handed_the_edges_that_touch_it() {
        // Small shapes on either side of a strip boundary, one across three
        // strips, and one that ends exactly on a boundary.
        let mut path = Rect::new(1.0, 1.0, 3.0, 3.0).to_path(0.1);
        path.extend(Rect::new(4.0, 6.5, 6.0, 9.5).to_path(0.1));
        path.extend(Rect::new(8.0, 2.0, 9.0, 21.0).to_path(0.1));
        path.extend(Rect::new(11.0, 12.0, 13.0, 16.0).to_path(0.1));
        let total: f32 = cover_of(&path, 24, false).iter().sum();
        assert!((total - (4.0 + 6.0 + 19.0 + 8.0)).abs() < 0.01, "{total}");
    }

    #[test]
    fn only_a_crowd_is_crowded() {
        let lone = Rect::new(1.0, 1.0, 90.0, 90.0).to_path(0.1);
        assert!(crowding(&edges_of(&lone, Affine::IDENTITY, 100, 100), 100, 100).is_none());
        let mut many = BezPath::new();
        for i in 0..2000 {
            let x = 1.0 + 98.0 * (f64::from(i) * 0.618_034).fract();
            many.extend(Rect::new(x, 1.0, x + 0.01, 99.0).to_path(0.1));
        }
        let crossings = crowding(&edges_of(&many, Affine::IDENTITY, 100, 100), 100, 100);
        // Four thousand edges, each crossing ninety-eight rows.
        assert!(crossings.is_some_and(|c| (c - 4000.0 * 98.0).abs() < 1.0));
    }
}
