//! Coverage for large compound fills. The fill rule applies to the winding
//! *at a point*. Applying it to a pixel's average winding counts coincident
//! slivers several times and can cancel disjoint pieces of opposite sign.
//!
//! Sparse rows are integrated as trapezoids, splitting at vertices and at
//! intersections where the order of edges changes. Crowded rows instead
//! sample one axis and integrate along the other, with an integer winding
//! at every crossing. For densely crossing paths, a second sweep in the
//! other direction resolves near-parallel edges the first can step over.
//! Both produce a mask for the *current* Vello draw.

#[cfg(test)]
use hayro::vello_cpu::kurbo::BezPath;
use hayro::vello_cpu::kurbo::{Affine, PathEl, Point, Rect};
use hayro::vello_cpu::{Mask, RenderContext};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

// 16 integer bits cover the full Vello viewport, 15 fractional bits retain
// very narrow spans, and one bit records the direction of a crossing.
const SHIFT: u32 = 15;
const UNIT: u32 = 1 << SHIFT;
const DIR: u32 = 1 << 31;
const SPARSE: usize = 16;
const MAX_KNOTS: usize = 32;
// Maximum extra crossings introduced by sloping edges in a row with
// dense rectangular marks. More complex rows use normal band sampling.
const MAX_GRID_EXTRA: usize = 1024;
pub(crate) const MAX_SEGMENTS: usize = 4 * 1024 * 1024;
const MAX_MASK_BYTES: usize = 128 * 1024 * 1024;
const SCRATCH_BYTES: usize = 96 * 1024 * 1024;
const MAX_CROSSINGS: u64 = 4_000_000_000;

/// Use a page mask when it fits. For a small screen surrounded by wide
/// margins, integrate just its visible bounds and paint one device-space
/// patch. Both the coverage and the premultiplied color fit the same budget.
pub(crate) fn bounded_fill(
    ctx: &mut RenderContext,
    path: impl Iterator<Item = PathEl> + Clone,
    transform: Affine,
    even_odd: bool,
    budget: usize,
) -> bool {
    use hayro::vello_cpu::peniko::{ImageQuality, ImageSampler};
    use hayro::vello_cpu::{Image, ImageSource, PaintType, Pixmap};
    let (w, h) = (ctx.width(), ctx.height());
    if usize::from(w) * usize::from(h) <= budget {
        return fill(ctx, path, transform, even_odd);
    }
    let PaintType::Solid(color) = *ctx.paint() else {
        return false;
    };
    let mut bounds: Option<Rect> = None;
    for el in path.clone() {
        let r = match transform * el {
            PathEl::MoveTo(p) | PathEl::LineTo(p) => Rect::from_points(p, p),
            PathEl::QuadTo(a, b) => Rect::from_points(a, b),
            PathEl::CurveTo(a, b, c) => Rect::from_points(a, b).union_pt(c),
            PathEl::ClosePath => continue,
        };
        if !r.is_finite() {
            return false;
        }
        bounds = Some(bounds.map_or(r, |b| b.union(r)));
    }
    let viewport = Rect::new(0., 0., w.into(), h.into());
    let visible = bounds.unwrap_or_default().intersect(viewport);
    if visible.is_zero_area() {
        return true;
    }
    let rect = visible.expand();
    let (w, h) = (rect.width() as u16, rect.height() as u16);
    if usize::from(w) * usize::from(h) > budget / 5 {
        return false;
    }
    let offset = Affine::translate((rect.x0, rect.y0));
    let Some(alpha) = coverage_iter(path, offset.inverse() * transform, even_odd, w, h) else {
        return false;
    };
    let mut patch = Pixmap::new(w, h);
    for (pixel, coverage) in patch.data_mut().iter_mut().zip(alpha) {
        *pixel = color
            .multiply_alpha(f32::from(coverage) / 255.)
            .premultiply()
            .to_rgba8();
    }
    let blend = ctx.blend_mode();
    let state = ctx.take_current_state();
    ctx.set_blend_mode(blend);
    ctx.set_paint_transform(offset);
    ctx.set_paint(PaintType::Image(Image {
        image: ImageSource::Pixmap(patch.into()),
        sampler: ImageSampler {
            quality: ImageQuality::Low,
            ..Default::default()
        },
    }));
    ctx.fill_rect(&rect);
    ctx.restore_state(state);
    true
}

/// The caller has selected a solid paint and uses no other per-draw mask.
/// A decline leaves the context untouched. The clip stack stays in place.
pub(crate) fn fill(
    ctx: &mut RenderContext,
    path: impl Iterator<Item = PathEl> + Clone,
    transform: Affine,
    even_odd: bool,
) -> bool {
    let (w, h) = (ctx.width(), ctx.height());
    let Some(alpha) = coverage_iter(path, transform, even_odd, w, h) else {
        return false;
    };
    if alpha.iter().any(|&v| v != 0) {
        let saved = *ctx.transform();
        ctx.reset_transform();
        ctx.set_mask(Mask::from_parts(alpha, w, h));
        ctx.fill_rect(&Rect::new(0., 0., f64::from(w), f64::from(h)));
        ctx.reset_mask();
        ctx.set_transform(saved);
    }
    true
}

#[derive(Clone, Copy)]
struct Edge {
    // x(y) in fixed-point units, evaluated in f64. Always parameterize
    // from the top vertex so reverse traversals cancel exactly.
    intercept: f64,
    slope: f64,
    top: u32,
    end: u32,
}

impl Edge {
    fn bottom(self) -> u32 {
        self.end & !DIR
    }

    fn x(self, y: f64) -> f64 {
        self.intercept + y * self.slope
    }
}

#[derive(Default)]
struct Row {
    change: i32,
    count: usize,
    motion: f64,
    missing: f64,
    knots: Vec<u32>,
    grid: bool,
}

impl Row {
    // Keep actual endpoints if there are few distinct ones. In particular a
    // stack of coincident narrow rectangles only needs two cut positions.
    fn knot(&mut self, y: u32) {
        if self.knots.len() <= MAX_KNOTS && !self.knots.contains(&y) {
            self.knots.push(y);
        }
    }

    fn travel(&self) -> f64 {
        if self.count <= SPARSE {
            return 0.;
        }
        self.motion.max(0.) / (self.count as f64 - self.missing)
    }

    fn refinement(&self) -> u32 {
        // An extra band per eighth of a pixel of excess horizontal travel
        // per crossing. Unlike splitting individual edges, a band sees one
        // coherent set of integer windings.
        (8. * self.travel()).round().min(16.) as u32
    }

    fn uncertainty(&self) -> f64 {
        // The square of the excess travel estimates relative sampling
        // variance. A dense row still has finite sampling error at zero
        // excess travel. A sparse row was integrated, so prefer it outright.
        if self.count <= SPARSE {
            0.
        } else {
            (self.travel() + 1. / 32.).powi(2)
        }
    }

    fn plan(&mut self, row: usize, samples: u32) {
        let y = row as u32 * UNIT;
        let samples = if self.count <= SPARSE { 1 } else { samples };
        for i in 0..=samples {
            self.knots.push(y + i * UNIT / samples);
        }
        self.knots.sort_unstable();
        self.knots.dedup();
    }
}

struct Sweep {
    width: usize,
    rows: Vec<Row>,
    buckets: Vec<Vec<Edge>>,
    segments: usize,
    extent_x: f64,
    extent_y: f64,
}

impl Sweep {
    fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            rows: (0..height).map(|_| Row::default()).collect(),
            buckets: vec![Vec::new(); height.next_power_of_two() * 2],
            segments: 0,
            extent_x: 0.,
            extent_y: 0.,
        }
    }

    /// An edge spanning R rows lives in the block of size R.next_power_of_two()
    /// containing its first row. A row only needs its own and the preceding
    /// block at each scale. No edge lists duplicated across strips or threads.
    fn candidates(&self, row: usize) -> impl Iterator<Item = &Edge> {
        let leaf = self.buckets.len() / 2 + row;
        std::iter::successors(Some(leaf), |&i| (i > 1).then_some(i / 2))
            .flat_map(|i| [i, if i.is_power_of_two() { 0 } else { i - 1 }])
            .flat_map(|i| &self.buckets[i])
    }

    fn line(&mut self, a: Point, b: Point) -> Option<()> {
        self.segments += 1;
        if self.segments > MAX_SEGMENTS {
            return None;
        }
        let (w, h) = (self.width as f64, self.rows.len() as f64);
        if a.x.min(b.x) >= w || a.y.min(b.y) >= h || a.y.max(b.y) <= 0. {
            return Some(());
        }
        self.extent_x += (a.x.clamp(0., w) - b.x.clamp(0., w)).abs();
        self.extent_y += (a.y.clamp(0., h) - b.y.clamp(0., h)).abs();
        if a.y == b.y {
            return Some(());
        }
        let (a, b, dir) = if a.y < b.y { (a, b, DIR) } else { (b, a, 0) };
        let tick = |v: f64| (v.clamp(0., self.rows.len() as f64) * f64::from(UNIT)).round() as u32;
        let (top, bottom) = (tick(a.y), tick(b.y));
        if top >= bottom {
            return Some(());
        }
        let first = (top >> SHIFT) as usize;
        let last = ((bottom - 1) >> SHIFT) as usize;
        self.rows[first].change += 1;
        // Only the portion of an edge in this row counts toward the
        // average. Splitting a line at an interior vertex preserves it.
        self.rows[first].missing += f64::from(top % UNIT) / f64::from(UNIT);
        self.rows[last].missing += f64::from(UNIT - 1 - (bottom - 1) % UNIT) / f64::from(UNIT);
        if let Some(row) = self.rows.get_mut(last + 1) {
            row.change -= 1;
        }
        if top % UNIT != 0 {
            self.rows[first].knot(top);
            self.rows[first].grid |= a.x == b.x;
        }
        if bottom % UNIT != 0 {
            self.rows[last].knot(bottom);
            self.rows[last].grid |= a.x == b.x;
        }
        let slope = (b.x - a.x) / (b.y - a.y);
        let intercept = (a.x - a.y * slope) * f64::from(UNIT);
        if !slope.is_finite() || !intercept.is_finite() {
            return None;
        }
        // An edge travelling more than four columns per row can step over
        // whole pixels. Range-add its excess travel, weighting both end
        // rows by the fraction of the row crossed.
        let excess = slope.abs().min(w) - 4.;
        if excess > 0. && a.x.max(b.x) > 0. {
            for (pos, change) in [(top, excess), (bottom, -excess)] {
                let i = (pos >> SHIFT) as usize;
                let fraction = f64::from(pos % UNIT) / f64::from(UNIT);
                if let Some(row) = self.rows.get_mut(i) {
                    row.motion += (1. - fraction) * change;
                }
                if let Some(row) = self.rows.get_mut(i + 1) {
                    row.motion += fraction * change;
                }
            }
        }
        let block = (last - first + 1).next_power_of_two();
        let index = (self.buckets.len() / 2 + first) / block;
        self.buckets[index].push(Edge {
            intercept,
            slope,
            top,
            end: bottom | dir,
        });
        Some(())
    }

    // Subdivide in device space. Check distance to the chord *segment*, not
    // just its supporting line. A closed cubic can enclose a large area.
    fn cubic(&mut self, [a, b, c, d]: [Point; 4], depth: u8) -> Option<()> {
        if [a, b, c, d].iter().any(|p| !p.is_finite()) {
            return None;
        }
        let chord = d - a;
        let len2 = chord.hypot2();
        let close = |p: Point| {
            let t = if len2 > 0. {
                ((p - a).dot(chord) / len2).clamp(0., 1.)
            } else {
                0.
            };
            (p - (a + chord * t)).hypot2() <= 0.04 * 0.04
        };
        if (close(b) && close(c))
            || [a, b, c, d].iter().all(|p| p.x <= 0.)
            || [a, b, c, d].iter().all(|p| p.x >= self.width as f64)
            || [a, b, c, d].iter().all(|p| p.y <= 0.)
            || [a, b, c, d].iter().all(|p| p.y >= self.rows.len() as f64)
        {
            return self.line(a, d);
        }
        if depth == 24 {
            return None;
        }
        let (ab, bc, cd) = (a.midpoint(b), b.midpoint(c), c.midpoint(d));
        let (left, right) = (ab.midpoint(bc), bc.midpoint(cd));
        let mid = left.midpoint(right);
        self.cubic([a, ab, left, mid], depth + 1)?;
        self.cubic([mid, right, cd, d], depth + 1)
    }

    fn add_path(&mut self, path: impl Iterator<Item = PathEl>, transform: Affine) -> Option<()> {
        let (mut at, mut start) = (Point::ZERO, Point::ZERO);
        for el in path {
            match transform * el {
                PathEl::MoveTo(p) => {
                    if at != start {
                        self.line(at, start)?;
                    }
                    start = p;
                    at = p;
                }
                PathEl::LineTo(p) => {
                    self.line(at, p)?;
                    at = p;
                }
                PathEl::QuadTo(p, q) => {
                    self.cubic([at, at.lerp(p, 2. / 3.), q.lerp(p, 2. / 3.), q], 0)?;
                    at = q;
                }
                PathEl::CurveTo(p, q, r) => {
                    self.cubic([at, p, q, r], 0)?;
                    at = r;
                }
                PathEl::ClosePath => {
                    self.line(at, start)?;
                    at = start;
                }
            }
            if !at.is_finite() {
                return None;
            }
        }
        if at != start {
            self.line(at, start)?;
        }
        Some(())
    }
}

#[cfg(test)]
fn coverage(path: &BezPath, transform: Affine, even_odd: bool, w: u16, h: u16) -> Option<Vec<u8>> {
    coverage_iter(path.iter(), transform, even_odd, w, h)
}

pub(crate) fn coverage_iter(
    path: impl Iterator<Item = PathEl> + Clone,
    transform: Affine,
    even_odd: bool,
    w: u16,
    h: u16,
) -> Option<Vec<u8>> {
    let (width, height) = (usize::from(w), usize::from(h));
    if width * height > MAX_MASK_BYTES {
        return None;
    }
    if width == 0 || height == 0 {
        return Some(vec![0; width * height]);
    }
    let mut sweep = Sweep::new(width, height);
    sweep.add_path(path.clone(), transform)?;
    let crowded = sweep.rows.iter().any(|row| row.knots.len() > MAX_KNOTS);
    let across = || {
        let mut columns = Sweep::new(height, width);
        columns.add_path(
            path.clone(),
            Affine::new([0., 1., 1., 0., 0., 0.]) * transform,
        )?;
        Some(columns)
    };
    // Highly directional hatching can align with every vertical sample and
    // vanish or turn solid. When the endpoint budget is exhausted, measure
    // across the shorter dimension continuously instead.
    if crowded
        && sweep.extent_x > 4. * sweep.extent_y
        && sweep.extent_x < MAX_CROSSINGS as f64 * 0.5
    {
        drop(sweep);
        let data = render(across()?, even_odd, MAX_CROSSINGS)?.alpha;
        let mut out = vec![0; data.len()];
        for (x, column) in data.chunks_exact(height).enumerate() {
            for (y, &v) in column.iter().enumerate() {
                out[y * width + x] = v;
            }
        }
        return Some(out);
    }
    // Where both directions are crowded, an edge may lie almost parallel
    // to either sweep. Weight each pixel toward the direction with less
    // motion across sample bands. Never split the path by direction: that
    // would lose winding cancellation between the two groups of edges.
    let projected = sweep.extent_x;
    let mut rows = render(sweep, even_odd, MAX_CROSSINGS)?;
    if crowded
        && projected < rows.remaining as f64
        && rows.alpha.len() <= MAX_MASK_BYTES / 2
        && rows.uncertainty.iter().any(|&v| v > 0.25 * 0.25)
    {
        if let Some(cols) = across().and_then(|c| render(c, even_odd, rows.remaining)) {
            for (x, column) in cols.alpha.chunks_exact(height).enumerate() {
                for (y, &v) in column.iter().enumerate() {
                    let a = &mut rows.alpha[y * width + x];
                    let (r, c) = (rows.uncertainty[y], cols.uncertainty[x]);
                    if r > 0. {
                        *a = ((f64::from(*a) * c + f64::from(v) * r) / (r + c)).round() as u8;
                    }
                }
            }
        }
    }
    Some(rows.alpha)
}

struct Pass {
    alpha: Vec<u8>,
    uncertainty: Vec<f64>,
    remaining: u64,
}

fn render(mut sweep: Sweep, even_odd: bool, limit: u64) -> Option<Pass> {
    let (width, height) = (sweep.width, sweep.rows.len());
    let mut count = 0;
    let mut peak = 0;
    let mut crossings = 0;
    let mut extra = 0;
    let mut motion = 0.;
    let mut refinement_cost = 0;
    let mut grid_rows = 0u64;
    for row in &mut sweep.rows {
        count += row.change;
        row.count = count as usize;
        motion += row.motion;
        row.motion = motion;
        peak = peak.max(row.count);
        if row.knots.len() > MAX_KNOTS {
            row.knots.clear();
            grid_rows += u64::from(row.grid);
        } else {
            row.grid = false;
        }
        extra += row.count as u64 * row.knots.len() as u64;
        if row.count > SPARSE {
            crossings += row.count as u64;
            refinement_cost += u64::from(row.refinement()) * row.count as u64;
        }
    }
    // Choose one base grid for the fill. Allow fewer bands before declining
    // at very large zoom. Every retained sample sees all active edges,
    // including those outside the left edge of the viewport.
    let budget = limit.checked_sub(extra)?;
    if crossings > budget {
        return None;
    }
    let samples = (512 * (width * height) as u64 / crossings.max(1))
        .clamp(2, 16)
        .min(budget / crossings.max(1)) as u32;
    let refine = crossings * u64::from(samples) + refinement_cost <= budget;
    let mut remaining = limit;
    for (i, row) in sweep.rows.iter_mut().enumerate() {
        if row.count != 0 {
            let more = if refine { row.refinement() } else { 0 };
            row.plan(i, (samples + more).min(16));
            remaining = remaining.checked_sub(row.count as u64 * (row.knots.len() - 1) as u64)?;
        }
    }
    let mut alpha = vec![0; width * height];
    let uncertainty = sweep.rows.iter().map(Row::uncertainty).collect();
    if peak == 0 {
        return Some(Pass {
            alpha,
            uncertainty,
            remaining,
        });
    }
    // A saturated orthogonal row can instead sweep x once, keeping a
    // histogram of winding along y. Reserve its extra space and work
    // up front. Ordinary band sampling stays within budget if it declines.
    let per_worker = peak * (size_of::<Edge>() + 8) + width * 24 + LOW_BUCKETS * 4 + 64;
    // Each crossing uses eight bytes and at most two u16 interval
    // boundaries. A split edge still contributes only one winding at y.
    let grid_bytes = (peak + MAX_GRID_EXTRA) * 12 + peak * 8 + (UNIT as usize + 2) * 4;
    let grid_budget = if grid_rows > 0 && per_worker + grid_bytes <= SCRATCH_BYTES {
        let updates = (remaining / grid_rows).min(4 * u64::from(UNIT));
        remaining -= updates * grid_rows;
        updates as usize
    } else {
        0
    };
    let render = |first: usize, rows: &mut [u8]| {
        let mut scratch = (peak > SPARSE).then(|| Scratch::new(peak, width));
        for (offset, out) in rows.chunks_exact_mut(width).enumerate() {
            let y = first + offset;
            let row = &sweep.rows[y];
            if row.count == 0 {
                continue;
            }
            if row.count <= SPARSE {
                let top = y as u32 * UNIT;
                let edges: Vec<_> = sweep
                    .candidates(y)
                    .filter(|e| e.top < top + UNIT && e.bottom() > top)
                    .copied()
                    .collect();
                sparse_row(&edges, row, even_odd, out);
            } else {
                scratch
                    .as_mut()
                    .unwrap()
                    .dense_row(&sweep, y, even_odd, out, grid_budget);
            }
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        // The two crossing buffers can dwarf the output on highly detailed
        // paths. Limit concurrent strips by their actual scratch footprint.
        let per_worker = per_worker + if grid_budget > 0 { grid_bytes } else { 0 };
        let workers = (SCRATCH_BYTES / per_worker)
            .max(1)
            .min(rayon::current_num_threads());
        if workers == 1 || (alpha.len() <= 65536 && crossings + extra <= 32768) {
            render(0, &mut alpha);
        } else {
            let rows = height.div_ceil(workers);
            alpha
                .par_chunks_mut(rows * width)
                .enumerate()
                .for_each(|(i, strip)| render(i * rows, strip));
        }
    }
    #[cfg(target_arch = "wasm32")]
    render(0, &mut alpha);
    Some(Pass {
        alpha,
        uncertainty,
        remaining,
    })
}

#[inline]
fn inside(winding: i32, even_odd: bool) -> bool {
    if even_odd {
        winding & 1 != 0
    } else {
        winding != 0
    }
}

fn sparse_row(edges: &[Edge], row: &Row, even_odd: bool, out: &mut [u8]) {
    let mut cuts: Vec<_> = row.knots.iter().copied().map(f64::from).collect();
    let (start, end) = (cuts[0], *cuts.last().unwrap());
    for (i, a) in edges.iter().enumerate() {
        for b in &edges[..i] {
            if a.slope != b.slope {
                let at = (b.intercept - a.intercept) / (a.slope - b.slope);
                if at > start.max(f64::from(a.top.max(b.top)))
                    && at < end.min(f64::from(a.bottom().min(b.bottom())))
                {
                    cuts.push(at);
                }
            }
        }
    }
    cuts.sort_unstable_by(f64::total_cmp);
    cuts.dedup();
    let mut changes = vec![0.; out.len() + 1];
    let mut active = Vec::with_capacity(edges.len());
    for band in cuts.windows(2) {
        let (lo, hi) = (band[0], band[1]);
        let mid = (lo + hi) * 0.5;
        active.clear();
        for &e in edges {
            if f64::from(e.top) <= mid && mid < f64::from(e.bottom()) {
                active.push((e.x(mid), e));
            }
        }
        active.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut winding = 0;
        for &(_, edge) in &active {
            let before = inside(winding, even_odd);
            winding += if edge.end & DIR != 0 { 1 } else { -1 };
            if inside(winding, even_odd) != before {
                let weight = if before { lo - hi } else { hi - lo };
                boundary(&mut changes, edge.x(lo), edge.x(hi), weight);
            }
        }
    }
    let mut sum = 0.;
    for (v, &delta) in out.iter_mut().zip(&changes) {
        sum += delta;
        *v = (sum * (255. / f64::from(UNIT))).round() as u8;
    }
}

/// Add the signed area to the right of a linear boundary. The integral of
/// clamp(x, 0, 1) is quadratic inside a pixel and linear beyond it.
fn boundary(changes: &mut [f64], a: f64, b: f64, weight: f64) {
    let primitive = |x: f64| {
        if x <= 0. {
            0.
        } else if x >= 1. {
            x - 0.5
        } else {
            0.5 * x * x
        }
    };
    let (lo, hi) = (a.min(b) / f64::from(UNIT), a.max(b) / f64::from(UNIT));
    let width = changes.len() - 1;
    let begin = (lo.floor() as usize).min(width);
    let end = (hi.ceil() as usize).min(width);
    let mut prev = 0.;
    for (i, delta) in changes[begin..end].iter_mut().enumerate() {
        let right = (begin + i + 1) as f64;
        let fraction = if hi - lo < 1e-8 {
            (right - lo).clamp(0., 1.)
        } else {
            (primitive(right - lo) - primitive(right - hi)) / (hi - lo)
        };
        *delta += (fraction - prev) * weight;
        prev = fraction;
    }
    changes[end] += (1. - prev) * weight;
}

const LOW_BITS: u32 = 13;
const LOW_BUCKETS: usize = 1 << LOW_BITS;

struct Scratch {
    row_edges: Vec<Edge>,
    crossings: Vec<u32>,
    spare: Vec<u32>,
    low: Vec<u32>,
    high: Vec<u32>,
    changes: Vec<i64>,
}

impl Scratch {
    fn new(peak: usize, width: usize) -> Self {
        Self {
            row_edges: Vec::with_capacity(peak),
            crossings: Vec::with_capacity(peak),
            spare: Vec::with_capacity(peak),
            low: vec![0; LOW_BUCKETS],
            high: vec![0; (width << (SHIFT - LOW_BITS)) + 1],
            changes: vec![0; width + 2],
        }
    }

    fn dense_row(
        &mut self,
        sweep: &Sweep,
        y: usize,
        even_odd: bool,
        out: &mut [u8],
        grid_budget: usize,
    ) {
        self.changes.fill(0);
        let right = (out.len() as u32) << SHIFT;
        if !sweep.rows[y].grid
            || grid_budget == 0
            || !self.grid_row(sweep, y, even_odd, right, grid_budget)
        {
            self.sample_bands(sweep, y, even_odd, right);
        }
        let full = i64::from(UNIT).pow(2);
        let mut sum = 0;
        for (v, &delta) in out.iter_mut().zip(&self.changes) {
            sum += delta;
            *v = ((sum * 255 + full / 2) / full) as u8;
        }
    }

    fn step(changes: &mut [i64], x: u32, weight: i64) {
        let column = (x >> SHIFT) as usize;
        let fraction = x & (UNIT - 1);
        changes[column] += i64::from(UNIT - fraction) * weight;
        changes[column + 1] += i64::from(fraction) * weight;
    }

    /// Regular crosshatching can coincide with *both* sampling axes.
    /// For vertical edges, integrate every change in the covered height
    /// exactly at tick precision. Full-height crossings just shift the
    /// histogram's origin. Sloping edges are sampled at the same bands as
    /// in sample_bands. A curve elsewhere must not turn off exact coverage
    /// for every hatch in this path.
    fn grid_row(
        &mut self,
        sweep: &Sweep,
        y: usize,
        even_odd: bool,
        right: u32,
        budget: usize,
    ) -> bool {
        let top = y as u32 * UNIT;
        let size = sweep.rows[y].count;
        let mut ordered = Vec::with_capacity(size + MAX_GRID_EXTRA);
        let mut cuts = Vec::with_capacity(2 * (size + MAX_GRID_EXTRA) + 2);
        cuts.extend([0u16, UNIT as u16]);
        let bands = &sweep.rows[y].knots;
        let mut extra = 0;
        for e in sweep.candidates(y) {
            if e.top >= top + UNIT || e.bottom() <= top {
                continue;
            }
            let mut emit = |lo: u32, hi: u32| {
                let x = (e.x(f64::from(lo + hi) * 0.5) + 0.5) as u32;
                if x >= right {
                    return;
                }
                let (a, b) = ((lo - top) as u16, (hi - top) as u16);
                ordered.push(((x << 1) | (e.end >> 31), a, b));
                if hi - lo < UNIT {
                    cuts.extend([a, b]);
                }
            };
            if e.slope == 0. {
                emit(e.top.max(top), e.bottom().min(top + UNIT));
            } else {
                let start = bands.partition_point(|&v| v <= e.top).saturating_sub(1);
                let end = bands
                    .partition_point(|&v| v < e.bottom())
                    .min(bands.len() - 1);
                extra += end.saturating_sub(start + 1);
                if extra > MAX_GRID_EXTRA {
                    return false;
                }
                for span in bands[start..=end].windows(2) {
                    emit(e.top.max(span[0]), e.bottom().min(span[1]));
                }
            }
        }
        // Compress shared heights. A partial edge visits one entry per
        // interval where winding can change, not one per fixed-point tick.
        cuts.sort_unstable();
        cuts.dedup();
        let mut work = 0;
        for (_, lo, hi) in &mut ordered {
            if *lo == 0 && *hi == UNIT as u16 {
                continue;
            }
            *lo = cuts.partition_point(|v| v < lo) as u16;
            *hi = cuts.partition_point(|v| v < hi) as u16;
            work += usize::from(*hi - *lo);
            if work > budget {
                return false;
            }
        }
        ordered.sort_unstable_by_key(|e| e.0);
        let mut winding = vec![0i32; cuts.len() - 1];
        let mut hist = vec![0i32; 2 * size + 1];
        hist[size] = UNIT as i32;
        let (mut offset, mut odd, mut covered) = (0i32, 0i32, 0i32);
        for (event, lo, hi) in ordered {
            let x = event >> 1;
            let dir = (event & 1) as i32 * 2 - 1;
            if lo == 0 && hi == UNIT as u16 {
                offset += dir;
            } else {
                for i in usize::from(lo)..usize::from(hi) {
                    let w = &mut winding[i];
                    let height = i32::from(cuts[i + 1] - cuts[i]);
                    hist[(size as i32 + *w) as usize] -= height;
                    *w += dir;
                    hist[(size as i32 + *w) as usize] += height;
                    odd += ((*w & 1) * 2 - 1) * height;
                }
            }
            let now = if even_odd {
                if offset & 1 == 0 {
                    odd
                } else {
                    UNIT as i32 - odd
                }
            } else {
                UNIT as i32 - hist[(size as i32 - offset) as usize]
            };
            Self::step(&mut self.changes, x, i64::from(now - covered));
            covered = now;
        }
        true
    }

    fn sample_bands(&mut self, sweep: &Sweep, y: usize, even_odd: bool, right: u32) {
        let knots = &sweep.rows[y].knots;
        if knots.len() < 2 {
            return;
        }
        let row_top = knots[0];
        let row_bot = *knots.last().unwrap();
        // Hoist the per-row edge filter once instead of re-traversing the
        // segment tree for every sub-band in `knots.windows(2)`.
        self.row_edges.clear();
        for &e in sweep.candidates(y) {
            if e.top < row_bot && e.bottom() > row_top {
                self.row_edges.push(e);
            }
        }
        for band in knots.windows(2) {
            let (lo, hi) = (band[0], band[1]);
            let mid = lo + (hi - lo) / 2;
            let sample = f64::from(lo + hi) * 0.5;
            self.crossings.clear();
            for &e in &self.row_edges {
                if e.top <= mid && mid < e.bottom() {
                    let x = (e.x(sample) + 0.5) as u32;
                    if x < right {
                        self.crossings.push((x << 1) | (e.end >> 31));
                    }
                }
            }
            self.sort();
            let mut winding = 0;
            let height = i64::from(hi - lo);
            for &crossing in &self.crossings {
                let before = inside(winding, even_odd);
                winding += (crossing & 1) as i32 * 2 - 1;
                if inside(winding, even_odd) != before {
                    let weight = if before { -height } else { height };
                    Self::step(&mut self.changes, crossing >> 1, weight);
                }
            }
        }
    }

    /// Two stable counting passes on x alone. Equal-position events need
    /// no tie breaker since the span between them has zero area.
    fn sort(&mut self) {
        if self.crossings.len() < 2048 {
            self.crossings.sort_unstable();
            return;
        }
        let low = |event: u32| (event >> 1) as usize & (LOW_BUCKETS - 1);
        let high = |event: u32| (event >> (LOW_BITS + 1)) as usize;
        self.low.fill(0);
        self.high.fill(0);
        for &event in &self.crossings {
            self.low[low(event)] += 1;
            self.high[high(event)] += 1;
        }
        for buckets in [&mut self.low, &mut self.high] {
            let mut cursor = 0;
            for slot in buckets {
                let n = *slot;
                *slot = cursor;
                cursor += n;
            }
        }
        self.spare.resize(self.crossings.len(), 0);
        for &event in &self.crossings {
            let slot = &mut self.low[low(event)];
            self.spare[*slot as usize] = event;
            *slot += 1;
        }
        for &event in &self.spare {
            let slot = &mut self.high[high(event)];
            self.crossings[*slot as usize] = event;
            *slot += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hayro::vello_cpu::{color::AlphaColor, kurbo::Shape, PaintType, Resources};

    fn mask(p: &BezPath, even_odd: bool, w: u16, h: u16) -> Vec<u8> {
        coverage(p, Affine::IDENTITY, even_odd, w, h).unwrap()
    }

    #[test]
    fn self_intersection_splits_two_opposing_wedges() {
        let mut p = BezPath::new();
        p.move_to((0., 0.));
        p.line_to((8., 1.));
        p.line_to((0., 1.));
        p.line_to((8., 0.));
        // The final edge is implicit. A sample at mid-height alone sees
        // only the point where the two diagonal edges cross.
        for even_odd in [false, true] {
            assert_eq!(
                mask(&p, even_odd, 8, 1),
                [32, 96, 159, 223, 223, 159, 96, 32]
            );
        }
    }

    #[test]
    fn coincident_subpixel_strips_obey_both_fill_rules() {
        let mut p = BezPath::new();
        for _ in 0..2048 {
            p.extend(Rect::new(1., 2.02, 6., 2.04).to_path(0.1));
        }
        let alpha = mask(&p, false, 8, 4);
        assert_eq!(&alpha[16..24], &[0, 5, 5, 5, 5, 5, 0, 0]);
        assert_eq!(mask(&p, true, 8, 4), vec![0; 32]);

        // A second, disjoint strip traversed in the opposite direction
        // should add ink even when it occupies the very same pixel.
        for _ in 0..2048 {
            p.extend(Rect::new(1., 2.08, 6., 2.06).to_path(0.1));
        }
        assert_eq!(
            &mask(&p, false, 8, 4)[16..24],
            &[0, 10, 10, 10, 10, 10, 0, 0]
        );
    }

    #[test]
    fn many_distinct_slivers_cover_half_a_pixel_in_either_orientation() {
        let mut p = BezPath::new();
        for i in 0..4096 {
            let x = 1. + f64::from(i) / 4096.;
            p.extend(Rect::new(x, -1., x + 1. / 8192., 4.).to_path(0.1));
        }
        for even_odd in [false, true] {
            assert_eq!(mask(&p, even_odd, 3, 2), [0, 128, 0, 0, 128, 0]);
            let swap = Affine::new([0., 1., 1., 0., 0., 0.]);
            let horizontal = coverage(&p, swap, even_odd, 2, 3).unwrap();
            assert_eq!(horizontal, [0, 0, 128, 128, 0, 0]);
        }
    }

    #[test]
    fn dense_crosshatching_measures_union_and_parity() {
        // Each family of stripes fills half a pixel. A quarter of the
        // area is covered twice, even when all sample bands line up.
        let mut p = BezPath::new();
        for i in 0..4096 {
            let x = f64::from(i) / 4096.;
            let end = x + 1. / 8192.;
            p.extend(Rect::new(x, 0., end, 1.).to_path(0.1));
            p.extend(Rect::new(0., x, 1., end).to_path(0.1));
        }
        assert_eq!(mask(&p, false, 1, 1), [191]);
        assert_eq!(mask(&p, true, 1, 1), [128]);
    }

    #[test]
    fn nearby_curves_do_not_change_the_coverage_of_a_print_screen() {
        // Two quarter-duty screens. A separate curved contour occupies
        // some of the same scanlines but none of the same columns.
        let mut p = BezPath::new();
        for i in 0..256 {
            let t = f64::from(i) / 64.;
            let end = t + 1. / 256.;
            p.extend(Rect::new(t, 0., end, 4.).to_path(0.1));
            p.extend(Rect::new(0., t, 4., end).to_path(0.1));
        }
        p.move_to((6., 0.));
        p.curve_to((11., 0.), (11., 4.), (6., 4.));
        p.close_path();
        for (parity, expected) in [(false, 112), (true, 96)] {
            let alpha = mask(&p, parity, 10, 4);
            for row in alpha.chunks_exact(10) {
                assert_eq!(&row[..4], &[expected; 4]);
                assert_eq!(row[5], 0);
            }
            assert_eq!(alpha[17], 255);
        }
    }

    #[test]
    fn a_shallow_diagonal_still_has_a_smooth_edge_amid_tall_rectangles() {
        let mut p = BezPath::new();
        for _ in 0..4096 {
            p.move_to((0., 0.));
            p.line_to((16., 0.));
            p.line_to((0., 1.));
            p.close_path();
            p.extend(Rect::new(17., 0., 19., 24.).to_path(0.1));
        }
        let alpha = mask(&p, false, 20, 24);
        for (x, &a) in alpha[..16].iter().enumerate() {
            let expected = 255. * (1. - (x as f64 + 0.5) / 16.);
            assert!(
                (f64::from(a) - expected).abs() <= 1.,
                "{x}: got {a}, want {expected}"
            );
        }
    }

    #[test]
    fn a_comb_of_wedges_survives_alignment_with_the_sampling_grid() {
        // At every horizontal sample the wedges all have width zero.
        // But the area decreases linearly from half a pixel to nothing.
        // The vertical bars elsewhere prevent a single preferred axis.
        let mut p = BezPath::new();
        for i in 0..128 {
            let y = f64::from(i) / 128.;
            p.move_to((0., y));
            p.line_to((16., y + 1. / 256.));
            p.line_to((0., y + 1. / 256.));
            p.close_path();
            p.extend(Rect::new(17., 2., 19., 18.).to_path(0.1));
        }
        for even_odd in [false, true] {
            let alpha = mask(&p, even_odd, 20, 18);
            for (x, &a) in alpha[..16].iter().enumerate() {
                let expected = 127.5 * (1. - (x as f64 + 0.5) / 16.);
                assert!(
                    (f64::from(a) - expected).abs() <= 1.,
                    "{x}: got {a}, want {expected}"
                );
            }
            assert_eq!(alpha[3 * 20 + 17], if even_odd { 0 } else { 255 });
        }
    }

    #[test]
    fn a_cubic_returning_to_its_start_can_enclose_area() {
        let mut p = BezPath::new();
        p.move_to((2., 2.));
        p.curve_to((2., 14.), (14., 2.), (2., 2.));
        let area = |v: Vec<u8>| v.into_iter().map(f64::from).sum::<f64>() / 255.;
        let want = p.area().abs();
        assert!((area(mask(&p, false, 16, 16)) - want).abs() < 0.4);
        let flip = Affine::new([-1., 0., 0., 1., 16., 0.]);
        let mirrored = coverage(&p, flip, false, 16, 16).unwrap();
        for (left, right) in mask(&p, false, 16, 16).chunks(16).zip(mirrored.chunks(16)) {
            assert!(left
                .iter()
                .rev()
                .zip(right)
                .all(|(&a, &b)| a.abs_diff(b) <= 1));
        }
    }

    #[test]
    fn rows_find_edges_from_all_scales_even_when_both_sides_are_offscreen() {
        let mut p = Rect::new(-30., -2., 40., 39.).to_path(0.1);
        for i in 0..16 {
            let x = f64::from(i);
            p.extend(Rect::new(x, x, x + 1., 2. * x + 1.).to_path(0.1));
        }
        let a = mask(&p, true, 16, 33);
        for (i, pixel) in a.into_iter().enumerate() {
            let (x, y) = (i % 16, i / 16);
            assert_eq!(pixel, if x <= y && y <= 2 * x { 0 } else { 255 });
        }
    }

    #[test]
    fn a_masked_fill_obeys_the_clip_and_does_not_affect_the_next_draw() {
        let mut ctx = RenderContext::new(8, 8);
        ctx.push_clip_path(&Rect::new(1., 1., 7., 7.).to_path(0.1));
        let saved = Affine::translate((3., 3.));
        ctx.set_transform(saved);
        ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(255, 0, 0, 128)));
        let p = Rect::new(0., 0., 4., 8.).to_path(0.1);
        assert!(fill(&mut ctx, p.iter(), Affine::IDENTITY, false));
        assert_eq!(*ctx.transform(), saved);
        ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(0, 0, 255, 255)));
        ctx.fill_rect(&Rect::new(0., 0., 3., 2.));
        ctx.pop_clip();
        let mut pixels = [0; 8 * 8 * 4];
        ctx.flush();
        ctx.render(
            hayro::vello_cpu::PixmapMut::new(8, 8, &mut pixels).unwrap(),
            &mut Resources::new(),
        );
        let pixel = |x: usize, y: usize| &pixels[(y * 8 + x) * 4..][..4];
        assert_eq!(pixel(0, 2), [0, 0, 0, 0]);
        assert_eq!(pixel(2, 2), [128, 0, 0, 128]);
        assert_eq!(pixel(3, 3), [0, 0, 255, 255]);
        assert_eq!(pixel(5, 3), [0, 0, 255, 255]);
        assert_eq!(pixel(5, 6), [0, 0, 0, 0]);
    }

    #[test]
    fn invalid_coordinates_and_excessive_masks_decline_before_drawing() {
        let path = Rect::new(0., 0., 3., 3.).to_path(0.1);
        assert!(coverage(&path, Affine::scale(f64::NAN), false, 4, 4).is_none());
        assert!(coverage(&path, Affine::IDENTITY, false, u16::MAX, u16::MAX).is_none());
    }
}
