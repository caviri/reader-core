//! Intersections of successive clips followed by opaque, covering fills.
//!
//! At a point the only visible colour is that of the last clip it survived.
//! Keep the remaining spans on each scanline. When an intersection shortens
//! a span, the portion it removes can be painted once and forgotten. No
//! intermediate clip images are needed, even for compound paths with holes.

use std::sync::Arc;

use hayro::vello_cpu::color::PremulRgba8;
use hayro::vello_cpu::kurbo::{BezPath, PathEl, Point, Rect};
use hayro::vello_cpu::peniko::{Fill, ImageQuality, ImageSampler};
use hayro::vello_cpu::{Image, ImageSource, Mask, PaintType, Pixmap, RenderContext};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

const ROWS: usize = 16;
const Y: usize = 8;
const X: u32 = 256;
const MAX_PIXELS: usize = 32 * 1024 * 1024;
const MAX_EVENTS: usize = 512;
pub(crate) const MAX_ELEMENTS: usize = 4 * 1024 * 1024;

/// The caller has verified that each fill covers the corresponding clip.
/// All paths are in device space. On refusal the context is unchanged.
pub(crate) fn paint(
    ctx: &mut RenderContext,
    clips: &[(BezPath, Fill)],
    colors: &[[f32; 3]],
) -> bool {
    let (w, h) = (ctx.width(), ctx.height());
    let Some(pixels) = render(w.into(), h.into(), clips, colors) else {
        return false;
    };
    let state = ctx.take_current_state();
    ctx.set_paint(PaintType::Image(Image {
        image: ImageSource::Pixmap(Arc::new(Pixmap::from_parts(pixels, w, h))),
        sampler: ImageSampler {
            quality: ImageQuality::Low,
            ..Default::default()
        },
    }));
    ctx.fill_rect(&Rect::new(0., 0., w.into(), h.into()));
    ctx.restore_state(state);
    true
}

fn render(
    w: usize,
    h: usize,
    clips: &[(BezPath, Fill)],
    colors: &[[f32; 3]],
) -> Option<Vec<PremulRgba8>> {
    if clips.len() != colors.len() || colors.iter().flatten().any(|v| !(0.0..=1.0).contains(v)) {
        return None;
    }
    rasterize(w, h, clips, Some(colors), PremulRgba8::from_u8_array)
}

/// Collapse the clips that are still active when another draw follows the run.
/// A sample contributes only if it survived every intersection.
pub(crate) fn mask(w: u16, h: u16, clips: &[(BezPath, Fill)]) -> Option<Mask> {
    let alpha = rasterize(w.into(), h.into(), clips, None, |pixel| pixel[3])?;
    Some(Mask::from_parts(alpha, w, h))
}

fn rasterize<T: Copy + Send>(
    w: usize,
    h: usize,
    clips: &[(BezPath, Fill)],
    colors: Option<&[[f32; 3]]>,
    convert: impl Fn([u8; 4]) -> T + Sync,
) -> Option<Vec<T>> {
    if w == 0 || h == 0 || w * h > MAX_PIXELS || clips.is_empty() {
        return None;
    }
    let mut remaining = MAX_ELEMENTS;
    for (path, _) in clips {
        remaining = remaining.checked_sub(path.elements().len() + 1)?;
        if !path.is_finite() {
            return None;
        }
    }
    // At most one MiB of accumulated colour per worker, even on wide pages.
    let band = w * ROWS.min(65536 / w);
    let mut image = vec![convert([0; 4]); w * h];
    #[cfg(not(target_arch = "wasm32"))]
    let chunks = image.par_chunks_mut(band);
    #[cfg(target_arch = "wasm32")]
    let chunks = image.chunks_mut(band);
    chunks.enumerate().try_for_each(|(i, pixels)| {
        let mut raster = Band::new(w, i * band / w, pixels.len() / w);
        raster.draw(clips, colors)?;
        let denom = X * Y as u32 * 257;
        for (pixel, sum) in pixels.iter_mut().zip(&raster.pixels) {
            *pixel = convert(sum.map(|v| ((v + denom / 2) / denom) as u8));
        }
        Some(())
    })?;
    Some(image)
}

#[derive(Clone, Copy)]
struct Span {
    lo: u32,
    hi: u32,
}

struct Line {
    // Sorted, disjoint intervals surviving all clips so far.
    live: Vec<Span>,
    // The low bit of each crossing gives its winding direction.
    events: Vec<u32>,
}

struct Band {
    top: f64,
    bottom: f64,
    width: usize,
    lines: Vec<Line>,
    pixels: Vec<[u32; 4]>,
    // Scratch space shared by the rows with more than two crossings.
    spans: Vec<Span>,
    next: Vec<Span>,
    budget: usize,
}

impl Band {
    fn new(width: usize, top: usize, rows: usize) -> Self {
        let full = Span {
            lo: 0,
            hi: width as u32 * X,
        };
        Self {
            top: top as f64,
            bottom: (top + rows) as f64,
            width,
            lines: (0..rows * Y)
                .map(|_| Line {
                    live: vec![full],
                    events: Vec::with_capacity(2),
                })
                .collect(),
            pixels: vec![[0; 4]; width * rows],
            spans: Vec::new(),
            next: Vec::new(),
            budget: 32 * 1024 * 1024,
        }
    }

    fn draw(&mut self, clips: &[(BezPath, Fill)], colors: Option<&[[f32; 3]]>) -> Option<()> {
        let mut previous = [0; 4];
        for (i, (path, rule)) in clips.iter().enumerate() {
            self.crossings(path)?;
            let mut any = false;
            for (row, line) in self.lines.iter_mut().enumerate() {
                if !line.live.is_empty() {
                    let start = row / Y * self.width;
                    let pixels = &mut self.pixels[start..start + self.width];
                    line.intersect(*rule, previous, pixels, &mut self.spans, &mut self.next)?;
                    any |= !line.live.is_empty();
                }
                line.events.clear();
            }
            if !any {
                break;
            }
            if let Some(colors) = colors {
                let [r, g, b] = colors[i].map(|v| (v * 65535. + 0.5) as u32);
                previous = [r, g, b, 65535];
            }
        }
        if colors.is_none() {
            previous = [65535; 4];
        }
        for (row, line) in self.lines.iter().enumerate() {
            let start = row / Y * self.width;
            let pixels = &mut self.pixels[start..start + self.width];
            for span in &line.live {
                emit(pixels, span.lo, span.hi, previous);
            }
        }
        Some(())
    }

    fn crossings(&mut self, path: &BezPath) -> Option<()> {
        let (mut at, mut start) = (Point::ZERO, Point::ZERO);
        for el in path.elements() {
            match *el {
                PathEl::MoveTo(p) => {
                    self.line(at, start)?;
                    start = p;
                    at = p;
                }
                PathEl::LineTo(p) => {
                    self.line(at, p)?;
                    at = p;
                }
                PathEl::QuadTo(b, c) => {
                    self.cubic(at, at.lerp(b, 2. / 3.), c.lerp(b, 2. / 3.), c, 0)?;
                    at = c;
                }
                PathEl::CurveTo(b, c, d) => {
                    self.cubic(at, b, c, d, 0)?;
                    at = d;
                }
                PathEl::ClosePath => {
                    self.line(at, start)?;
                    at = start;
                }
            }
        }
        self.line(at, start)
    }

    fn cubic(&mut self, a: Point, b: Point, c: Point, d: Point, depth: u8) -> Option<()> {
        // The convex hull bounds this portion of the curve. Subdivide only
        // where the band can see it. The second differences bound deviation
        // from the chord even for a loop with coincident endpoints.
        if (a.y <= self.top && b.y <= self.top && c.y <= self.top && d.y <= self.top)
            || (a.y >= self.bottom
                && b.y >= self.bottom
                && c.y >= self.bottom
                && d.y >= self.bottom)
        {
            return Some(());
        }
        self.budget = self.budget.checked_sub(1)?;
        if depth == 24 {
            return None;
        }
        const LIMIT: f64 = 0.02 * 0.02;
        if (a == b && c == d)
            || ((a - b + (c - b)).hypot2() <= LIMIT && (b - c + (d - c)).hypot2() <= LIMIT)
        {
            return self.line(a, d);
        }
        let (ab, bc, cd) = (a.midpoint(b), b.midpoint(c), c.midpoint(d));
        let (left, right) = (ab.midpoint(bc), bc.midpoint(cd));
        let mid = left.midpoint(right);
        self.cubic(a, ab, left, mid, depth + 1)?;
        self.cubic(mid, right, cd, d, depth + 1)
    }

    #[inline]
    fn line(&mut self, a: Point, b: Point) -> Option<()> {
        if a.y == b.y {
            return Some(());
        }
        let (a, b, dir) = if a.y < b.y { (a, b, 1) } else { (b, a, 0) };
        // Include the top vertex, exclude the bottom, regardless of winding.
        let first = (((a.y - self.top) * Y as f64 - 0.5).ceil()) as usize;
        let end = ((((b.y - self.top) * Y as f64 - 0.5).ceil()) as usize).min(self.lines.len());
        if first >= end {
            return Some(());
        }
        let slope = (b.x - a.x) / (b.y - a.y);
        let y = self.top + (first as f64 + 0.5) / Y as f64;
        let mut x = (a.x + (y - a.y) * slope) * f64::from(X);
        let step = slope * f64::from(X) / Y as f64;
        if !x.is_finite() || !step.is_finite() {
            return None;
        }
        let right = self.width as u32 * X;
        for line in &mut self.lines[first..end] {
            if line.events.len() == MAX_EVENTS {
                return None;
            }
            line.events.push((((x + 0.5) as u32).min(right) << 1) | dir);
            x += step;
        }
        Some(())
    }
}

impl Line {
    fn intersect(
        &mut self,
        rule: Fill,
        color: [u32; 4],
        pixels: &mut [[u32; 4]],
        spans: &mut Vec<Span>,
        next: &mut Vec<Span>,
    ) -> Option<()> {
        if self.events.is_empty() {
            for old in self.live.drain(..) {
                emit(pixels, old.lo, old.hi, color);
            }
            return Some(());
        }
        if let ([a, b], [old]) = (&self.events[..], &mut self.live[..]) {
            let lo = old.lo.max(a.min(b) >> 1);
            let hi = old.hi.min(a.max(b) >> 1);
            if lo >= hi {
                emit(pixels, old.lo, old.hi, color);
                self.live.clear();
            } else {
                if old.lo < lo {
                    emit(pixels, old.lo, lo, color);
                }
                if hi < old.hi {
                    emit(pixels, hi, old.hi, color);
                }
                *old = Span { lo, hi };
            }
            return Some(());
        }

        self.events.sort_unstable();
        spans.clear();
        let mut winding = 0i32;
        let mut start = 0;
        let inside = |n: i32| match rule {
            Fill::NonZero => n != 0,
            Fill::EvenOdd => n & 1 != 0,
        };
        // Coincident edges change the winding together. Splitting at a
        // shared edge would fragment the live spans on each new clip.
        for group in self.events.chunk_by(|a, b| a >> 1 == b >> 1) {
            let was = inside(winding);
            for &event in group {
                winding += if event & 1 == 1 { 1 } else { -1 };
            }
            let x = group[0] >> 1;
            if !was && inside(winding) {
                start = x;
            } else if was && !inside(winding) && x > start {
                spans.push(Span { lo: start, hi: x });
            }
        }
        if winding != 0 {
            return None;
        }
        next.clear();
        let mut incoming = spans.as_slice();
        for old in &self.live {
            let mut cursor = old.lo;
            while let Some(span) = incoming.first() {
                if span.lo >= old.hi {
                    break;
                }
                let lo = cursor.max(span.lo);
                let hi = old.hi.min(span.hi);
                if lo < hi {
                    emit(pixels, cursor, lo, color);
                    next.push(Span { lo, hi });
                    cursor = hi;
                }
                if span.hi >= old.hi {
                    break;
                }
                incoming = &incoming[1..];
            }
            emit(pixels, cursor, old.hi, color);
        }
        if next.len() > MAX_EVENTS {
            return None;
        }
        std::mem::swap(&mut self.live, next);
        Some(())
    }
}

/// Accumulate the horizontal length inside each pixel. There is no further
/// overdraw, so the total weight in a pixel is at most X × Y.
#[inline]
fn emit(pixels: &mut [[u32; 4]], mut x: u32, end: u32, color: [u32; 4]) {
    if color[3] == 0 {
        return;
    }
    while x < end {
        let i = x / X;
        let next = end.min((i + 1) * X);
        let sum = &mut pixels[i as usize];
        for k in 0..4 {
            sum[k] += (next - x) * color[k];
        }
        x = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hayro::vello_cpu::color::AlphaColor;
    use hayro::vello_cpu::kurbo::{Affine, Shape};
    use hayro::vello_cpu::{RenderSettings, Resources};

    const RED: [f32; 3] = [1., 0., 0.];
    const GREEN: [f32; 3] = [0., 1., 0.];
    const BLUE: [f32; 3] = [0., 0., 1.];

    fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> BezPath {
        Rect::new(x0, y0, x1, y1).to_path(0.1)
    }

    #[test]
    fn a_hole_cannot_be_repainted_by_a_later_clip() {
        let mut ring = rect(-10., -20., 12., 30.);
        ring.extend(rect(3., 2., 9., 21.));
        let mut clips = [
            (rect(1.25, 0.375, 14., 25.), Fill::NonZero),
            (ring, Fill::EvenOdd),
            (rect(2., 4., 10., 23.), Fill::NonZero),
        ];
        let colors = [RED, BLUE, GREEN];
        let image = render(16, 26, &clips, &colors).unwrap();
        let at = |x: usize, y: usize| image[y * 16 + x].to_u8_array();
        assert_eq!(at(0, 1), [0; 4]);
        assert_eq!(at(1, 0), [0, 0, 120, 120]);
        assert_eq!(at(4, 17), [255, 0, 0, 255]);
        assert_eq!(at(9, 17), [0, 255, 0, 255]);
        assert_eq!(at(11, 17), [0, 0, 255, 255]);
        assert_eq!(at(13, 17), [255, 0, 0, 255]);
        // Both contours have the same orientation, so NonZero has no hole.
        clips[1].1 = Fill::NonZero;
        let solid = render(16, 26, &clips, &colors).unwrap();
        assert_eq!(solid[17 * 16 + 4].to_u8_array(), [0, 255, 0, 255]);
    }

    #[test]
    fn mask_retains_only_the_final_intersection() {
        let mut ring = rect(0., 0., 12., 26.);
        ring.extend(rect(3., 2., 9., 21.));
        let clips = [
            (rect(1.25, 0.375, 14., 25.), Fill::NonZero),
            (ring, Fill::EvenOdd),
            (rect(0., 0., 10., 23.), Fill::NonZero),
        ];
        let alpha = mask(16, 26, &clips).unwrap();
        assert_eq!(alpha.sample(1, 0), 120);
        assert_eq!(alpha.sample(4, 17), 0);
        assert_eq!(alpha.sample(9, 17), 255);
        assert_eq!(alpha.sample(11, 17), 0);
        assert_eq!(alpha.sample(1, 24), 0);
        assert!(mask(16, 26, &[]).is_none());
    }

    #[test]
    fn adjoining_contours_do_not_fragment_a_deep_intersection() {
        let clips: Vec<_> = (1..=MAX_EVENTS)
            .map(|i| {
                let cut = i as f64 / 64.;
                let mut pair = rect(0., 0., cut, 1.);
                pair.extend(rect(cut, 0., 9., 1.));
                (pair, Fill::EvenOdd)
            })
            .collect();
        let alpha = mask(9, 1, &clips).unwrap();
        assert!((0..9).all(|x| alpha.sample(x, 0) == 255));
    }

    #[test]
    fn crossing_curves_match_pointwise_winding() {
        let mut looped = BezPath::new();
        looped.move_to((0.5, 0.25));
        looped.curve_to((15., 18.), (14., 3.), (1., 18.));
        looped.line_to((10., 18.));
        looped.quad_to((-8., 10.), (10., 1.));
        // Each open subpath is closed implicitly by the clip operation.
        let mut strips = rect(2., 1., 6., 19.);
        strips.extend(rect(8., 1., 11., 18.));
        let clips = [
            (rect(0.125, 0.625, 11.5, 18.75), Fill::NonZero),
            (looped, Fill::EvenOdd),
            (strips, Fill::NonZero),
        ];
        let colors = [RED, GREEN, BLUE];
        let image = render(12, 19, &clips, &colors).unwrap();
        // Kurbo's winding evaluator uses the original curves. Close the
        // contour explicitly for this independent point-sampling oracle.
        let mut closed = clips.clone();
        closed[1].0.close_path();
        let mut total = 0.;
        let mut worst = 0.0f64;
        const S: usize = 32;
        for (i, pixel) in image.iter().enumerate() {
            let mut sums = [0usize; 4];
            for sy in 0..S {
                for sx in 0..S {
                    let p = Point::new(
                        (i % 12) as f64 + (sx as f64 + 0.5) / S as f64,
                        (i / 12) as f64 + (sy as f64 + 0.5) / S as f64,
                    );
                    let mut last = None;
                    for (index, (path, rule)) in closed.iter().enumerate() {
                        let n = path.winding(p);
                        if n == 0 || (*rule == Fill::EvenOdd && n % 2 == 0) {
                            break;
                        }
                        last = Some(index);
                    }
                    if let Some(ch) = last {
                        sums[ch] += 255;
                        sums[3] += 255;
                    }
                }
            }
            for (v, sum) in pixel.to_u8_array().into_iter().zip(sums) {
                let error = (f64::from(v) - sum as f64 / (S * S) as f64).abs();
                total += error;
                worst = worst.max(error);
            }
        }
        let mean = total / (4 * image.len()) as f64;
        assert!(mean < 0.8 && worst < 16., "mean {mean}, worst {worst}");
    }

    #[test]
    fn repeating_a_clip_does_not_erode_its_antialiased_edge() {
        let mut path = BezPath::new();
        path.move_to((2., 3.));
        path.curve_to((23., 0.), (2., 38.), (2., 3.));
        let clip = (path, Fill::NonZero);
        let expected = render(17, 24, std::slice::from_ref(&clip), &[RED]).unwrap();
        assert!(expected.iter().any(|pixel| pixel.a == 255));
        let mut colors = [BLUE; 512];
        colors[511] = RED;
        let actual = render(17, 24, &vec![clip; 512], &colors).unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn the_caller_can_keep_or_restore_an_outer_clip() {
        let mut ctx = RenderContext::new_with(
            12,
            8,
            RenderSettings {
                num_threads: 0,
                ..Default::default()
            },
        );
        ctx.push_clip_path(&rect(0., 0., 7., 8.));
        let matrix = Affine::translate((1., 0.));
        ctx.set_transform(matrix);
        ctx.set_paint(AlphaColor::from_rgba8(0, 0, 255, 255));
        let clips = [(rect(0., 0., 12., 8.), Fill::NonZero)];
        assert!(paint(&mut ctx, &clips, &[RED]));
        assert_eq!(*ctx.transform(), matrix);
        ctx.fill_rect(&Rect::new(4., 0., 10., 3.));
        ctx.pop_clip_path();
        ctx.fill_rect(&Rect::new(8., 0., 10., 8.));
        let mut pixmap = Pixmap::new(12, 8);
        ctx.flush();
        ctx.render_to_pixmap(&mut Resources::new(), &mut pixmap);
        let row = pixmap.data();
        assert_eq!(row[0].to_u8_array(), [255, 0, 0, 255]);
        assert_eq!(row[5].to_u8_array(), [0, 0, 255, 255]);
        assert_eq!(row[7].to_u8_array(), [0; 4]);
        assert_eq!(row[9].to_u8_array(), [0, 0, 255, 255]);
    }

    #[test]
    fn an_unsupported_late_clip_leaves_no_partial_result() {
        let mut ctx = RenderContext::new(11, 12);
        let mut crowded = BezPath::new();
        for _ in 0..=MAX_EVENTS / 2 {
            crowded.extend(rect(0., 0., 11., 12.));
        }
        let clips = [
            (rect(0., 0., 11., 12.), Fill::NonZero),
            (crowded, Fill::NonZero),
        ];
        assert!(!paint(&mut ctx, &clips, &[RED, GREEN]));
        assert!(!paint(&mut ctx, &clips, &[RED]));
        assert!(!paint(&mut ctx, &clips, &[RED, [f32::NAN; 3]]));
        let mut pixmap = Pixmap::new(11, 12);
        ctx.flush();
        ctx.render_to_pixmap(&mut Resources::new(), &mut pixmap);
        assert!(pixmap.data().iter().all(|pixel| pixel.a == 0));
    }
}
