//! One page, painted in order by two painters.
//!
//! A page with millions of marks smaller than a pixel cannot be given to a
//! path rasteriser one mark at a time, and does not need to be: a mark that
//! small shows only as how much of its pixel it covers. So a tiny mark is
//! composited straight into the page by its area, and everything else goes
//! to `vello_cpu`.
//!
//! What makes that a page and not two pictures laid over each other is
//! order. A PDF is painted back to front, and a dot painted after a line is
//! on top of the line. [`PageCanvas`] keeps the two painters in step: before
//! a tiny mark is composited, whatever `vello_cpu` has been handed since the
//! last time is rendered and laid down first. Pages come in long runs of one
//! kind or the other, so that happens a handful of times; a page that
//! alternates on every mark gives up on tiny marks and is drawn by
//! `vello_cpu` throughout, slower and still in order.
//!
//! A mark's coverage is its real area — the polygon's, the stroke's length
//! times its width with its caps — spread over the pixels its box touches,
//! and marks are composited one over another. Two marks in one pixel
//! therefore cover less than their sum, as overlapping paint does.

use std::sync::Arc;

use hayro::vello_cpu::color::AlphaColor;
use hayro::vello_cpu::kurbo::{
    Affine, BezPath, Cap, Circle, Join, PathEl, Point, Rect, Shape, Stroke,
};
use hayro::vello_cpu::peniko::Fill as VelloFill;
use hayro::vello_cpu::{PaintType, RenderContext, RenderMode, RenderSettings as VelloSettings};

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::crowded_fill;
use crate::raster::Raster;
use crate::settled::SettledContext;

/// A mark whose box, stroke included, fits in this many pixels each way is
/// composited by area. At that size it touches at most four pixels.
const TINY_MARK_PX: f64 = 1.0;

/// A filled path with at least this many elements is asked whether its
/// edges crowd the pixels they cross.
const CROWDED_FILL_ELEMENTS: usize = 1024;

/// A stroke thinner than this on the device, in a path long enough to be
/// asked whether it is crowded, is filled as slivers instead of being
/// widened to a pixel. At a quarter of a pixel the caps and joins that
/// leaves out are each a sixteenth of a pixel at most.
const HAIRLINE_PX: f64 = 0.25;

/// A stroked path with at least this many elements is looked at a subpath
/// at a time.
const SPLIT_STROKE_ELEMENTS: usize = 256;

/// How often `vello_cpu`'s work may be laid down to let a tiny mark go on
/// top of it, before tiny marks are handed to `vello_cpu` as well. Each time
/// costs a pass over the page.
const MAX_INTERLEAVES: usize = 256;

/// How many clip masks may be rasterised for tiny marks under clips that are
/// not rectangles, before such marks go to `vello_cpu` instead.
const MAX_CLIP_MASKS: usize = 32;

/// Dashes whose whole period is shorter than this on the device are drawn
/// as their average: a solid stroke at the dash's share of the ink.
const SUBPIXEL_DASH_PX: f64 = 0.75;

/// A stroke thinner than a pixel is drawn one pixel wide at its share of
/// the ink. Below this share there is nothing left to draw.
const MIN_STROKE_ALPHA: f64 = 1.0 / 510.0;

/// A stroked path of many subpaths is judged this many elements at a time.
const JUDGE_STRETCH_ELEMENTS: usize = 16 * 1024;

/// How a path is stroked, in the path's own units.
#[derive(Clone, Copy)]
pub(crate) struct StrokeSpec<'a> {
    pub width: f64,
    pub cap: Cap,
    pub join: Join,
    pub miter_limit: f64,
    pub dashes: &'a [f64],
    pub dash_offset: f64,
}

impl StrokeSpec<'_> {
    /// The share of a dashed line that is ink; 1 for a solid one.
    pub(crate) fn duty(&self) -> f64 {
        dash_duty(self.dashes)
    }
}

/// The share of a dashed line that is ink. An odd array is used twice over,
/// so its dashes and gaps trade places and the share is a half.
pub(crate) fn dash_duty(dashes: &[f64]) -> f64 {
    let period: f64 = dashes.iter().sum();
    if dashes.is_empty() || period <= 0.0 {
        return 1.0;
    }
    if dashes.len() % 2 == 1 {
        return 0.5;
    }
    let on: f64 = dashes.iter().step_by(2).sum();
    (on / period).clamp(0.0, 1.0)
}

struct Clip {
    path: BezPath,
    rule: VelloFill,
    /// The clip as a rectangle, when it is one.
    rect: Option<Rect>,
}

/// What tells a stroked subpath small enough to be a mark from one that is
/// not.
struct SubpathJudge {
    transform: Affine,
    device_width: f64,
    cap: Cap,
    duty: f64,
    page: Rect,
}

/// A stretch of a stroked path, judged: the marks its tiny subpaths come
/// to, each a box and an area, and the subpaths that are not tiny.
struct Judged {
    marks: Vec<(Rect, f64)>,
    rest: Vec<PathEl>,
}

impl SubpathJudge {
    fn judge(&self, els: &[PathEl]) -> Judged {
        let half = self.device_width * 0.5;
        let mut out = Judged {
            marks: Vec::new(),
            rest: Vec::new(),
        };
        let mut from = 0usize;
        while from < els.len() {
            let mut to = from + 1;
            while to < els.len() && !matches!(els[to], PathEl::MoveTo(_)) {
                to += 1;
            }
            let piece = &els[from..to];
            from = to;
            let Some(bbox) = device_bbox_of(piece, self.transform) else {
                continue;
            };
            let inked = bbox.inflate(half, half);
            if inked.x1 < self.page.x0
                || inked.y1 < self.page.y0
                || inked.x0 > self.page.x1
                || inked.y0 > self.page.y1
            {
                continue;
            }
            if inked.width() <= TINY_MARK_PX && inked.height() <= TINY_MARK_PX {
                let area = stroke_area_of(piece, self.transform, self.device_width, self.cap);
                out.marks.push((inked, area * self.duty));
            } else {
                out.rest.extend_from_slice(piece);
            }
        }
        out
    }
}

/// Cut `els` into stretches of about `target` elements, each ending where a
/// subpath does.
fn stretches_of_subpaths(els: &[PathEl], target: usize) -> Vec<&[PathEl]> {
    let mut out = Vec::new();
    let mut from = 0usize;
    while from < els.len() {
        let mut to = (from + target.max(1)).min(els.len());
        while to < els.len() && !matches!(els[to], PathEl::MoveTo(_)) {
            to += 1;
        }
        out.push(&els[from..to]);
        from = to;
    }
    out
}

/// What a tiny mark is clipped by.
enum MarkClip {
    /// Nothing, or rectangles only: their intersection.
    Rect(Option<Rect>),
    /// A shape: its coverage of every pixel.
    Mask(Arc<Vec<u8>>),
}

pub(crate) struct PageCanvas {
    width: u32,
    height: u32,
    /// What `vello_cpu` has been handed since it was last laid down.
    ctx: SettledContext,
    resources: hayro::vello_cpu::Resources,
    pending: bool,
    /// Whether what `vello_cpu` holds begins with the blank page. It does
    /// until something is composited straight into the page, so a page that
    /// `vello_cpu` paints alone is painted by it whole, onto white, exactly
    /// as it would be without this canvas in between.
    backed: bool,
    /// The page so far: opaque, each channel 0..=255.
    page: Vec<[f32; 3]>,
    scratch: Vec<u8>,
    clips: Vec<Clip>,
    mark_clip: Option<MarkClip>,
    interleaves: usize,
    clip_masks: usize,
}

impl PageCanvas {
    pub(crate) fn new(width: u16, height: u16) -> Self {
        let pixels = usize::from(width) * usize::from(height);
        let mut ctx = SettledContext::new(width, height, VelloSettings::default());
        ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(255, 255, 255, 255)));
        ctx.fill_rect(&Rect::new(0.0, 0.0, f64::from(width), f64::from(height)));
        Self {
            width: u32::from(width),
            height: u32::from(height),
            ctx,
            resources: hayro::vello_cpu::Resources::new(),
            pending: false,
            backed: true,
            page: vec![[255.0; 3]; pixels],
            scratch: Vec::new(),
            clips: Vec::new(),
            mark_clip: None,
            interleaves: 0,
            clip_masks: 0,
        }
    }

    pub(crate) fn size(&self) -> (f64, f64) {
        (f64::from(self.width), f64::from(self.height))
    }

    /// `vello_cpu`'s context, for something drawn after everything so far.
    /// The clips in force are already pushed; the caller sets the transform.
    pub(crate) fn vello(&mut self) -> &mut RenderContext {
        self.pending = true;
        &mut self.ctx
    }

    // ---------------------------------------------------------------- clips

    /// Clip everything that follows to `path`, given in device space.
    pub(crate) fn push_clip(&mut self, path: &BezPath, rule: VelloFill) {
        self.ctx.set_transform(Affine::IDENTITY);
        self.ctx.set_fill_rule(rule);
        self.ctx.push_clip_path(path);
        self.clips.push(Clip {
            path: path.clone(),
            rule,
            rect: path_as_rect(path),
        });
        self.mark_clip = None;
    }

    pub(crate) fn pop_clip(&mut self) {
        if self.clips.pop().is_some() {
            self.ctx.pop_clip_path();
            self.mark_clip = None;
        }
    }

    // ---------------------------------------------------------------- fills

    /// Fill `path`, which `transform` takes to device space.
    pub(crate) fn fill(
        &mut self,
        path: &BezPath,
        transform: Affine,
        rule: VelloFill,
        rgba: [u8; 4],
    ) {
        if rgba[3] == 0 || path.elements().is_empty() {
            return;
        }
        let Some(bbox) = device_bbox(path, transform) else {
            return;
        };
        if self.misses_page(bbox, 0.0) {
            return;
        }
        if bbox.width() <= TINY_MARK_PX && bbox.height() <= TINY_MARK_PX && self.marks_allowed() {
            let area = (path.area() * transform.determinant()).abs();
            self.mark(bbox, area, rgba);
            return;
        }
        // A path of very many edges may put more of them through each pixel
        // than can lie side by side there, and then it is not `vello_cpu`'s
        // to fill: see `crowded_fill`.
        if path.elements().len() >= CROWDED_FILL_ELEMENTS && self.marks_allowed() {
            let edges = crowded_fill::edges_of(path, transform, self.width, self.height);
            if let Some(crossings) = crowded_fill::crowding(&edges, self.width, self.height) {
                self.fill_crowded(&edges, crossings, rule, rgba, 1.0);
                return;
            }
        }
        let ctx = self.vello();
        ctx.set_transform(transform);
        ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(
            rgba[0], rgba[1], rgba[2], rgba[3],
        )));
        ctx.set_fill_rule(rule);
        ctx.fill_path(path);
    }

    /// Composite a fill given as its edges, over everything painted so far,
    /// at `ink` of its paint's strength.
    fn fill_crowded(
        &mut self,
        edges: &[crowded_fill::Edge],
        crossings: f64,
        rule: VelloFill,
        rgba: [u8; 4],
        ink: f32,
    ) {
        self.settle();
        if self.mark_clip.is_none() {
            self.mark_clip = Some(self.build_mark_clip());
        }
        let even_odd = matches!(rule, VelloFill::EvenOdd);
        let cover = crowded_fill::coverage(edges, crossings, self.width, self.height, even_odd);
        let alpha = f32::from(rgba[3]) / 255.0 * ink;
        let color = [f32::from(rgba[0]), f32::from(rgba[1]), f32::from(rgba[2])];
        let w = self.width as usize;
        // What a rectangle clip leaves of each pixel is its overlap with it.
        let (clip_rect, clip_mask) = match self.mark_clip.as_ref() {
            Some(MarkClip::Rect(rect)) => (*rect, None),
            Some(MarkClip::Mask(mask)) => (None, Some(Arc::clone(mask))),
            None => (None, None),
        };
        for (index, (px, &cover)) in self.page.iter_mut().zip(&cover).enumerate() {
            if cover <= 0.0 {
                continue;
            }
            let mut share = cover * alpha;
            if let Some(clip) = clip_rect {
                let (x, y) = ((index % w) as f64, (index / w) as f64);
                let seen = clip.intersect(Rect::new(x, y, x + 1.0, y + 1.0));
                if seen.width() <= 0.0 || seen.height() <= 0.0 {
                    continue;
                }
                share *= seen.area() as f32;
            } else if let Some(mask) = clip_mask.as_ref() {
                share *= f32::from(mask[index]) / 255.0;
            }
            px[0] += (color[0] - px[0]) * share;
            px[1] += (color[1] - px[1]) * share;
            px[2] += (color[2] - px[2]) * share;
        }
    }

    // -------------------------------------------------------------- strokes

    /// Stroke `path`, which `transform` takes to device space.
    pub(crate) fn stroke(
        &mut self,
        path: &BezPath,
        transform: Affine,
        spec: &StrokeSpec<'_>,
        rgba: [u8; 4],
    ) {
        if rgba[3] == 0 || path.elements().is_empty() {
            return;
        }
        let Some(bbox) = device_bbox(path, transform) else {
            return;
        };
        let scale = transform.determinant().abs().sqrt();
        let device_width = spec.width * scale;
        let inked = bbox.inflate(device_width * 0.5, device_width * 0.5);
        if self.misses_page(inked, 0.0) {
            return;
        }
        if inked.width() <= TINY_MARK_PX && inked.height() <= TINY_MARK_PX && self.marks_allowed() {
            let area = stroke_area(path, transform, device_width, spec.cap) * spec.duty();
            self.mark(inked, area, rgba);
            return;
        }
        // One stroke of very many subpaths is very often a grid of things
        // each smaller than a pixel. Subpaths of a stroke do not act on one
        // another, so each may be judged alone.
        if path.elements().len() >= SPLIT_STROKE_ELEMENTS && self.marks_allowed() {
            self.stroke_by_subpath(path, transform, spec, rgba, scale, device_width);
            return;
        }
        self.stroke_large(path, transform, spec, rgba, scale);
    }

    /// Stroke a path of many subpaths: the tiny ones as marks, the rest
    /// together. Both are the same paint, so which goes down first is not
    /// seen; the marks go first, which lets the rest wait with whatever
    /// `vello_cpu` is handed next.
    fn stroke_by_subpath(
        &mut self,
        path: &BezPath,
        transform: Affine,
        spec: &StrokeSpec<'_>,
        rgba: [u8; 4],
        scale: f64,
        device_width: f64,
    ) {
        let judge = SubpathJudge {
            transform,
            device_width,
            cap: spec.cap,
            duty: spec.duty(),
            page: Rect::new(0.0, 0.0, f64::from(self.width), f64::from(self.height)),
        };
        // Judging a subpath needs nothing but the subpath, so stretches of
        // the path are judged side by side.
        let stretches = stretches_of_subpaths(path.elements(), JUDGE_STRETCH_ELEMENTS);
        #[cfg(not(target_arch = "wasm32"))]
        let judged: Vec<Judged> = if stretches.len() > 1 {
            stretches.par_iter().map(|els| judge.judge(els)).collect()
        } else {
            stretches.iter().map(|els| judge.judge(els)).collect()
        };
        #[cfg(target_arch = "wasm32")]
        let judged: Vec<Judged> = stretches.iter().map(|els| judge.judge(els)).collect();

        let mut rest = BezPath::new();
        for stretch in judged {
            for (inked, area) in stretch.marks {
                self.mark(inked, area, rgba);
            }
            rest.extend(stretch.rest);
        }
        if !rest.elements().is_empty() {
            self.stroke_large(&rest, transform, spec, rgba, scale);
        }
    }

    fn stroke_large(
        &mut self,
        path: &BezPath,
        transform: Affine,
        spec: &StrokeSpec<'_>,
        rgba: [u8; 4],
        scale: f64,
    ) {
        let scale = scale.max(1e-12);
        let device_width = spec.width * scale;

        // A subpath that goes nowhere has no direction for a cap to follow.
        // With round caps it is a disc; with any other it paints nothing
        // (ISO 32000-1, 8.5.3.2). A stroker handed one may draw a square.
        let (owned, dots) = split_degenerate(path);
        let path = owned.as_ref().unwrap_or(path);
        if spec.cap == Cap::Round {
            for dot in dots {
                let disc = Circle::new(dot, spec.width * 0.5).to_path(0.05 / scale);
                self.fill(&disc, transform, VelloFill::NonZero, rgba);
            }
        }
        if path.elements().is_empty() {
            return;
        }

        // Dashes too short to see are their average.
        let mut dashes = spec.dashes;
        let period: f64 = dashes.iter().sum();
        let mut ink = 1.0;
        if !dashes.is_empty() && (period <= 0.0 || period * scale < SUBPIXEL_DASH_PX) {
            ink = spec.duty();
            dashes = &[];
        }
        // Very many lines much thinner than a pixel are filled as the
        // slivers they are, so that those sharing a pixel each lay their
        // ink: see `crowded_fill`.
        if device_width < HAIRLINE_PX
            && dashes.is_empty()
            && path.elements().len() >= CROWDED_FILL_ELEMENTS
            && self.marks_allowed()
        {
            let edges = crowded_fill::hairline_edges(
                path,
                transform,
                device_width,
                self.width,
                self.height,
            );
            let crossings = crowded_fill::rows_crossed(&edges, self.height);
            self.fill_crowded(&edges, crossings, VelloFill::NonZero, rgba, ink as f32);
            return;
        }
        // A line thinner than a pixel is a pixel wide and that much fainter.
        let mut width = spec.width;
        if device_width < 1.0 {
            ink *= device_width;
            width = 1.0 / scale;
        }
        if ink < MIN_STROKE_ALPHA {
            return;
        }
        // Not rounded to a level of 255 here: three faint layers over one
        // another would each be a level out.
        let alpha = (f64::from(rgba[3]) / 255.0 * ink) as f32;

        let mut stroke = Stroke::new(width)
            .with_caps(spec.cap)
            .with_join(spec.join)
            .with_miter_limit(spec.miter_limit);
        if !dashes.is_empty() {
            stroke = stroke.with_dashes(spec.dash_offset, dashes.to_vec());
        }
        let ctx = self.vello();
        ctx.set_transform(transform);
        ctx.set_paint(PaintType::Solid(AlphaColor::new([
            f32::from(rgba[0]) / 255.0,
            f32::from(rgba[1]) / 255.0,
            f32::from(rgba[2]) / 255.0,
            alpha,
        ])));
        ctx.set_stroke(stroke);
        ctx.stroke_path(path);
    }

    // ---------------------------------------------------------------- marks

    /// Whether tiny marks are still composited by area.
    pub(crate) fn marks_allowed(&self) -> bool {
        self.interleaves < MAX_INTERLEAVES
            && (self.clip_masks < MAX_CLIP_MASKS || self.clips.iter().all(|c| c.rect.is_some()))
    }

    fn misses_page(&self, bbox: Rect, margin: f64) -> bool {
        bbox.x1 < -margin
            || bbox.y1 < -margin
            || bbox.x0 > f64::from(self.width) + margin
            || bbox.y0 > f64::from(self.height) + margin
    }

    /// Composite a mark of `area` square pixels that lies within `bbox`,
    /// over everything painted so far.
    ///
    /// The caller has checked [`Self::marks_allowed`] and that the box is no
    /// larger than a pixel each way.
    pub(crate) fn mark(&mut self, bbox: Rect, area: f64, rgba: [u8; 4]) {
        if area.is_nan() || area <= 0.0 || rgba[3] == 0 {
            return;
        }
        self.settle();
        if self.mark_clip.is_none() {
            self.mark_clip = Some(self.build_mark_clip());
        }
        // A box with no extent (a dot's centre, a hairline) still has a place.
        let bbox = Rect::new(
            bbox.x0,
            bbox.y0,
            bbox.x1.max(bbox.x0 + 1e-6),
            bbox.y1.max(bbox.y0 + 1e-6),
        );
        let box_area = bbox.area();
        let area = area.min(box_area.max(1e-12)) * f64::from(rgba[3]) / 255.0;
        // Nearly every mark lies inside one pixel, and nearly every page
        // of them is unclipped.
        if bbox.x0.floor() == bbox.x1.floor()
            && bbox.y0.floor() == bbox.y1.floor()
            && matches!(self.mark_clip, Some(MarkClip::Rect(None)))
        {
            let (x, y) = (bbox.x0.floor(), bbox.y0.floor());
            if x >= 0.0 && y >= 0.0 && x < f64::from(self.width) && y < f64::from(self.height) {
                let cover = area.min(1.0) as f32;
                let px = &mut self.page[y as usize * self.width as usize + x as usize];
                px[0] += (f32::from(rgba[0]) - px[0]) * cover;
                px[1] += (f32::from(rgba[1]) - px[1]) * cover;
                px[2] += (f32::from(rgba[2]) - px[2]) * cover;
            }
            return;
        }
        let (w, h) = (i64::from(self.width), i64::from(self.height));
        let x_first = (bbox.x0.floor() as i64).max(0);
        let x_last = (bbox.x1.floor() as i64).min(w - 1);
        let y_first = (bbox.y0.floor() as i64).max(0);
        let y_last = (bbox.y1.floor() as i64).min(h - 1);
        let color = [f32::from(rgba[0]), f32::from(rgba[1]), f32::from(rgba[2])];
        for y in y_first..=y_last {
            for x in x_first..=x_last {
                let cell = Rect::new(x as f64, y as f64, (x + 1) as f64, (y + 1) as f64);
                let mut part = bbox.intersect(cell);
                if part.width() <= 0.0 || part.height() <= 0.0 {
                    continue;
                }
                let index = (y * w + x) as usize;
                let mut share = 1.0;
                match self.mark_clip.as_ref() {
                    Some(MarkClip::Rect(Some(clip))) => {
                        part = part.intersect(*clip);
                        if part.width() <= 0.0 || part.height() <= 0.0 {
                            continue;
                        }
                    }
                    Some(MarkClip::Mask(mask)) => share = f64::from(mask[index]) / 255.0,
                    _ => {}
                }
                let cover = (area * part.area() / box_area * share).min(1.0) as f32;
                if cover <= 0.0 {
                    continue;
                }
                let px = &mut self.page[index];
                px[0] += (color[0] - px[0]) * cover;
                px[1] += (color[1] - px[1]) * cover;
                px[2] += (color[2] - px[2]) * cover;
            }
        }
    }

    fn build_mark_clip(&mut self) -> MarkClip {
        if self.clips.iter().all(|c| c.rect.is_some()) {
            let mut all: Option<Rect> = None;
            for rect in self.clips.iter().filter_map(|c| c.rect) {
                all = Some(match all {
                    Some(so_far) => so_far.intersect(rect),
                    None => rect,
                });
            }
            return MarkClip::Rect(all);
        }
        // Rasterise what the clips leave of a full page.
        self.clip_masks += 1;
        let (w, h) = (self.width as u16, self.height as u16);
        let mut ctx = SettledContext::new(w, h, VelloSettings::default());
        ctx.set_transform(Affine::IDENTITY);
        for clip in &self.clips {
            ctx.set_fill_rule(clip.rule);
            ctx.push_clip_path(&clip.path);
        }
        ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(255, 255, 255, 255)));
        ctx.fill_rect(&Rect::new(0.0, 0.0, f64::from(w), f64::from(h)));
        for _ in &self.clips {
            ctx.pop_clip_path();
        }
        let mut rgba = vec![0u8; usize::from(w) * usize::from(h) * 4];
        let mut resources = hayro::vello_cpu::Resources::new();
        ctx.flush();
        ctx.render_to_buffer(&mut resources, &mut rgba, w, h, RenderMode::OptimizeSpeed);
        MarkClip::Mask(Arc::new(rgba.chunks_exact(4).map(|p| p[3]).collect()))
    }

    // ------------------------------------------------------------ finishing

    /// Render what `vello_cpu` holds and composite it over the page.
    fn lay_down(&mut self) {
        self.pending = false;
        self.interleaves += 1;
        let (w, h) = (self.width as u16, self.height as u16);
        for _ in &self.clips {
            self.ctx.pop_clip_path();
        }
        self.scratch.clear();
        self.scratch.resize(self.page.len() * 4, 0);
        self.ctx.flush();
        self.ctx.render_to_buffer(
            &mut self.resources,
            &mut self.scratch,
            w,
            h,
            RenderMode::OptimizeSpeed,
        );
        if self.backed {
            // The layer began as the whole blank page, so it is the whole
            // page and opaque, whatever a level or two of rounding has done
            // to its alpha on the way.
            for (px, layer) in self.page.iter_mut().zip(self.scratch.chunks_exact(4)) {
                *px = [
                    f32::from(layer[0]),
                    f32::from(layer[1]),
                    f32::from(layer[2]),
                ];
            }
            return;
        }
        // The buffer is premultiplied.
        for (px, layer) in self.page.iter_mut().zip(self.scratch.chunks_exact(4)) {
            if layer[3] == 0 {
                continue;
            }
            let keep = 1.0 - f32::from(layer[3]) / 255.0;
            px[0] = f32::from(layer[0]) + px[0] * keep;
            px[1] = f32::from(layer[1]) + px[1] * keep;
            px[2] = f32::from(layer[2]) + px[2] * keep;
        }
    }

    /// Get the page ready to be composited into directly: everything
    /// `vello_cpu` holds is laid down first, and it holds nothing after.
    fn settle(&mut self) {
        if self.pending {
            self.lay_down();
            self.start_over();
        } else if self.backed {
            self.start_over();
        }
    }

    /// Empty `vello_cpu`'s context, under the clips in force.
    fn start_over(&mut self) {
        self.backed = false;
        self.ctx.reset();
        self.ctx.set_transform(Affine::IDENTITY);
        for clip in &self.clips {
            self.ctx.set_fill_rule(clip.rule);
            self.ctx.push_clip_path(&clip.path);
        }
    }

    pub(crate) fn finish(mut self) -> Raster {
        if self.pending {
            self.lay_down();
        }
        let mut rgba = Vec::with_capacity(self.page.len() * 4);
        for px in &self.page {
            rgba.extend_from_slice(&[
                (px[0] + 0.5).clamp(0.0, 255.0) as u8,
                (px[1] + 0.5).clamp(0.0, 255.0) as u8,
                (px[2] + 0.5).clamp(0.0, 255.0) as u8,
                255,
            ]);
        }
        Raster::from_rgba(self.width, self.height, rgba)
    }
}

// --------------------------------------------------------------------------
// Geometry
// --------------------------------------------------------------------------

/// The box of a path's points and control points, in device space.
pub(crate) fn device_bbox(path: &BezPath, transform: Affine) -> Option<Rect> {
    device_bbox_of(path.elements(), transform)
}

fn device_bbox_of(els: &[PathEl], transform: Affine) -> Option<Rect> {
    let c = transform.as_coeffs();
    let mut bbox: Option<Rect> = None;
    let mut push = |p: Point| {
        let q = Point::new(
            c[0] * p.x + c[2] * p.y + c[4],
            c[1] * p.x + c[3] * p.y + c[5],
        );
        bbox = Some(match bbox {
            Some(b) => Rect::new(b.x0.min(q.x), b.y0.min(q.y), b.x1.max(q.x), b.y1.max(q.y)),
            None => Rect::new(q.x, q.y, q.x, q.y),
        });
    };
    for el in els {
        match *el {
            PathEl::MoveTo(p) | PathEl::LineTo(p) => push(p),
            PathEl::QuadTo(p1, p2) => {
                push(p1);
                push(p2);
            }
            PathEl::CurveTo(p1, p2, p3) => {
                push(p1);
                push(p2);
                push(p3);
            }
            PathEl::ClosePath => {}
        }
    }
    bbox.filter(|b| b.x0.is_finite() && b.y0.is_finite() && b.x1.is_finite() && b.y1.is_finite())
}

/// The ink a stroke of `device_width` lays along `path`, in square pixels:
/// its length times its width, and its caps. Meant for strokes that fit in a
/// pixel, where a curve is as long as its control polygon to within nothing
/// that shows.
pub(crate) fn stroke_area(path: &BezPath, transform: Affine, device_width: f64, cap: Cap) -> f64 {
    stroke_area_of(path.elements(), transform, device_width, cap)
}

fn stroke_area_of(els: &[PathEl], transform: Affine, device_width: f64, cap: Cap) -> f64 {
    let half = device_width * 0.5;
    let cap_area = match cap {
        Cap::Round => std::f64::consts::PI * half * half,
        Cap::Square => device_width * device_width,
        Cap::Butt => 0.0,
    };
    let mut area = 0.0;
    let mut start = Point::ZERO;
    let mut at = Point::ZERO;
    // Of the subpath being walked: its length, whether it has a segment,
    // and whether it was closed.
    let (mut length, mut segments, mut closed) = (0.0f64, false, false);
    let end_subpath = |length: f64, segments: bool, closed: bool| -> f64 {
        if !segments {
            // A lone point paints nothing.
            0.0
        } else if length <= 0.0 {
            // A subpath that goes nowhere is a disc under round caps, and
            // nothing under any other.
            if cap == Cap::Round {
                std::f64::consts::PI * half * half
            } else {
                0.0
            }
        } else if closed {
            length * device_width
        } else {
            length * device_width + cap_area
        }
    };
    for el in els {
        match *el {
            PathEl::MoveTo(p) => {
                area += end_subpath(length, segments, closed);
                (length, segments, closed) = (0.0, false, false);
                start = transform * p;
                at = start;
            }
            PathEl::LineTo(p) => {
                let q = transform * p;
                length += (q - at).hypot();
                segments = true;
                at = q;
            }
            PathEl::QuadTo(p1, p2) => {
                let (q1, q2) = (transform * p1, transform * p2);
                length += (q1 - at).hypot() + (q2 - q1).hypot();
                segments = true;
                at = q2;
            }
            PathEl::CurveTo(p1, p2, p3) => {
                let (q1, q2, q3) = (transform * p1, transform * p2, transform * p3);
                length += (q1 - at).hypot() + (q2 - q1).hypot() + (q3 - q2).hypot();
                segments = true;
                at = q3;
            }
            PathEl::ClosePath => {
                length += (start - at).hypot();
                segments = true;
                closed = true;
                at = start;
            }
        }
    }
    area + end_subpath(length, segments, closed)
}

/// Separate the subpaths of `path` that go nowhere. Returns the path
/// without them (or `None` when it has none, and the original stands), and
/// the point each one sits on. A lone `MoveTo` is neither: it paints
/// nothing under any cap, and is dropped.
fn split_degenerate(path: &BezPath) -> (Option<BezPath>, Vec<Point>) {
    let els = path.elements();
    let mut ranges: Vec<(usize, usize, bool)> = Vec::new();
    let mut any = false;
    let mut i = 0usize;
    while i < els.len() {
        let PathEl::MoveTo(start) = els[i] else {
            // A path that does not open with a `MoveTo` is left alone.
            return (None, Vec::new());
        };
        let mut j = i + 1;
        let mut moves = false;
        while j < els.len() && !matches!(els[j], PathEl::MoveTo(_)) {
            moves |= match els[j] {
                PathEl::LineTo(p) => p != start,
                PathEl::QuadTo(p1, p2) => p1 != start || p2 != start,
                PathEl::CurveTo(p1, p2, p3) => p1 != start || p2 != start || p3 != start,
                PathEl::MoveTo(_) | PathEl::ClosePath => false,
            };
            j += 1;
        }
        any |= !moves;
        ranges.push((i, j, moves));
        i = j;
    }
    if !any {
        return (None, Vec::new());
    }
    let mut kept = BezPath::new();
    let mut dots = Vec::new();
    for (from, to, moves) in ranges {
        if moves {
            for el in &els[from..to] {
                kept.push(*el);
            }
        } else if to - from > 1 {
            if let PathEl::MoveTo(p) = els[from] {
                dots.push(p);
            }
        }
    }
    (Some(kept), dots)
}

/// The rectangle `path` traces, if it traces one with sides along the axes.
fn path_as_rect(path: &BezPath) -> Option<Rect> {
    let mut pts: Vec<Point> = Vec::with_capacity(5);
    for (i, el) in path.elements().iter().enumerate() {
        match *el {
            PathEl::MoveTo(p) if i == 0 => pts.push(p),
            PathEl::LineTo(p) => pts.push(p),
            PathEl::ClosePath => {}
            _ => return None,
        }
    }
    if pts.len() == 5 && pts[0] == pts[4] {
        pts.pop();
    }
    let [a, b, c, d] = pts[..] else {
        return None;
    };
    let eps = 1e-9
        * pts
            .iter()
            .fold(1.0f64, |m, p| m.max(p.x.abs()).max(p.y.abs()));
    let same = |u: f64, v: f64| (u - v).abs() <= eps;
    let across_first = same(a.y, b.y) && same(b.x, c.x) && same(c.y, d.y) && same(d.x, a.x);
    let up_first = same(a.x, b.x) && same(b.y, c.y) && same(c.x, d.x) && same(d.y, a.y);
    (across_first || up_first).then(|| Rect::from_points(a, c))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOLID: StrokeSpec<'static> = StrokeSpec {
        width: 0.2,
        cap: Cap::Round,
        join: Join::Round,
        miter_limit: 10.0,
        dashes: &[],
        dash_offset: 0.0,
    };

    fn pixel(raster: &Raster, x: u32, y: u32) -> [u8; 3] {
        let i = ((y * raster.width + x) * 4) as usize;
        [raster.rgba[i], raster.rgba[i + 1], raster.rgba[i + 2]]
    }

    fn square(x: f64, y: f64, side: f64) -> BezPath {
        Rect::new(x, y, x + side, y + side).to_path(0.1)
    }

    fn dot(x: f64, y: f64) -> BezPath {
        let mut p = BezPath::new();
        p.move_to((x, y));
        p.line_to((x, y));
        p
    }

    #[test]
    fn a_tiny_mark_covers_its_pixel_by_its_area() {
        let mut canvas = PageCanvas::new(8, 8);
        // Half a pixel wide and high: a quarter of the pixel.
        canvas.fill(
            &square(3.25, 3.25, 0.5),
            Affine::IDENTITY,
            VelloFill::NonZero,
            [0, 0, 0, 255],
        );
        let raster = canvas.finish();
        assert_eq!(pixel(&raster, 3, 3), [191, 191, 191]);
        assert_eq!(pixel(&raster, 4, 3), [255, 255, 255]);
    }

    #[test]
    fn marks_that_overlap_cover_less_than_their_sum() {
        let mut canvas = PageCanvas::new(4, 4);
        for _ in 0..2 {
            canvas.fill(
                &square(1.0, 1.0, 1.0),
                Affine::scale(0.5).then_translate((1.0, 1.0).into()),
                VelloFill::NonZero,
                [0, 0, 0, 255],
            );
        }
        let raster = canvas.finish();
        // A quarter, then a quarter of what was left: 7/16 covered.
        let got = pixel(&raster, 1, 1)[0];
        assert!((i32::from(got) - 143).abs() <= 1, "got {got}");
    }

    #[test]
    fn many_dots_make_a_solid_area() {
        let mut canvas = PageCanvas::new(6, 6);
        let spec = StrokeSpec {
            width: 0.25,
            ..SOLID
        };
        for j in 0..40 {
            for i in 0..40 {
                let p = dot(1.0 + f64::from(i) * 0.1, 1.0 + f64::from(j) * 0.1);
                canvas.stroke(&p, Affine::IDENTITY, &spec, [200, 0, 0, 255]);
            }
        }
        let raster = canvas.finish();
        let inside = pixel(&raster, 2, 2);
        assert!(
            inside[0] >= 199 && inside[1] <= 2,
            "a covered pixel is the ink: {inside:?}"
        );
        assert_eq!(pixel(&raster, 5, 5), [255, 255, 255]);
    }

    #[test]
    fn a_dot_paints_only_under_round_caps() {
        for (cap, paints) in [(Cap::Round, true), (Cap::Butt, false), (Cap::Square, false)] {
            // Small, by area; and large, through the stroker.
            for width in [0.5, 6.0] {
                let mut canvas = PageCanvas::new(12, 12);
                let spec = StrokeSpec {
                    width,
                    cap,
                    ..SOLID
                };
                canvas.stroke(&dot(6.5, 6.5), Affine::IDENTITY, &spec, [0, 0, 0, 255]);
                let raster = canvas.finish();
                let painted = pixel(&raster, 6, 6) != [255, 255, 255];
                assert_eq!(painted, paints, "{cap:?}, width {width}");
            }
        }
    }

    #[test]
    fn what_is_painted_later_is_on_top_whichever_painter_paints_it() {
        // Large, tiny, large: red field, a black speck, a blue square over both.
        let mut canvas = PageCanvas::new(8, 8);
        canvas.fill(
            &square(0.0, 0.0, 8.0),
            Affine::IDENTITY,
            VelloFill::NonZero,
            [255, 0, 0, 255],
        );
        canvas.fill(
            &square(2.0, 2.0, 1.0),
            Affine::IDENTITY,
            VelloFill::NonZero,
            [0, 0, 0, 255],
        );
        canvas.fill(
            &square(5.0, 5.0, 1.0),
            Affine::IDENTITY,
            VelloFill::NonZero,
            [0, 0, 0, 255],
        );
        canvas.fill(
            &square(4.0, 4.0, 3.0),
            Affine::IDENTITY,
            VelloFill::NonZero,
            [0, 0, 255, 255],
        );
        let raster = canvas.finish();
        assert_eq!(pixel(&raster, 0, 0), [255, 0, 0], "the field");
        assert_eq!(
            pixel(&raster, 2, 2),
            [0, 0, 0],
            "a speck painted over the field"
        );
        assert_eq!(
            pixel(&raster, 5, 5),
            [0, 0, 255],
            "a speck painted under the square"
        );
    }

    #[test]
    fn a_tiny_mark_respects_a_rectangular_clip_and_a_shaped_one() {
        let speck = square(2.0, 2.0, 1.0);
        // Left half of the speck's pixel.
        let mut canvas = PageCanvas::new(6, 6);
        canvas.push_clip(
            &Rect::new(0.0, 0.0, 2.5, 6.0).to_path(0.1),
            VelloFill::NonZero,
        );
        canvas.fill(&speck, Affine::IDENTITY, VelloFill::NonZero, [0, 0, 0, 255]);
        canvas.pop_clip();
        canvas.fill(
            &square(4.0, 4.0, 1.0),
            Affine::IDENTITY,
            VelloFill::NonZero,
            [0, 0, 0, 255],
        );
        let raster = canvas.finish();
        let half = pixel(&raster, 2, 2)[0];
        assert!((i32::from(half) - 128).abs() <= 1, "half the speck: {half}");
        assert_eq!(pixel(&raster, 4, 4), [0, 0, 0], "outside the clip's scope");

        // A triangle that leaves the speck's pixel out altogether.
        let mut canvas = PageCanvas::new(6, 6);
        let mut triangle = BezPath::new();
        triangle.move_to((3.5, 0.0));
        triangle.line_to((6.0, 0.0));
        triangle.line_to((6.0, 2.5));
        triangle.close_path();
        canvas.push_clip(&triangle, VelloFill::NonZero);
        canvas.fill(&speck, Affine::IDENTITY, VelloFill::NonZero, [0, 0, 0, 255]);
        canvas.pop_clip();
        let raster = canvas.finish();
        assert_eq!(pixel(&raster, 2, 2), [255, 255, 255]);
    }

    #[test]
    fn dashes_too_fine_to_see_are_their_average() {
        let mut canvas = PageCanvas::new(40, 12);
        let mut line = BezPath::new();
        line.move_to((2.0, 6.0));
        line.line_to((38.0, 6.0));
        let spec = StrokeSpec {
            width: 6.0,
            cap: Cap::Butt,
            dashes: &[0.03, 0.01],
            ..SOLID
        };
        canvas.stroke(&line, Affine::IDENTITY, &spec, [0, 0, 0, 255]);
        let raster = canvas.finish();
        let got = pixel(&raster, 20, 6)[0];
        assert!(
            (i32::from(got) - 64).abs() <= 2,
            "three quarters ink: {got}"
        );
    }

    #[test]
    fn the_share_of_ink_in_a_dash_array() {
        assert_eq!(dash_duty(&[]), 1.0);
        assert_eq!(dash_duty(&[3.0, 1.0]), 0.75);
        assert_eq!(dash_duty(&[5.0]), 0.5);
        assert_eq!(dash_duty(&[0.0, 0.0]), 1.0);
    }
}
