//! Ordered drawing for streamed page content. Only the current path needs
//! to survive an input window. Vello's own command buffers can grow with
//! the number of marks too, so periodically composite into a retained pixmap
//! and replay the active clip stack. There is no second, out-of-order pass.

use std::collections::HashMap;

use hayro::hayro_interpret::font::{Glyph, GlyphRun};
use hayro::hayro_interpret::{
    BlendMode, ClipPath, Device, DrawMode, DrawProps, FillRule, Image, ImageDrawProps, SoftMask,
};
use hayro::vello_cpu::color::{AlphaColor, PremulRgba8};
use hayro::vello_cpu::kurbo::{
    Affine, BezPath, Cap, Circle, Join, PathEl, Point, Rect, Shape, Stroke,
};
use hayro::vello_cpu::peniko::Fill;
use hayro::vello_cpu::{Mask, PaintType, Pixmap, RenderSettings, Resources};

use super::bands::Bands;
use super::labels::Metric;
use super::path::{Path, STROKE_ELEMENTS};
use super::{max_scale_factor, paint_fill, paint_stroke, GState};
use crate::raster::Raster;
use crate::round_marks::RoundMarks;
use crate::settled::SettledContext;

const BATCH_ELEMENTS: usize = 512 * 1024;
pub(super) const CLIP_RUN: usize = 32;

struct Outline {
    path: BezPath,
    bbox: Rect,
    area: f64,
}

pub(super) struct Canvas {
    ctx: SettledContext,
    pixels: Option<Pixmap>,
    clips: Vec<(BezPath, Fill)>,
    // Only the prefix below applied is on Vello's clip stack. The suffix
    // begins with one covering colour per clip, followed by unpainted clips.
    applied: usize,
    // A deep prefix can be represented by a single mask layer.
    masked: Option<(usize, Mask)>,
    covers: Vec<[f32; 3]>,
    bands: Bands,
    marks: RoundMarks,
    queued: usize,
    dash_steps: usize,
    outlines: HashMap<u128, Outline>,
    outline_elements: usize,
    pub(super) measuring: Option<Vec<Metric>>,
    // Unresolved glyph coverage for a run of tiny type of one colour.
    small_type: Vec<f32>,
    type_bounds: Option<Rect>,
    type_color: [f32; 3],
    pub(super) declined: bool,
}

// A moveto alone has no segment. Equal endpoints on a cubic do not
// imply zero length unless both control points also coincide.
fn point_contour(elements: &[PathEl]) -> Option<Point> {
    let [PathEl::MoveTo(p), rest @ ..] = elements else {
        return None;
    };
    (!rest.is_empty()
        && rest.iter().all(|el| match el {
            PathEl::LineTo(a) => a == p,
            PathEl::QuadTo(a, b) => a == p && b == p,
            PathEl::CurveTo(a, b, c) => a == p && b == p && c == p,
            PathEl::ClosePath => true,
            PathEl::MoveTo(_) => false,
        }))
    .then_some(*p)
}

// A single quadrilateral covers the viewport if every viewport corner
// lies on the interior side of all four edges. A bounding box alone
// would also accept a diamond, a bow tie, or a path containing a hole.
fn covers_page(path: &BezPath, ctm: Affine, bounds: Rect) -> bool {
    use PathEl::*;
    let elements = path.elements();
    let vertices = elements.strip_suffix(&[ClosePath]).unwrap_or(elements);
    let [MoveTo(p), LineTo(q), LineTo(r), LineTo(s), tail @ ..] = vertices else {
        return false;
    };
    if !tail.is_empty() && tail != [LineTo(*p)] {
        return false;
    }
    let points = [ctm * *p, ctm * *q, ctm * *r, ctm * *s];
    let orientation = (points[1] - points[0])
        .cross(points[2] - points[1])
        .signum();
    let center = bounds.center();
    (0..4).all(|i| {
        let a = points[i];
        let edge = points[(i + 1) % 4] - a;
        let extent = edge.x.abs() * bounds.height() + edge.y.abs() * bounds.width();
        extent > 0. && 2. * orientation * edge.cross(center - a) >= extent
    })
}

impl Canvas {
    pub(super) fn new(width: u16, height: u16) -> Self {
        let mut settings = RenderSettings::default();
        #[cfg(target_arch = "wasm32")]
        {
            settings.num_threads = 0;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let pixels = u64::from(width) * u64::from(height);
            if pixels >= 200_000 && rayon::current_num_threads() >= 2 {
                let avail = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1);
                settings.num_threads = avail.saturating_sub(1).clamp(1, 12) as u16;
            } else {
                settings.num_threads = 0;
            }
        }
        let mut ctx = SettledContext::new(width, height, settings);
        ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(255, 255, 255, 255)));
        ctx.fill_rect(&Rect::new(0., 0., width.into(), height.into()));
        Self {
            ctx,
            pixels: None,
            clips: Vec::new(),
            applied: 0,
            masked: None,
            covers: Vec::new(),
            bands: Bands::default(),
            marks: RoundMarks::default(),
            queued: 0,
            dash_steps: 0,
            outlines: HashMap::new(),
            outline_elements: 0,
            measuring: None,
            small_type: Vec::new(),
            type_bounds: None,
            type_color: [0.; 3],
            declined: false,
        }
    }

    pub(super) fn bounds(&self) -> Rect {
        Rect::new(0., 0., self.ctx.width().into(), self.ctx.height().into())
    }

    pub(super) fn finish(mut self) -> Raster {
        self.flush_type();
        self.flush_marks();
        self.restore_clips(0);
        self.composite();
        let pixels = self.pixels.unwrap();
        Raster::from_rgba(
            u32::from(pixels.width()),
            u32::from(pixels.height()),
            crate::pdf::opaque_pixmap_to_rgba(&pixels),
        )
    }

    fn composite(&mut self) {
        self.ctx.flush();
        let mut resources = Resources::new();
        if let Some(pixels) = self.pixels.as_mut() {
            self.ctx.render_with(
                pixels,
                &mut resources,
                hayro::vello_cpu::RasterizerSettings {
                    target_init: hayro::vello_cpu::TargetInit::SrcOver,
                    ..Default::default()
                },
            );
        } else {
            let mut pixels = Pixmap::new(self.ctx.width(), self.ctx.height());
            self.ctx.render(&mut pixels, &mut resources);
            self.pixels = Some(pixels);
        }
    }

    fn charge(&mut self, n: usize) {
        self.queued += n;
        if self.queued >= BATCH_ELEMENTS || self.dash_steps >= super::work_limits::MAX_DASH_STEPS {
            // Vello allows a pending clip stack at rasterization, but
            // requires every mask layer to be closed first.
            let depth = self.applied;
            let masked = self.masked.clone();
            self.rewind(0);
            self.composite();
            self.ctx.reset();
            if let Some((n, mask)) = masked {
                self.ctx.push_mask_layer(mask.clone());
                self.masked = Some((n, mask));
                self.applied = n;
            }
            self.push_to(depth);
            self.queued = 0;
            self.dash_steps = 0;
        }
    }

    /// Hand over the page as it stands, and take back what `paint` makes of
    /// it wherever the clip allows. Along the edge of the clip that is a mix
    /// of the two pictures in proportion to its coverage. `paint` returns
    /// whether it changed anything.
    pub(super) fn repaint<E>(
        &mut self,
        paint: impl FnOnce(&mut Pixmap) -> Result<bool, E>,
    ) -> Result<bool, E> {
        self.flush_type();
        self.flush_marks();
        self.settle_covers();
        self.rewind(0);
        self.composite();
        self.ctx.reset();
        self.queued = 0;
        self.dash_steps = 0;
        let Some(page) = self.pixels.as_mut() else {
            return Ok(false);
        };
        if self.clips.is_empty() {
            return paint(page);
        }
        let mut picture = page.clone();
        if !paint(&mut picture)? {
            return Ok(false);
        }
        self.apply_clips();
        let bytes = crate::pdf::paint_patch(&mut self.ctx, 0., 0., picture);
        self.charge(bytes.div_ceil(size_of::<PathEl>()));
        Ok(true)
    }

    fn flush_marks(&mut self) {
        let n = self.bands.flush(&mut self.ctx);
        if n != 0 {
            self.charge(n);
        }
        if !self.marks.is_empty() {
            let bytes = self.marks.flush(&mut self.ctx);
            self.charge(bytes.div_ceil(size_of::<PathEl>()));
        }
    }

    pub(super) fn clip_depth(&self) -> usize {
        self.clips.len()
    }

    pub(super) fn clip(&mut self, path: BezPath, rule: Fill) {
        self.flush_type();
        self.flush_marks();
        self.clips.push((path, rule));
    }

    pub(super) fn restore_clips(&mut self, depth: usize) {
        if self.clips.len() > depth {
            self.flush_type();
            self.flush_marks();
            self.settle_covers();
            self.rewind(depth);
            self.clips.truncate(depth);
        }
    }

    fn rewind(&mut self, depth: usize) {
        while self.applied > depth {
            if self
                .masked
                .as_ref()
                .is_some_and(|(n, _)| *n == self.applied)
            {
                self.ctx.pop_layer();
                self.masked = None;
                self.applied = 0;
            } else {
                self.ctx.pop_clip();
                self.applied -= 1;
            }
        }
    }

    fn push_to(&mut self, depth: usize) {
        if depth == self.applied {
            return;
        }
        self.ctx.reset_transform();
        if depth - self.applied >= CLIP_RUN {
            if let Some(mask) =
                crate::clip_runs::mask(self.ctx.width(), self.ctx.height(), &self.clips[..depth])
            {
                self.rewind(0);
                self.ctx.push_mask_layer(mask.clone());
                self.masked = Some((depth, mask));
                self.applied = depth;
                return;
            }
        }
        for (path, rule) in &self.clips[self.applied..depth] {
            self.ctx.set_fill_rule(*rule);
            self.ctx.push_clip_path(path);
        }
        self.applied = depth;
    }

    fn apply_clips(&mut self) {
        self.settle_covers();
        self.push_to(self.clips.len());
    }

    // Defer a clip until we see what it clips. Resolving the whole run at
    // Q or end-of-page often means *none* of the new clips need to survive.
    // A subsequent mark still sees precisely the stack saved at its depth.
    fn settle_covers(&mut self) {
        if self.covers.is_empty() {
            return;
        }
        let bounds = self.bounds();
        self.ctx.reset_transform();
        let run = &self.clips[self.applied..self.applied + self.covers.len()];
        let mut cost = 0;
        if run.len() >= CLIP_RUN && crate::clip_runs::paint(&mut self.ctx, run, &self.covers) {
            cost = (4 * bounds.area() as usize).div_ceil(size_of::<PathEl>());
        } else {
            for ((path, rule), &[r, g, b]) in run.iter().zip(&self.covers) {
                self.ctx.set_fill_rule(*rule);
                self.ctx.push_clip_path(path);
                self.applied += 1;
                self.ctx
                    .set_paint(PaintType::Solid(AlphaColor::new([r, g, b, 1.])));
                self.ctx.fill_rect(&bounds);
                cost += path.elements().len() + 4;
            }
        }
        self.covers.clear();
        self.charge(cost);
    }

    pub(super) fn fill(&mut self, path: &Path, state: &GState, even_odd: bool) {
        self.flush_type();
        self.flush_marks();
        if self.applied + self.covers.len() + 1 == self.clips.len()
            && state.fill_alpha == 1.
            && path
                .small()
                .is_some_and(|p| covers_page(p, state.ctm, self.bounds()))
        {
            self.covers.push(state.fill_rgb);
            return;
        }
        self.apply_clips();
        let count = path.len();
        if let Some(small) = path.small() {
            paint_fill(
                &mut self.ctx,
                state,
                small,
                count,
                even_odd,
                &mut self.declined,
            );
        } else {
            super::set_fill_paint(&mut self.ctx, state, even_odd);
            self.declined |= !crate::winding::fill(&mut self.ctx, path.iter(), state.ctm, even_odd);
        }
        // A winding mask is retained by Vello until the next composite.
        self.charge(if count >= super::GIANT_PATH_SEGMENTS {
            count.max((self.bounds().area() as usize).div_ceil(size_of::<PathEl>()))
        } else {
            count
        });
    }

    pub(super) fn stroke_path(&mut self, path: &Path, state: &GState) {
        self.flush_type();
        self.apply_clips();
        if let Some(line) = path.small().filter(|p| p.elements().len() == 2) {
            if !self.marks.is_empty() {
                self.flush_marks();
            }
            if self.bands.add(line, state) {
                return;
            }
            if !self.bands.is_empty() {
                self.flush_marks();
                if self.bands.add(line, state) {
                    return;
                }
            }
        } else if !self.bands.is_empty() {
            self.flush_marks();
        }
        if self.stroke_union(path, state) {
            return;
        }
        if let Some(path) = path.small() {
            self.stroke(path, state);
        } else {
            let mut batch = BezPath::with_capacity(STROKE_ELEMENTS);
            for el in path.iter() {
                if matches!(el, PathEl::MoveTo(_)) && batch.elements().len() >= STROKE_ELEMENTS {
                    self.stroke(&batch, state);
                    batch.truncate(0);
                }
                batch.push(el);
            }
            self.stroke(&batch, state);
        }
    }

    // Vello accumulates fractional winding within a pixel. When separate
    // thin contours overlap, integrate their *union* before quantizing it.
    // Ask the same stroker for the outlines so joins, caps and anisotropic
    // transforms survive. Only split the expansion between contours.
    fn stroke_union(&mut self, path: &Path, state: &GState) -> bool {
        if path.len() < 4
            || state.line_width == 0.
            || state.stroke_alpha != 1.
            || !state.dash_array.is_empty()
            || state.line_width * max_scale_factor(state.ctm) >= 1.
        {
            return false;
        }
        let Some((mut bounds, has_joins)) =
            path.linear_contours(state.ctm, crate::winding::MAX_SEGMENTS)
        else {
            return false;
        };
        // Bound the work by the pen's footprint. A column norm times
        // the *full* width allows for skew and square caps. Include the
        // sharpest possible mitre for joined segments.
        let mut pad = state.line_width * max_scale_factor(state.ctm);
        if state.line_join == Join::Miter && has_joins {
            pad *= state.miter_limit;
        }
        bounds = bounds.inflate(pad, pad).expand().intersect(self.bounds());
        if bounds.is_zero_area() {
            return true;
        }
        // Keep widely separated lines on the sparse vector path. A full
        // raster for a few lines across a large sheet can dominate the page.
        if bounds.area() > 4096. * path.len() as f64 {
            return false;
        }
        let style = Stroke::new(state.line_width)
            .with_caps(state.line_cap)
            .with_join(state.line_join)
            .with_miter_limit(state.miter_limit);
        bounds = self.mask_bounds(bounds);
        let ctm = Affine::translate((-bounds.x0, -bounds.y0)) * state.ctm;
        let Some(mask) = crate::winding::coverage_iter(
            path.outlines(style),
            ctm,
            false,
            bounds.width() as u16,
            bounds.height() as u16,
        ) else {
            return false;
        };
        self.flush_marks();
        self.paint_mask(bounds, mask, state.stroke_rgb);
        true
    }

    // A full-size alpha mask costs less than a quarter-page RGBA tile.
    fn mask_bounds(&self, bounds: Rect) -> Rect {
        if bounds.area() * 4. >= self.bounds().area() {
            self.bounds()
        } else {
            bounds
        }
    }

    fn paint_mask(&mut self, bounds: Rect, mask: Vec<u8>, rgb: [f32; 3]) {
        let (w, h) = (bounds.width() as u16, bounds.height() as u16);
        let bytes = if bounds == self.bounds() {
            let [r, g, b] = rgb;
            self.ctx.reset_transform();
            self.ctx
                .set_paint(PaintType::Solid(AlphaColor::new([r, g, b, 1.])));
            let len = mask.len();
            self.ctx.set_mask(Mask::from_parts(mask, w, h));
            self.ctx.fill_rect(&bounds);
            self.ctx.reset_mask();
            len
        } else {
            let pixels = mask
                .into_iter()
                .map(|a| {
                    let [r, g, b] = rgb.map(|c| (c * f32::from(a)).round() as u8);
                    PremulRgba8::from_u8_array([r, g, b, a])
                })
                .collect();
            crate::pdf::paint_patch(
                &mut self.ctx,
                bounds.x0,
                bounds.y0,
                crate::pdf::premul_pixmap(pixels, w, h),
            )
        };
        self.charge(bytes.div_ceil(size_of::<PathEl>()));
    }

    fn stroke(&mut self, path: &BezPath, state: &GState) {
        let count = path.elements().len();
        if state.dash_array.is_empty() {
            if let Some(p) = point_contour(path.elements()) {
                self.dot(p, state);
                return;
            }
        }
        let split = state.dash_array.is_empty()
            && path
                .subpaths()
                .any(|p| p.len() < 2 || point_contour(p).is_some());
        if !split || state.stroke_alpha < 1. {
            self.stroke_batch(path, state);
            return;
        }

        // Each opaque subpath has the same ink. Split only between
        // subpaths, never within a join or a dash sequence.
        let mut batch = BezPath::with_capacity(count.min(STROKE_ELEMENTS));
        for subpath in path.subpaths() {
            if subpath.len() < 2 {
                continue;
            }
            if state.dash_array.is_empty() {
                if let Some(p) = point_contour(subpath) {
                    self.dot(p, state);
                    continue;
                }
            }
            batch.extend(subpath.iter().copied());
            if batch.elements().len() >= STROKE_ELEMENTS {
                self.stroke_batch(&batch, state);
                batch.truncate(0);
            }
        }
        self.stroke_batch(&batch, state);
    }

    fn stroke_batch(&mut self, path: &BezPath, state: &GState) {
        if !path.elements().is_empty() {
            self.flush_marks();
            let Some((path, steps)) =
                super::work_limits::bounded_stroke(path, state, self.bounds())
            else {
                self.declined = true;
                return;
            };
            paint_stroke(&mut self.ctx, state, &path);
            self.dash_steps += steps;
            self.charge(path.elements().len());
        }
    }

    fn dot(&mut self, p: Point, state: &GState) {
        if state.line_cap != Cap::Round {
            return;
        }
        let [a, b, c, d, _, _] = state.ctm.as_coeffs();
        let scale = (a * a + b * b).sqrt();
        let center = state.ctm * p;
        let width = state.line_width;
        let radius = if width == 0. {
            0.5
        } else {
            0.5 * width * scale
        };
        // A circle remains circular under a similarity, including reflection.
        let tol = scale * scale * 1e-10;
        let round = (a * c + b * d).abs() <= tol && (a * a + b * b - c * c - d * d).abs() <= tol;
        if (round || width == 0.)
            && state.stroke_alpha == 1.
            && self.marks.add(
                &mut self.ctx,
                center,
                radius,
                state.stroke_rgb.map(|v| (v * 255.).round() as u8),
            )
        {
            return;
        }
        self.flush_marks();
        let [r, g, b] = state.stroke_rgb;
        self.ctx.set_paint(PaintType::Solid(AlphaColor::new([
            r,
            g,
            b,
            state.stroke_alpha,
        ])));
        self.ctx.set_fill_rule(Fill::NonZero);
        let outline = if width == 0. {
            self.ctx.reset_transform();
            Circle::new(center, 0.5).to_path(0.01)
        } else {
            self.ctx.set_transform(state.ctm);
            Circle::new(p, width * 0.5).to_path(0.05 / max_scale_factor(state.ctm).max(1e-9))
        };
        self.ctx.fill_path(&outline);
        self.charge(outline.elements().len());
    }

    pub(super) fn can_accumulate_type(&self) -> bool {
        self.ctx.width() as usize * self.ctx.height() as usize <= 16 * 1024 * 1024
    }

    pub(super) fn deposit(&mut self, bbox: Rect, area: f64) {
        let w = usize::from(self.ctx.width());
        let h = usize::from(self.ctx.height());
        if bbox.x1 <= 0. || bbox.y1 <= 0. || bbox.x0 >= w as f64 || bbox.y0 >= h as f64 {
            return;
        }
        if area <= 0. || !area.is_finite() || !bbox.is_finite() || bbox.is_zero_area() {
            return;
        }
        if self.small_type.is_empty() {
            self.small_type.resize(w * h, 0.);
        }
        self.type_bounds = Some(self.type_bounds.map_or(bbox, |active| active.union(bbox)));
        let x0 = bbox.x0.floor();
        let y0 = bbox.y0.floor();
        if x0 >= 0. && y0 >= 0. && bbox.x1 <= x0 + 1. && bbox.y1 <= y0 + 1. {
            let pixel = &mut self.small_type[y0 as usize * w + x0 as usize];
            *pixel += area.min(bbox.area()) as f32 * (1. - *pixel);
            return;
        }
        let density = (area / bbox.area()).clamp(0., 1.);
        for y in bbox.y0 as usize..(bbox.y1.ceil() as usize).min(h) {
            let dy = bbox.y1.min((y + 1) as f64) - bbox.y0.max(y as f64);
            for x in bbox.x0 as usize..(bbox.x1.ceil() as usize).min(w) {
                let dx = bbox.x1.min((x + 1) as f64) - bbox.x0.max(x as f64);
                let pixel = &mut self.small_type[y * w + x];
                *pixel += (density * dx * dy) as f32 * (1. - *pixel);
            }
        }
    }

    pub(super) fn begin_type(&mut self, color: [f32; 3]) {
        self.flush_marks();
        self.apply_clips();
        if color != self.type_color {
            self.flush_type();
            self.type_color = color;
        }
    }

    // Keep the fractional coverage until another paint, a new text colour
    // or a change in clipping. Rounding a mask at each state instruction
    // can discard every glyph in a dense but legible patch of text.
    fn flush_type(&mut self) {
        let Some(active) = self.type_bounds.take() else {
            return;
        };
        let bounds = self.mask_bounds(active.expand().intersect(self.bounds()));
        let mut mask = Vec::with_capacity(bounds.area() as usize);
        let w = usize::from(self.ctx.width());
        for y in bounds.y0 as usize..bounds.y1 as usize {
            let start = y * w + bounds.x0 as usize;
            let row = &mut self.small_type[start..start + bounds.width() as usize];
            mask.extend(
                row.iter_mut()
                    .map(|area| (std::mem::take(area) * 255.).round() as u8),
            );
        }
        self.paint_mask(bounds, mask, self.type_color);
    }
}

// Text is shaped by hayro, including font resolution, glyph widths and
// positioning. The streamed subset only admits fill text. Other callbacks
// decline the entire attempt instead of returning a partially drawn page.
impl<'a> Device<'a> for Canvas {
    fn draw_glyph_run(&mut self, run: &GlyphRun<'_, 'a>, props: DrawProps<'a>, mode: &DrawMode) {
        self.declined |= props.soft_mask.is_some() || props.blend_mode != BlendMode::Normal;
        let transform = props.transform;

        let selector = crate::pdf::glyph::Selector::new(run);
        for positioned in run.glyphs() {
            let glyph_transform = positioned.transform();
            let glyph: &Glyph<'a> = positioned;

            let (Glyph::Outline(glyph), DrawMode::Fill(_)) = (glyph, mode) else {
                self.declined = true;
                continue;
            };
            let full = transform * glyph_transform;
            // Keep at most one drawing batch of glyph geometry, even on a
            // single page that switches among many embedded fonts.
            if self.outline_elements >= BATCH_ELEMENTS || self.outlines.len() >= 4096 {
                self.outlines.clear();
                self.outline_elements = 0;
            }
            let selected = selector.select(glyph);
            let outline = self.outlines.entry(selected.key()).or_insert_with(|| {
                let path = selected.outline();
                self.outline_elements += path.elements().len();
                Outline {
                    bbox: path.bounding_box(),
                    area: path.area().abs(),
                    path,
                }
            });
            if let Some(metrics) = &mut self.measuring {
                metrics.push(Metric {
                    bbox: outline.bbox,
                    area: outline.area,
                    advance: f64::from(glyph.advance_width().unwrap_or(0.)),
                });
            }
            let bbox = full.transform_rect_bbox(outline.bbox);
            let w = usize::from(self.ctx.width());
            let h = usize::from(self.ctx.height());
            if bbox.x1 <= 0. || bbox.y1 <= 0. || bbox.x0 >= w as f64 || bbox.y0 >= h as f64 {
                continue;
            }
            // A sub-pixel glyph is still ink. Scale its actual outline area by
            // the transform determinant and apportion it across touched pixels.
            if bbox.width().max(bbox.height()) < 0.5 && w * h <= 16 * 1024 * 1024 {
                let area = full.determinant().abs() * outline.area;
                self.deposit(bbox, area);
                continue;
            }
            let [r, g, b] = self.type_color;
            self.ctx.set_transform(full);
            self.ctx
                .set_paint(PaintType::Solid(AlphaColor::new([r, g, b, 1.])));
            self.ctx.set_fill_rule(Fill::NonZero);
            self.ctx.fill_path(&outline.path);
            let count = outline.path.elements().len();
            self.charge(count);
        }
    }

    fn draw_path(&mut self, _: &BezPath, _: DrawProps<'a>, _: &DrawMode) {
        self.declined = true;
    }
    fn draw_image(&mut self, _: Image<'a, '_>, _: ImageDrawProps<'a>) {
        self.declined = true;
    }
    fn push_clip_path(&mut self, clip: &ClipPath) {
        self.clip(
            clip.path.clone(),
            match clip.fill {
                FillRule::NonZero => Fill::NonZero,
                FillRule::EvenOdd => Fill::EvenOdd,
            },
        );
    }
    fn pop_clip(&mut self) {
        self.restore_clips(self.clips.len().saturating_sub(1));
    }
    fn push_transparency_group(
        &mut self,
        _: f32,
        _: Option<SoftMask<'a>>,
        _: BlendMode,
        _: bool,
        _: bool,
    ) {
        self.declined = true;
    }
    fn pop_transparency_group(&mut self) {
        self.declined = true;
    }
}
