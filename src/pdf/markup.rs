//! Screen markup for annotations whose author supplied geometry but no artwork.

use hayro::hayro_interpret::{
    interpret, ClipPath, Context, Device, FillRule, InterpreterCache, InterpreterSettings, RectExt,
};
use hayro::hayro_syntax::content::TypedIter;
use hayro::hayro_syntax::object::{dict::keys, Array, Dict, Name, Rect as PdfRect, Stream};
use hayro::hayro_syntax::page::{Page, Resources as PdfResources};
use hayro::vello_cpu::color::AlphaColor;
use hayro::vello_cpu::kurbo::{Affine, BezPath, Cap, Ellipse, Join, Point, Rect, Shape, Stroke};
use hayro::vello_cpu::peniko::{BlendMode, Compose, Mix};
use hayro::vello_cpu::{PaintType, Pixmap, RenderContext, RenderSettings, Resources};

use crate::Raster;
pub(super) mod border;
mod icons;
mod lines;
mod stamp;
use border::Border;

const MAX_POINTS: usize = 65536;
const MAX_TILE_PIXELS: usize = 2 * 1024 * 1024;
type Rgb = [f32; 3];

pub(super) fn write_path(out: &mut String, path: &BezPath) -> Option<()> {
    use hayro::kurbo::PathEl;
    use std::fmt::Write;

    let mut prev = Point::ZERO;
    for e in path.iter() {
        match e {
            PathEl::MoveTo(p) => write!(out, "{} {} m ", p.x, p.y),
            PathEl::LineTo(p) => write!(out, "{} {} l ", p.x, p.y),
            PathEl::CurveTo(a, b, c) => {
                write!(out, "{} {} {} {} {} {} c ", a.x, a.y, b.x, b.y, c.x, c.y)
            }
            PathEl::ClosePath => write!(out, "h "),
            PathEl::QuadTo(ctrl, end) => {
                let a = prev.lerp(ctrl, 2. / 3.);
                let b = end.lerp(ctrl, 2. / 3.);
                write!(
                    out,
                    "{} {} {} {} {} {} c ",
                    a.x, a.y, b.x, b.y, end.x, end.y
                )
            }
        }
        .ok()?;
        if let Some(end) = e.end_point() {
            prev = end;
        }
    }
    Some(())
}

pub(super) fn is_markup(a: &Dict<'_>) -> bool {
    super::fields::is_variable(a)
        || (a.get::<Name<'_>>(keys::SUBTYPE).as_deref() == Some(b"Link")
            && Border::read(a).width > 0.)
        || matches!(
            a.get::<Name<'_>>(keys::SUBTYPE).as_deref(),
            Some(
                b"Highlight"
                    | b"Text"
                    | b"FileAttachment"
                    | b"Sound"
                    | b"Caret"
                    | b"Stamp"
                    | b"Underline"
                    | b"StrikeOut"
                    | b"Squiggly"
                    | b"Ink"
                    | b"Line"
                    | b"Square"
                    | b"Circle"
                    | b"Polygon"
                    | b"PolyLine"
            )
        )
}

pub(crate) fn has_markup(page: &Page<'_>) -> bool {
    super::annotations::visible(page).any(|a| is_markup(&a.dict))
}

pub(super) fn has_caption(dict: &Dict<'_>) -> bool {
    dict.get::<bool>(b"Cap") == Some(true)
        && dict.get::<Name<'_>>(keys::SUBTYPE).as_deref() == Some(b"Line")
        && (dict.contains_key(keys::CONTENTS) || dict.contains_key(b"RC"))
}

enum Appearance<'a> {
    Embedded(Stream<'a>, Rect),
    Variable(Dict<'a>, Rect, f32),
    Generated(Mark, Rect, f32, Option<Box<(Dict<'a>, Rect)>>),
}

/// Keep the author's appearance (including a deliberately empty state)
/// whenever one is present. Never reveal optional content unconditionally.
fn visit<'a>(
    page: &Page<'a>,
    base: Affine,
    viewport: Rect,
    embedded: bool,
    mut paint: impl FnMut(Affine, Appearance<'a>) -> Option<()>,
) -> Option<()> {
    let mut pixels_left = 16_000_000 + 4 * viewport.area() as u64;
    let mut elements_left = 1_000_000;
    let mut marks_left = 4096;
    let unit = f64::from(super::user_unit(page));
    for item in super::annotations::visible(page) {
        let base = item.transform(base, unit);
        let annot = item.dict;
        let rect = item.rect;
        if item.has_appearance {
            if embedded {
                if let Some(stream) = item.appearance {
                    paint(base, Appearance::Embedded(stream, rect))?;
                }
            }
            continue;
        }
        if elements_left == 0 || marks_left == 0 {
            continue;
        }
        marks_left -= 1;
        let opacity = annot.get::<f32>(b"CA").unwrap_or(1.).clamp(0., 1.);
        if opacity == 0. {
            continue;
        }
        if super::fields::is_variable(&annot) {
            let bounds = base.transform_rect_bbox(rect);
            if embedded
                && bounds.is_finite()
                && bounds.width().max(bounds.height()) <= 1e6
                && bounds.intersect(viewport).area() > 0.
            {
                paint(base, Appearance::Variable(annot, rect, opacity))?;
            }
            continue;
        }
        let Some(mut mark) = Mark::read(&annot, rect, unit) else {
            continue;
        };
        let mut padded = mark.path.bounding_box().inflate(mark.width, mark.width);
        let mut elements = mark.path.elements().len();
        for (path, _) in &mark.panels {
            padded = padded.union(path.bounding_box());
            elements += path.elements().len();
        }
        for ending in &mark.endings {
            // Include the miter at the tip of an arrow in the raster patch.
            let pad = 2. * mark.width;
            padded = padded.union(ending.path.bounding_box().inflate(pad, pad));
            elements += ending.path.elements().len();
        }
        let caption = if embedded && has_caption(&annot) {
            padded = padded.union(rect);
            Some(Box::new((annot, rect)))
        } else {
            None
        };
        let rect = base.transform_rect_bbox(padded);
        // Bound stroke tessellation before handing coordinates to Vello.
        if !rect.is_finite() || rect.width().max(rect.height()) > 1e6 {
            continue;
        }
        let bounds = rect.expand().intersect(viewport);
        let (w, h) = (bounds.width() as usize, bounds.height() as usize);
        if w == 0 || h == 0 {
            continue;
        }
        let steps = mark.prepare_dashes(base);
        let elements = elements
            .saturating_add(steps)
            .saturating_mul(h.div_ceil(MAX_TILE_PIXELS / w));
        let pixels = (w * h) as u64;
        if elements > elements_left || pixels > pixels_left {
            elements_left = 0;
            continue;
        }
        elements_left -= elements;
        pixels_left -= pixels;
        paint(base, Appearance::Generated(mark, bounds, opacity, caption))?;
    }
    Some(())
}

pub(crate) fn draw(page: &Page<'_>, base: Affine, raster: &mut Raster) {
    let viewport = Rect::new(0., 0., raster.width as f64, raster.height as f64);
    visit(page, base, viewport, false, |base, appearance| {
        let Appearance::Generated(mark, bounds, opacity, _) = appearance else {
            return None;
        };
        let (w, h) = (bounds.width() as usize, bounds.height() as usize);
        let rows = MAX_TILE_PIXELS / w;
        for start in (0..h).step_by(rows) {
            let x = bounds.x0 as usize;
            let y = bounds.y0 as usize + start;
            let patch = mark.paint(base, x, y, w as u16, (h - start).min(rows) as u16);
            let stride = raster.width as usize * 4;
            for (source, row) in patch
                .data()
                .chunks_exact(w)
                .zip(raster.rgba[y * stride..].chunks_exact_mut(stride))
            {
                for (s, dst) in source.iter().zip(row[x * 4..].chunks_exact_mut(4)) {
                    if s.a == 0 {
                        continue;
                    }
                    // One constant opacity for the whole annotation, even
                    // where two pen strokes cross. A marker tints the paper
                    // but must leave black ink black.
                    for (d, src) in dst.iter_mut().zip([s.r, s.g, s.b]) {
                        let old = f32::from(*d);
                        let foreground = if mark.multiply { old / 255. } else { 1. };
                        let delta = f32::from(src) * foreground - f32::from(s.a) * old / 255.;
                        *d = (old + opacity * delta).round() as u8;
                    }
                }
            }
        }
        Some(())
    });
}

/// Generated geometry paints into a raster device's active canvas. Text
/// extraction only needs the PDF operations. A device can also install
/// the appearance's resource scope for its images during interpretation.
pub(crate) trait AppearanceDevice<'a>: Device<'a> + Sized {
    fn canvas(&mut self) -> Option<&mut RenderContext> {
        None
    }

    fn draw_appearance(
        &mut self,
        data: &[u8],
        resources: &PdfResources<'a>,
        context: &mut Context<'a>,
    ) {
        interpret(TypedIter::new(data), resources, context, self);
    }
}

/// Interleave generated marks and standard appearance forms. Generated
/// geometry is painted directly, so the transparency device's accounting
/// for PDF operations remains in sync. Field text uses the same device.
pub(crate) fn draw_ordered<'a, D: AppearanceDevice<'a>>(
    page: &Page<'a>,
    base: Affine,
    viewport: Rect,
    cache: &InterpreterCache<'a>,
    settings: &InterpreterSettings,
    device: &mut D,
) -> Option<()> {
    let mut fields = None;
    visit(page, base, viewport, true, |base, appearance| {
        match appearance {
            Appearance::Variable(dict, rect, opacity) => {
                fields
                    .get_or_insert_with(|| super::fields::Renderer::new(page, viewport, cache))
                    .draw(&dict, rect, base, opacity, device, settings);
            }
            Appearance::Generated(mut mark, _, opacity, caption) => {
                let label = caption.and_then(|pair| {
                    let (dict, rect) = *pair;
                    let renderer = fields
                        .get_or_insert_with(|| super::fields::Renderer::new(page, viewport, cache));
                    let text = mark.caption(&dict, rect, base, renderer, settings)?;
                    Some((renderer, text))
                });
                let state = device.canvas().map(|ctx| {
                    let state = ctx.take_current_state();
                    let mix = if mark.multiply {
                        Mix::Multiply
                    } else {
                        Mix::Normal
                    };
                    ctx.push_layer(
                        None,
                        Some(BlendMode::new(mix, Compose::SrcOver)),
                        Some(opacity),
                        None,
                        None,
                    );
                    mark.paint_into(ctx, base);
                    state
                });
                // Keep text and strokes in the same opacity layer.
                if let Some((renderer, text)) = label {
                    renderer.paint_caption(text, device, settings);
                }
                if let Some(state) = state {
                    let ctx = device.canvas()?;
                    ctx.pop_layer();
                    ctx.restore_state(state);
                }
            }
            Appearance::Embedded(stream, rect) => {
                let dict = stream.dict();
                let group = dict.get::<Dict<'_>>(keys::GROUP);
                let Some(bbox) = dict.get::<PdfRect>(keys::BBOX).map(|r| r.to_kurbo()) else {
                    return Some(());
                };
                let matrix = Affine::new(
                    dict.get::<[f64; 6]>(keys::MATRIX)
                        .unwrap_or(Affine::IDENTITY.as_coeffs()),
                );
                // Map the bounding box *after* the form's own matrix into
                // the annotation rectangle, clipping to the original box.
                let src = matrix.transform_rect_bbox(bbox);
                if src.is_zero_area() || rect.is_zero_area() {
                    return Some(());
                }
                let ctm = base
                    * Affine::translate(rect.origin().to_vec2())
                    * Affine::scale_non_uniform(
                        rect.width() / src.width(),
                        rect.height() / src.height(),
                    )
                    * Affine::translate(-src.origin().to_vec2())
                    * matrix;
                if !ctm.is_finite() {
                    return None;
                }
                let resources = dict.get::<Dict<'_>>(keys::RESOURCES).map(PdfResources::new);
                let data = stream.decoded_data().ok()?;
                let mut ctx = Context::new(ctm, viewport, cache, page.xref(), settings.clone());
                if let Some(g) = &group {
                    device.push_transparency_group(
                        1.,
                        None,
                        hayro::hayro_interpret::BlendMode::Normal,
                        g.get::<bool>(keys::I).unwrap_or(false),
                        g.get::<bool>(keys::K).unwrap_or(false),
                    );
                }
                device.push_clip_path(&ClipPath {
                    path: ctm * bbox.to_path(0.1),
                    fill: FillRule::NonZero,
                });
                device.draw_appearance(
                    &data,
                    resources.as_ref().unwrap_or(page.resources()),
                    &mut ctx,
                );
                device.pop_clip();
                if group.is_some() {
                    device.pop_transparency_group();
                }
            }
        }
        Some(())
    })
}

pub(super) fn color(annot: &Dict<'_>, key: &[u8], default: Option<Rgb>) -> Option<Rgb> {
    let Some(array) = annot.get::<Array<'_>>(key) else {
        return default;
    };
    let values: Vec<f64> = array.iter().take(5).collect();
    crate::pdf_fast::device_components_to_rgb(&values).map(|c| c.map(|v| v.clamp(0., 1.) as f32))
}

/// ISO 32000-1 Tables 174 and 177, ISO 32000-2 Tables 177 and 180.
/// /RD lists edge differences in default user space. Top is the edge
/// with the greater y coordinate, before the page transform is applied.
pub(super) fn inner_rect(annot: &Dict<'_>, rect: Rect) -> Rect {
    let [left, top, right, bottom] = annot.get::<[f64; 4]>(b"RD").unwrap_or_default();
    Rect::new(
        rect.x0 + left.max(0.),
        rect.y0 + bottom.max(0.),
        rect.x1 - right.max(0.),
        rect.y1 - top.max(0.),
    )
}

struct Mark {
    path: BezPath,
    endings: Vec<lines::Ending>,
    panels: Vec<(BezPath, Rgb)>,
    width: f64,
    stroke: Option<Rgb>,
    fill: Option<Rgb>,
    multiply: bool,
    dashes: Vec<f64>,
    stroke_alpha: f32,
    rectangular: bool,
}

impl Mark {
    fn read(annot: &Dict<'_>, rect: Rect, unit: f64) -> Option<Self> {
        let name = annot.get::<Name<'_>>(keys::SUBTYPE)?;
        let kind = name.as_ref();
        if matches!(kind, b"Text" | b"FileAttachment" | b"Sound") {
            return Self::icon(annot, kind, rect, unit);
        }
        let highlight = kind == b"Highlight";
        let default = if highlight { [1., 1., 0.] } else { [0.; 3] };
        let ink = color(annot, b"C", Some(default));
        let border = Border::read(annot);
        let mut mark = Mark {
            path: BezPath::new(),
            width: border.width,
            endings: Vec::new(),
            panels: Vec::new(),
            rectangular: matches!(kind, b"Link" | b"Square"),
            dashes: Vec::new(),
            stroke_alpha: 1.,
            stroke: ink,
            fill: None,
            multiply: highlight,
        };
        match kind {
            b"Highlight" | b"Underline" | b"StrikeOut" | b"Squiggly" => {
                let quads = annot.get::<Array<'_>>(b"QuadPoints")?;
                mark.path = markup_quads(kind, &quads)?;
                mark.stroke = None;
                mark.width = 0.;
                mark.fill = ink;
            }
            b"Link" => {
                if ink.is_none()
                    || mark.width <= 0.
                    || rect.width().min(rect.height()) <= mark.width
                {
                    return None;
                }
                mark.path = border.link(annot, rect);
                if let Some(bands) = border.bevel(rect, None) {
                    mark.panels.extend(bands);
                }
            }
            b"Square" | b"Circle" => {
                let inset = if ink.is_some() { mark.width / 2. } else { 0. };
                let outer = inner_rect(annot, rect);
                let shape = outer.inset(-inset);
                if !shape.is_finite() || shape.width() <= 0. || shape.height() <= 0. {
                    return None;
                }
                mark.fill = color(annot, b"IC", None);
                mark.path = if kind == b"Square" {
                    if border.underlined() {
                        if let Some(rgb) = mark.fill.take() {
                            mark.panels.push((outer.to_path(0.1), rgb));
                        }
                    } else if ink.is_some() {
                        if let Some(bands) = border.bevel(outer, mark.fill) {
                            mark.panels.extend(bands);
                        }
                    }
                    border.rectangle(shape)
                } else {
                    let tolerance = (shape.width().max(shape.height()) * 1e-6).max(1e-3);
                    Ellipse::from_rect(shape).to_path(tolerance)
                };
            }
            b"Stamp" | b"Caret" => {
                mark.path = if kind == b"Stamp" {
                    stamp::path(annot, rect)?
                } else {
                    icons::caret(annot, rect, unit)?
                };
                mark.width = 0.;
                mark.fill = ink;
            }
            b"Line" => mark.line(annot)?,
            b"Ink" => {
                let lines = annot.get::<Array<'_>>(b"InkList")?;
                for line in lines.iter::<Array<'_>>().take(MAX_POINTS) {
                    polyline(&mut mark.path, &line)?;
                }
            }
            b"Polygon" | b"PolyLine" => {
                mark.path = lines::polygon_path(annot)?;
                if kind == b"Polygon" {
                    mark.path.close_path();
                    mark.fill = color(annot, b"IC", None);
                } else {
                    mark.add_endings(annot);
                }
            }
            _ => return None,
        }
        if mark.width <= 0. {
            mark.stroke = None;
        } else if mark.stroke.is_some() {
            mark.dashes = border.dashes;
        }
        (mark.path.is_finite()
            && !mark.path.is_empty()
            && (mark.stroke.is_some()
                || mark.fill.is_some()
                || !mark.endings.is_empty()
                || !mark.panels.is_empty()
                || has_caption(annot)))
        .then_some(mark)
    }

    fn prepare_dashes(&mut self, base: Affine) -> usize {
        if self.dashes.is_empty() {
            return 0;
        }
        let scale = crate::pdf_fast::max_scale_factor(base);
        if let Some(duty) = crate::pdf_fast::subpixel_dash_alpha(&self.dashes, scale) {
            self.stroke_alpha = duty as f32;
            self.dashes.clear();
            return 0;
        }
        crate::pdf_fast::dash_steps(&self.path, &self.dashes)
    }

    fn paint(&self, base: Affine, x: usize, y: usize, w: u16, h: u16) -> Pixmap {
        let mut ctx = RenderContext::new_with(
            w,
            h,
            RenderSettings {
                num_threads: 0,
                ..Default::default()
            },
        );
        self.paint_into(
            &mut ctx,
            Affine::translate((-(x as f64), -(y as f64))) * base,
        );
        let mut pix = Pixmap::new(w, h);
        ctx.flush();
        ctx.render(&mut pix, &mut Resources::new());
        pix
    }

    fn paint_into(&self, ctx: &mut RenderContext, base: Affine) {
        ctx.set_transform(base);
        if let Some([r, g, b]) = self.fill {
            ctx.set_paint(PaintType::Solid(AlphaColor::new([r, g, b, 1.])));
            ctx.fill_path(&self.path);
        }
        for (path, [r, g, b]) in &self.panels {
            ctx.set_paint(PaintType::Solid(AlphaColor::new([*r, *g, *b, 1.])));
            ctx.fill_path(path);
        }
        if let Some([r, g, b]) = self.stroke {
            ctx.set_paint(PaintType::Solid(AlphaColor::new([
                r,
                g,
                b,
                self.stroke_alpha,
            ])));
            let join = if self.rectangular {
                Join::Miter
            } else {
                Join::Round
            };
            let stroke = Stroke::new(self.width).with_join(join);
            let stroke = if self.dashes.is_empty() {
                stroke.with_caps(if self.rectangular {
                    Cap::Butt
                } else {
                    Cap::Round
                })
            } else {
                stroke
                    .with_caps(Cap::Butt)
                    .with_dashes(0., self.dashes.iter().copied())
            };
            ctx.set_stroke(stroke);
            ctx.stroke_path(&self.path);
        }
        for ending in &self.endings {
            if let Some([r, g, b]) = ending.fill {
                ctx.set_paint(PaintType::Solid(AlphaColor::new([r, g, b, 1.])));
                ctx.fill_path(&ending.path);
            }
            if let Some([r, g, b]) = self.stroke {
                ctx.set_paint(PaintType::Solid(AlphaColor::new([r, g, b, 1.])));
                ctx.set_stroke(
                    Stroke::new(self.width)
                        .with_caps(Cap::Butt)
                        .with_join(Join::Miter),
                );
                ctx.stroke_path(&ending.path);
            }
        }
    }
}

fn polyline(path: &mut BezPath, line: &Array<'_>) -> Option<()> {
    let mut numbers = line.iter::<f64>();
    let mut start = true;
    while let Some(x) = numbers.next() {
        let y = numbers.next()?;
        if path.elements().len() >= MAX_POINTS {
            return None;
        }
        if start {
            path.move_to((x, y));
            start = false;
        } else {
            path.line_to((x, y));
        }
    }
    Some(())
}

fn markup_quads(kind: &[u8], array: &Array<'_>) -> Option<BezPath> {
    let mut numbers = array.iter::<f64>().take(MAX_POINTS * 2);
    let mut path = BezPath::new();
    while let Some(x) = numbers.next() {
        let a = Point::new(x, numbers.next()?);
        let b = Point::new(numbers.next()?, numbers.next()?);
        let c = Point::new(numbers.next()?, numbers.next()?);
        let d = Point::new(numbers.next()?, numbers.next()?);
        // PDF describes the four corners counter-clockwise. Many writers
        // instead give the top pair followed by the bottom pair, both in
        // reading order. Work in the text's own axes, including vertical text.
        let (c, d) = if (b - a).dot(d - c) < 0. {
            (d, c)
        } else {
            (c, d)
        };
        let (tl, tr, bl, br) = if (b - a).cross(c - a) > 0. {
            (c, d, a, b)
        } else {
            (a, b, c, d)
        };
        let rise = tl - bl;
        let height = rise.hypot();
        if height <= 0. || br == bl {
            continue;
        }
        if path.elements().len() >= MAX_POINTS {
            return None;
        }
        if kind == b"Squiggly" {
            let n = (bl.distance(br) * 6. / height).ceil().max(2.) as usize;
            if n > (MAX_POINTS - path.elements().len()) / 2 {
                return None;
            }
            let wave = |i: usize| {
                let bottom = bl.lerp(br, i as f64 / n as f64);
                bottom + rise * if i.is_multiple_of(2) { 0.02 } else { 0.16 }
            };
            path.move_to(wave(0));
            for i in 1..=n {
                path.line_to(wave(i));
            }
            for i in (0..=n).rev() {
                path.line_to(wave(i) + rise * 0.065);
            }
        } else {
            let (lo, hi) = match kind {
                b"Highlight" => (0., 1.),
                b"StrikeOut" => (0.465, 0.535),
                _ => (0.04, 0.11),
            };
            path.move_to(bl.lerp(tl, lo));
            path.line_to(br.lerp(tr, lo));
            path.line_to(br.lerp(tr, hi));
            path.line_to(bl.lerp(tl, hi));
        }
        path.close_path();
    }
    Some(path)
}

#[cfg(test)]
mod tests {
    mod borders;
    mod icons;
    mod lines;

    use crate::pdf_fast::test_pdf::{document, stream};
    use crate::{FastPdf, Raster};

    fn draw(entries: &str, content: &str, annots: &[&str], side: u32) -> Raster {
        let refs = (0..annots.len())
            .map(|i| format!("{} 0 R ", i + 5))
            .collect::<String>();
        let mut objects = vec![
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 120] /Resources << >> \
                     /Annots [{refs}] /Contents 4 0 R {entries} >>"
            ),
            stream("", content),
        ];
        objects.extend(annots.iter().map(|s| s.to_string()));
        FastPdf::open(document(&objects))
            .unwrap()
            .render_fit(0, side)
            .unwrap()
    }

    fn pixel(r: &Raster, x: usize, y: usize) -> &[u8] {
        let at = (y * r.width as usize + x) * 4;
        &r.rgba[at..at + 4]
    }

    #[test]
    fn asymmetric_insets_apply_to_the_same_edges_before_page_rotation() {
        for details in [
            "/Subtype /Square /IC [1 0 0]",
            "/Subtype /Circle /IC [1 0 0]",
            "/Subtype /FreeText /Contents (Label) /DA (/Helvetica 10 Tf 0 g)",
        ] {
            for rotation in ["", "/Rotate 90"] {
                let render = |bounds: &str| {
                    let annot =
                        format!("<< /Type /Annot {details} {bounds} /C [1 0 0] /BS << /W 0 >> >>");
                    draw(rotation, "", &[&annot], 120)
                };
                let inset = render("/Rect [10 10 110 110] /RD [14 30 31 5]");
                let explicit = render("/Rect [24 15 79 80]");
                assert!(inset.rgba == explicit.rgba, "{details} {rotation}");
                if rotation.is_empty() {
                    assert_eq!(pixel(&inset, 50, 25), [255; 4]);
                    assert_eq!(pixel(&inset, 50, 95), [255, 0, 0, 255]);
                }
            }
        }
    }

    #[test]
    fn marker_multiplies_with_the_underlying_ink_in_both_quad_orders() {
        let r = draw(
            "",
            "0 0 0 rg 45 10 10 100 re f",
            &[
                "<< /Subtype /Highlight /Rect [8 10 98 105] /C [1 1 0] /CA 0.5 \
             /QuadPoints [10 100 95 100 10 80 95 80  10 30 95 30 95 50 10 50] >>",
            ],
            120,
        );
        for y in [30, 80] {
            assert!(matches!(pixel(&r, 30, y), [255, 255, 126..=129, 255]));
            assert_eq!(pixel(&r, 50, y), [0, 0, 0, 255]);
        }
        assert_eq!(pixel(&r, 30, 60), [255; 4]);
    }

    #[test]
    fn pen_strokes_keep_their_position_across_rotation_and_crop() {
        let r = draw("/Rotate 90 /CropBox [10 20 90 80]", "", &[
            "<< /Subtype /Ink /Rect [80 65 20 35] /C [0 0 1] /BS << /W 6 >> \
             /InkList [[20 40 60 40 60 55] [20 60 35 60]] >>",
            "<< /Subtype /Line /Rect [68 25 72 75] /C [1 0 0] /L [70 25 70 75] /Border [0 0 4] >>",
        ],160);
        assert_eq!((r.width, r.height), (120, 160));
        assert_eq!(pixel(&r, 40, 60), [0, 0, 255, 255]);
        assert_eq!(pixel(&r, 80, 35), [0, 0, 255, 255]);
        assert_eq!(pixel(&r, 70, 120), [255, 0, 0, 255]);
        assert_eq!(pixel(&r, 70, 60), [255; 4]);
    }

    #[test]
    fn a_fixed_size_transparency_group_composites_against_the_page() {
        let r = draw(
            "",
            ".8 .6 .4 rg 0 0 120 120 re f",
            &[
                "<< /Subtype /Stamp /F 8 /Rect [10 20 50 60] /AP << /N 6 0 R >> >>",
                &stream(
                    "/Subtype /Form /BBox [0 0 40 40] /Group << /S /Transparency >> \
                     /Resources << /ExtGState << /Mul << /BM /Multiply >> >> >>",
                    "/Mul gs .4 1 .6 rg 0 0 40 40 re f",
                ),
            ],
            240,
        );
        assert!(matches!(
            pixel(&r, 40, 140),
            [80..=84, 151..=155, 59..=63, 255]
        ));
        assert_eq!(pixel(&r, 80, 140), [204, 153, 102, 255]);
    }

    #[test]
    fn fixed_upright_stamps_keep_their_flags_with_blending_or_gradients() {
        for (resources, ops, gradient) in [
            (
                "/ExtGState << /M << /BM /Multiply >> >>",
                "/M gs .4 1 .6 rg 0 0 20 15 re f",
                false,
            ),
            (
                "/Shading << /Shade << /ShadingType 2 /ColorSpace /DeviceRGB \
              /Coords [0 0 20 0] /Function << /FunctionType 2 /Domain [0 1] \
              /C0 [1 0 0] /C1 [0 0 1] /N 1 >> >> >>",
                "/Shade sh",
                true,
            ),
        ] {
            let r = draw(
                "/UserUnit 2 /Rotate 90",
                ".8 .6 .4 rg 0 0 120 120 re f",
                &[
                    "<< /Subtype /Stamp /F 24 /Rect [30 30 50 45] /AP << /N 6 0 R >> >>",
                    &stream(
                        &format!("/Subtype /Form /BBox [0 0 20 15] /Resources << {resources} >>"),
                        ops,
                    ),
                ],
                360,
            );
            // The anchor (30,45) rotates to (135,90). The appearance
            // itself stays upright and occupies 40 by 30 physical points.
            let center = pixel(&r, 155, 105);
            if gradient {
                assert!(
                    matches!(center, [116..=139, 0, 116..=139, 255]),
                    "{center:?}"
                );
            } else {
                assert!(
                    matches!(center, [80..=84, 151..=155, 59..=63, 255]),
                    "{center:?}"
                );
            }
            for (x, y) in [(134, 105), (176, 105), (150, 121), (150, 89)] {
                assert_eq!(pixel(&r, x, y), [204, 153, 102, 255]);
            }
        }
    }

    #[test]
    fn visibility_is_preserved_when_page_art_requires_the_general_renderer() {
        let pdf = document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources \
                 << /Shading << /Fade 5 0 R >> >> /Annots [6 0 R] /Contents 4 0 R >>"
                .into(),
            stream("", "/Fade sh"),
            "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 100 0] \
                /Function << /FunctionType 2 /Domain [0 1] /C0 [0 1 0] /C1 [0 0 1] /N 1 >> >>"
                .into(),
            "<< /Subtype /Private /F 1 /Rect [10 10 90 90] /AP << /N 7 0 R >> >>".into(),
            stream("/Subtype /Form /BBox [0 0 1 1]", "1 0 0 rg 0 0 1 1 re f"),
        ]);
        let r = FastPdf::open(pdf).unwrap().render_fit(0, 200).unwrap();
        let center = pixel(&r, 100, 100);
        assert!(
            center[0] < 5 && center[1] > 90 && center[2] > 90,
            "{center:?}"
        );
    }

    #[test]
    fn standard_note_icons_stay_upright_at_a_fixed_size() {
        let mut icons = std::collections::HashSet::new();
        for name in [
            "Note",
            "Comment",
            "Key",
            "Help",
            "Insert",
            "Paragraph",
            "NewParagraph",
        ] {
            let annotation=format!("<< /Subtype /Text /Rect [20 10 40 30] /Name /{name} /C [1 0.9 0] /Contents (Review) >>");
            let plain = draw("", "", &[&annotation], 120);
            let turned = draw("/Rotate 90", "", &[&annotation], 240);
            let mut pixels = Vec::new();
            for y in 0..20 {
                for x in 0..20 {
                    let p = pixel(&plain, 20 + x, 90 + y);
                    assert_eq!(p, pixel(&turned, 60 + x, 40 + y), "{name}");
                    pixels.extend_from_slice(p);
                }
            }
            assert!(
                pixels.chunks_exact(4).filter(|p| p[2] < 230).count() >= 25,
                "{name}"
            );
            assert!(icons.insert(pixels), "{name} icon was duplicated");
            assert_eq!(pixel(&turned, 84, 56), [255; 4]);
        }
    }

    #[test]
    fn a_large_note_rectangle_still_gets_an_icon_at_its_upper_left() {
        // Some authors use the bounds of the reviewed artwork as the
        // annotation rectangle. The viewer-supplied icon must not hide it.
        for (entries, side) in [("", 120), ("/UserUnit 12", 240)] {
            let r = draw(
                entries,
                "0 .5 1 rg 0 0 120 120 re f",
                &["<< /Subtype /Text /Rect [0 0 120 120] /Contents (Check the map) >>"],
                side,
            );
            assert!(pixel(&r, 8, 8)[0] > 200);
            assert_eq!(pixel(&r, 40, 40), [0, 128, 255, 255]);
            assert_eq!(pixel(&r, 100, 100), [0, 128, 255, 255]);
        }
    }

    #[test]
    fn fixed_size_stamps_and_sticky_notes_keep_their_screen_anchor() {
        // Only the stamp rotates with the page. A Text annotation behaves
        // as if both NoZoom and NoRotate were set, including custom artwork.
        let r = draw(
            "/Rotate 90",
            "",
            &[
                "<< /Subtype /Stamp /Rect [20 10 30 30] /F 8 /AP << /N 7 0 R >> >>",
                "<< /Subtype /Text /Rect [70 40 80 60] /AP << /N 7 0 R >> >>",
                &stream(
                    "/Subtype /Form /BBox [0 0 10 20]",
                    "1 0 0 rg 0 0 10 20 re f",
                ),
            ],
            240,
        );
        assert_eq!(pixel(&r, 43, 45), [255, 0, 0, 255]);
        assert_eq!(pixel(&r, 35, 45), [255; 4]);
        assert_eq!(pixel(&r, 50, 55), [255; 4]);
        assert_eq!(pixel(&r, 125, 155), [255, 0, 0, 255]);
        assert_eq!(pixel(&r, 110, 145), [255; 4]);
    }

    #[test]
    fn invisible_flag_suppresses_unknown_annotations_only() {
        let r = draw(
            "",
            "",
            &[
                "<< /Subtype /Stamp /F 1 /Rect [10 20 40 60] /AP << /N 7 0 R >> >>",
                "<< /Subtype /PrivateTag /F 1 /Rect [60 20 90 60] /AP << /N 7 0 R >> >>",
                &stream("/Subtype /Form /BBox [0 0 30 40]", "0 g 0 0 30 40 re f"),
            ],
            120,
        );
        assert_eq!(pixel(&r, 25, 80), [0, 0, 0, 255]);
        assert_eq!(pixel(&r, 75, 80), [255; 4]);
    }

    #[test]
    fn annotation_layers_cover_forms_generated_geometry_and_visibility_expressions() {
        let pdf = document(&[
            "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [5 0 R 6 0 R] \
                /D << /BaseState /OFF /ON [5 0 R] >> >> >>"
                .into(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 120] /Resources << >> \
                 /Annots [7 0 R 8 0 R 9 0 R 10 0 R 11 0 R 12 0 R] /Contents 4 0 R >>"
                .into(),
            stream("", ""),
            "<< /Type /OCG /Name (Shown) >>".into(),
            "<< /Type /OCG /Name (Hidden) >>".into(),
            "<< /Subtype /Square /Rect [5 10 15 90] /IC [1 0 0] /OC 5 0 R >>".into(),
            "<< /Subtype /Square /Rect [25 10 35 90] /IC [1 0 0] /OC 6 0 R >>".into(),
            "<< /Subtype /Widget /Rect [45 10 55 90] /OC 6 0 R /AP << /N 13 0 R >> >>".into(),
            "<< /Subtype /Stamp /Rect [65 10 75 90] /AP << /N 13 0 R >> \
                /OC << /Type /OCMD /OCGs [5 0 R 6 0 R] /P /AllOn \
                       /VE [/And 5 0 R [/Not 6 0 R]] >> >>"
                .into(),
            "<< /Subtype /Stamp /Rect [85 10 95 90] /AP << /N 13 0 R >> \
                /OC << /Type /OCMD /OCGs [5 0 R 6 0 R] /P /AllOn >> >>"
                .into(),
            "<< /Subtype /Stamp /Rect [105 10 115 90] /AP << /N 13 0 R >> \
                /OC << /Type /OCMD /OCGs 6 0 R /P /AnyOff >> >>"
                .into(),
            stream("/Subtype /Form /BBox [0 0 1 1]", "0 0 1 rg 0 0 1 1 re f"),
        ]);
        let r = FastPdf::open(pdf.clone())
            .unwrap()
            .render_fit(0, 120)
            .unwrap();
        assert_eq!(pixel(&r, 10, 60), [255, 0, 0, 255]);
        for x in [30, 50, 90] {
            assert_eq!(pixel(&r, x, 60), [255; 4], "x={x}");
        }
        for x in [70, 110] {
            assert_eq!(pixel(&r, x, 60), [0, 0, 255, 255], "x={x}");
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut streamed = crate::StreamingPdf::from_bytes(pdf).unwrap();
            assert_eq!(r.rgba, streamed.render_fit(0, 120).unwrap().rgba);
        }
    }

    #[test]
    fn upright_appearances_keep_their_top_left_anchor_on_a_rotated_crop() {
        for (rotation, x, y) in [(90, 40, 30), (180, 60, 40), (270, 40, 60)] {
            // The page-space anchor (40, 60) stays fixed. The stamp's
            // own matrix still flips the asymmetric artwork left to right.
            let r = draw(
                &format!("/Rotate {rotation} /CropBox [10 20 100 100]"),
                "",
                &[
                    "<< /Subtype /Stamp /Rect [40 40 50 60] /F 20 /AP << /N 6 0 R >> >>",
                    &stream(
                        "/Subtype /Form /BBox [-2 0 3 10] /Matrix [-1 0 0 1 7 3]",
                        "0 0 1 rg -10 -10 20 30 re f 1 0 0 rg -2 8 2 2 re f",
                    ),
                ],
                180,
            );
            let (x, y) = (2 * x, 2 * y);
            assert_eq!(pixel(&r, x + 16, y + 4), [255, 0, 0, 255], "{rotation}");
            assert_eq!(pixel(&r, x + 4, y + 4), [0, 0, 255, 255]);
            assert_eq!(pixel(&r, x + 10, y + 38), [0, 0, 255, 255]);
            assert_eq!(pixel(&r, x - 2, y + 5), [255; 4]);
            assert_eq!(pixel(&r, x + 22, y + 5), [255; 4]);
        }
    }

    #[test]
    fn upright_markup_without_an_appearance_respects_the_same_flag() {
        let r = draw(
            "/Rotate 270",
            "",
            &["<< /Subtype /Square /Rect [60 30 70 60] /F 16 /C [] /IC [0 0 1] >>"],
            120,
        );
        assert_eq!(pixel(&r, 65, 85), [0, 0, 255, 255]);
        assert_eq!(pixel(&r, 85, 55), [255; 4]);
    }

    #[test]
    fn generated_and_embedded_appearances_paint_in_document_order() {
        let r = draw(
            "",
            "",
            &[
                "<< /Subtype /Square /Rect [10 10 110 110] /IC [1 0 0] /C [] >>",
                "<< /Subtype /Widget /Rect [20 20 100 100] /AS /Checked \
                 /AP << /N << /Checked 8 0 R >> >> >>",
                "<< /Subtype /Highlight /Rect [30 30 90 90] /C [1 1 0] /CA 0.5 \
                 /QuadPoints [30 90 90 90 30 30 90 30] >>",
                &stream(
                    "/Subtype /Form /BBox [0 0 10 10]",
                    "0 0 1 rg 0 0 10 10 re f",
                ),
            ],
            120,
        );
        assert_eq!(pixel(&r, 15, 60), [255, 0, 0, 255]);
        assert_eq!(pixel(&r, 25, 60), [0, 0, 255, 255]);
        assert!(matches!(pixel(&r, 60, 60), [0, 0, 126..=129, 255]));
    }

    #[test]
    fn null_appearance_is_absent_but_empty_appearance_states_stay_blank() {
        for ap in ["", "/AP null", "/AP 7 0 R", "/AP << /N << >> >>"] {
            let data = document(&[
                "<< /Type /Catalog /Pages 2 0 R >>".into(),
                "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 120] /Resources << >> \
                    /Annots [5 0 R 6 0 R] /Contents 4 0 R >>"
                    .into(),
                stream("", ""),
                format!("<< /Subtype /Square /Rect [10 75 90 105] /IC [1 0 0] {ap} >>"),
                format!(
                    "<< /Subtype /Widget /Rect [10 5 110 60] /FT /Tx /T (Title) \
                    /DA (/Helvetica 20 Tf 0 0 1 rg) /V (Sample) {ap} >>"
                ),
                "null".into(),
            ]);
            let visible = !ap.contains("/N");
            for r in [
                FastPdf::open(data.clone())
                    .unwrap()
                    .render_fit(0, 120)
                    .unwrap(),
                crate::StreamingPdf::from_bytes(data)
                    .unwrap()
                    .render_fit(0, 120)
                    .unwrap(),
            ] {
                assert_eq!(pixel(&r, 40, 30) == [255, 0, 0, 255], visible, "{ap}");
                assert_eq!(
                    r.rgba.chunks_exact(4).any(|p| p[0] < 100 && p[2] > 200),
                    visible,
                    "{ap}"
                );
            }
        }
    }

    #[test]
    fn shape_appearance_and_visibility_override_fallback_styles() {
        let r = draw("", "", &[
            "<< /Subtype /Square /Rect [10 75 45 105] /C [0] /IC [1 0 0] /BS << /W 4 >> >>",
            "<< /Subtype /Circle /Rect [60 70 110 110] /C [1 0 0] /IC [0 0 1] /Border [0 0 0] >>",
            "<< /Subtype /Square /Rect [10 5 40 40] /IC [1 0 1] /F 32 >>",
            "<< /Subtype /Square /Rect [45 5 70 40] /IC [1 0 1] /F 2 >>",
            "<< /Subtype /Square /Rect [75 5 115 40] /IC [1 0 1] /AP << /N 10 0 R >> >>",
            &stream("/Subtype /Form /BBox [0 0 40 35]", "0 1 0 rg 0 0 40 35 re f"),
        ], 120);
        assert_eq!(pixel(&r, 25, 30), [255, 0, 0, 255]);
        assert_eq!(pixel(&r, 12, 30), [0, 0, 0, 255]);
        assert_eq!(pixel(&r, 85, 30), [0, 0, 255, 255]);
        assert_eq!(pixel(&r, 61, 11), [255; 4]);
        assert_eq!(pixel(&r, 20, 90), [255; 4]);
        assert_eq!(pixel(&r, 52, 90), [255; 4]);
        assert_eq!(pixel(&r, 100, 90), [0, 255, 0, 255]);
    }

    #[test]
    fn malformed_quads_are_local_and_markup_follows_the_text_direction() {
        let r = draw(
            "",
            "",
            &[
                "<< /Subtype /Highlight /Rect [5 5 110 110] /QuadPoints [1 8 1] >>",
                "<< /Subtype /StrikeOut /Rect [5 5 110 110] /C [1 0 0] \
             /QuadPoints [10 20 10 95 30 20 30 95] >>",
                "<< /Subtype /Underline /Rect [35 5 110 110] /C [0 0 1] \
             /QuadPoints [50 20 50 95 70 20 70 95] >>",
            ],
            600,
        );
        assert_eq!(pixel(&r, 100, 300), [255, 0, 0, 255]);
        assert!((330..=350).any(|x| pixel(&r, x, 300) == [0, 0, 255, 255]));
        assert_eq!(pixel(&r, 300, 300), [255; 4]);
    }
}
