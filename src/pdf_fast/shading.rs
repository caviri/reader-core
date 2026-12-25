//! Function-based shadings (ISO 32000-1 §8.7.4.5.2). Coordinates pass
//! through the inverse shading matrix, then the function. Only final
//! device samples are rounded to bytes.

mod color;
mod sampled;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::Arc;

use super::{
    affine_from_pdf_array, compile_type4_stream, ext_gstate_is_inert, f64_to_u8,
    for_each_chunk_mut, is_plain_marked_content, open_plain_form, pdf_numbers, CompiledPsFn,
    MAX_PLAIN_FORMS, MAX_PLAIN_FORM_DEPTH,
};
use crate::{Raster, Result};
use hayro::hayro_syntax::content::{ops::TypedInstruction, TypedIter};
use hayro::hayro_syntax::object::{dict::keys, Name, Object, Stream};
use hayro::hayro_syntax::page::{Page, Resources};
use hayro::kurbo::{Affine, Point, Rect};

enum StreamFunction {
    Calculator(Box<CompiledPsFn>),
    Sampled(sampled::Samples),
}

impl StreamFunction {
    fn domain(&self) -> &[f64] {
        match self {
            Self::Calculator(f) => &f.domain,
            Self::Sampled(f) => &f.domain,
        }
    }

    fn eval_one(&self, input: &[f64], out: &mut [f64]) {
        match self {
            Self::Calculator(f) => f.eval_one(input, out),
            Self::Sampled(f) => f.eval(&[input[0], input[1]], out),
        }
    }
}

/// Streams are indirect PDF objects. The backing dictionary stays at
/// the same address for the duration of this page scan. A scalar stream
/// can occur in several channels or be shared across multiple placements.
struct Functions {
    cache: HashMap<(usize, usize, usize), Arc<StreamFunction>>,
    remaining: usize,
}

impl Functions {
    fn new() -> Self {
        Self {
            cache: HashMap::new(),
            remaining: 64 << 20,
        }
    }

    fn get(
        &mut self,
        s: &Stream<'_>,
        inputs: usize,
        outputs: usize,
    ) -> Result<Option<Arc<StreamFunction>>> {
        let key = (s.dict().data().as_ptr() as usize, inputs, outputs);
        if let Some(f) = self.cache.get(&key) {
            return Ok(Some(f.clone()));
        }
        if self.cache.len() >= 1024 {
            return Ok(None);
        }
        let parsed = match s.dict().get::<i32>(b"FunctionType") {
            Some(0) if inputs == 2 => {
                sampled::Samples::read(s, outputs, &mut self.remaining).map(StreamFunction::Sampled)
            }
            Some(4) => {
                let Some(f) = compile_type4_stream(s, inputs, outputs)? else {
                    return Ok(None);
                };
                let size = std::mem::size_of_val(f.code.as_slice())
                    + f.param_tables.iter().map(|t| t.len() * 8).sum::<usize>();
                let Some(left) = self.remaining.checked_sub(size) else {
                    return Ok(None);
                };
                self.remaining = left;
                Some(StreamFunction::Calculator(Box::new(f)))
            }
            _ => None,
        };
        let Some(f) = parsed.map(Arc::new) else {
            return Ok(None);
        };
        self.cache.insert(key, f.clone());
        Ok(Some(f))
    }
}

pub(crate) struct ParsedPsShading {
    ctm: Affine,
    domain: [f64; 4],
    color: color::Color,
    fns: Vec<Arc<StreamFunction>>,
    clip: Option<Rect>,
}

/// Gathers opaque shadings under transforms and axis-aligned rectangular clips.
struct PsShadingScan {
    viewport: Rect,
    shadings: Vec<ParsedPsShading>,
    forms_left: usize,
    functions: Functions,
}

impl PsShadingScan {
    /// Returns whether everything in `ops` was understood.
    fn read(
        &mut self,
        ops: TypedIter<'_>,
        resources: &Resources<'_>,
        base: Affine,
        mut clip: Rect,
        depth: usize,
    ) -> Result<bool> {
        let mut stack = Vec::new();
        let mut ctm = base;
        let mut path = None;
        let mut pending_clip = false;
        let mut ops = ops;
        while let Some(op) = ops.next() {
            match op {
                TypedInstruction::SaveState(_) => stack.push((ctm, clip)),
                TypedInstruction::RestoreState(_) => {
                    if let Some(prev) = stack.pop() {
                        (ctm, clip) = prev;
                    }
                }
                TypedInstruction::Transform(t) => {
                    ctm *= Affine::new([
                        t.0.as_f64(),
                        t.1.as_f64(),
                        t.2.as_f64(),
                        t.3.as_f64(),
                        t.4.as_f64(),
                        t.5.as_f64(),
                    ]);
                }
                TypedInstruction::RectPath(r) => {
                    let [a, b, c, d, _, _] = ctm.as_coeffs();
                    if path.is_some() || !((b == 0. && c == 0.) || (a == 0. && d == 0.)) {
                        return Ok(false);
                    }
                    let (x, y) = (r.0.as_f64(), r.1.as_f64());
                    let rect = Rect::new(x, y, x + r.2.as_f64(), y + r.3.as_f64()).abs();
                    path = Some(ctm.transform_rect_bbox(rect));
                }
                TypedInstruction::ClipNonZero(_) | TypedInstruction::ClipEvenOdd(_) => {
                    if path.is_none() {
                        return Ok(false);
                    }
                    pending_clip = true;
                }
                TypedInstruction::EndPath(_) => {
                    if pending_clip {
                        let Some(rect) = path else { return Ok(false) };
                        clip = clip.intersect(rect);
                    }
                    path = None;
                    pending_clip = false;
                }
                TypedInstruction::Shading(sh) => {
                    if path.is_some() || self.shadings.len() >= 4096 {
                        return Ok(false);
                    }
                    let Some(mut parsed) = parse_with(resources, sh.0, ctm, &mut self.functions)?
                    else {
                        return Ok(false);
                    };
                    parsed.clip = Some(clip);
                    self.shadings.push(parsed);
                }
                TypedInstruction::SetGraphicsState(gs) => {
                    if !resources
                        .get_ext_g_state(gs.0)
                        .is_some_and(|dict| ext_gstate_is_inert(&dict))
                    {
                        return Ok(false);
                    }
                }
                TypedInstruction::BeginMarkedContentWithProperties(bdc) => {
                    if !is_plain_marked_content(bdc.0, bdc.1) {
                        return Ok(false);
                    }
                }
                TypedInstruction::XObject(x) => {
                    if depth >= MAX_PLAIN_FORM_DEPTH || self.forms_left == 0 {
                        return Ok(false);
                    }
                    self.forms_left -= 1;
                    let Some(open) = open_plain_form(resources, x.0) else {
                        return Ok(false);
                    };
                    let inner = ctm * open.form.matrix;
                    if !self.is_covered_by(open.form.bbox, inner) {
                        return Ok(false);
                    }
                    let Some(content) = open.content() else {
                        return Ok(false);
                    };
                    if !self.read(
                        TypedIter::new(&content),
                        &open.resources,
                        inner,
                        clip,
                        depth + 1,
                    )? {
                        return Ok(false);
                    }
                }
                TypedInstruction::FillPathNonZero(_)
                | TypedInstruction::FillPathNonZeroCompatibility(_)
                | TypedInstruction::FillPathEvenOdd(_)
                | TypedInstruction::StrokePath(_)
                | TypedInstruction::CloseAndStrokePath(_)
                | TypedInstruction::FillAndStrokeNonZero(_)
                | TypedInstruction::FillAndStrokeEvenOdd(_)
                | TypedInstruction::CloseFillAndStrokeNonZero(_)
                | TypedInstruction::CloseFillAndStrokeEvenOdd(_)
                | TypedInstruction::InlineImage(_)
                | TypedInstruction::ShowText(_)
                | TypedInstruction::ShowTexts(_)
                | TypedInstruction::NextLineAndShowText(_)
                | TypedInstruction::ShowTextWithParameters(_)
                | TypedInstruction::MoveTo(_)
                | TypedInstruction::LineTo(_)
                | TypedInstruction::CubicTo(_)
                | TypedInstruction::CubicStartTo(_)
                | TypedInstruction::CubicEndTo(_) => return Ok(false),
                _ => {}
            }
        }
        Ok(true)
    }

    /// Whether the clip of a form leaves every pixel of the page alone.
    fn is_covered_by(&self, bbox: Rect, to_device: Affine) -> bool {
        // An edge this close to the border of the page takes less than half
        // a level off the pixels along it.
        const SLACK_PX: f64 = 1. / 512.;
        let view = self.viewport.inset(-SLACK_PX);
        let to_form = to_device.inverse();
        // Both are convex, so the corners decide.
        [
            (view.x0, view.y0),
            (view.x1, view.y0),
            (view.x1, view.y1),
            (view.x0, view.y1),
        ]
        .into_iter()
        .map(|corner| to_form * Point::from(corner))
        .all(|p| p.x >= bbox.x0 && p.x <= bbox.x1 && p.y >= bbox.y0 && p.y <= bbox.y1)
    }
}

pub(super) fn try_render_ps_shading(
    page: &Page<'_>,
    base_transform: Affine,
    width: u32,
    height: u32,
) -> Result<Option<Raster>> {
    let mut rgba = vec![255u8; (width as usize) * (height as usize) * 4];
    let ops = page.typed_operations();
    Ok(paint_over(
        ops,
        page.resources(),
        base_transform,
        (width, height),
        &mut rgba,
    )?
    .then(|| Raster::from_rgba(width, height, rgba)))
}

/// Paint content that consists of function-based shadings onto `rgba`.
/// `false`, with nothing painted, if there is anything else in it.
pub(super) fn paint_over(
    ops: TypedIter<'_>,
    resources: &Resources<'_>,
    base_transform: Affine,
    (width, height): (u32, u32),
    rgba: &mut [u8],
) -> Result<bool> {
    // Any other paint, arbitrary paths or transparency need the general
    // compositor. A rectangular clip must keep its fractional coverage.
    let mut scan = PsShadingScan {
        viewport: Rect::new(0., 0., f64::from(width), f64::from(height)),
        shadings: Vec::new(),
        forms_left: MAX_PLAIN_FORMS,
        functions: Functions::new(),
    };
    if !scan.read(ops, resources, base_transform, scan.viewport, 0)? || scan.shadings.is_empty() {
        return Ok(false);
    }
    render_shadings_into(&scan.shadings, width, height, rgba);
    Ok(true)
}

pub(crate) fn parse_ps_shading(
    resources: &Resources<'_>,
    name: &Name<'_>,
    ctm: Affine,
) -> Result<Option<ParsedPsShading>> {
    parse_with(resources, name, ctm, &mut Functions::new())
}

fn parse_with(
    resources: &Resources<'_>,
    name: &Name<'_>,
    ctm: Affine,
    functions: &mut Functions,
) -> Result<Option<ParsedPsShading>> {
    let Some(obj) = resources.get_shading(name) else {
        return Ok(None);
    };
    let dict = match obj {
        Object::Dict(d) => d,
        Object::Stream(s) => s.dict().clone(),
        _ => return Ok(None),
    };
    if dict.get::<i32>(keys::SHADING_TYPE) != Some(1) {
        return Ok(None);
    }
    // A shading's own bounding box may be rotated relative to the page clip.
    if dict.get::<Object<'_>>(keys::BBOX).is_some() {
        return Ok(None);
    }

    let Some(obj) = dict.get::<Object<'_>>(keys::COLORSPACE) else {
        return Ok(None);
    };
    let Some(color) = color::Color::new(resources, obj, functions)? else {
        return Ok(None);
    };
    let color_components = color.components;

    let domain: [f64; 4] = match dict.get::<Object<'_>>(keys::DOMAIN) {
        None => [0.0, 1.0, 0.0, 1.0],
        Some(Object::Array(a)) => {
            let Some(v) = pdf_numbers(&a, 4) else {
                return Ok(None);
            };
            [v[0], v[1], v[2], v[3]]
        }
        _ => return Ok(None),
    };
    if domain[0] > domain[1] || domain[2] > domain[3] {
        return Ok(None);
    }
    let matrix = match dict.get::<Object<'_>>(keys::MATRIX) {
        None => Affine::IDENTITY,
        Some(Object::Array(a)) => {
            let Some(m) = affine_from_pdf_array(&a) else {
                return Ok(None);
            };
            m
        }
        _ => return Ok(None),
    };
    let ctm = ctm * matrix;
    if !ctm.inverse().is_finite() {
        return Ok(None);
    }

    // ISO 32000-1 Table 79. A single function emits all channels. An
    // array has one scalar function per channel, each covering the domain.
    let mut fns = Vec::with_capacity(color_components);
    match dict.get::<Object<'_>>(keys::FUNCTION) {
        Some(Object::Stream(s)) => {
            let Some(f) = functions.get(&s, 2, color_components)? else {
                return Ok(None);
            };
            fns.push(f);
        }
        Some(Object::Array(arr)) => {
            for item in arr.iter::<Object<'_>>() {
                let Object::Stream(s) = item else {
                    return Ok(None);
                };
                if fns.len() == color_components {
                    return Ok(None);
                }
                let Some(f) = functions.get(&s, 2, 1)? else {
                    return Ok(None);
                };
                fns.push(f);
            }
            if fns.len() != color_components {
                return Ok(None);
            }
        }
        _ => return Ok(None),
    }
    if fns.iter().any(|f| {
        let limits = f.domain();
        limits[0] > domain[0]
            || limits[1] < domain[1]
            || limits[2] > domain[2]
            || limits[3] < domain[3]
    }) {
        return Ok(None);
    }

    Ok(Some(ParsedPsShading {
        ctm,
        domain,
        color,
        fns,
        clip: None,
    }))
}

#[inline]
fn write_color_rgba(dst: &mut [u8], color: &color::Color, comps: &[f64], coverage: f64) {
    let Some(rgb) = color.rgb(comps) else {
        return;
    };
    if coverage >= 1. {
        dst[..3].copy_from_slice(&rgb.map(f64_to_u8));
        dst[3] = 255;
    } else {
        let behind = (1. - coverage) * f64::from(dst[3]) / 255.;
        let alpha = coverage + behind;
        if alpha > 0. {
            for (channel, src) in dst.iter_mut().zip(rgb) {
                let combined = src.clamp(0., 1.) * coverage + f64::from(*channel) / 255. * behind;
                *channel = f64_to_u8(combined / alpha);
            }
            dst[3] = f64_to_u8(alpha);
        }
    }
}

#[inline]
fn overlap(pos: usize, lo: f64, hi: f64) -> f64 {
    let x = pos as f64;
    (x + 1.).min(hi) - x.max(lo)
}

pub(crate) fn render_shadings_into(
    shadings: &[ParsedPsShading],
    width: u32,
    height: u32,
    rgba: &mut [u8],
) {
    debug_assert_eq!(rgba.len(), width as usize * height as usize * 4);
    if width == 0 || height == 0 {
        return;
    }
    let stride = width as usize * 4;
    let viewport = Rect::new(0., 0., f64::from(width), f64::from(height));

    for sh in shadings {
        let inv = sh.ctm.inverse();
        let inv_c = inv.as_coeffs();
        let [dx0, dx1, dy0, dy1] = sh.domain;
        let comps = sh.color.components;
        let single_fn = sh.fns.len() == 1;

        let clip = sh.clip.unwrap_or(viewport).intersect(viewport);
        if clip.width() <= 0. || clip.height() <= 0. {
            continue;
        }
        let (x0, x1) = (clip.x0.floor() as usize, clip.x1.ceil() as usize);
        let (y0, y1) = (clip.y0.floor() as usize, clip.y1.ceil() as usize);
        let batch = match sh.fns[0].as_ref() {
            StreamFunction::Calculator(f) if single_fn && f.is_branchless => Some(f),
            _ => None,
        };
        for_each_chunk_mut(&mut rgba[y0 * stride..y1 * stride], stride, |py, row| {
            let fy = (y0 + py) as f64 + 0.5;
            let row = &mut row[x0 * 4..x1 * 4];
            let vertical = overlap(y0 + py, clip.y0, clip.y1);
            let coverage = |px| vertical * overlap(x0 + px, clip.x0, clip.x1);
            if let Some(f) = batch {
                const N: usize = CompiledPsFn::BATCH;
                for (b, dst) in row.chunks_mut(N * 4).enumerate() {
                    let len = dst.len() / 4;
                    let (mut xs, mut ys) = ([0.0f64; N], [0.0f64; N]);
                    let mut in_dom = [false; N];
                    for l in 0..len {
                        let fx = (x0 + b * N + l) as f64 + 0.5;
                        xs[l] = inv_c[0] * fx + inv_c[2] * fy + inv_c[4];
                        ys[l] = inv_c[1] * fx + inv_c[3] * fy + inv_c[5];
                        in_dom[l] = xs[l] >= dx0 && xs[l] <= dx1 && ys[l] >= dy0 && ys[l] <= dy1;
                    }
                    if !in_dom[..len].contains(&true) {
                        continue;
                    }
                    let mut out = [[0.0f64; 4]; N];
                    f.eval_batch(&xs[..len], &ys[..len], &mut out[..len], comps);
                    for l in (0..len).filter(|&l| in_dom[l]) {
                        write_color_rgba(
                            &mut dst[l * 4..l * 4 + 4],
                            &sh.color,
                            &out[l][..comps],
                            coverage(b * N + l),
                        );
                    }
                }
            } else {
                let mut out = [0.0f64; 4];
                for (px, dst) in row.chunks_exact_mut(4).enumerate() {
                    let fx = (x0 + px) as f64 + 0.5;
                    let ux = inv_c[0] * fx + inv_c[2] * fy + inv_c[4];
                    let uy = inv_c[1] * fx + inv_c[3] * fy + inv_c[5];
                    if ux < dx0 || ux > dx1 || uy < dy0 || uy > dy1 {
                        continue;
                    }
                    if single_fn {
                        sh.fns[0].eval_one(&[ux, uy], &mut out[..comps]);
                    } else {
                        let mut one = [0.0f64; 1];
                        for (c, f) in sh.fns.iter().enumerate().take(comps) {
                            f.eval_one(&[ux, uy], &mut one);
                            out[c] = one[0];
                        }
                    }
                    write_color_rgba(dst, &sh.color, &out[..comps], coverage(px));
                }
            }
        });
    }
}
