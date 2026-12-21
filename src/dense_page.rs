//! Pages of millions of marks: a device for `hayro`'s interpreter, and a
//! scanner that does without the interpreter where it can.
//!
//! Both paint onto a [`PageCanvas`], which is what keeps a page of this kind
//! affordable and in order. They differ in who reads the content stream.
//!
//! [`DenseDevice`] is a `hayro_interpret::Device`: `hayro` reads the stream,
//! with everything `hayro` knows about PDF, and the device is told what to
//! paint. It is the reading that costs, at this size.
//!
//! [`scan_dense_stream`] reads the stream itself. It knows paths, device
//! colours, line styles, dashes, transforms, clips and state, and gives
//! text to `hayro` a run at a time. It is several times faster, and it stops
//! at the first thing it does not know and says so, so that the page can be
//! read again by something that does.

use std::collections::HashMap;
use std::rc::Rc;

use hayro::hayro_interpret::font::Glyph;
use hayro::hayro_interpret::{
    BlendMode, CacheKey, ClipPath, Context as InterpretContext, Device, FillRule, GlyphDrawMode,
    Image as InterpretImage, InterpreterCache, InterpreterSettings, Paint, PathDrawMode, SoftMask,
};
use hayro::hayro_syntax::content::TypedIter;
use hayro::hayro_syntax::page::Page;
use hayro::vello_cpu::color::AlphaColor;
use hayro::vello_cpu::kurbo::{Affine, BezPath, Cap, Join, PathEl, Point, Rect, Shape};
use hayro::vello_cpu::peniko::Fill as VelloFill;
use hayro::vello_cpu::PaintType;

use crate::page_canvas::{PageCanvas, StrokeSpec};
use crate::pdf_fast::{cmyk_to_rgb, fast_parse_f64, max_scale_factor};
use crate::raster::Raster;

/// Text set smaller than this on the device is not drawn: at 0.7 px a line
/// of it is a faint grey rule, and reading it costs what a paragraph does.
const MIN_TEXT_PX: f64 = 0.7;

/// Glyphs of one colour gathered into one path before they are filled.
const GLYPH_BATCH: usize = 512;

fn vello_rule(rule: &FillRule) -> VelloFill {
    match rule {
        FillRule::NonZero => VelloFill::NonZero,
        FillRule::EvenOdd => VelloFill::EvenOdd,
    }
}

// --------------------------------------------------------------------------
// The device
// --------------------------------------------------------------------------

struct Outline {
    path: Rc<BezPath>,
    bbox: Rect,
    area: f64,
}

pub(crate) struct DenseDevice {
    pub(crate) canvas: PageCanvas,
    outlines: HashMap<u128, Outline>,
    batch_color: Option<[u8; 4]>,
    batch_path: BezPath,
    batch_len: usize,
    /// Set when the page asked for something this device does not draw.
    /// What it has painted is then not the page.
    declined: bool,
}

impl DenseDevice {
    pub(crate) fn new(width: u16, height: u16) -> Self {
        Self {
            canvas: PageCanvas::new(width, height),
            outlines: HashMap::new(),
            batch_color: None,
            batch_path: BezPath::new(),
            batch_len: 0,
            declined: false,
        }
    }

    pub(crate) fn declined(&self) -> bool {
        self.declined
    }

    /// Paint the glyphs gathered so far. Everything that is not a glyph
    /// calls this first, so that it lands after them.
    pub(crate) fn flush_glyphs(&mut self) {
        if let Some([r, g, b, a]) = self.batch_color.take() {
            if !self.batch_path.elements().is_empty() {
                let ctx = self.canvas.vello();
                ctx.set_transform(Affine::IDENTITY);
                ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(r, g, b, a)));
                ctx.set_fill_rule(VelloFill::NonZero);
                ctx.fill_path(&self.batch_path);
                self.batch_path.truncate(0);
            }
        }
        self.batch_len = 0;
    }

    pub(crate) fn finish(mut self) -> Raster {
        self.flush_glyphs();
        self.canvas.finish()
    }
}

impl<'a> Device<'a> for DenseDevice {
    fn set_soft_mask(&mut self, mask: Option<SoftMask<'a>>) {
        self.declined |= mask.is_some();
    }

    fn set_blend_mode(&mut self, blend_mode: BlendMode) {
        self.declined |= blend_mode != BlendMode::Normal;
    }

    fn draw_path(
        &mut self,
        path: &BezPath,
        transform: Affine,
        paint: &Paint<'a>,
        draw_mode: &PathDrawMode,
    ) {
        let Paint::Color(color) = paint else {
            self.declined = true;
            return;
        };
        let rgba = color.to_rgba().to_rgba8();
        self.flush_glyphs();
        match draw_mode {
            PathDrawMode::Fill(rule) => {
                self.canvas.fill(path, transform, vello_rule(rule), rgba);
            }
            PathDrawMode::Stroke(props) => {
                let dashes: Vec<f64> = props.dash_array.iter().map(|&v| f64::from(v)).collect();
                let spec = StrokeSpec {
                    width: f64::from(props.line_width),
                    cap: props.line_cap,
                    join: props.line_join,
                    miter_limit: f64::from(props.miter_limit),
                    dashes: &dashes,
                    dash_offset: f64::from(props.dash_offset),
                };
                self.canvas.stroke(path, transform, &spec, rgba);
            }
        }
    }

    fn push_clip_path(&mut self, clip_path: &ClipPath) {
        self.flush_glyphs();
        self.canvas
            .push_clip(&clip_path.path, vello_rule(&clip_path.fill));
    }

    fn pop_clip_path(&mut self) {
        self.flush_glyphs();
        self.canvas.pop_clip();
    }

    fn push_transparency_group(
        &mut self,
        opacity: f32,
        mask: Option<SoftMask<'a>>,
        blend_mode: BlendMode,
    ) {
        // A group that neither fades nor masks nor blends is its contents.
        self.declined |= opacity < 1.0 || mask.is_some() || blend_mode != BlendMode::Normal;
    }

    fn pop_transparency_group(&mut self) {}

    fn draw_glyph(
        &mut self,
        glyph: &Glyph<'a>,
        transform: Affine,
        glyph_transform: Affine,
        paint: &Paint<'a>,
        draw_mode: &GlyphDrawMode,
    ) {
        let GlyphDrawMode::Fill = draw_mode else {
            self.declined |= !matches!(draw_mode, GlyphDrawMode::Invisible);
            return;
        };
        let (Glyph::Outline(o), Paint::Color(color)) = (glyph, paint) else {
            self.declined = true;
            return;
        };
        let rgba = color.to_rgba().to_rgba8();
        if rgba[3] == 0 {
            return;
        }
        let full = transform * glyph_transform;
        let outline = self
            .outlines
            .entry(o.identifier().cache_key())
            .or_insert_with(|| {
                let path = o.outline();
                Outline {
                    bbox: path.bounding_box(),
                    area: path.area().abs(),
                    path: Rc::new(path),
                }
            });
        let (path, bbox, area) = (outline.path.clone(), outline.bbox, outline.area);
        if path.elements().is_empty() {
            return;
        }
        let device_box = full.transform_rect_bbox(bbox);
        let (page_w, page_h) = self.canvas.size();
        if device_box.x1 < 0.0
            || device_box.y1 < 0.0
            || device_box.x0 > page_w
            || device_box.y0 > page_h
        {
            return;
        }
        // A glyph that fits in a pixel is its ink, as any mark that small is.
        // But not in the middle of text that does not: a hyphen and a full
        // stop are that small in a line a reader can still make out, and
        // taking them out of the run would mean laying the run down first,
        // once for every one of them.
        if self.batch_len == 0
            && device_box.width() <= 1.0
            && device_box.height() <= 1.0
            && self.canvas.marks_allowed()
        {
            self.flush_glyphs();
            self.canvas
                .mark(device_box, area * full.determinant().abs(), rgba);
            return;
        }
        if rgba[3] != 255 {
            // Translucent glyphs that overlap must each be composited.
            self.flush_glyphs();
            let ctx = self.canvas.vello();
            ctx.set_transform(full);
            ctx.set_paint(PaintType::Solid(AlphaColor::from_rgba8(
                rgba[0], rgba[1], rgba[2], rgba[3],
            )));
            ctx.set_fill_rule(VelloFill::NonZero);
            ctx.fill_path(path.as_ref());
            return;
        }
        if self.batch_color != Some(rgba) || self.batch_len >= GLYPH_BATCH {
            self.flush_glyphs();
            self.batch_color = Some(rgba);
        }
        for el in path.elements() {
            match *el {
                PathEl::MoveTo(p) => self.batch_path.move_to(full * p),
                PathEl::LineTo(p) => self.batch_path.line_to(full * p),
                PathEl::QuadTo(p1, p2) => self.batch_path.quad_to(full * p1, full * p2),
                PathEl::CurveTo(p1, p2, p3) => {
                    self.batch_path.curve_to(full * p1, full * p2, full * p3);
                }
                PathEl::ClosePath => self.batch_path.close_path(),
            }
        }
        self.batch_len += 1;
    }

    fn draw_image(&mut self, _image: InterpretImage<'a, '_>, _transform: Affine) {
        self.declined = true;
    }
}

// --------------------------------------------------------------------------
// The scanner
// --------------------------------------------------------------------------

#[derive(Clone)]
struct ScanState {
    ctm: Affine,
    fill: [u8; 3],
    stroke: [u8; 3],
    /// Components the current colour space takes: 1, 3 or 4.
    fill_components: usize,
    stroke_components: usize,
    line_width: f64,
    cap: Cap,
    join: Join,
    miter_limit: f64,
    dashes: Rc<[f64]>,
    dash_offset: f64,
    /// Clips in force when this state was current.
    clips: usize,
}

fn to_byte(v: f64) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Device colour components as RGB bytes, when there are as many as the
/// colour space takes.
fn device_color(nums: &[f64], components: usize) -> Option<[u8; 3]> {
    if nums.len() != components {
        return None;
    }
    Some(match *nums {
        [g] => [to_byte(g); 3],
        [r, g, b] => [to_byte(r), to_byte(g), to_byte(b)],
        [c, m, y, k] => cmyk_to_rgb(c, m, y, k).map(to_byte),
        _ => return None,
    })
}

fn device_space_components(name: &[u8]) -> Option<usize> {
    match name {
        b"DeviceGray" => Some(1),
        b"DeviceRGB" => Some(3),
        b"DeviceCMYK" => Some(4),
        _ => None,
    }
}

fn is_delimiter(b: u8) -> bool {
    b <= b' '
        || matches!(
            b,
            b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'/' | b'%' | b'{' | b'}'
        )
}

/// Past a literal string that opens at `i`. `None` if it never closes.
fn skip_string(s: &[u8], mut i: usize) -> Option<usize> {
    let mut depth = 1usize;
    i += 1;
    while i < s.len() {
        match s[i] {
            b'\\' => i += 1,
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// The numbers written in a dash array.
fn parse_dash_array(inner: &[u8]) -> Option<Vec<f64>> {
    let mut out = Vec::new();
    for tok in inner
        .split(|b| b.is_ascii_whitespace())
        .filter(|t| !t.is_empty())
    {
        let v = fast_parse_f64(tok)?;
        if v < 0.0 {
            return None;
        }
        out.push(v);
    }
    Some(out)
}

/// Draw a content stream of paths and text onto a page, reading it directly.
///
/// `None` means the stream holds something this does not read — an XObject,
/// a shading, an extended graphics state, a colour space with a profile, an
/// operator it has never heard of — and nothing has been drawn that should
/// be kept.
pub(crate) fn scan_dense_stream(
    stream: &[u8],
    page: &Page<'_>,
    xref: &hayro::hayro_syntax::xref::XRef,
    base_transform: Affine,
    width: u16,
    height: u16,
) -> Option<Raster> {
    let mut device = DenseDevice::new(width, height);
    let cache = InterpreterCache::new();
    let mut text_ctx = InterpretContext::new(
        base_transform,
        Rect::new(0.0, 0.0, f64::from(width), f64::from(height)),
        &cache,
        xref,
        InterpreterSettings::default(),
    );
    let to_base = base_transform.inverse();

    let mut st = ScanState {
        ctm: base_transform,
        fill: [0; 3],
        stroke: [0; 3],
        fill_components: 1,
        stroke_components: 1,
        line_width: 1.0,
        cap: Cap::Butt,
        join: Join::Miter,
        miter_limit: 10.0,
        dashes: Rc::from(Vec::new()),
        dash_offset: 0.0,
        clips: 0,
    };
    let mut stack: Vec<ScanState> = Vec::new();

    let mut nums = [0.0f64; 8];
    let mut n = 0usize;
    // Operands that are not numbers, since the last operator.
    let mut last_name: Option<&[u8]> = None;
    let mut last_array: Option<&[u8]> = None;
    let mut other_operands = false;

    let mut path = BezPath::new();
    let (mut at, mut start) = (Point::ZERO, Point::ZERO);
    let mut has_point = false;
    let mut pending_clip: Option<VelloFill> = None;

    // Text blocks waiting to be drawn, each wrapped in the state it was
    // written under. They go to `hayro` together, before the next thing
    // that is not text.
    let mut text: Vec<u8> = Vec::new();
    let mut text_start: Option<usize> = None;
    let mut text_size = 0.0f64;
    let mut text_matrix_scale = 1.0f64;
    // A font, and spacing, leading, scaling or rise, outlast the text
    // object that set them. Each block is handed over alone, so one that
    // counts on what an earlier one set cannot be handed over at all.
    let mut text_has_font = false;
    let mut text_state_lingers = false;

    macro_rules! flush_text {
        () => {
            if !text.is_empty() {
                hayro::hayro_interpret::interpret(
                    TypedIter::new(&text),
                    page.resources(),
                    &mut text_ctx,
                    &mut device,
                );
                device.flush_glyphs();
                text.clear();
            }
        };
    }

    let len = stream.len();
    let mut i = 0usize;
    while i < len {
        let b = stream[i];
        if b <= b' ' {
            i += 1;
            continue;
        }
        match b {
            b'%' => {
                while i < len && stream[i] != b'\n' && stream[i] != b'\r' {
                    i += 1;
                }
                continue;
            }
            b'(' => {
                i = skip_string(stream, i)?;
                other_operands = true;
                continue;
            }
            b'<' if stream.get(i + 1) == Some(&b'<') => {
                // A dictionary operand: marked content properties.
                let mut depth = 1usize;
                i += 2;
                while depth > 0 {
                    match stream.get(i)? {
                        b'(' => {
                            i = skip_string(stream, i)?;
                            continue;
                        }
                        b'<' if stream.get(i + 1) == Some(&b'<') => {
                            depth += 1;
                            i += 1;
                        }
                        b'>' if stream.get(i + 1) == Some(&b'>') => {
                            depth -= 1;
                            i += 1;
                        }
                        _ => {}
                    }
                    i += 1;
                }
                other_operands = true;
                continue;
            }
            b'<' => {
                while *stream.get(i)? != b'>' {
                    i += 1;
                }
                i += 1;
                other_operands = true;
                continue;
            }
            b'[' => {
                let open = i + 1;
                let mut depth = 1usize;
                i += 1;
                while depth > 0 {
                    match stream.get(i)? {
                        b'(' => {
                            i = skip_string(stream, i)?;
                            continue;
                        }
                        b'[' => depth += 1,
                        b']' => depth -= 1,
                        _ => {}
                    }
                    i += 1;
                }
                last_array = Some(&stream[open..i - 1]);
                continue;
            }
            b'/' => {
                let from = i + 1;
                i += 1;
                while i < len && !is_delimiter(stream[i]) {
                    i += 1;
                }
                last_name = Some(&stream[from..i]);
                continue;
            }
            _ => {}
        }
        if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.') {
            let from = i;
            i += 1;
            while i < len && !is_delimiter(stream[i]) {
                i += 1;
            }
            // More numbers than any operator here takes is not an operand
            // list this reads.
            if n == nums.len() {
                return None;
            }
            nums[n] = fast_parse_f64(&stream[from..i])?;
            n += 1;
            continue;
        }

        let op_start = i;
        i += 1;
        while i < len && !is_delimiter(stream[i]) {
            i += 1;
        }
        let op = &stream[op_start..i];
        let args = &nums[..n];

        if let Some(from) = text_start {
            match op {
                b"Tf" => {
                    text_size = args.last()?.abs();
                    text_has_font = true;
                }
                b"Tj" | b"TJ" | b"'" | b"\"" if !text_has_font => return None,
                b"Tc" | b"Tw" | b"Tz" | b"TL" | b"Ts" => text_state_lingers = true,
                b"Tm" if n == 6 => {
                    text_matrix_scale = args[0].hypot(args[1]).max(args[2].hypot(args[3]));
                }
                // A rendering mode can stroke the text or add it to the clip.
                b"Tr" => return None,
                b"ET" => {
                    text_start = None;
                    if text_size * text_matrix_scale * max_scale_factor(st.ctm) >= MIN_TEXT_PX {
                        let [a, b_, c, d, e, f] = (to_base * st.ctm).as_coeffs();
                        let [r, g, bl] = st.fill.map(|v| f64::from(v) / 255.0);
                        text.extend_from_slice(
                            format!("q {a} {b_} {c} {d} {e} {f} cm {r:.4} {g:.4} {bl:.4} rg ")
                                .as_bytes(),
                        );
                        text.extend_from_slice(&stream[from..i]);
                        text.extend_from_slice(b" Q\n");
                    }
                }
                _ => {}
            }
            n = 0;
            last_name = None;
            last_array = None;
            other_operands = false;
            continue;
        }

        // Finish the path under construction: clip to it if `W` asked.
        macro_rules! end_path {
            () => {
                if let Some(rule) = pending_clip.take() {
                    let mut clip = path.clone();
                    clip.apply_affine(st.ctm);
                    device.canvas.push_clip(&clip, rule);
                    st.clips += 1;
                }
                path.truncate(0);
                has_point = false;
            };
        }
        macro_rules! fill {
            ($rule:expr) => {
                device.canvas.fill(
                    &path,
                    st.ctm,
                    $rule,
                    [st.fill[0], st.fill[1], st.fill[2], 255],
                );
            };
        }
        macro_rules! stroke {
            () => {
                let spec = StrokeSpec {
                    width: st.line_width,
                    cap: st.cap,
                    join: st.join,
                    miter_limit: st.miter_limit,
                    dashes: &st.dashes,
                    dash_offset: st.dash_offset,
                };
                device.canvas.stroke(
                    &path,
                    st.ctm,
                    &spec,
                    [st.stroke[0], st.stroke[1], st.stroke[2], 255],
                );
            };
        }
        let paints = matches!(
            op,
            b"f" | b"F" | b"f*" | b"S" | b"s" | b"B" | b"B*" | b"b" | b"b*" | b"n" | b"Q"
        );
        if paints {
            flush_text!();
        }

        match (op, n) {
            (b"m", 2) => {
                at = Point::new(args[0], args[1]);
                start = at;
                has_point = true;
                path.move_to(at);
            }
            (b"l", 2) if has_point => {
                at = Point::new(args[0], args[1]);
                path.line_to(at);
            }
            (b"c", 6) if has_point => {
                at = Point::new(args[4], args[5]);
                path.curve_to(
                    Point::new(args[0], args[1]),
                    Point::new(args[2], args[3]),
                    at,
                );
            }
            (b"v", 4) if has_point => {
                let from = at;
                at = Point::new(args[2], args[3]);
                path.curve_to(from, Point::new(args[0], args[1]), at);
            }
            (b"y", 4) if has_point => {
                at = Point::new(args[2], args[3]);
                path.curve_to(Point::new(args[0], args[1]), at, at);
            }
            (b"re", 4) => {
                let (x, y, w, h) = (args[0], args[1], args[2], args[3]);
                path.move_to((x, y));
                path.line_to((x + w, y));
                path.line_to((x + w, y + h));
                path.line_to((x, y + h));
                path.close_path();
                at = Point::new(x, y);
                start = at;
                has_point = true;
            }
            (b"h", 0) => {
                if has_point {
                    path.close_path();
                    at = start;
                }
            }
            (b"W", 0) => pending_clip = Some(VelloFill::NonZero),
            (b"W*", 0) => pending_clip = Some(VelloFill::EvenOdd),
            (b"n", 0) => {
                end_path!();
            }
            (b"f" | b"F", 0) => {
                fill!(VelloFill::NonZero);
                end_path!();
            }
            (b"f*", 0) => {
                fill!(VelloFill::EvenOdd);
                end_path!();
            }
            (b"S", 0) => {
                stroke!();
                end_path!();
            }
            (b"s", 0) => {
                path.close_path();
                stroke!();
                end_path!();
            }
            (b"B" | b"B*" | b"b" | b"b*", 0) => {
                if matches!(op, b"b" | b"b*") {
                    path.close_path();
                }
                fill!(if matches!(op, b"B*" | b"b*") {
                    VelloFill::EvenOdd
                } else {
                    VelloFill::NonZero
                });
                stroke!();
                end_path!();
            }

            (b"q", 0) => stack.push(st.clone()),
            (b"Q", 0) => {
                if let Some(saved) = stack.pop() {
                    while st.clips > saved.clips {
                        device.canvas.pop_clip();
                        st.clips -= 1;
                    }
                    st = saved;
                }
            }
            (b"cm", 6) => {
                st.ctm *= Affine::new([args[0], args[1], args[2], args[3], args[4], args[5]]);
            }

            (b"w", 1) => st.line_width = args[0].abs(),
            (b"J", 1) => {
                st.cap = match args[0] as i32 {
                    0 => Cap::Butt,
                    1 => Cap::Round,
                    2 => Cap::Square,
                    _ => return None,
                };
            }
            (b"j", 1) => {
                st.join = match args[0] as i32 {
                    0 => Join::Miter,
                    1 => Join::Round,
                    2 => Join::Bevel,
                    _ => return None,
                };
            }
            (b"M", 1) => st.miter_limit = args[0].max(1.0),
            (b"d", 1) => {
                st.dashes = Rc::from(parse_dash_array(last_array?)?);
                st.dash_offset = args[0];
            }
            (b"i", 1) | (b"ri", 0) => {}

            (b"g", 1) => {
                st.fill_components = 1;
                st.fill = device_color(args, 1)?;
            }
            (b"G", 1) => {
                st.stroke_components = 1;
                st.stroke = device_color(args, 1)?;
            }
            (b"rg", 3) => {
                st.fill_components = 3;
                st.fill = device_color(args, 3)?;
            }
            (b"RG", 3) => {
                st.stroke_components = 3;
                st.stroke = device_color(args, 3)?;
            }
            (b"k", 4) => {
                st.fill_components = 4;
                st.fill = device_color(args, 4)?;
            }
            (b"K", 4) => {
                st.stroke_components = 4;
                st.stroke = device_color(args, 4)?;
            }
            // Selecting a colour space also selects its initial colour: black.
            (b"cs", 0) => {
                st.fill_components = device_space_components(last_name?)?;
                st.fill = [0; 3];
            }
            (b"CS", 0) => {
                st.stroke_components = device_space_components(last_name?)?;
                st.stroke = [0; 3];
            }
            // A name among the operands is a pattern.
            (b"sc" | b"scn", _) if last_name.is_none() => {
                st.fill = device_color(args, st.fill_components)?;
            }
            (b"SC" | b"SCN", _) if last_name.is_none() => {
                st.stroke = device_color(args, st.stroke_components)?;
            }

            (b"BT", 0) => {
                if text_state_lingers {
                    return None;
                }
                text_start = Some(op_start);
                text_size = 0.0;
                text_matrix_scale = 1.0;
                text_has_font = false;
            }
            (b"BMC" | b"BDC" | b"EMC" | b"MP" | b"DP" | b"BX" | b"EX", _) => {}

            // `gs`, `Do`, `sh`, `BI`, text state outside a text object, an
            // operator with the wrong operands, or one not listed.
            _ => return None,
        }
        // Strings belong to text and to marked content only.
        if other_operands && !matches!(op, b"BDC" | b"DP") {
            return None;
        }
        n = 0;
        last_name = None;
        last_array = None;
        other_operands = false;
    }

    // A text object left open has no end to draw up to.
    if text_start.is_some() {
        return None;
    }
    flush_text!();
    if device.declined() {
        return None;
    }
    Some(device.finish())
}
