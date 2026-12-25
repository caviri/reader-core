//! A page is one operator sequence, however many compressed streams and
//! decoder windows it spans. Carry the current path, graphics state and text
//! state forward. Only an unfinished instruction is copied to the next window.
//!
//! A form that is only a coordinate system and a clip is part of the same
//! sequence, and is read in place.
//!
//! This is deliberately a subset. An unsupported instruction discards the
//! whole attempt. The caller then uses the ordinary, preflighted page reader.
//! For a page that reader would struggle with, pictures, gradients,
//! patterns and transparency can instead be lent out, one element at a
//! time, to a renderer which paints them over the page so far.

use std::borrow::Cow;
use std::collections::HashMap;
use std::rc::Rc;

use hayro::hayro_interpret::{interpret, Context, FillRule, InterpreterCache, InterpreterSettings};
use hayro::hayro_syntax::content::{ops::TypedInstruction, TypedIter};
use hayro::hayro_syntax::object::dict::keys;
use hayro::hayro_syntax::object::{Array, Dict, FromBytes, Name, Object, Stream};
use hayro::hayro_syntax::page::{Page, Resources};
use hayro::vello_cpu::kurbo::{Affine, Cap, Join, Point, Rect, Shape};
use hayro::vello_cpu::peniko::Fill;

use super::canvas::Canvas;
use super::elements::{
    inline_image_end, shading_kind, write_path, Borrowed, Graphs, Ink, Kind, Loans, Probe,
};
use super::input::Input;
use super::labels::Labels;
use super::path::Path;
use super::{
    check_stream_budget, ext_gstate_is_inert, is_inert_entry, plain_form, push_crop_clip_if_needed,
    scan_parse_f64, GState, PlainForm, MAX_SAFE_CONTENT_STREAM_BYTES, MAX_SAFE_Q_DEPTH,
};
use crate::{Raster, ReaderError, Result};

const MAX_INSTRUCTION: usize = 1024 * 1024;
const MAX_PATH_ELEMENTS: usize = 8 * 1024 * 1024;
const MAX_FORM_DEPTH: usize = 16;
/// Work allowed for painting forms again, at their length plus an overhead.
/// The first use of each is bounded by the file, but a few small forms that
/// paint one another twice are an exponential amount of drawing.
const MAX_REPEATED_FORM_BYTES: u64 = 32 * 1024 * 1024;
const FORM_OVERHEAD_BYTES: u64 = 512;
/// Decoded forms kept for their next use, each and altogether.
const MAX_KEPT_FORM_BYTES: usize = 1024 * 1024;
const MAX_KEPT_FORMS_BYTES: usize = 16 * 1024 * 1024;
const MAX_DICT_DEPTH: usize = 32;
/// Longest path written out for another renderer.
const MAX_LENT_PATH: usize = 16 * 1024;

/// The numeric text state, with initial values (ISO 32000-1 Table 104).
/// Leading comes first: it is the only one that never moves a glyph on the
/// line it is shown on.
const TEXT_SETTINGS: [(&[u8], f64); 5] = [
    (b"TL", 0.),
    (b"Tc", 0.),
    (b"Tw", 0.),
    (b"Tz", 100.),
    (b"Ts", 0.),
];
const LEADING: usize = 0;

pub(super) fn render(
    page: &Page<'_>,
    base: Affine,
    size: (u32, u32),
    input: Option<&Input<'_>>,
    settings: &InterpreterSettings,
    lend: bool,
) -> Result<Option<Raster>> {
    let annotated = if lend {
        super::has_appearances(page)
    } else {
        page.raw().get::<Object<'_>>(b"Annots").is_some()
    };
    if annotated {
        return Ok(None);
    }
    render_content(page, base, size, input, settings, lend)
}

/// The same, leaving any annotations to the caller.
pub(super) fn render_content(
    page: &Page<'_>,
    base: Affine,
    (width, height): (u32, u32),
    input: Option<&Input<'_>>,
    settings: &InterpreterSettings,
    lend: bool,
) -> Result<Option<Raster>> {
    let (Ok(w), Ok(h)) = (u16::try_from(width), u16::try_from(height)) else {
        return Ok(None);
    };
    if w == 0
        || h == 0
        || (!lend && page.raw().get::<Object<'_>>(b"Group").is_some())
        || remaps_device_colors(page.resources())
    {
        return Ok(None);
    }
    let mut renderer = Renderer::new(page, base, w, h, settings.clone());
    renderer.state.borrowed = lend.then(|| Box::new(Borrowed::new(base)));
    let accepted = if let Some(input) = input {
        input.read(|chunk| renderer.feed(chunk))?
    } else {
        let Some(stream) = page.page_stream() else {
            return Ok(None);
        };
        stream.chunks(256 * 1024).all(|chunk| renderer.feed(chunk))
    };
    renderer.finish(accepted)
}

#[derive(Clone, Default)]
struct State {
    style: GState,
    clips: usize,
    clip_elements: usize,
    fill_rgb: bool,
    stroke_rgb: bool,
    // Tf belongs to the graphics state and survives ET. Replay it when
    // starting a fresh interpreter invocation for a new text object.
    font: Vec<u8>,
    font_name: Vec<u8>,
    font_size: f64,
    // The font was selected outside a form that has resources of its own,
    // where the same name can stand for another font.
    font_is_foreign: bool,
    // The instruction that made each of TEXT_SETTINGS what it is, replayed
    // like the font. Empty for an initial value.
    text_settings: [Vec<u8>; TEXT_SETTINGS.len()],
    // Present if elements this reader does not draw may be lent out.
    borrowed: Option<Box<Borrowed>>,
}

impl State {
    /// Where the colour set by `op` goes if this reader has no use for it.
    fn ink(&mut self, op: &[u8]) -> Option<&mut Ink> {
        let borrowed = self.borrowed.as_mut()?;
        Some(if op[0].is_ascii_uppercase() {
            &mut borrowed.stroke
        } else {
            &mut borrowed.fill
        })
    }

    fn set_text(&mut self, index: usize, value: f64, raw: &[u8]) -> Option<()> {
        if raw.len() > 256 {
            return None;
        }
        let setting = &mut self.text_settings[index];
        setting.clear();
        if value != TEXT_SETTINGS[index].1 {
            setting.extend_from_slice(raw);
            setting.push(b'\n');
        }
        Some(())
    }

    fn glyphs_are_spaced(&self) -> bool {
        self.text_settings[LEADING + 1..]
            .iter()
            .any(|setting| !setting.is_empty())
    }
}

struct Renderer<'p, 'a> {
    page: &'p Page<'a>,
    // Those of the innermost form that has any, or of the page.
    resources: Resources<'a>,
    form_depth: usize,
    // Every form painted so far, with its content if that was worth keeping.
    forms: HashMap<usize, Option<Rc<Cow<'a, [u8]>>>>,
    kept_form_bytes: usize,
    form_bytes: u64,
    repeated_form_bytes: u64,
    cache: InterpreterCache<'a>,
    settings: InterpreterSettings,
    canvas: Canvas,
    state: State,
    stack: Vec<State>,
    path: Path,
    current: Point,
    first: Point,
    clip: Option<Fill>,
    window: Vec<u8>,
    text: Vec<u8>,
    in_text: bool,
    pending_font: bool,
    font_reads: super::work_limits::FontReads,
    labels: Labels,
    loans: Loans,
    graphs: Graphs,
    // The program that leads up to the text object that is open, if its
    // colours are not all this reader's.
    text_state: Option<Vec<u8>>,
    // Whether that object adds to the clip, and whether it paints at all.
    text_clips: bool,
    text_paints: bool,
    // Marked content that is open, and whether it is hidden.
    marks: Vec<bool>,
    // No more of the content stream is to come.
    at_end: bool,
    layers: HashMap<Vec<u8>, bool>,
    failure: Option<ReaderError>,
}

impl<'p, 'a> Renderer<'p, 'a> {
    fn new(
        page: &'p Page<'a>,
        base: Affine,
        w: u16,
        h: u16,
        settings: InterpreterSettings,
    ) -> Self {
        let mut canvas = Canvas::new(w, h);
        push_crop_clip_if_needed(page, base, w.into(), h.into(), &mut canvas);
        let mut state = State::default();
        state.style.ctm = base;
        state.clips = canvas.clip_depth();
        Self {
            page,
            resources: page.resources().clone(),
            form_depth: 0,
            forms: HashMap::new(),
            kept_form_bytes: 0,
            form_bytes: 0,
            repeated_form_bytes: 0,
            cache: InterpreterCache::new(),
            settings,
            canvas,
            state,
            stack: Vec::new(),
            path: Path::default(),
            current: Point::ZERO,
            first: Point::ZERO,
            clip: None,
            window: Vec::new(),
            text: Vec::new(),
            in_text: false,
            pending_font: false,
            font_reads: super::work_limits::FontReads::default(),
            labels: Labels::new(),
            loans: Loans::default(),
            graphs: Graphs::default(),
            text_state: None,
            text_clips: false,
            text_paints: true,
            marks: Vec::new(),
            at_end: false,
            layers: HashMap::new(),
            failure: None,
        }
    }

    /// Whether the page is one whose elements can be lent out.
    fn lends(&self) -> bool {
        self.state.borrowed.is_some()
    }

    /// Queue an element of the page, given the operators that paint it.
    fn lend(&mut self, kind: Kind, paint: &[u8]) -> Option<()> {
        if self.is_hidden() {
            return Some(());
        }
        let origin = self.state.borrowed.as_ref()?.origin;
        if !self.loans.accepts(kind, origin) {
            self.settle()?;
        }
        let borrowed = self.state.borrowed.as_ref()?;
        self.loans.push(kind, borrowed, &self.state.style, paint);
        Some(())
    }

    fn is_hidden(&self) -> bool {
        self.marks.contains(&true)
    }

    fn begin_marked(&mut self, op: &[u8], tag: &[u8], object: &[u8], raw: &[u8]) -> Option<()> {
        if op == b"DP" {
            return marked_content_is_inert(op, tag, object).then_some(());
        }
        if op != b"BDC" || self.marks.len() >= MAX_SAFE_Q_DEPTH {
            return None;
        }
        let hidden = if marked_content_is_inert(op, tag, object) {
            false
        } else if let Some(&hidden) = self.layers.get(raw) {
            hidden
        } else {
            let scope = (self.page.xref(), &self.cache, &self.settings);
            let hidden = !Probe::shows(raw, &self.resources, scope);
            if self.layers.len() < 4096 && raw.len() < 256 {
                self.layers.insert(raw.to_vec(), hidden);
            }
            hidden
        };
        // Part of a text object cannot be left out of it.
        if hidden && self.in_text {
            return None;
        }
        self.marks.push(hidden);
        Some(())
    }

    /// Paint what has been lent out, before anything goes on top of it, the
    /// clip changes or the names in it come to mean something else.
    fn settle(&mut self) -> Option<()> {
        let Some(element) = self.loans.take().ok()? else {
            return Some(());
        };
        let scope = (self.page.xref(), &self.cache, &self.settings);
        let resources = &self.resources;
        match self
            .canvas
            .repaint(|pixels| element.paint(resources, scope, pixels))
        {
            Ok(painted) => painted.then_some(()),
            Err(error) => {
                self.failure = Some(error);
                None
            }
        }
    }

    fn feed(&mut self, bytes: &[u8]) -> bool {
        let mut data = std::mem::take(&mut self.window);
        data.extend_from_slice(bytes);
        let Some(used) = self.consume(&data) else {
            return false;
        };
        if data.len() - used > MAX_INSTRUCTION || self.canvas.declined {
            return false;
        }
        data.drain(..used);
        self.window = data;
        true
    }

    fn finish(mut self, accepted: bool) -> Result<Option<Raster>> {
        self.at_end = true;
        let accepted = accepted && self.feed(b"\n") && self.settle().is_some();
        if let Some(error) = self.failure {
            return Err(error);
        }
        // Retrying a geometry budget violation in a renderer that
        // expands the same paths would bypass the limit.
        if self.path.len() > MAX_PATH_ELEMENTS
            || self.state.clip_elements > crate::clip_runs::MAX_ELEMENTS
        {
            return Err(ReaderError::Pdf(
                "retained page geometry exceeds safe limit".into(),
            ));
        }
        if !accepted
            || self.canvas.declined
            || !self.window.is_empty()
            || !self.is_between_objects()
            || !self.stack.is_empty()
        {
            return Ok(None);
        }
        Ok(Some(self.canvas.finish()))
    }

    // Neither a path nor a text object is open.
    fn is_between_objects(&self) -> bool {
        !self.in_text && self.path.is_empty() && self.clip.is_none()
    }

    // None = unsupported. On a short read return the start of the current
    // instruction. In particular, don't commit a number or an operator at
    // the end of the buffer until its delimiter arrives.
    fn consume(&mut self, data: &[u8]) -> Option<usize> {
        let mut pos = 0;
        let mut start = 0;
        let mut operands = [0.; 6];
        let mut count = 0;
        let mut object: Option<&[u8]> = None;
        // The first operand of the two that marked content can have.
        let mut tag = None;
        while pos < data.len() {
            let b = data[pos];
            if white(b) || b == b'%' {
                if b == b'%' {
                    let Some(end) = line_end(data, pos) else {
                        break;
                    };
                    pos = end;
                } else {
                    pos += 1;
                }
                if count == 0 && object.is_none() {
                    start = pos;
                }
                continue;
            }
            if matches!(b, b'0'..=b'9' | b'.' | b'-' | b'+') {
                let value = scan_parse_f64(data, &mut pos);
                if pos == data.len() {
                    break;
                }
                let number = value.filter(|n| n.is_finite())?;
                *operands.get_mut(count)? = number;
                count += 1;
                continue;
            }
            let from = pos;
            if matches!(b, b'/' | b'(' | b'[' | b'<') {
                if count != 0
                    || tag.is_some()
                    || object.is_some_and(|first| !first.starts_with(b"/"))
                {
                    return None;
                }
                let Some(end) = object_end(data, from)? else {
                    break;
                };
                pos = end;
                tag = object.replace(&data[from..end]);
                continue;
            }
            while pos < data.len() && !delimiter(data[pos]) {
                pos += 1;
            }
            if pos == data.len() {
                break;
            }
            if pos == from {
                return None;
            }
            let op = &data[from..pos];
            let args = &operands[..count];
            if let Some(tag) = tag.take() {
                if !self.path.is_empty() || self.clip.is_some() || !args.is_empty() {
                    return None;
                }
                if self.lends() {
                    self.begin_marked(op, tag, object?, &data[start..pos])?;
                } else {
                    marked_content_is_inert(op, tag, object?).then_some(())?;
                }
            } else if self.lends() && op == b"BI" {
                if !self.is_between_objects() || object.is_some() || !args.is_empty() {
                    return None;
                }
                let Some(end) = inline_image_end(data, pos, self.at_end)? else {
                    break;
                };
                self.lend(Kind::General, &data[start..end])?;
                pos = end;
            } else if self.lends() && op == b"EMC" {
                self.marks.pop();
            } else if self.lends() && op == b"BMC" {
                self.marks.push(false);
            } else if self.in_text || op == b"BT" {
                self.text_op(op, object, args, &data[start..pos])?;
            } else {
                if self.canvas.declined {
                    return None;
                }
                self.graphic_op(op, object, args, &data[start..pos])?;
            }
            start = pos;
            count = 0;
            object = None;
        }
        Some(start)
    }

    fn graphic_op(
        &mut self,
        op: &[u8],
        object: Option<&[u8]>,
        args: &[f64],
        raw: &[u8],
    ) -> Option<()> {
        if object.is_some() && !matches!(op, b"d" | b"cs" | b"CS") {
            if !self.is_between_objects() {
                return None;
            }
            return self.state_op(op, object, args, raw);
        }
        if self.path.len() > MAX_PATH_ELEMENTS {
            return None;
        }
        let active = !self.path.is_empty();
        let style = &mut self.state.style;
        match (op, args) {
            (b"m", &[x, y]) => {
                self.current = Point::new(x, y);
                self.first = self.current;
                self.path.move_to(self.current);
            }
            (b"l", &[x, y]) if active => {
                self.current = Point::new(x, y);
                self.path.line_to(self.current);
            }
            (b"c", &[x1, y1, x2, y2, x, y]) if active => {
                self.cubic((x1, y1).into(), (x2, y2).into(), (x, y).into());
            }
            (b"v", &[x2, y2, x, y]) if active => {
                self.cubic(self.current, (x2, y2).into(), (x, y).into());
            }
            (b"y", &[x1, y1, x, y]) if active => {
                self.cubic((x1, y1).into(), (x, y).into(), (x, y).into());
            }
            (b"re", &[x, y, w, h]) => {
                self.first = Point::new(x, y);
                self.current = self.first;
                self.path.move_to(self.first);
                self.path.line_to((x + w, y));
                self.path.line_to((x + w, y + h));
                self.path.line_to((x, y + h));
                self.path.close_path();
            }
            (b"h", []) if active => {
                self.path.close_path();
                self.current = self.first;
            }
            (b"W" | b"W*", []) if self.clip.is_none() => {
                self.clip = Some(if op == b"W*" {
                    Fill::EvenOdd
                } else {
                    Fill::NonZero
                });
            }
            (b"S" | b"s" | b"f" | b"F" | b"f*" | b"B" | b"B*" | b"b" | b"b*" | b"n", []) => {
                if active && matches!(op, b"s" | b"b" | b"b*") {
                    self.path.close_path();
                }
                let fills = matches!(op, b"f" | b"F" | b"f*" | b"B" | b"B*" | b"b" | b"b*");
                let strokes = matches!(op, b"S" | b"s" | b"B" | b"B*" | b"b" | b"b*");
                let hidden = self.is_hidden();
                let style = &self.state.style;
                // Both paints are one object, which a constant opacity is for.
                let blended =
                    fills && strokes && (style.fill_alpha < 1. || style.stroke_alpha < 1.);
                // The long ones are stroked in parts, which must not overlap.
                if strokes && style.stroke_alpha < 1. && self.path.small().is_none() {
                    return None;
                }
                let foreign = active
                    && self.state.borrowed.as_ref().is_some_and(|b| {
                        (fills || strokes) && (b.is_complex() || blended)
                            || fills && b.fill.is_set()
                            || strokes && b.stroke.is_set()
                    });
                if hidden {
                } else if foreign {
                    // Longer paths belong to the renderers below.
                    if self.path.len() > MAX_LENT_PATH {
                        return None;
                    }
                    let mut paint = Vec::new();
                    write_path(&mut paint, self.path.iter());
                    paint.extend_from_slice(op);
                    let kind = match &self.state.borrowed {
                        Some(borrowed) if fills => borrowed.fill_kind(&self.resources),
                        _ => Kind::General,
                    };
                    self.lend(kind, &paint)?;
                } else {
                    if fills || strokes {
                        self.settle()?;
                    }
                    if fills {
                        self.canvas
                            .fill(&self.path, &self.state.style, op.ends_with(b"*"));
                    }
                    if strokes {
                        self.canvas.stroke_path(&self.path, &self.state.style);
                    }
                }
                // W/W* changes the clip only after the path has been painted.
                if let Some(rule) = self.clip.take() {
                    self.settle()?;
                    self.charge_clip(self.path.len() + 1)?;
                    self.canvas.clip(
                        self.path
                            .iter()
                            .map(|el| self.state.style.ctm * el)
                            .collect(),
                        rule,
                    );
                    self.state.clips = self.canvas.clip_depth();
                }
                self.path.clear();
            }
            _ if active || self.clip.is_some() => return None,
            (b"q", []) if self.stack.len() < MAX_SAFE_Q_DEPTH => {
                self.stack.push(self.state.clone())
            }
            (b"Q", []) => {
                let saved = self.stack.pop()?;
                if saved.clips != self.canvas.clip_depth() {
                    self.settle()?;
                }
                self.state = saved;
                self.canvas.restore_clips(self.state.clips);
            }
            (b"cm", &[a, b, c, d, e, f]) => {
                style.ctm *= Affine::new([a, b, c, d, e, f]);
                if !style.ctm.is_finite() || style.ctm.determinant() == 0. {
                    return None;
                }
                if let Some(borrowed) = &mut self.state.borrowed {
                    borrowed.user *= Affine::new([a, b, c, d, e, f]);
                }
            }
            (b"w", &[width]) if width >= 0. => style.line_width = width,
            (b"J", &[cap]) => {
                style.line_cap = match cap {
                    0. => Cap::Butt,
                    1. => Cap::Round,
                    2. => Cap::Square,
                    _ => return None,
                }
            }
            (b"j", &[join]) => {
                style.line_join = match join {
                    0. => Join::Miter,
                    1. => Join::Round,
                    2. => Join::Bevel,
                    _ => return None,
                }
            }
            (b"M", &[limit]) if limit >= 1. => style.miter_limit = limit,
            (b"d", &[phase]) if object.is_some_and(|a| a.starts_with(b"[")) => {
                let arr_bytes = object?;
                // Fast inline numeric array parser for simple `[a b ...]` dash
                // patterns; falls back to `TypedIter` if comments or non-simple
                // tokens appear inside the array.
                let pattern = if let Some(inner) = arr_bytes
                    .strip_prefix(b"[")
                    .and_then(|s| s.strip_suffix(b"]"))
                {
                    let mut fast = Vec::new();
                    let mut pos = 0usize;
                    let mut ok = true;
                    while pos < inner.len() {
                        while pos < inner.len()
                            && matches!(inner[pos], b' ' | b'\t' | b'\r' | b'\n' | 0x00 | 0x0c)
                        {
                            pos += 1;
                        }
                        if pos >= inner.len() {
                            break;
                        }
                        if fast.len() > 256 {
                            ok = false;
                            break;
                        }
                        let Some(v) = scan_parse_f64(inner, &mut pos) else {
                            ok = false;
                            break;
                        };
                        if pos < inner.len()
                            && !matches!(inner[pos], b' ' | b'\t' | b'\r' | b'\n' | 0x00 | 0x0c)
                        {
                            ok = false;
                            break;
                        }
                        fast.push(v);
                    }
                    if ok {
                        fast
                    } else {
                        let mut iter = TypedIter::new(raw);
                        let TypedInstruction::DashPattern(dash) = iter.next()? else {
                            return None;
                        };
                        dash.0.iter::<f64>().take(257).collect()
                    }
                } else {
                    let mut iter = TypedIter::new(raw);
                    let TypedInstruction::DashPattern(dash) = iter.next()? else {
                        return None;
                    };
                    dash.0.iter::<f64>().take(257).collect()
                };
                set_dash(style, pattern, phase)?;
            }
            (b"CS" | b"cs", []) => {
                let name = Name::new(object?.strip_prefix(b"/")?)?;
                let rgb = match name.as_ref() {
                    b"DeviceRGB" => true,
                    b"DeviceGray" => false,
                    _ => {
                        self.state.ink(op)?.set_space(raw);
                        return Some(());
                    }
                };
                if let Some(ink) = self.state.ink(op) {
                    ink.clear();
                }
                let style = &mut self.state.style;
                if op == b"CS" {
                    self.state.stroke_rgb = rgb;
                    style.stroke_rgb = [0.; 3];
                } else {
                    self.state.fill_rgb = rgb;
                    style.fill_rgb = [0.; 3];
                }
            }
            (b"rg" | b"RG" | b"g" | b"G" | b"SC" | b"SCN" | b"sc" | b"scn", _) => {
                let stroking = op[0].is_ascii_uppercase();
                let chosen = matches!(op, b"rg" | b"RG" | b"g" | b"G");
                if let Some(ink) = self.state.ink(op).filter(|ink| ink.is_set()) {
                    if !chosen {
                        ink.set_color(raw);
                        return Some(());
                    }
                    ink.clear();
                }
                let style = &mut self.state.style;
                let (is_rgb, color) = if stroking {
                    (&mut self.state.stroke_rgb, &mut style.stroke_rgb)
                } else {
                    (&mut self.state.fill_rgb, &mut style.fill_rgb)
                };
                match op {
                    b"rg" | b"RG" => *is_rgb = true,
                    b"g" | b"G" => *is_rgb = false,
                    _ => {}
                }
                *color = match (*is_rgb, args) {
                    (true, &[r, g, b]) => [r, g, b],
                    (false, &[v]) => [v; 3],
                    _ => return None,
                }
                .map(|v| v.clamp(0., 1.) as f32);
            }
            _ => return self.state_op(op, object, args, raw),
        }
        Some(())
    }

    fn charge_clip(&mut self, elements: usize) -> Option<()> {
        self.state.clip_elements += elements;
        (self.state.clip_elements <= crate::clip_runs::MAX_ELEMENTS).then_some(())
    }

    // What may stand between two graphics objects and is not itself one,
    // apart from the operators above.
    fn state_op(
        &mut self,
        op: &[u8],
        object: Option<&[u8]>,
        args: &[f64],
        raw: &[u8],
    ) -> Option<()> {
        match (op, args) {
            (b"Do", []) => self.x_object(object?),
            (b"sh", []) if self.lends() => {
                let name = Name::new(object?.strip_prefix(b"/")?)?;
                let kind = shading_kind(&self.resources, &name)?;
                self.lend(kind, raw)
            }
            (b"scn" | b"SCN", _) if object.is_some_and(|name| name.starts_with(b"/")) => {
                let ink = self.state.ink(op).filter(|ink| ink.is_set())?;
                ink.set_color(raw);
                Some(())
            }
            (b"k" | b"K", [_, _, _, _]) => {
                self.state.ink(op)?.set_space(raw);
                Some(())
            }
            (b"gs", []) if self.lends() => self.graphics_state(object?, raw),
            (b"Tr", &[mode]) => {
                self.state.borrowed.as_mut()?.mode = text_mode(mode)?;
                Some(())
            }
            (b"Tf" | b"TL" | b"Tc" | b"Tw" | b"Tz" | b"Ts", _) => {
                self.text_setting(op, object, args, raw)
            }
            _ => self.inert_op(op, object, args),
        }
    }

    fn graphics_state(&mut self, object: &[u8], raw: &[u8]) -> Option<()> {
        let name = Name::new(object.strip_prefix(b"/")?)?;
        let dict = self.resources.get_ext_g_state(&name)?;
        let borrowed = self.state.borrowed.as_mut()?;
        if ext_gstate_is_inert(&dict) && !borrowed.has_states() {
            return Some(());
        }
        let mut opacity = false;
        let mut complex = false;
        let style = &mut self.state.style;
        for key in dict.keys() {
            match key.as_ref() {
                key @ (b"ca" | b"CA") => {
                    let alpha = dict.get::<f32>(key)?.clamp(0., 1.);
                    if key == b"ca" {
                        style.fill_alpha = alpha;
                    } else {
                        style.stroke_alpha = alpha;
                    }
                    opacity = true;
                }
                b"LW" => style.line_width = dict.get::<f64>(b"LW").filter(|w| *w >= 0.)?,
                b"ML" => style.miter_limit = dict.get::<f64>(b"ML").filter(|m| *m >= 1.)?,
                b"LC" => {
                    style.line_cap = match dict.get::<i32>(b"LC")? {
                        0 => Cap::Butt,
                        1 => Cap::Round,
                        2 => Cap::Square,
                        _ => return None,
                    }
                }
                b"LJ" => {
                    style.line_join = match dict.get::<i32>(b"LJ")? {
                        0 => Join::Miter,
                        1 => Join::Round,
                        2 => Join::Bevel,
                        _ => return None,
                    }
                }
                b"D" => {
                    let dash = dict.get::<Array<'_>>(b"D")?;
                    let mut parts = dash.flex_iter();
                    let pattern = parts.next::<Array<'_>>()?;
                    let phase = parts.next::<f64>().unwrap_or(0.);
                    let pattern = pattern.iter::<f64>().take(257).collect();
                    set_dash(style, pattern, phase)?;
                }
                // Text and transfer functions belong to other readers.
                key @ (b"Font" | b"TR" | b"TR2") => {
                    is_inert_entry(&dict, key).then_some(())?;
                }
                key => complex |= !is_inert_entry(&dict, key),
            }
        }
        if opacity || complex || borrowed.has_states() {
            borrowed.push_state(raw, complex)?;
        }
        Some(())
    }

    // A form that only places its content is read in place. Of the others, and
    // of images, the page gets the picture.
    fn x_object(&mut self, object: &[u8]) -> Option<()> {
        let Some(borrowed) = &self.state.borrowed else {
            return self.form(object);
        };
        if self.is_hidden() {
            return Some(());
        }
        let plain = borrowed.is_plain() && borrowed.mode < 4.;
        let name = Name::new(object.strip_prefix(b"/")?)?;
        let stream = self.resources.get_x_object(&name)?;
        let dict = stream.dict();
        let is_form = dict.get::<Name<'_>>(keys::SUBTYPE).as_deref() == Some(b"Form");
        let kind = if is_form && self.graphs.is_graph(&self.resources, name.as_ref()) {
            Kind::Graph
        } else {
            let in_place = plain
                && is_form
                && plain_form(dict).is_some()
                && !dict
                    .get::<Dict<'_>>(keys::RESOURCES)
                    .is_some_and(|own| remaps_device_colors(&Resources::new(own)));
            if in_place {
                return self.form(object);
            }
            Kind::General
        };
        self.lend(kind, &[object, b" Do"].concat())
    }

    // Accepts what cannot change an opaque RGB raster. Every other extended
    // graphics state is declined, so that one stating initial values never
    // has anything to reset.
    fn inert_op(&self, op: &[u8], object: Option<&[u8]>, args: &[f64]) -> Option<()> {
        match (op, object, args) {
            (b"EMC", None, []) | (b"i", None, [_]) => Some(()),
            (b"ri" | b"BMC" | b"MP", Some(name), []) => name.starts_with(b"/").then_some(()),
            (b"gs", Some(name), []) => {
                let name = Name::new(name.strip_prefix(b"/")?)?;
                let dict = self.resources.get_ext_g_state(&name)?;
                ext_gstate_is_inert(&dict).then_some(())
            }
            _ => None,
        }
    }

    // The text state belongs to the graphics state, inside a text object or
    // out of it. Only text ever reads it, so carry the instructions along.
    fn text_setting(
        &mut self,
        op: &[u8],
        object: Option<&[u8]>,
        args: &[f64],
        raw: &[u8],
    ) -> Option<()> {
        match (op, object, args) {
            (b"Tf", Some(name), &[size]) if name.starts_with(b"/") && raw.len() <= 4096 => {
                let state = &mut self.state;
                state.font_name.clear();
                state.font_name.extend_from_slice(&name[1..]);
                state.font_size = size;
                state.font.clear();
                state.font.extend_from_slice(raw);
                state.font.push(b'\n');
                state.font_is_foreign = false;
                Some(())
            }
            (_, None, &[value]) => {
                let index = TEXT_SETTINGS.iter().position(|(name, _)| *name == op)?;
                self.state.set_text(index, value, raw)
            }
            _ => None,
        }
    }

    // Paint a form as if its content stood here between q and Q, after
    // concatenating its matrix and clipping to its box (ISO 32000-1 §8.10.1).
    fn form(&mut self, name: &[u8]) -> Option<()> {
        if self.form_depth >= MAX_FORM_DEPTH {
            return None;
        }
        let name = Name::new(name.strip_prefix(b"/")?)?;
        let stream = self.resources.get_x_object(&name)?;
        let dict = stream.dict();
        // The interpreter paints nothing at all without a subtype.
        if !dict.contains_key(keys::SUBTYPE) {
            return None;
        }
        let PlainForm { matrix, bbox } = plain_form(dict)?;
        let content = self.form_content(&stream)?;

        let saved = self.state.clone();
        // A stray Q in the form must not reach the states of its parent.
        let stack = std::mem::take(&mut self.stack);
        let mut outer = None;
        if let Some(own) = dict.get::<Dict<'a>>(keys::RESOURCES) {
            let own = Resources::new(own);
            if remaps_device_colors(&own) {
                return None;
            }
            self.settle()?;
            outer = Some(std::mem::replace(&mut self.resources, own));
            self.layers.clear();
            self.font_reads.change_scope();
            self.labels.forget();
            self.state.font_is_foreign = !self.state.font.is_empty();
        }

        let ctm = self.state.style.ctm * matrix;
        if !ctm.is_finite() || ctm.determinant() == 0. {
            return None;
        }
        self.state.style.ctm = ctm;
        if let Some(borrowed) = &mut self.state.borrowed {
            borrowed.origin = ctm;
            borrowed.user = Affine::IDENTITY;
        }
        if !box_covers(bbox, ctm, self.canvas.bounds()) {
            self.settle()?;
            let outline = ctm * bbox.to_path(0.1);
            self.charge_clip(outline.elements().len() + 1)?;
            self.canvas.clip(outline, Fill::NonZero);
            self.state.clips = self.canvas.clip_depth();
        }

        self.form_depth += 1;
        let outer_end = std::mem::replace(&mut self.at_end, true);
        let used = self.consume(&content)?;
        // The end of the stream delimits its last token.
        let mut tail = content[used..].to_vec();
        if tail.len() > MAX_INSTRUCTION {
            return None;
        }
        tail.push(b'\n');
        if self.consume(&tail)? != tail.len()
            || !self.is_between_objects()
            || !self.stack.is_empty()
        {
            return None;
        }
        self.at_end = outer_end;
        self.form_depth -= 1;

        if outer.is_some() || saved.clips != self.canvas.clip_depth() {
            self.settle()?;
        }
        if let Some(outer) = outer {
            self.resources = outer;
            self.layers.clear();
            self.font_reads.change_scope();
            self.labels.forget();
        }
        self.stack = stack;
        self.state = saved;
        self.canvas.restore_clips(self.state.clips);
        Some(())
    }

    fn form_content(&mut self, stream: &Stream<'a>) -> Option<Rc<Cow<'a, [u8]>>> {
        let id = stream.dict().data().as_ptr() as usize;
        let known = self.forms.get(&id).cloned();
        let content = match &known {
            Some(Some(content)) => content.clone(),
            _ => {
                check_stream_budget(stream, MAX_SAFE_CONTENT_STREAM_BYTES, false).ok()?;
                Rc::new(stream.decoded().ok()?)
            }
        };
        let len = content.len();
        if known.is_some() {
            self.repeated_form_bytes += len as u64 + FORM_OVERHEAD_BYTES;
        } else {
            self.form_bytes += len as u64;
            let keep =
                len <= MAX_KEPT_FORM_BYTES && self.kept_form_bytes + len <= MAX_KEPT_FORMS_BYTES;
            if keep {
                self.kept_form_bytes += len;
            }
            self.forms.insert(id, keep.then(|| content.clone()));
        }
        (self.repeated_form_bytes <= MAX_REPEATED_FORM_BYTES
            && self.form_bytes <= MAX_SAFE_CONTENT_STREAM_BYTES)
            .then_some(content)
    }

    fn cubic(&mut self, a: Point, b: Point, end: Point) {
        // Endpoint control points are a reparameterization of the line.
        if a == self.current && b == end {
            self.path.line_to(end);
        } else {
            self.path.curve_to(a, b, end);
        }
        self.current = end;
    }

    fn text_op(
        &mut self,
        op: &[u8],
        object: Option<&[u8]>,
        args: &[f64],
        raw: &[u8],
    ) -> Option<()> {
        match (op, object, args) {
            (b"BT", None, []) if !self.in_text && self.path.is_empty() && self.clip.is_none() => {
                self.in_text = true;
                self.text_state = None;
                let mode = self.state.borrowed.as_ref().map_or(0., |b| b.mode);
                self.text_clips = mode >= 4.;
                self.text_paints = !matches!(mode as u8, 3 | 7);
                if self
                    .state
                    .borrowed
                    .as_ref()
                    .is_some_and(|b| !b.is_plain() || mode != 0.)
                {
                    self.keep_text_state();
                }
                self.labels.begin();
                self.pending_font = !self.state.font.is_empty();
                for setting in &self.state.text_settings {
                    self.text.extend_from_slice(setting);
                }
            }
            (b"ET", None, []) if self.in_text => self.in_text = false,
            (b"Tf", ..) => {
                // Tf sets a pair of text-state values. No operator in this
                // subset reads them until a show, and ET leaves them intact.
                // Do not resolve (or even buffer) a superseded selection.
                if !self.state.font_is_foreign && self.state.font.strip_suffix(b"\n") == Some(raw) {
                    return Some(());
                }
                self.text_setting(op, object, args, raw)?;
                self.pending_font = true;
                self.labels.observe(op, args, 0..0);
                return Some(());
            }
            (b"TL" | b"Tc" | b"Tw" | b"Tz" | b"Ts", ..) => {
                self.text_setting(op, object, args, raw)?;
            }
            // Also sets the leading to -ty. As a setting it is replayed ahead
            // of BT, which discards the move and keeps the leading.
            (b"TD", None, &[_, y]) => self.state.set_text(LEADING, -y, raw)?,
            (b"Tj" | b"'" | b"TJ", ..) if self.state.font_is_foreign => return None,
            (b"Td", None, [_, _]) | (b"Tm", None, [_, _, _, _, _, _]) | (b"T*", None, []) => {}
            (b"Tj" | b"'", Some(s), []) if s.starts_with(b"(") || s.starts_with(b"<") => {}
            (b"TJ", Some(s), []) if s.starts_with(b"[") => {}
            (b"Tr", None, &[mode]) if self.in_text && self.lends() => {
                let mode = text_mode(mode)?;
                self.keep_text_state();
                self.text_clips |= mode >= 4.;
                self.text_paints |= !matches!(mode as u8, 3 | 7);
                self.state.borrowed.as_mut()?.mode = mode;
            }
            (
                b"rg" | b"RG" | b"g" | b"G" | b"k" | b"K" | b"cs" | b"CS" | b"sc" | b"SC" | b"scn"
                | b"SCN" | b"gs" | b"w" | b"J" | b"j" | b"M" | b"d",
                ..,
            ) if self.in_text && self.lends() => {
                // Part of the text object, and of the state it leaves behind.
                self.keep_text_state();
                self.in_text = false;
                let accepted = self.graphic_op(op, object, args, raw);
                self.in_text = true;
                accepted?;
            }
            // Tr and colour changes require more state than this replay
            // carries. What has no effect need not be replayed.
            _ if self.in_text => return self.inert_op(op, object, args),
            _ => return None,
        }
        if self.pending_font && matches!(op, b"Tj" | b"TJ" | b"'") {
            let name = Name::new(&self.state.font_name)?;
            if !self.font_reads.select(&self.resources, &name) {
                return None;
            }
            self.text.extend_from_slice(&self.state.font);
            self.pending_font = false;
        }
        if !matches!(op, b"BT" | b"ET") {
            let start = self.text.len();
            self.labels.observe(op, args, start..start + raw.len());
        }
        self.text.extend_from_slice(raw);
        self.text.push(b'\n');
        if self.text.len() > MAX_INSTRUCTION {
            return None;
        }
        if !self.in_text {
            let text = std::mem::take(&mut self.text);
            if let Some(state) = self.text_state.take() {
                let program = [state, text].concat();
                if self.text_paints {
                    self.lend(Kind::General, &[b"Q q\n", &program[..]].concat())?;
                }
                if self.text_clips {
                    self.settle()?;
                    let origin = self.state.borrowed.as_ref()?.origin;
                    let scope = (self.page.xref(), &self.cache, &self.settings);
                    let bounds = self.canvas.bounds();
                    let clips = Probe::text_clip(&program, &self.resources, scope, origin, bounds);
                    if clips.is_empty() {
                        // Not a glyph to see anything through.
                        self.canvas.clip(Default::default(), Fill::NonZero);
                    }
                    for clip in clips {
                        self.charge_clip(clip.path.elements().len() + 1)?;
                        let rule = match clip.fill {
                            FillRule::NonZero => Fill::NonZero,
                            FillRule::EvenOdd => Fill::EvenOdd,
                        };
                        self.canvas.clip(clip.path, rule);
                    }
                    self.state.clips = self.canvas.clip_depth();
                }
            } else if !self.is_hidden() {
                self.settle()?;
                self.text = text;
                self.interpret_text();
            }
            self.text.clear();
        }
        Some(())
    }

    // The state a text object began with, once it is known to matter.
    fn keep_text_state(&mut self) {
        if self.text_state.is_none() {
            let mut state = Vec::new();
            if let Some(borrowed) = &self.state.borrowed {
                borrowed.write(&self.state.style, &mut state);
            }
            self.text_state = Some(state);
        }
    }

    fn interpret_text(&mut self) {
        self.canvas.begin_type(self.state.style.fill_rgb);
        // Cached advances know nothing of spacing, scale or rise.
        if !self.state.glyphs_are_spaced()
            && self.labels.draw(
                &self.resources,
                &mut self.canvas,
                self.state.style.ctm,
                &self.state.font_name,
                self.state.font_size,
                &self.text,
            )
        {
            return;
        }
        let mut ctx = Context::new(
            self.state.style.ctm,
            self.canvas.bounds(),
            &self.cache,
            self.page.xref(),
            self.settings.clone(),
        );
        interpret(
            TypedIter::new(&self.text),
            &self.resources,
            &mut ctx,
            &mut self.canvas,
        );
        if let Some(metrics) = self.canvas.measuring.take() {
            self.labels.remember(metrics);
        }
    }
}

fn set_dash(style: &mut GState, pattern: Vec<f64>, phase: f64) -> Option<()> {
    let period: f64 = pattern.iter().sum();
    if pattern.len() > 256
        || pattern.iter().any(|&v| v < 0.)
        || !period.is_finite()
        || (!pattern.is_empty() && period == 0.)
    {
        return None;
    }
    style.dash_array = pattern;
    style.dash_offset = if period == 0. {
        0.
    } else {
        let cycle = if style.dash_array.len() % 2 == 1 {
            period * 2.
        } else {
            period
        };
        phase.rem_euclid(cycle)
    };
    Some(())
}

fn text_mode(mode: f64) -> Option<f64> {
    (mode.fract() == 0. && (0. ..=7.).contains(&mode)).then_some(mode)
}

// The device operators then stand for other colour spaces.
fn remaps_device_colors(resources: &Resources<'_>) -> bool {
    [b"DefaultGray".as_slice(), b"DefaultRGB"]
        .iter()
        .any(|name| Name::new(name).is_some_and(|n| resources.get_color_space(&n).is_some()))
}

// Whether clipping to a transformed box would leave every pixel as it is.
// Allow for rounding: a page wrapped in a form has the two edges coincide.
fn box_covers(bbox: Rect, ctm: Affine, view: Rect) -> bool {
    let view = view.inflate(-1e-3, -1e-3);
    let inverse = ctm.inverse();
    [
        (view.x0, view.y0),
        (view.x1, view.y0),
        (view.x1, view.y1),
        (view.x0, view.y1),
    ]
    .into_iter()
    .map(|corner| inverse * Point::from(corner))
    .all(|p| p.x >= bbox.x0 && p.x <= bbox.x1 && p.y >= bbox.y0 && p.y <= bbox.y1)
}

// Marked content with properties. A sequence can belong to a layer that is
// switched off, through a property list named in the resources or an /OC
// entry, so accept only an inline dictionary that states no such thing. A
// marked point encloses nothing which could be hidden.
fn marked_content_is_inert(op: &[u8], tag: &[u8], properties: &[u8]) -> bool {
    let inline = properties.starts_with(b"<<");
    match op {
        b"DP" => inline || properties.starts_with(b"/"),
        b"BDC" => {
            inline
                && tag
                    .strip_prefix(b"/")
                    .and_then(Name::new)
                    .is_some_and(|tag| tag.as_ref() != b"OC")
                && Dict::from_bytes(properties).is_some_and(|dict| !dict.contains_key(keys::OC))
        }
        _ => false,
    }
}

fn white(b: u8) -> bool {
    matches!(b, 0 | 9 | 10 | 12 | 13 | 32)
}

fn delimiter(b: u8) -> bool {
    white(b)
        || matches!(
            b,
            b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'/' | b'%' | b'{' | b'}'
        )
}

fn line_end(data: &[u8], start: usize) -> Option<usize> {
    data[start..]
        .iter()
        .position(|b| matches!(b, b'\r' | b'\n'))
        .map(|n| start + n + 1)
}

// The end of a dictionary, whose values can be dictionaries, and whose
// strings and comments can hold anything that looks like the end of one.
// Like object_end, Some(None) is a short read and None is not supported.
fn dict_end(data: &[u8], start: usize) -> Option<Option<usize>> {
    let mut i = start;
    let mut depth = 0;
    while i < data.len() {
        match data[i] {
            b @ (b'<' | b'>') => {
                let Some(&next) = data.get(i + 1) else { break };
                if b == b'<' && next != b'<' {
                    let Some(end) = object_end(data, i)? else {
                        break;
                    };
                    i = end;
                    continue;
                }
                if next != b {
                    return None;
                }
                i += 2;
                if b == b'<' {
                    depth += 1;
                    if depth > MAX_DICT_DEPTH {
                        return None;
                    }
                } else {
                    depth -= 1;
                    if depth == 0 {
                        return Some(Some(i));
                    }
                }
            }
            b'(' => {
                let Some(end) = object_end(data, i)? else {
                    break;
                };
                i = end;
            }
            b'%' => {
                let Some(end) = line_end(data, i) else { break };
                i = end;
            }
            b')' | b'{' | b'}' => return None,
            _ => i += 1,
        }
    }
    Some(None)
}

// Only names, strings, flat arrays and the dictionaries of marked content
// are operands of the supported subset. A literal string may contain escaped
// or nested parentheses, apparent operators, comments and array delimiters.
fn object_end(data: &[u8], start: usize) -> Option<Option<usize>> {
    let mut i = start + 1;
    let mut depth = 0;
    match data[start] {
        b'/' => {
            while i < data.len() && !delimiter(data[i]) {
                i += 1;
            }
            return Some((i < data.len()).then_some(i));
        }
        b'(' => depth = 1,
        b'<' => {
            if data.get(i) == Some(&b'<') {
                return dict_end(data, start);
            }
            return Some(data[i..].iter().position(|&b| b == b'>').map(|n| i + n + 1));
        }
        _ => {}
    }
    while i < data.len() {
        let b = data[i];
        i += 1;
        if depth > 0 {
            match b {
                b'\\' => i += 1,
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth == 0 && data[start] == b'(' {
                        return Some(Some(i));
                    }
                }
                _ => {}
            }
        } else {
            match b {
                b'(' => depth = 1,
                b']' => return Some(Some(i)),
                b'[' => return None,
                b'%' => {
                    let Some(end) = line_end(data, i) else { break };
                    i = end;
                }
                _ => {}
            }
        }
    }
    Some(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hayro::hayro_syntax::Pdf;
    use std::sync::Arc;

    fn document() -> Pdf {
        // The syntax reader reconstructs the index for this small document.
        Pdf::new(Arc::new(
            b"%PDF-1.7
1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj
3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 40 40]
    /Resources << /Font << /Text 4 0 R >> >> >> endobj
4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj
trailer << /Root 1 0 R /Size 5 >>
%%EOF"
                .to_vec(),
        ))
        .unwrap()
    }

    #[test]
    fn an_exhausted_geometry_budget_never_retries_unbounded() {
        let pdf = document();
        let page = pdf.pages().first().unwrap();
        let mut renderer = Renderer::new(page, Affine::IDENTITY, 40, 40, crate::fonts::settings());
        renderer.state.clip_elements = crate::clip_runs::MAX_ELEMENTS;
        let accepted = renderer.feed(b"10 10 20 20 re W n\n");
        assert!(!accepted);
        assert!(renderer.finish(accepted).is_err());
    }

    #[test]
    fn the_decoder_can_stop_in_any_token() {
        let pdf = document();
        let page = pdf.pages().first().unwrap();
        let ops = br"q 0 0 35 35 re W* n
/D#65viceRGB cs .12 .24 .56 sc 2 4 19 7 re f
/DeviceGr#61y CS 0 G
[3 % ] 999
2 1] -2 d 1 0 0 RG 1.25 w 3 17 m 21 27 24.75 14 v 31 21 36 15 y S
BT /Text 6 Tf 1 26 Td (A\(B\) (ET)%\134) Tj ET
BT 2 32 Td [(x]) 18 <4142>] TJ ET Q % final comment";
        let paint = |parts: &[&[u8]]| {
            let mut renderer =
                Renderer::new(page, Affine::IDENTITY, 40, 40, crate::fonts::settings());
            for part in parts {
                assert!(renderer.feed(part));
            }
            renderer.finish(true).unwrap().unwrap().rgba
        };
        let expected = paint(&[ops]);
        assert!(expected.chunks_exact(4).any(|px| px[0] < 100));
        for i in 0..=ops.len() {
            let got = paint(&[&ops[..i], &ops[i..]]);
            assert!(got == expected, "split at {i}");
        }
        assert!(paint(&ops.chunks(1).collect::<Vec<_>>()) == expected);
    }

    #[test]
    fn never_accept_partial_state_or_an_unimplemented_text_setting() {
        let pdf = document();
        let page = pdf.pages().first().unwrap();
        for tail in [
            "q",
            "Q",
            "1 2 m",
            "3 4",
            "W",
            "BT /Text 2 Tf (unfinished",
            "BT /Text 12 Tf 7 Tr (clip) Tj ET",
            "/Layer /Invisible BDC 1 g 10 10 10 10 re f EMC",
            "/Im Do",
        ] {
            let mut renderer =
                Renderer::new(page, Affine::IDENTITY, 40, 40, crate::fonts::settings());
            assert!(renderer.feed(b"1 0 0 rg 0 0 40 40 re f\n"));
            assert!(
                !renderer.feed(tail.as_bytes()) || renderer.finish(true).unwrap().is_none(),
                "{tail}"
            );
        }
    }

    /// The document above with a page of `size` points and other resources.
    /// `objects` are numbered from 5.
    fn page_with(size: u32, resources: &str, content: &str, objects: &[String]) -> Pdf {
        let mut data = format!(
            "%PDF-1.7
1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj
3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 {size} {size}] /Contents 4 0 R
    /Resources << {resources} >> >> endobj
4 0 obj {} endobj\n",
            stream("", content)
        );
        for (i, object) in objects.iter().enumerate() {
            data += &format!("{} 0 obj {object} endobj\n", i + 5);
        }
        data += "trailer << /Root 1 0 R >>\n%%EOF";
        Pdf::new(Arc::new(data.into_bytes())).unwrap()
    }

    fn stream(entries: &str, content: &str) -> String {
        format!(
            "<< {entries} /Length {} >> stream\n{content}\nendstream",
            content.len()
        )
    }

    fn form(entries: &str, content: &str) -> String {
        stream(&format!("/Type /XObject /Subtype /Form {entries}"), content)
    }

    /// Page one through this reader, at one pixel a point.
    fn paint(pdf: &Pdf) -> Option<Vec<u8>> {
        let page = &pdf.pages()[0];
        let (w, h) = page.render_dimensions();
        let base = super::super::page_to_device_affine(page, 1., 1.);
        let raster = render(
            page,
            base,
            (w as u32, h as u32),
            None,
            &crate::fonts::settings(),
            false,
        )
        .unwrap()?;
        Some(raster.rgba)
    }

    /// The largest channel difference between this reader and the interpreter.
    fn off_from_hayro(pdf: &Pdf) -> u8 {
        let ours = paint(pdf).expect("a supported page");
        let settings = hayro::PixmapSettings {
            bg_color: hayro::vello_cpu::color::AlphaColor::from_rgba8(255, 255, 255, 255),
            ..Default::default()
        };
        let reference = hayro::render(
            &pdf.pages()[0],
            &hayro::RenderCache::new(),
            &InterpreterSettings::default(),
            &hayro::RenderSettings {
                hinting: false,
                glyph_caching: false,
                ..Default::default()
            },
            &settings,
        );
        let reference = reference.data_as_u8_slice();
        assert_eq!(ours.len(), reference.len());
        assert!(
            reference.chunks_exact(4).any(|px| px[1] < 128),
            "blank page"
        );
        ours.iter()
            .zip(reference)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap()
    }

    fn pixel(image: &[u8], side: usize, x: usize, y: usize) -> [u8; 3] {
        let i = ((side - 1 - y) * side + x) * 4;
        [image[i], image[i + 1], image[i + 2]]
    }

    const RED: [u8; 3] = [255, 0, 0];
    const BLUE: [u8; 3] = [0, 0, 255];
    const WHITE: [u8; 3] = [255, 255, 255];

    const STATES: &str = "/ExtGState << /Plain << /Type /ExtGState /ca 1 /BM /Normal /SA true >>
        /Faint << /ca .5 >> /Wide << /LW 9 >> >>
        /Properties << /Note << /MCID 3 >> >>
        /Font << /Text << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >>";

    /// Whether `op` is accepted before a mark, and if so that it, like a
    /// comment in its place, leaves the page alone.
    fn is_ignored(op: &str) -> bool {
        let draw = |op: &str| {
            let content = format!(
                "1 0 0 rg {op}\n5 5 20 20 re f 0 0 1 rg
                 BT {op}\n/Text 30 Tf 8 10 Td (M) Tj ET 1 1 3 3 re f"
            );
            paint(&page_with(40, STATES, &content, &[]))
        };
        let expected = draw("% nothing").unwrap();
        assert!(expected.chunks_exact(4).any(|px| px[..3] == RED));
        assert!(expected.chunks_exact(4).any(|px| px[..3] == BLUE));
        draw(op).is_some_and(|got| {
            assert!(got == expected, "{op}");
            true
        })
    }

    #[test]
    fn operators_without_effect_are_skipped() {
        for op in [
            "/Perceptual ri",
            "50 i",
            "/Artifact BMC EMC",
            "/Point MP",
            "/Point << /OC 9 0 R >> DP",
            "/Point /Note DP",
            "/Span << >> BDC EMC",
            "/P <</MCID 0>>BDC EMC",
            "/Span << /Lang (en) /Attached [/Top << /A 1 >>] /E << /F << >> >> >> BDC EMC",
            "/Plain gs",
            "/Pl#61in gs",
        ] {
            assert!(is_ignored(op), "{op}");
        }
    }

    #[test]
    fn content_that_may_belong_to_a_layer_is_declined() {
        for op in [
            // A named list, whatever it holds: only the resources can tell.
            "/OC /Note BDC EMC",
            "/Span /Note BDC EMC",
            "/Span /Missing BDC EMC",
            "/Span << /OC 9 0 R >> BDC EMC",
            "/Span << /MCID 1 /OC << /Type /OCG >> >> BDC EMC",
            "/Span << /O#43 9 0 R >> BDC EMC",
            "/Span << /A (>>) % >> BDC\n /OC 9 0 R >> BDC EMC",
            "/OC << /Type /OCMD >> BDC EMC",
            "/#4fC << >> BDC EMC",
            // Neither of the forms a marked-content operator has.
            "<< >> BDC EMC",
            "/Span BDC EMC",
            "/Span (x) BDC EMC",
            "/A /B << >> BDC EMC",
            "/A /B BMC EMC",
            "/A 1 << >> BDC EMC",
        ] {
            assert!(!is_ignored(op), "{op}");
        }
    }

    #[test]
    fn only_a_state_that_changes_nothing_is_skipped() {
        for op in ["/Faint gs", "/Wide gs", "/Missing gs", "gs", "(Plain) gs"] {
            assert!(!is_ignored(op), "{op}");
        }
    }

    #[test]
    fn nothing_but_construction_may_interrupt_a_path() {
        for op in [
            "/Plain gs",
            "/Perceptual ri",
            "/Span << >> BDC",
            "/A BMC",
            "12 TL",
            "/Fm Do",
        ] {
            let resources = format!("{STATES} /XObject << /Fm 5 0 R >>");
            let forms = [form("/BBox [0 0 9 9]", "")];
            for content in [
                format!("1 1 m {op} 9 9 l S"),
                format!("1 1 9 9 re W {op} n"),
            ] {
                let pdf = page_with(40, &resources, &content, &forms);
                assert!(paint(&pdf).is_none(), "{content}");
            }
        }
    }

    #[test]
    fn a_dictionary_ends_where_its_brackets_balance() {
        for (data, end) in [
            ("<<>>", 4),
            ("<< /A << /B << >> >> /C 1 >> BDC", 28),
            ("<</A(>>\\)>>)>> x", 14),
            ("<</A<3e3e>>> x", 12),
            ("<< % >> ( <<\n/A 1 %>>\r>> x", 24),
            ("<</A[<</B 1>>(])]>> x", 19),
        ] {
            assert_eq!(object_end(data.as_bytes(), 0), Some(Some(end)), "{data}");
            // Any prefix is a short read, not a different answer.
            for i in 1..end {
                assert_eq!(
                    object_end(&data.as_bytes()[..i], 0),
                    Some(None),
                    "{data} {i}"
                );
            }
        }
        for data in ["<< /A > >>", "<< ) >>", "<< { >>"] {
            assert_eq!(object_end(data.as_bytes(), 0), None, "{data}");
        }
        let deep = "<</A".repeat(MAX_DICT_DEPTH + 1);
        assert_eq!(object_end(deep.as_bytes(), 0), None);
    }

    #[test]
    fn marked_content_and_text_state_survive_any_window() {
        let ops = br"/Span << /A (>>\)) % >> /OC
 /B << /C <3E> >> >> BDC 0 0 1 rg 9 TL
BT /Text 9 Tf 1 Tc 80 Tz 2 26 Td (AB) Tj T* (C) ' ET EMC /Plain gs /X ri 1 i
BT 0 -11 TD (D) Tj ET BT 3 34 Td T* (E) Tj ET ";
        let pdf = page_with(40, STATES, "", &[]);
        let page = &pdf.pages()[0];
        let paint = |parts: &[&[u8]]| {
            let mut renderer =
                Renderer::new(page, Affine::IDENTITY, 40, 40, crate::fonts::settings());
            for part in parts {
                assert!(renderer.feed(part));
            }
            renderer.finish(true).unwrap().unwrap().rgba
        };
        let expected = paint(&[ops]);
        assert!(expected.chunks_exact(4).any(|px| px[0] < 100));
        for i in 0..=ops.len() {
            assert!(paint(&[&ops[..i], &ops[i..]]) == expected, "split at {i}");
        }
        assert!(paint(&ops.chunks(1).collect::<Vec<_>>()) == expected);
    }

    #[test]
    fn text_settings_persist_and_are_restored() {
        for content in [
            // Leading, in the object that uses it, before it, and by TD.
            "BT /Text 20 Tf 22 TL 5 70 Td (A) Tj T* (B) Tj (C) ' ET",
            "22 TL BT /Text 20 Tf 5 70 Td (A) Tj T* (B) Tj ET",
            "BT /Text 20 Tf 22 TL ET BT 5 70 Td (A) Tj T* (B) Tj ET",
            "BT /Text 20 Tf 5 90 Td 0 -22 TD (A) Tj ET BT 5 60 Td T* (B) Tj ET",
            "BT /Text 20 Tf 22 TL ET q 5 TL Q BT 5 70 Td (A) Tj T* (B) Tj ET",
            "22 TL BT /Text 20 Tf 0 TL ET BT 5 70 Td (A) Tj T* (B) Tj ET",
            // The rest, alone and together.
            "/Text 20 Tf 9 Tc BT 5 40 Td (AB C) Tj ET",
            "/Text 20 Tf 9 Tw BT 5 40 Td (A B C) Tj ET",
            "/Text 20 Tf 50 Tz BT 5 40 Td [(AB) -500 (C)] TJ ET",
            "/Text 20 Tf 15 Ts BT 5 40 Td (AB) Tj 0 Ts (C) Tj ET",
            "q /Text 20 Tf 5 Tc 9 Tw 70 Tz -8 Ts BT ET BT 5 40 Td (A B) Tj ET Q
             /Text 20 Tf BT 5 70 Td (A B) Tj ET",
        ] {
            let off = off_from_hayro(&page_with(100, STATES, content, &[]));
            assert!(off <= 16, "{content}: {off}");
        }
        for content in [
            "/Text 20 Tf BT 2 Tr 5 40 Td (A) Tj ET",
            "/Text 20 Tf BT 5 40 Td 1 2 (A) \" ET",
            "1 2 TL",
            "(A) Tc",
        ] {
            assert!(
                paint(&page_with(100, STATES, content, &[])).is_none(),
                "{content}"
            );
        }
    }

    /// Labels are learned from plain text. Spaced ones must not be placed by
    /// the same advances, nor plain ones by whatever a spaced one left.
    #[test]
    fn learned_labels_are_only_for_unspaced_text() {
        // Letters of a tenth of a pixel that spacing carries far away.
        let label = "BT /Text .1 Tf 1 0 0 1 10.2 10.2 Tm (MMMMMMMM) Tj ET\n";
        let ink = |content: &str| {
            let image = paint(&page_with(40, STATES, content, &[])).unwrap();
            let row = |x: usize| 255 - u32::from(pixel(&image, 40, x, 10)[0]);
            (row(10), (11..40).map(row).sum::<u32>())
        };
        // No single label is dark enough to see, so repeat them.
        let plain = label.repeat(40);
        let (home, away) = ink(&plain);
        assert!(home > 40 && away == 0, "{home} {away}");
        for spaced in ["3 Tc", "4000 Tz"] {
            let (_, away) = ink(&format!("{plain} q {spaced} {plain} Q"));
            assert!(away > 40, "{spaced} {away}");
            let restored = ink(&format!("{plain} q {spaced} Q {plain}"));
            assert_eq!(restored, ink(&format!("{plain} {plain}")), "{spaced}");
            // Set within the text object, and set back to the initial value.
            let inside = plain.replace("Tf", &format!("Tf {spaced}"));
            assert!(ink(&format!("{plain} {inside}")).1 > 40, "{spaced}");
        }
        assert_eq!(ink(&format!("3 Tc 0 Tc {plain}")), (home, away));
    }

    #[test]
    fn a_plain_form_is_painted_in_place() {
        let resources = format!("/XObject << /Fm 5 0 R >> {STATES}");
        let inner = "/Resources << /XObject << /Fm 6 0 R >> >>";
        let cases = [
            // The matrix, the box, and the state on either side.
            (
                "1 0 0 rg 0 0 1 RG 4 w 1 0 0 1 10 0 cm /Fm Do 60 60 20 20 re f",
                vec![form(
                    "/BBox [0 0 20 30] /Matrix [2 0 0 1 5 10]",
                    "2 2 50 10 re B 0 1 0 rg 9 w 1 0 0 1 3 3 cm 4 14 6 30 re f",
                )],
            ),
            // A box that a rotation keeps from being a rectangle on the page.
            (
                "0 0 1 rg .8 .6 -.6 .8 50 10 cm /Fm Do",
                vec![form("/BBox [40 40 0 0]", "-99 -99 300 300 re f")],
            ),
            // The page itself in a form, twice over, and used again.
            (
                "/Fm Do q .5 0 0 .5 50 50 cm /Fm Do Q",
                vec![
                    form(&format!("/BBox [0 0 100 100] {inner}"), "/Fm Do /Fm Do"),
                    form("/BBox [0 0 100 100]", "1 0 0 rg 10 10 50 30 re f"),
                ],
            ),
            // No resources of its own: the names are those of the page. A
            // text state set outside applies inside, and not the reverse.
            (
                "/Text 20 Tf 5 Tc 0 0 1 rg /Fm Do BT 5 10 Td (AB) Tj ET",
                vec![form(
                    "/BBox [0 0 100 100]",
                    "BT 5 60 Td (AB) Tj 90 Tz 9 Tc 25 TL T* (AB) Tj ET /Plain gs",
                )],
            ),
            // Comments, and a last token that nothing follows.
            (
                "/Fm % a form\n Do",
                vec![form(
                    "/BBox [0 0 100 100]",
                    "1 0 0 rg 9 9 60 60 re % box\nf",
                )],
            ),
        ];
        for (content, forms) in cases {
            let off = off_from_hayro(&page_with(100, &resources, content, &forms));
            assert!(off <= 16, "{content}: {off}");
        }
    }

    #[test]
    fn a_name_in_a_form_is_looked_up_in_the_form() {
        // The same name, a font of large glyphs outside and a form's own.
        let font = |name: &str| format!("<< /Type /Font /Subtype /Type1 /BaseFont /{name} >>");
        let resources = format!(
            "/XObject << /Fm 5 0 R >> /Font << /Text {} >>",
            font("Helvetica")
        );
        let own = format!(
            "/BBox [0 0 100 100] /Resources << /Font << /Text {} >> >>",
            font("Courier-Bold")
        );
        let page = |content: &str, inside: &str| {
            page_with(100, &resources, content, &[form(&own, inside)])
        };
        let show = "BT /Text 30 Tf 5 60 Td (iWi) Tj ET ";
        let content = format!("{show} q /Fm Do Q 1 0 0 1 0 -50 cm {show}");
        let off = off_from_hayro(&page(&content, show));
        assert!(off <= 16, "{off}");

        // The same with labels small enough to be learned by name. They must
        // match a page on which the two fonts have names of their own.
        let show = "BT /Text .2 Tf 10.1 60.1 Td (iWi) Tj ET ".repeat(40);
        let content = format!("{show} /Fm Do 1 0 0 1 9 0 cm {show}");
        let shared = paint(&page(&content, &show.replace("10.1", "30.1"))).unwrap();
        let distinct = |inside: &str| {
            let resources = format!("{resources} /Unused <<").replace(
                " >> /Unused <<",
                &format!(" /Other {} >>", font("Courier-Bold")),
            );
            let inside = show.replace("10.1", "30.1").replace("Text", inside);
            let form = form("/BBox [0 0 100 100]", &inside);
            paint(&page_with(100, &resources, &content, &[form])).unwrap()
        };
        assert!(shared == distinct("Other"));
        assert!(shared != distinct("Text"), "the fonts can be told apart");

        // The font in force is still the outer one, which the name inside
        // does not reach. Unless the form shows nothing with it.
        let shown = page("/Text 30 Tf /Fm Do", "BT 5 60 Td (iWi) Tj ET");
        assert!(paint(&shown).is_none());
        let unused = page("/Text 30 Tf /Fm Do", "BT ET 5 5 20 20 re f");
        assert!(off_from_hayro(&unused) == 0);
        let device = "/BBox [0 0 9 9] /Resources << /ColorSpace <<
            /DefaultRGB [/CalRGB << /WhitePoint [1 1 1] >>] >> >>";
        let remapped = page_with(100, &resources, "/Fm Do", &[form(device, "0 0 9 9 re f")]);
        assert!(paint(&remapped).is_none());
    }

    #[test]
    fn a_form_that_is_more_than_a_coordinate_system_is_declined() {
        let paints = "0 0 40 40 re f";
        let nested = "/BBox [0 0 40 40] /Resources << /XObject << /Fm 6 0 R >> >>";
        let image = "/Type /XObject /Subtype /Image /Width 1 /Height 1
            /ColorSpace /DeviceGray /BitsPerComponent 8";
        let group = "/BBox [0 0 40 40] /Group << /S /Transparency >>";
        for (what, forms) in [
            ("a group", vec![form(group, paints)]),
            (
                "a nested group",
                vec![form(nested, "/Fm Do"), form(group, paints)],
            ),
            (
                "a layer",
                vec![form("/BBox [0 0 40 40] /OC << /Type /OCG >>", paints)],
            ),
            (
                "a layer by reference",
                vec![
                    form("/BBox [0 0 40 40] /OC 6 0 R", paints),
                    "<< /Type /OCG >>".into(),
                ],
            ),
            ("no box", vec![form("", paints)]),
            ("no subtype", vec![stream("/BBox [0 0 40 40]", paints)]),
            ("an image", vec![stream(image, "x")]),
            ("no object", vec![]),
            (
                "itself",
                vec![form(nested.replace('6', "5").as_str(), "/Fm Do")],
            ),
            (
                "a layer inside",
                vec![form("/BBox [0 0 40 40]", "/OC /L BDC EMC")],
            ),
            ("a stray Q", vec![form("/BBox [0 0 40 40]", "Q q")]),
            ("an open q", vec![form("/BBox [0 0 40 40]", "q")]),
            (
                "an open path",
                vec![form("/BBox [0 0 40 40]", "1 1 m 5 5 l")],
            ),
            ("open text", vec![form("/BBox [0 0 40 40]", "BT")]),
            ("an operand", vec![form("/BBox [0 0 40 40]", "1 0 0")]),
        ] {
            let content = "q /Fm Do Q 0 0 5 5 re f";
            let pdf = page_with(40, "/XObject << /Fm 5 0 R >>", content, &forms);
            assert!(paint(&pdf).is_none(), "{what}");
        }
    }

    #[test]
    fn forms_nest_to_a_limit_and_repeat_within_a_budget() {
        // Each paints the next `uses` times, and the last a square.
        let chain = |depth: usize, uses: usize| {
            let mut forms: Vec<_> = (1..depth)
                .map(|i| {
                    let next = i + 5;
                    form(
                        &format!(
                            "/BBox [0 0 40 40] /Resources << /XObject << /Fm {next} 0 R >> >>"
                        ),
                        &"/Fm Do ".repeat(uses),
                    )
                })
                .collect();
            forms.push(form("/BBox [0 0 40 40]", "1 0 0 rg 5 5 9 9 re f"));
            paint(&page_with(40, "/XObject << /Fm 5 0 R >>", "/Fm Do", &forms))
        };
        let image = chain(MAX_FORM_DEPTH, 1).unwrap();
        assert_eq!(pixel(&image, 40, 9, 9), RED);
        assert_eq!(pixel(&image, 40, 30, 30), WHITE);
        assert!(chain(MAX_FORM_DEPTH + 1, 1).is_none());
        assert!(chain(4, 3).is_some());
        assert!(chain(12, 8).is_none(), "eight to the eleventh squares");
    }

    #[test]
    fn a_page_in_a_form_is_the_same_page() {
        // Coincident edges must not cost the border a level of coverage.
        let content = "1 0 0 rg 0 0 40 40 re f 0 0 1 rg 3 3 9 9 re f";
        let bare = paint(&page_with(40, "", content, &[])).unwrap();
        let forms = [form("/BBox [0 0 40 40]", content)];
        let wrapped = page_with(40, "/XObject << /Fm 5 0 R >>", "/Fm Do", &forms);
        assert!(paint(&wrapped).unwrap() == bare);
    }
}
