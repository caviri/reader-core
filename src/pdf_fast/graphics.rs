//! A page is one operator sequence, however many compressed streams and
//! decoder windows it spans. Carry the current path, graphics state and text
//! state forward. Only an unfinished instruction is copied to the next window.
//!
//! This is deliberately a subset. An unsupported instruction discards the
//! whole attempt. The caller then uses the ordinary, preflighted page reader.

use hayro::hayro_interpret::{interpret, Context, InterpreterCache, InterpreterSettings};
use hayro::hayro_syntax::content::{ops::TypedInstruction, TypedIter};
use hayro::hayro_syntax::object::{Name, Object};
use hayro::hayro_syntax::page::Page;
use hayro::vello_cpu::kurbo::{Affine, BezPath, Cap, Join, PathEl, Point};
use hayro::vello_cpu::peniko::Fill;

use super::canvas::Canvas;
use super::input::Input;
use super::labels::Labels;
use super::{push_crop_clip_if_needed, scan_parse_f64, GState, MAX_SAFE_Q_DEPTH};
use crate::{Raster, Result};

const MAX_INSTRUCTION: usize = 1024 * 1024;
const MAX_PATH_ELEMENTS: usize = 8 * 1024 * 1024;

pub(super) fn render(
    page: &Page<'_>,
    base: Affine,
    width: u32,
    height: u32,
    input: Option<&Input<'_>>,
) -> Result<Option<Raster>> {
    let (Ok(w), Ok(h)) = (u16::try_from(width), u16::try_from(height)) else {
        return Ok(None);
    };
    if w == 0
        || h == 0
        || page.raw().get::<Object<'_>>(b"Annots").is_some()
        || page.raw().get::<Object<'_>>(b"Group").is_some()
        || [b"DefaultGray".as_slice(), b"DefaultRGB"]
            .iter()
            .any(|name| {
                Name::new(name).is_some_and(|n| page.resources().get_color_space(&n).is_some())
            })
    {
        return Ok(None);
    }
    let mut renderer = Renderer::new(page, base, w, h);
    let accepted = if let Some(input) = input {
        input.read(|chunk| renderer.feed(chunk))?
    } else {
        let Some(stream) = page.page_stream() else {
            return Ok(None);
        };
        stream.chunks(256 * 1024).all(|chunk| renderer.feed(chunk))
    };
    if !accepted {
        return Ok(None);
    }
    Ok(renderer.finish())
}

#[derive(Clone, Default)]
struct State {
    style: GState,
    clips: usize,
    fill_rgb: bool,
    stroke_rgb: bool,
    // Tf belongs to the graphics state and survives ET. Replay it when
    // starting a fresh interpreter invocation for a new text object.
    font: Vec<u8>,
    font_name: Vec<u8>,
    font_size: f64,
}

struct Renderer<'p, 'a> {
    page: &'p Page<'a>,
    cache: InterpreterCache<'a>,
    canvas: Canvas,
    state: State,
    stack: Vec<State>,
    path: BezPath,
    current: Point,
    first: Point,
    clip: Option<Fill>,
    window: Vec<u8>,
    text: Vec<u8>,
    in_text: bool,
    labels: Labels,
}

impl<'p, 'a> Renderer<'p, 'a> {
    fn new(page: &'p Page<'a>, base: Affine, w: u16, h: u16) -> Self {
        let mut canvas = Canvas::new(w, h);
        push_crop_clip_if_needed(page, base, w.into(), h.into(), &mut canvas);
        let mut state = State::default();
        state.style.ctm = base;
        state.clips = canvas.clip_depth();
        Self {
            page,
            cache: InterpreterCache::new(),
            canvas,
            state,
            stack: Vec::new(),
            path: BezPath::new(),
            current: Point::ZERO,
            first: Point::ZERO,
            clip: None,
            window: Vec::new(),
            text: Vec::new(),
            in_text: false,
            labels: Labels::new(),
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

    fn finish(mut self) -> Option<Raster> {
        if !self.feed(b"\n")
            || !self.window.is_empty()
            || self.in_text
            || self.clip.is_some()
            || !self.path.elements().is_empty()
            || !self.stack.is_empty()
        {
            return None;
        }
        (!self.canvas.declined).then(|| self.canvas.finish())
    }

    // None = unsupported. On a short read return the start of the current
    // instruction. In particular, don't commit a number or an operator at
    // the end of the buffer until its delimiter arrives.
    fn consume(&mut self, data: &[u8]) -> Option<usize> {
        let mut pos = 0;
        let mut start = 0;
        let mut operands = [0.; 6];
        let mut count = 0;
        let mut object = None;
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
                if object.is_some() || count != 0 {
                    return None;
                }
                let Some(end) = object_end(data, from)? else {
                    break;
                };
                pos = end;
                object = Some(&data[from..end]);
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
            if self.in_text || op == b"BT" {
                self.text_op(op, object, args, &data[start..pos])?;
            } else {
                if self.canvas.has_type() {
                    self.canvas.flush_type();
                }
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
            return None;
        }
        if self.path.elements().len() > MAX_PATH_ELEMENTS {
            return None;
        }
        let active = !self.path.elements().is_empty();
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
                self.current = Point::new(x, y);
                self.path.curve_to((x1, y1), (x2, y2), (x, y));
            }
            (b"v", &[x2, y2, x, y]) if active => {
                self.path
                    .curve_to(self.current, Point::new(x2, y2), Point::new(x, y));
                self.current = Point::new(x, y);
            }
            (b"y", &[x1, y1, x, y]) if active => {
                self.current = Point::new(x, y);
                self.path
                    .curve_to(Point::new(x1, y1), self.current, self.current);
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
                self.close_path();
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
                    self.close_path();
                }
                if matches!(op, b"f" | b"F" | b"f*" | b"B" | b"B*" | b"b" | b"b*") {
                    self.canvas
                        .fill(&self.path, &self.state.style, op.ends_with(b"*"));
                }
                if matches!(op, b"S" | b"s" | b"B" | b"B*" | b"b" | b"b*") {
                    self.canvas.stroke(&self.path, &self.state.style);
                }
                // W/W* changes the clip only after the path has been painted.
                if let Some(rule) = self.clip.take() {
                    self.canvas.clip(self.state.style.ctm * &self.path, rule);
                    self.state.clips = self.canvas.clip_depth();
                }
                self.path.truncate(0);
            }
            _ if active || self.clip.is_some() => return None,
            (b"q", []) if self.stack.len() < MAX_SAFE_Q_DEPTH => {
                self.stack.push(self.state.clone())
            }
            (b"Q", []) => {
                self.state = self.stack.pop()?;
                self.canvas.restore_clips(self.state.clips);
            }
            (b"cm", &[a, b, c, d, e, f]) => {
                style.ctm *= Affine::new([a, b, c, d, e, f]);
                if !style.ctm.is_finite() || style.ctm.determinant() == 0. {
                    return None;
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
                let mut iter = TypedIter::new(raw);
                let TypedInstruction::DashPattern(dash) = iter.next()? else {
                    return None;
                };
                let pattern: Vec<_> = dash.0.iter::<f64>().take(257).collect();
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
            }
            (b"CS" | b"cs", []) => {
                let rgb = match object? {
                    b"/DeviceRGB" => true,
                    b"/DeviceGray" => false,
                    _ => return None,
                };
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
            _ => return None,
        }
        Some(())
    }

    fn close_path(&mut self) {
        if !matches!(self.path.elements().last(), Some(PathEl::ClosePath)) {
            self.path.close_path();
        }
    }

    fn text_op(
        &mut self,
        op: &[u8],
        object: Option<&[u8]>,
        args: &[f64],
        raw: &[u8],
    ) -> Option<()> {
        match (op, object, args) {
            (b"BT", None, [])
                if !self.in_text && self.path.elements().is_empty() && self.clip.is_none() =>
            {
                self.in_text = true;
                self.labels.begin();
                self.text.extend_from_slice(&self.state.font);
            }
            (b"ET", None, []) if self.in_text => self.in_text = false,
            (b"Tf", Some(name), &[size]) if name.starts_with(b"/") && raw.len() <= 4096 => {
                self.state.font_name.clear();
                self.state.font_name.extend_from_slice(&name[1..]);
                self.state.font_size = size;
                self.state.font.clear();
                self.state.font.extend_from_slice(raw);
                self.state.font.push(b'\n');
            }
            (b"Td", None, [_, _]) | (b"Tm", None, [_, _, _, _, _, _]) | (b"T*", None, []) => {}
            (b"Tj" | b"'", Some(s), []) if s.starts_with(b"(") || s.starts_with(b"<") => {}
            (b"TJ", Some(s), []) if s.starts_with(b"[") => {}
            // Tr, TD, colour changes, and the other persistent text settings
            // require more state than this replay carries.
            _ => return None,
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
            self.interpret_text();
            self.text.clear();
        }
        Some(())
    }

    fn interpret_text(&mut self) {
        self.canvas.begin_type(self.state.style.fill_rgb);
        if self.labels.draw(
            self.page,
            &mut self.canvas,
            self.state.style.ctm,
            &self.state.font_name,
            self.state.font_size,
            &self.text,
        ) {
            return;
        }
        let mut ctx = Context::new(
            self.state.style.ctm,
            self.canvas.bounds(),
            &self.cache,
            self.page.xref(),
            InterpreterSettings::default(),
        );
        interpret(
            TypedIter::new(&self.text),
            self.page.resources(),
            &mut ctx,
            &mut self.canvas,
        );
        if let Some(metrics) = self.canvas.measuring.take() {
            self.labels.remember(metrics);
        }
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

// Only names, strings and flat arrays are operands of the supported subset.
// A literal string may contain escaped or nested parentheses, apparent
// operators, comments and array delimiters.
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
                return None;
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
