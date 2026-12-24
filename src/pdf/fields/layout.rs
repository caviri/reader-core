//! Convert Unicode form values to PDF font codes and measure those
//! exact codes before positioning text. All coordinates are in the local
//! (unrotated) appearance rectangle.
use hayro::hayro_interpret::InterpreterSettings;
use hayro::hayro_syntax::content::{ops::TypedInstruction as Op, TypedIter};
use hayro::hayro_syntax::object::{dict::keys, Dict, Name};
use hayro::hayro_syntax::page::Resources;
use hayro::kurbo::{Affine, Rect, Shape};
use hayro_font::{hayro_cmap::BfString, CharCode, Font, FontCache, FontGlyph, UNITS_PER_EM};
use std::collections::HashMap;
use std::fmt::Write;

mod composite;
mod styled;
pub(super) use styled::Styled;
#[cfg(feature = "unicode-fallback")]
mod unicode;
#[cfg(feature = "unicode-fallback")]
pub(super) use unicode::ShapingBudget;

pub(super) struct Row {
    pub text: String,
    pub selected: bool,
}

impl Row {
    pub fn plain(text: String) -> Self {
        Self {
            text,
            selected: false,
        }
    }
}

#[derive(Clone)]
pub(super) struct Style {
    pub font: Vec<u8>,
    pub size: f64,
    pub rgb: [f64; 3],
    matrix: [f64; 4],
    scale: f64,
    leading: f64,
    char_space: f64,
    word_space: f64,
}

impl Style {
    pub fn parse(da: &[u8], resources: &Resources<'_>) -> Self {
        let mut style = Self {
            font: Vec::new(),
            size: 0.,
            rgb: [0.; 3],
            matrix: [1., 0., 0., 1.],
            scale: 1.,
            leading: 0.,
            char_space: 0.,
            word_space: 0.,
        };
        if da.len() > 8192 {
            return style;
        }
        // g, rg and k change the current space too. A following sc or
        // scn must use that space and have exactly its component count.
        let mut space = Name::new_unescaped(b"DeviceGray");
        let mut components = [0.; 4];
        let mut count = 1;
        let mut ops = TypedIter::new(da);
        while let Some(op) = ops.next() {
            let values = match &op {
                Op::NonStrokeColor(c) => Some(c.0.as_slice()),
                Op::NonStrokeColorNamed(c) if c.1.is_none() => Some(c.0.as_slice()),
                _ => None,
            };
            if let Some(values) = values {
                if matches!(values.len(), 1 | 3 | 4) && (count == 0 || count == values.len()) {
                    count = values.len();
                    for (v, n) in components.iter_mut().zip(values) {
                        *v = n.as_f64();
                    }
                }
                continue;
            }
            match op {
                Op::TextFont(t) if t.0.len() <= 127 => {
                    style.font = t.0.as_ref().to_vec();
                    style.size = t.1.as_f64().clamp(0., 16384.);
                }
                Op::ColorSpaceNonStroke(c) if c.0.len() <= 127 => {
                    space = c.0.clone();
                    count = 0;
                }
                Op::NonStrokeColorDeviceGray(g) => {
                    space = Name::new_unescaped(b"DeviceGray");
                    count = 1;
                    components[0] = g.0.as_f64();
                }
                Op::NonStrokeColorDeviceRgb(c) => {
                    space = Name::new_unescaped(b"DeviceRGB");
                    count = 3;
                    components = [c.0.as_f64(), c.1.as_f64(), c.2.as_f64(), 0.];
                }
                Op::NonStrokeColorCmyk(c) => {
                    space = Name::new_unescaped(b"DeviceCMYK");
                    count = 4;
                    components = [c.0.as_f64(), c.1.as_f64(), c.2.as_f64(), c.3.as_f64()];
                }
                Op::SetTextMatrix(m) => {
                    // The reader supplies the translation, including when
                    // the producer has already written one (§12.7.3.3).
                    let linear = [m.0.as_f64(), m.1.as_f64(), m.2.as_f64(), m.3.as_f64()];
                    if linear.iter().all(|v| v.abs() <= 1024.) {
                        style.matrix = linear;
                    }
                }
                Op::TextLeading(l) => style.leading = l.0.as_f64().clamp(0., 16384.),
                Op::CharacterSpacing(c) => style.char_space = c.0.as_f64().clamp(-16384., 16384.),
                Op::WordSpacing(w) => style.word_space = w.0.as_f64().clamp(-16384., 16384.),
                Op::HorizontalScaling(h) => style.scale = (h.0.as_f64() / 100.).clamp(0., 100.),
                _ => {}
            }
        }
        // Only the final colour affects the generated text. Resolve it once
        // even if the string sets the colour repeatedly.
        style.rgb = crate::pdf_fast::appearance_colors(resources, &space, &components[..count])
            .unwrap_or_default()
            .map(|v| v.clamp(0., 1.));
        style
    }
}

#[derive(Clone, Copy)]
struct Glyph {
    code: CharCode,
    em: f64,
    ch: char,
    missing: bool,
    // A later scalar of the same shaped cluster has no separate advance.
    continuation: bool,
    top: Option<f64>,
}

impl Glyph {
    fn write_code(&self, out: &mut String) -> Option<()> {
        let width = usize::from(self.code.len) * 2;
        write!(out, "{:0width$X}", self.code.value).ok()
    }

    fn spacing(&self, style: &Style) -> f64 {
        if self.continuation {
            return 0.;
        }
        // §9.3.3: Tw applies only to the single-byte code 32.
        style.char_space
            + if self.code.len == 1 && self.code.value == 32 {
                style.word_space
            } else {
                0.
            }
    }
}

/// A font can lack a character present in the value. Keep its logical
/// text even when the only available shape is a substitute. Limit the
/// replacement to one glyph so clipped text stays out of the selection.
fn show<'a>(out: &mut String, glyphs: impl IntoIterator<Item = &'a Glyph>) -> Option<()> {
    let mut in_string = false;
    for glyph in glyphs {
        if glyph.missing || glyph.ch == '\u{a0}' {
            let c = glyph.ch;
            if in_string {
                out.push_str("> Tj ");
                in_string = false;
            }
            out.push_str("/Span << /ActualText <FEFF");
            for u in c.encode_utf16(&mut [0; 2]) {
                write!(out, "{u:04X}").ok()?;
            }
            out.push_str("> >> BDC <");
            glyph.write_code(out)?;
            out.push_str("> Tj EMC ");
        } else {
            if !in_string {
                out.push('<');
                in_string = true;
            }
            glyph.write_code(out)?;
        }
    }
    if in_string {
        out.push_str("> Tj ");
    }
    Some(())
}

type Key = (usize, Vec<u8>);
pub(super) struct Metrics<'a> {
    chars: HashMap<char, Glyph>,
    font: Font<'a>,
}

impl Metrics<'_> {
    // A fixed cap height can cut off accents on the first line. Only
    // measure outlines that actually reach it, once per code per font.
    fn ascent<'g>(&mut self, line: impl IntoIterator<Item = &'g Glyph>) -> f64 {
        let mut ascent = 0.8_f64;
        for g in line {
            if g.missing {
                ascent = ascent.max(g.top.unwrap_or_default());
            } else if let Some(cached) = self.chars.get_mut(&g.ch) {
                let top = cached.top.get_or_insert_with(|| {
                    let id = self.font.map_code(g.code);
                    match self.font.glyph(id, g.code) {
                        FontGlyph::Outline(g) => {
                            g.outline().bounding_box().y1 / f64::from(UNITS_PER_EM)
                        }
                        _ => 0.,
                    }
                });
                ascent = ascent.max(*top);
            }
        }
        ascent
    }
}

#[derive(Default)]
pub(super) struct Fonts<'a> {
    cache: FontCache<'a>,
    maps: HashMap<Key, Metrics<'a>>,
    composite: HashMap<Key, Option<composite::Face<'a>>>,
    budget: composite::Budget,
}

impl<'a> Fonts<'a> {
    fn key(res: &Resources<'a>, name: &[u8]) -> Key {
        (res.fonts.data().as_ptr() as usize, name.to_vec())
    }

    pub fn get(&mut self, res: &Resources<'a>, name: &[u8]) -> Option<&mut Metrics<'a>> {
        let key = Self::key(res, name);
        self.maps
            .get_mut(&key)
            .or_else(|| Some(&mut self.composite.get_mut(&key)?.as_mut()?.metrics))
    }

    pub fn prepare(
        &mut self,
        res: &Resources<'a>,
        name: &[u8],
        settings: &InterpreterSettings,
        rows: &[Row],
    ) -> bool {
        self.prepare_chars(
            res,
            name,
            settings,
            rows.iter().flat_map(|row| row.text.chars()),
        )
    }

    fn prepare_chars(
        &mut self,
        res: &Resources<'a>,
        name: &[u8],
        settings: &InterpreterSettings,
        chars: impl Iterator<Item = char>,
    ) -> bool {
        let key = Self::key(res, name);
        if self.maps.contains_key(&key) {
            return true;
        }
        let Some(dict) = res.fonts.get::<Dict<'_>>(name) else {
            return false;
        };
        if dict.data().len() > 65536 {
            return false;
        }
        let kind = dict.get::<Name<'_>>(keys::SUBTYPE);
        if kind.as_deref() == Some(b"Type0") {
            // Cache failed maps too. Avoid scanning a shared CMap for every
            // widget, and reserve the ordinary font cache for fallback.
            if self.composite.len() >= 8 && !self.composite.contains_key(&key) {
                return false;
            }
            return self
                .composite
                .entry(key)
                .or_insert_with(|| composite::Face::new(&dict, settings, &mut self.budget))
                .as_mut()
                .is_some_and(|face| face.prepare(chars, &mut self.budget));
        }
        if self.maps.len() >= 32
            || !matches!(kind.as_deref(), Some(b"Type1" | b"MMType1" | b"TrueType"))
        {
            return false;
        }
        let Some(font) = self
            .cache
            .font(&dict, &settings.font_resolver, &settings.cmap_resolver)
        else {
            return false;
        };
        let win_ansi = !dict.contains_key(keys::TO_UNICODE)
            && dict.get::<Name<'_>>(keys::ENCODING).as_deref() == Some(b"WinAnsiEncoding");
        let mut chars = HashMap::new();
        for byte in 0..=255u8 {
            let code = font.read_code(&[byte], 0);
            let id = font.map_code(code);
            let FontGlyph::Outline(g) = font.glyph(id, code) else {
                return false;
            };
            let c = match g.as_unicode() {
                Some(BfString::Char(c)) => c,
                Some(BfString::String(s)) if s.chars().count() == 1 => s.chars().next().unwrap(),
                _ => continue,
            };
            let em = font.code_advance(code).x / f64::from(UNITS_PER_EM);
            if em.is_finite() && em.abs() <= 64. {
                // WinAnsi code 160 is also named /space (Annex D.2).
                // Keep it distinct for line breaking, Tw and copying.
                let c = if win_ansi && byte == 160 && c == ' ' {
                    '\u{a0}'
                } else {
                    c
                };
                chars.entry(c).or_insert(Glyph {
                    code,
                    em,
                    ch: c,
                    missing: false,
                    continuation: false,
                    top: None,
                });
            }
        }
        if chars.is_empty() {
            return false;
        }
        self.maps.insert(key, Metrics { chars, font });
        true
    }
}

pub(super) struct BoxLayout {
    pub visible: Rect,
    pub free_text: bool,
    pub w: f64,
    pub h: f64,
    pub border: f64,
    pub align: u32,
    pub cells: Option<usize>,
    pub list: bool,
    pub multiline: bool,
}

struct Line<'a> {
    chars: &'a [Glyph],
    width: f64,
    selected: bool,
}

// Both ordinary and styled text wrap at the last breakable space.
fn split_line<T>(text: &[T], w: f64, measure: impl Fn(&T) -> (&Glyph, f64)) -> (&[T], &[T]) {
    let mut split = 0;
    let mut space = 0;
    let mut width = 0.;
    for item in text {
        let (g, step) = measure(item);
        // A separator can fall just outside a full line. Keep
        // its width out of quadding and skip it on the next line.
        if g.ch == ' ' {
            space = split;
        }
        let next = width + step;
        if split > 0 && !g.continuation && next > w {
            if space > 0 {
                split = space;
            }
            break;
        }
        width = next;
        split += 1;
    }
    let (mut line, mut rest) = text.split_at(split);
    if !rest.is_empty() && measure(&rest[0]).0.ch == ' ' {
        while line.last().is_some_and(|t| measure(t).0.ch == ' ') {
            line = &line[..line.len() - 1];
        }
        while rest.first().is_some_and(|t| measure(t).0.ch == ' ') {
            rest = &rest[1..];
        }
    }

    (line, rest)
}

impl BoxLayout {
    fn padding(&self) -> f64 {
        // /RD has already been applied to FreeText (§12.5.6.6).
        // Only widgets reserve an additional margin for their controls.
        if self.free_text {
            self.border
        } else {
            (self.border + 2.).min(0.15 * self.w.min(self.h))
        }
    }

    /// Return the widest line's advance for decorations such as the gap
    /// around an inline dimension label.
    pub fn write(
        &self,
        program: &mut String,
        style: &Style,
        metrics: &mut Metrics<'_>,
        rows: &[Row],
        #[cfg(feature = "unicode-fallback")] shaping: &mut ShapingBudget,
    ) -> Option<f64> {
        let pad = self.padding();
        let (w, h) = (self.w - 2. * pad, self.h - 2. * pad);
        if w.min(h) <= 0. {
            return Some(0.);
        }
        let [a, b, c, d] = style.matrix;
        let sx = style.scale * a.hypot(b);
        let sy = c.hypot(d);
        if sx == 0. || sy == 0. {
            return None;
        }
        let mut encoded = Vec::new();
        let mut max_em = 0.0_f64;
        let mut longest = 0.0_f64;
        for row in rows {
            let text = row.text.replace("\r\n", "\n");
            for line in text.split(['\r', '\n']) {
                let glyphs: Vec<Glyph> = line
                    .chars()
                    .map(|ch| {
                        metrics.chars.get(&ch).copied().unwrap_or_else(|| {
                            let question = metrics.chars.get(&'?');
                            Glyph {
                                code: question.map_or(
                                    CharCode {
                                        value: b'?' as u32,
                                        len: 1,
                                    },
                                    |g| g.code,
                                ),
                                em: question.map_or(0.5, |g| g.em),
                                ch,
                                missing: true,
                                continuation: false,
                                top: None,
                            }
                        })
                    })
                    .collect();
                #[cfg(feature = "unicode-fallback")]
                let glyphs = if self.cells.is_none() && glyphs.iter().any(|g| g.missing) {
                    shaping.measure(glyphs, self.free_text && encoded.is_empty())
                } else {
                    glyphs
                };
                let mut width = 0.;
                for g in &glyphs {
                    max_em = max_em.max(g.em);
                    width += g.em;
                }
                longest = longest.max(width);
                encoded.push((glyphs, row.selected));
                if !self.multiline {
                    break;
                }
            }
        }
        let mut size = style.size;
        if size == 0. {
            size = (h / sy).min(16384.);
            if let Some(cells) = self.cells {
                size = size.min(self.w / (sx * max_em * cells as f64));
            } else if self.multiline || self.list {
                // Keep a useful reading size for a scrollable field.
                size = size.min(12.);
            } else {
                size = size.min(w / (sx * longest));
            }
        }
        let em = size * sy;
        let leading = if style.leading > 0. {
            style.leading * sy
        } else {
            1.2 * em
        };
        let advance = |g: &Glyph| (g.em * size + g.spacing(style)) * sx;
        let mut lines = Vec::new();
        for (chars, selected) in &encoded {
            if !self.multiline || chars.is_empty() {
                lines.push(Line {
                    chars,
                    width: chars.iter().map(advance).sum(),
                    selected: *selected,
                });
                continue;
            }
            let mut text = chars.as_slice();
            while !text.is_empty() {
                let (line, rest) = split_line(text, w, |g| (g, advance(g)));
                lines.push(Line {
                    chars: line,
                    width: line.iter().map(advance).sum(),
                    selected: false,
                });
                text = rest;
            }
        }
        let align = match self.align {
            1 => 0.5,
            2 => 1.,
            _ => 0.,
        };
        let [r, g, bg] = style.rgb;
        let mut ascent = 0.8 * em;
        if self.free_text {
            if let Some(line) = lines.first() {
                // Keep room for descenders in shallow text boxes.
                ascent = ascent.max((metrics.ascent(line.chars) * em).min(h - 0.2 * em));
            }
        }
        let first_y = if self.multiline || self.list {
            self.h - pad - ascent
        } else {
            self.h * 0.5 - 0.3 * em
        };
        let mut y = first_y;
        for (i, line) in lines.iter().enumerate() {
            if i > 0 && y + ascent <= self.border {
                break;
            }
            if line.selected {
                write!(
                    program,
                    "0.73 0.84 1 rg {pad} {} {w} {leading} re f ",
                    y - 0.25 * em
                )
                .ok()?;
            }
            y -= leading;
        }
        program.push_str("/Tx BMC ");
        let start = program.len();
        write!(program, "BT {r} {g} {bg} rg /").ok()?;
        // Encode every name byte, including delimiters, and emit only
        // hex codes for values. Neither can add operators.
        for byte in &style.font {
            write!(program, "#{byte:02X}").ok()?;
        }
        write!(
            program,
            " {size} Tf {} Tz {} Tc {} Tw ",
            100. * style.scale,
            style.char_space,
            style.word_space
        )
        .ok()?;
        if let Some(n) = self.cells {
            let chars = &lines.first()?.chars;
            let cell = self.w / n as f64;
            let offset = ((n - chars.len().min(n)) as f64 * align).floor();
            // A comb is one field value. Its fixed cell spacing should
            // not add spaces or line breaks to copied text (§12.7.4.3).
            let mut actual = String::from("/Span << /ActualText <FEFF");
            let y = self.h * 0.5 - 0.3 * em;
            for (i, glyph) in chars.iter().take(n).enumerate() {
                let left = (i as f64 + offset) * cell;
                #[cfg(feature = "unicode-fallback")]
                if glyph.missing {
                    let placement = unicode::Placement {
                        style,
                        size,
                        pad: 0.,
                        align: 0.5,
                        y,
                        bounds: Rect::new(left, 0., left + cell, self.h),
                        visible: self.visible,
                        comb: Some(&mut actual),
                    };
                    if shaping
                        .show(std::slice::from_ref(glyph), placement, program)
                        .is_some()
                    {
                        continue;
                    }
                }
                let x = left + (cell - advance(glyph)) * 0.5;
                let matrix = Affine::new([a * style.scale, b * style.scale, c, d, x, y]);
                let area = Rect::new(0., -0.2 * size, glyph.em.max(0.001) * size, 0.8 * size);
                if !matrix
                    .transform_rect_bbox(area)
                    .intersect(self.visible)
                    .is_zero_area()
                {
                    for u in glyph.ch.encode_utf16(&mut [0; 2]) {
                        write!(actual, "{u:04X}").ok()?;
                    }
                }
                write!(program, "{a} {b} {c} {d} {x} {y} Tm <").ok()?;
                glyph.write_code(program)?;
                program.push_str("> Tj ");
            }
            actual.push_str("> >> BDC ");
            program.insert_str(start, &actual);
            program.push_str("ET EMC EMC");
            return Some(self.w);
        } else {
            let mut y = first_y;
            for (i, line) in lines.iter().enumerate() {
                if i > 0 && y + ascent <= self.border {
                    break;
                }
                #[cfg(feature = "unicode-fallback")]
                if line.chars.iter().any(|g| g.missing) {
                    let placement = unicode::Placement {
                        style,
                        size,
                        pad,
                        align,
                        y,
                        bounds: Rect::new(0., 0., self.w, self.h),
                        visible: self.visible,
                        comb: None,
                    };
                    if shaping.show(line.chars, placement, program).is_some() {
                        y -= leading;
                        continue;
                    }
                }
                let x = pad + (w - line.width) * align;
                write!(program, "{a} {b} {c} {d} {x} {y} Tm ").ok()?;
                show(program, line.chars)?;
                y -= leading;
            }
        }
        program.push_str("ET EMC");
        Some(lines.iter().map(|line| line.width).fold(0., f64::max))
    }
}
