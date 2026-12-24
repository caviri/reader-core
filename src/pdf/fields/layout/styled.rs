//! Static XHTML layout for horizontal text. Measure each run with its
//! actual PDF font, then wrap and align the paragraph as a single line of
//! advances. If a run needs complex shaping, keep the logical string intact
//! for the ordinary layout engine instead of shaping fragments separately.

use super::super::rich::{resource_name, standard_face, Attributes, Decoration, Run};
use super::{
    show, split_line, BoxLayout, Dict, Fonts, Glyph, InterpreterSettings, Name, Resources, Row,
    Style,
};
use std::collections::HashMap;
use std::fmt::Write;

pub(in super::super) struct Styled<'s, 'r, 'a> {
    pub runs: &'s [Run],
    pub base: &'s Style,
    pub resources: &'r Resources<'a>,
    pub fallback: &'r Resources<'a>,
    pub settings: &'s InterpreterSettings,
}

struct Paint {
    attrs: Attributes,
    style: Style,
    standard: Option<&'static [u8]>,
}

struct Letter {
    glyph: Glyph,
    paint: usize,
    advance: f64,
}

impl<'r, 'a> Styled<'_, 'r, 'a> {
    /// A generated program has one resource dictionary. Use the document
    /// faces when available. Only move the entire value to the built-in
    /// set if every participating face has an equivalent there.
    fn paints(&self) -> Option<(Vec<Paint>, &'r Resources<'a>)> {
        let selected = self.resources.fonts.get::<Dict<'_>>(&self.base.font);
        let current = match &selected {
            Some(dict) => dict
                .get::<Name<'_>>(b"BaseFont")
                .and_then(|name| standard_face(&name)),
            None => Some(b"Helvetica".as_slice()),
        };
        let mut names = HashMap::new();
        let mut paints = Vec::new();
        let mut substitute = false;
        for run in self.runs {
            let attrs = run.attrs;
            let mut style = self.base.clone();
            let face = attrs.style(&mut style, self.resources);
            if let Some(face) = face {
                match names
                    .entry(face)
                    .or_insert_with(|| resource_name(self.resources, face))
                {
                    Some(key) => style.font.clone_from(key),
                    None => substitute = true,
                }
            } else if selected.is_none() {
                substitute = true;
            }
            style.scale *= attrs.stretch.unwrap_or(1.);
            paints.push(Paint {
                style,
                attrs,
                standard: face.or(current),
            });
        }
        let res = if substitute {
            for paint in &mut paints {
                paint.style.font = paint.standard?.to_vec();
            }
            self.fallback
        } else {
            self.resources
        };
        Some((paints, res))
    }

    pub fn layout(
        self,
        layout: &BoxLayout,
        fonts: &mut Fonts<'a>,
        rows: &[Row],
    ) -> Option<(String, &'r Resources<'a>)> {
        if self.runs.is_empty()
            || self.runs.len() > 1024
            || layout.cells.is_some()
            || self.base.matrix != [1., 0., 0., 1.]
            || self.base.scale <= 0.
        {
            return None;
        }
        let (mut paints, resources) = self.paints()?;
        let text = &rows.first()?.text;
        let mut paragraphs = vec![Vec::new()];
        let mut start = 0;
        'runs: for (index, run) in self.runs.iter().enumerate() {
            let style = &paints[index].style;
            // A composite subset only needs to cover its own run. This
            // also makes preparing n spans linear in the value length.
            let span = text.get(start..run.end)?;
            if !fonts.prepare_chars(resources, &style.font, self.settings, span.chars()) {
                return None;
            }
            let font = fonts.get(resources, &style.font)?;
            for ch in span.chars() {
                if ch == '\n' {
                    if !layout.multiline {
                        break 'runs;
                    }
                    paragraphs.push(Vec::new());
                    continue;
                }
                let glyph = *font.chars.get(&ch)?;
                let advance = (glyph.em * style.size + glyph.spacing(style)) * style.scale;
                if !advance.is_finite() || advance < 0. {
                    return None;
                }
                paragraphs.last_mut()?.push(Letter {
                    glyph,
                    paint: index,
                    advance,
                });
            }
            start = run.end;
        }
        let pad = layout.padding();
        let width = layout.w - 2. * pad;
        if width <= 0. || layout.h <= 2. * pad {
            return None;
        }
        // A zero Tf size asks for fitting. Only runs without an
        // explicit point size share the remaining space.
        if paints.iter().any(|p| p.style.size == 0.) {
            let mut size = (layout.h - 2. * pad).min(16384.);
            if layout.multiline {
                size = size.min(12.);
            } else {
                let mut available = width;
                let mut em = 0.;
                for letter in paragraphs.first()? {
                    let style = &paints[letter.paint].style;
                    available -= letter.advance;
                    if style.size == 0. {
                        em += letter.glyph.em * style.scale;
                    }
                }
                if em > 0. {
                    size = size.min(available / em);
                }
            }
            if size <= 0. {
                return None;
            }
            for letter in paragraphs.iter_mut().flatten() {
                let style = &paints[letter.paint].style;
                if style.size == 0. {
                    letter.advance += letter.glyph.em * size * style.scale;
                }
            }
            for paint in &mut paints {
                if paint.style.size == 0. {
                    paint.style.size = size;
                }
            }
        }
        let mut program = String::from("/Tx BMC ");
        let mut top = layout.h - pad;
        for paragraph in &paragraphs {
            let mut rest = paragraph.as_slice();
            let align = rest
                .first()
                .and_then(|g| paints[g.paint].attrs.align)
                .unwrap_or(layout.align);
            let fraction = match align {
                1 => 0.5,
                2 => 1.,
                _ => 0.,
            };
            if rest.is_empty() {
                top -= 1.2 * paints.first()?.style.size;
            }
            while !rest.is_empty() && top > layout.border {
                let (line, next) = if layout.multiline {
                    split_line(rest, width, |g| (&g.glyph, g.advance))
                } else {
                    (rest, &[][..])
                };
                let advance: f64 = line.iter().map(|l| l.advance).sum();
                let em = line
                    .iter()
                    .map(|g| paints[g.paint].style.size)
                    .fold(0_f64, f64::max);
                if layout.free_text && top == layout.h - pad {
                    // A change of color or font later in the value
                    // must not cut off accents on the first line.
                    let mut ascent = 0.8 * em;
                    for run in line.chunk_by(|a, b| a.paint == b.paint) {
                        let paint = &paints[run[0].paint];
                        let font = fonts.get(resources, &paint.style.font)?;
                        let height = font.ascent(run.iter().map(|letter| &letter.glyph))
                            * paint.style.size
                            + paint.attrs.rise;
                        ascent = ascent.max(height.min(layout.h - 2. * pad - 0.2 * em));
                    }
                    top -= ascent - 0.8 * em;
                }
                let y = if layout.multiline {
                    top - 0.8 * em
                } else {
                    layout.h * 0.5 - 0.3 * em
                };
                let x = pad + (width - advance) * fraction;
                write_line(&mut program, line, &paints, x, y)?;
                top -= if self.base.leading > 0. {
                    self.base.leading
                } else {
                    1.2 * em
                };
                rest = next;
            }
        }
        program.push_str("EMC");
        Some((program, resources))
    }
}

fn write_line(
    out: &mut String,
    mut line: &[Letter],
    paints: &[Paint],
    mut x: f64,
    y: f64,
) -> Option<()> {
    while let Some(first) = line.first() {
        let paint = &paints[first.paint];
        let count = line.iter().take_while(|g| g.paint == first.paint).count();
        let (span, tail) = line.split_at(count);
        line = tail;
        let style = &paint.style;
        let [r, g, b] = style.rgb;
        let size = style.size;
        let rise = paint.attrs.rise;
        let width: f64 = span.iter().map(|g| g.advance).sum();
        write!(out, "BT {r} {g} {b} rg /").ok()?;
        for byte in &style.font {
            write!(out, "#{byte:02X}").ok()?;
        }
        write!(
            out,
            " {size} Tf {} Tz {} Tc {} Tw 1 0 0 1 {x} {} Tm ",
            100. * style.scale,
            style.char_space,
            style.word_space,
            y + rise
        )
        .ok()?;
        show(out, span.iter().map(|g| &g.glyph))?;
        out.push_str("ET ");
        if let Some(decoration) = paint.attrs.decoration {
            let offset = match decoration {
                Decoration::Underline => -0.12,
                Decoration::Strike => 0.27,
            };
            let thickness = size / 16.;
            let bottom = y + rise + offset * size - thickness * 0.5;
            write!(out, "{x} {bottom} {width} {thickness} re f ").ok()?;
        }
        x += width;
    }
    Some(())
}
