//! Shape a whole line when a simple font cannot represent the field value.
//! This applies only to newly composed text. PDF text-showing operators in
//! existing page or appearance streams already supply codes and positions.
use super::{Glyph, Style};
use crate::fonts::UNICODE_FONT as FONT;
use harfrust::{Buffer, Direction, GlyphPosition, ShapeOptions, ShaperFont};
use hayro::kurbo::{Affine, Rect};
use skrifa::{DrawMemory, GlyphId, PathSink, ScalerFont};
use std::fmt::Write;
use unicode_bidi::ParagraphBidiInfo;

/// Bound total shaping and generated path data across the page, even for
/// fields sharing a long value. On exhaustion keep the simple-font route.
pub(in crate::pdf::fields) struct ShapingBudget {
    chars: usize,
    runs: usize,
    bytes: usize,
}

impl Default for ShapingBudget {
    fn default() -> Self {
        Self {
            chars: 32768,
            runs: 2048,
            bytes: 8 << 20,
        }
    }
}

struct Positioned {
    id: GlyphId,
    cluster: usize,
    pos: GlyphPosition,
    em: f64,
    encoded: bool,
}

pub(super) struct Placement<'a> {
    pub style: &'a Style,
    pub size: f64,
    pub pad: f64,
    pub align: f64,
    pub y: f64,
    pub bounds: Rect,
    pub visible: Rect,
    pub comb: Option<&'a mut String>,
}

impl ShapingBudget {
    fn shape(&mut self, chars: &[Glyph]) -> Option<Vec<Positioned>> {
        if chars.is_empty() || chars.len() > 8192 {
            return None;
        }
        self.chars = self.chars.checked_sub(chars.len())?;
        let text: String = chars.iter().map(|g| g.ch).collect();
        let offsets: Vec<_> = text.char_indices().map(|(i, _)| i).collect();
        let bidi = ParagraphBidiInfo::new(&text, None);
        let (levels, runs) = bidi.visual_runs(0..text.len());
        self.runs = self.runs.checked_sub(runs.len())?;
        let face = FONT.as_ref()?;
        let units = f64::from(face.units_per_em());
        let font = ShaperFont::new(face);
        let mut independent = levels.iter().all(|level| level.is_ltr());
        let mut result = Vec::with_capacity(chars.len());
        for run in runs {
            let start = offsets.binary_search(&run.start).ok()?;
            let mut buf = Buffer::new();
            for (i, ch) in text.get(run.clone())?.chars().enumerate() {
                buf.push(ch as u32, (start + i) as u32);
            }
            buf.set_direction(if levels[run.start].is_rtl() {
                Direction::RightToLeft
            } else {
                Direction::LeftToRight
            });
            buf.guess_segment_properties();
            harfrust::shape(&font, &mut buf, ShapeOptions::default()).ok()?;
            for (glyph, pos) in buf.glyph_infos().iter().zip(buf.glyph_positions()) {
                let i = glyph.cluster as usize;
                if i != result.len()
                    || (i > 0
                        && glyph.flags().is_unsafe_to_break()
                        && chars[i].missing != chars[i - 1].missing)
                {
                    independent = false;
                }
                result.push(Positioned {
                    id: GlyphId::new(glyph.glyph_id),
                    cluster: glyph.cluster as usize,
                    pos: *pos,
                    em: f64::from(pos.x_advance) / units,
                    encoded: false,
                });
            }
        }
        // Preserve the requested PDF font and its exact code advances for
        // independently positioned characters. Leave reordered runs, joined
        // forms, ligatures and combining clusters with the line shaper.
        if independent && result.len() == chars.len() {
            for (g, ch) in result.iter_mut().zip(chars) {
                if !ch.missing {
                    g.encoded = true;
                    g.em = ch.em;
                }
            }
        }
        if result.iter().any(|g| !g.encoded && g.id == GlyphId::NOTDEF) {
            return None;
        }
        Some(result)
    }

    /// Keep advances in logical order for wrapping. On a line break,
    /// shape again so that contextual forms agree with their neighbours.
    pub(super) fn measure(&mut self, mut chars: Vec<Glyph>, measure_top: bool) -> Vec<Glyph> {
        if let (Some(face), Some(shaped)) = (FONT.as_ref(), self.shape(&chars)) {
            let font = ShaperFont::new(face);
            let units = f64::from(face.units_per_em());
            let ascent = face
                .metrics()
                .win_line
                .map_or(0., |line| line.ascender.to_f64())
                / units;
            for c in &mut chars {
                c.em = 0.;
                c.continuation = true;
            }
            for g in shaped {
                let ch = &mut chars[g.cluster];
                ch.em += g.em;
                ch.continuation = false;
                ch.missing = !g.encoded;
                if measure_top && !g.encoded {
                    let top = font.glyph_extents(g.id).map_or(0., |bounds| {
                        f64::from(bounds.y_bearing + g.pos.y_offset) / units
                    });
                    ch.top = Some(ch.top.unwrap_or(ascent).max(top));
                }
            }
        }
        chars
    }

    pub(super) fn show(
        &mut self,
        chars: &[Glyph],
        placement: Placement<'_>,
        program: &mut String,
    ) -> Option<()> {
        let Placement {
            style,
            size,
            pad,
            align,
            y,
            bounds,
            visible: clip,
            comb,
        } = placement;
        let glyphs = self.shape(chars)?;
        let font = FONT.as_ref()?;
        let unit = size / f64::from(font.units_per_em());
        let scaler = ScalerFont::unhinted(font.clone(), None);
        let advance = |(i, g): (usize, &Positioned)| {
            // A combining sequence receives character spacing once.
            let spacing = if glyphs
                .get(i + 1)
                .is_some_and(|next| next.cluster == g.cluster)
            {
                0.
            } else {
                chars[g.cluster].spacing(style)
            };
            g.em * size + spacing
        };
        let [a, b, c, d] = style.matrix;
        let width = glyphs.iter().enumerate().map(advance).sum::<f64>() * style.scale * a.hypot(b);
        let x = bounds.x0 + pad + (bounds.width() - 2. * pad - width) * align;
        let matrix = Affine::new([a * style.scale, b * style.scale, c, d, x, y]);
        let mut pen = Pen::default();
        let mut visible = vec![false; chars.len()];
        let mut origin = 0.;
        let mut text = String::new();
        let mut in_string = false;
        for (i, g) in glyphs.iter().enumerate() {
            let next = origin + advance((i, g));
            let cell = Rect::new(origin, -size * 0.25, next, size).abs();
            if !matrix
                .transform_rect_bbox(cell)
                .intersect(clip)
                .is_zero_area()
            {
                visible[g.cluster] = true;
            }
            // Keep the codes in runs. The same matrix positions each run
            // and the substitute outlines, including Tz and a rotated Tm.
            if g.encoded {
                if !in_string {
                    let at = matrix * hayro::kurbo::Point::new(origin, 0.);
                    write!(text, "{a} {b} {c} {d} {} {} Tm <", at.x, at.y).ok()?;
                    in_string = true;
                }
                chars[g.cluster].write_code(&mut text)?;
                origin = next;
                continue;
            }
            if in_string {
                text.push_str("> Tj ");
                in_string = false;
            }
            // Each glyph starts at the position computed by the shaper.
            // Keep integer outline coordinates in a safe numeric range.
            let dx = (origin / unit + f64::from(g.pos.x_offset)).round();
            if !dx.is_finite() || dx.abs() > 1e8 {
                return None;
            }
            pen.offset = (dx as i32, g.pos.y_offset);
            let start = pen.path.len();
            scaler
                .outline(g.id)?
                .draw(DrawMemory::Scratch, &mut pen)
                .ok()?;
            if pen.path.len() > start {
                pen.path.push_str("f ");
            }
            self.bytes = self.bytes.checked_sub(pen.path.len() - start)?;
            origin = next;
        }

        if in_string {
            text.push_str("> Tj ");
        }
        self.bytes = self.bytes.checked_sub(text.len())?;

        // Preserve the logical text of visible clusters, including the
        // subsequent characters of ligatures and combining sequences.
        let mut starts = vec![false; chars.len()];
        for g in &glyphs {
            starts[g.cluster] = true;
        }
        let mut include = false;
        let mut actual = String::new();
        for (i, g) in chars.iter().enumerate() {
            if starts[i] {
                include = visible[i];
            }
            if include {
                for u in g.ch.encode_utf16(&mut [0; 2]) {
                    write!(actual, "{u:04X}").ok()?;
                }
            }
        }
        let [a, b, c, d, x, y] = (matrix * Affine::scale(unit / 3.)).as_coeffs();
        program.push_str("ET ");
        let single = comb.is_none();
        if let Some(line) = comb {
            line.push_str(&actual);
        } else {
            write!(program, "/Span << /ActualText <FEFF{actual}> >> BDC ").ok()?;
        }
        if !text.is_empty() {
            write!(program, "BT {text}ET ").ok()?;
        }
        write!(program, "q {a} {b} {c} {d} {x} {y} cm ").ok()?;
        program.push_str(&pen.path);
        program.push_str("Q ");
        if single {
            program.push_str("EMC ");
        }
        program.push_str("BT ");
        Some(())
    }
}

// PDF has cubic curves. Using triples of font units lets us raise
// quadratic TrueType outlines without rounding the control points.
#[derive(Default)]
struct Pen {
    path: String,
    offset: (i32, i32),
    prev: (i32, i32),
}

impl Pen {
    fn point(&self, x: f32, y: f32) -> (i32, i32) {
        (
            self.offset.0 + x.round() as i32,
            self.offset.1 + y.round() as i32,
        )
    }
}

impl PathSink for Pen {
    fn move_to(&mut self, x: f32, y: f32) {
        let p = self.point(x, y);
        let _ = write!(self.path, "{} {} m ", 3 * p.0, 3 * p.1);
        self.prev = p;
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let p = self.point(x, y);
        let _ = write!(self.path, "{} {} l ", 3 * p.0, 3 * p.1);
        self.prev = p;
    }

    fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        let (u, v) = self.point(cx, cy);
        let p = self.point(x, y);
        let _ = write!(
            self.path,
            "{} {} {} {} {} {} c ",
            self.prev.0 + 2 * u,
            self.prev.1 + 2 * v,
            p.0 + 2 * u,
            p.1 + 2 * v,
            3 * p.0,
            3 * p.1
        );
        self.prev = p;
    }

    fn curve_to(&mut self, cx: f32, cy: f32, dx: f32, dy: f32, x: f32, y: f32) {
        let (u, v) = self.point(cx, cy);
        let (s, t) = self.point(dx, dy);
        let p = self.point(x, y);
        let _ = write!(
            self.path,
            "{} {} {} {} {} {} c ",
            3 * u,
            3 * v,
            3 * s,
            3 * t,
            3 * p.0,
            3 * p.1
        );
        self.prev = p;
    }

    fn close(&mut self) {
        self.path.push_str("h ");
    }
}
