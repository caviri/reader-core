//! Text selection in top-left page coordinates. Preserve the producer's
//! reading order, including invisible OCR overlays and rotated writing.

mod clips;
pub(super) mod reverse;
mod structure;
mod tracking;

use crate::pdf::text_string;

use hayro::hayro_interpret::font::{Glyph, GlyphRun};
use hayro::hayro_interpret::hayro_cmap::{BfString, WritingMode};
use hayro::hayro_interpret::{
    interpret_page, BlendMode, ClipPath, Context, Device, DrawMode, DrawProps, Image,
    ImageDrawProps, InterpreterCache, Paint, SoftMask,
};
use hayro::hayro_syntax::object::{dict::keys, Dict, String as PdfString};
use hayro::vello_cpu::kurbo::{BezPath, Point, Rect, Shape, Vec2};

const UNITS_PER_EM: f64 = 1000.;
const WORD_GAP: f64 = 0.17;
const MAX_GLYPHS: usize = 200_000;
const MAX_TEXT_BYTES: usize = 4 * 1024 * 1024;

pub(super) fn lines(doc: &mut crate::EngineDoc, page: usize, edge: Option<u32>) -> String {
    match doc {
        crate::EngineDoc::InMemory(doc) => extract(doc, page, edge),
        crate::EngineDoc::Streaming(doc) => doc
            .text_view(page)
            .ok()
            .and_then(|view| extract(&view, 0, edge)),
    }
    .unwrap_or_else(|| String::from("[]"))
}

fn extract(doc: &crate::FastPdf, index: usize, edge: Option<u32>) -> Option<String> {
    let view = doc.text_view(index).ok()?;
    let projected = view.is_some() || doc.materialized;
    let original = doc.page(index).ok()?;
    let pdf_page = if let Some(view) = &view {
        view.page(0).ok()?
    } else {
        original
    };
    let (lines, reversed) = collect(doc, pdf_page, projected, edge)?;
    // Ordinary text needs no extra inflation. Only retry after actually
    // seeing ReversedChars on a page where nested TJ arrays are possible.
    if !projected
        && reversed
        && (!pdf_page.resources().x_objects.is_empty() || pdf_page.raw().contains_key(keys::ANNOTS))
    {
        let retry = doc
            .projected_text(index)
            .ok()
            .and_then(|view| collect(doc, view.page(0).ok()?, true, edge));
        if let Some((normalized, _)) = retry {
            return Some(normalized);
        }
    }
    Some(lines)
}

fn collect(
    doc: &crate::FastPdf,
    pdf_page: &hayro::hayro_syntax::page::Page<'_>,
    projected: bool,
    edge: Option<u32>,
) -> Option<(String, bool)> {
    if !crate::pdf_fast::text_within_budget(pdf_page) {
        return None;
    }
    let (pw, ph, mut base) = crate::pdf::page_geometry(pdf_page);
    // Fixed-size annotations cannot be normalized before the raster scale
    // is known. Resolve the same uniform scale and rounded canvas as painting.
    let (width, height) = if let Some(edge) = edge {
        let fit = super::render_edge(edge, pw, ph);
        let (w, h, scale) = crate::pdf::PageTarget::Fit(fit).resolve(pw, ph).ok()?;
        base = scale * base;
        (f64::from(w), f64::from(h))
    } else {
        (pw, ph)
    };
    let viewport = Rect::new(0., 0., width, height);
    let cache = InterpreterCache::new();
    let mut context = Context::new(
        base,
        viewport,
        &cache,
        pdf_page.xref(),
        doc.settings.clone(),
    );
    let split = pdf_page.page_stream().and_then(reverse::split_arrays);
    let split = crate::pdf::glyph::with_clips(pdf_page, &doc.settings, split);
    let split = split
        .as_deref()
        .or_else(|| pdf_page.page_stream())
        .and_then(|s| tracking::annotate(s, pdf_page.resources()))
        .or(split);
    let content = split
        .as_deref()
        .or_else(|| pdf_page.page_stream())
        .unwrap_or_default();
    let mut collector = TextCollector {
        replacements: structure::replacements(pdf_page, content, projected),
        ..Default::default()
    };
    collector.clips.push_rect(viewport);
    if split.is_some() || crate::pdf::annotations::needs_ordered_appearances(pdf_page) {
        let operations = split
            .as_deref()
            .map(hayro::hayro_syntax::content::TypedIter::new)
            .unwrap_or_else(|| pdf_page.typed_operations());
        hayro::hayro_interpret::interpret(
            operations,
            pdf_page.resources(),
            &mut context,
            &mut collector,
        );
        crate::pdf::markup::draw_ordered(
            pdf_page,
            base,
            viewport,
            &cache,
            &doc.settings,
            &mut collector,
        );
    } else {
        interpret_page(pdf_page, &mut context, &mut collector);
    }

    let reversed = collector.saw_reversed;
    collector.finish_groups();
    Some((collector.json(width, height), reversed))
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

#[derive(PartialEq)]
struct PositionedGlyph {
    origin: Point,
    end: Point,
    along: Vec2,
    em: f64,
    bounds: Rect,
    text: String,
    vertical: bool,
    substituted: bool,
}

impl PositionedGlyph {
    fn combine(&mut self, rest: &[Self], text: String) {
        self.text = text;
        self.substituted = true;
        for next in rest {
            self.bounds = self.bounds.union(next.bounds);
            self.end = next.end;
        }
    }

    /// An owner may span a field label and its hint on the next line.
    /// A blank replacement omits the entire span. Otherwise, keep a
    /// rectangle per line only when the author supplies matching breaks.
    fn replace_lines(glyphs: &mut [Self], text: &str) -> bool {
        const BREAKS: [char; 4] = ['\r', '\n', '\u{2028}', '\u{2029}'];
        let blank = text.trim().is_empty();
        if !blank && !text.contains(BREAKS) {
            return false;
        }
        let same_line = |a: &Self, b: &Self| a.gap(b).is_some();
        let count = glyphs.chunk_by(same_line).count();
        if count < 2 {
            return false;
        }
        if blank {
            for g in glyphs {
                g.text.clear();
            }
            return true;
        }
        let normalized = text.replace("\r\n", "\n");
        let lines = normalized.split(BREAKS);
        if lines.clone().count() != count {
            return false;
        }
        for (line, chunk) in lines.zip(glyphs.chunk_by_mut(same_line)) {
            let Some((first, rest)) = chunk.split_first_mut() else {
                continue;
            };
            first.combine(rest, line.to_owned());
            for g in rest {
                g.text.clear();
            }
        }
        true
    }

    // A deleted character must consume its original advance too.
    fn omit(before: &mut [Self], hidden: &[Self]) {
        if let (Some(prev), Some(first), Some(last)) =
            (before.last_mut(), hidden.first(), hidden.last())
        {
            if prev.gap(first).is_some_and(|gap| gap <= WORD_GAP)
                && hidden
                    .windows(2)
                    .all(|pair| pair[0].gap(&pair[1]).is_some())
            {
                prev.end = last.end;
            }
        }
    }

    /// The distance between successive origins includes the advance of
    /// the previous character. Only the space *left over* is a word gap.
    fn gap(&self, next: &Self) -> Option<f64> {
        let offset = next.origin - self.end;
        let em = self.em.min(next.em);
        let gap = offset.dot(self.along) / em;
        // A new baseline, a different writing direction, or a column break.
        (self.along.dot(next.along) >= 0.98
            && offset.cross(self.along).abs() < 0.45 * em
            && gap.abs() <= 2.5)
            // Consecutive ActualText spans substitute characters. Only
            // an explicit space in either span separates words (§14.9.4).
            // In vertical writing the inter-origin distance includes
            // DW2 or a per-CID W2 displacement (§9.7.4.3). The interpreter
            // exposes horizontal widths only. Do not mistake a large
            // vertical advance for an extra character in the content.
            .then_some(
                if (self.vertical && next.vertical) || (self.substituted && next.substituted) {
                    0.
                } else {
                    gap
                },
            )
    }
}

/// Marked content can supply one logical string for several glyphs or
/// even several drawing operations (e.g. ligatures and math symbols).
struct Replacement {
    first: usize,
    nested: usize,
    artwork: Option<Rect>,
    text: String,
}

#[derive(Default)]
struct TextCollector {
    glyphs: Vec<PositionedGlyph>,
    #[cfg(feature = "unicode-fallback")]
    text_clip: crate::pdf::glyph::clip::Live,
    clips: clips::Clips,
    tracking: f64,
    reversed: usize,
    saw_reversed: bool,
    replacement: Option<Replacement>,
    replacements: structure::Replacements,
    visited: usize,
    bytes: usize,
}

impl TextCollector {
    fn finish_groups(&mut self) {
        // A later duplicate or an inline replacement may have invalidated
        // an earlier child. Original glyphs remain intact until this pass.
        for group in std::mem::take(&mut self.replacements).complete() {
            if group.text.len() > MAX_TEXT_BYTES.saturating_sub(self.bytes) {
                continue;
            }
            let (before, tail) = self.glyphs.split_at_mut(group.range.start);
            let glyphs = &mut tail[..group.range.len()];
            if !glyphs.windows(2).all(|p| p[0].gap(&p[1]).is_some()) {
                if PositionedGlyph::replace_lines(glyphs, &group.text) {
                    self.bytes += group.text.len();
                }
                continue;
            }
            self.bytes += group.text.len();
            if group.text.is_empty() {
                PositionedGlyph::omit(before, glyphs);
            }
            if let Some((first, rest)) = glyphs.split_first_mut() {
                first.combine(rest, group.text);
                for g in rest {
                    g.text.clear();
                }
            }
        }
    }

    fn artwork(&mut self, bounds: Rect) {
        if let Some(span) = &mut self.replacement {
            if let Some(bounds) = self.clips.visible(bounds) {
                span.artwork = Some(span.artwork.map_or(bounds, |old| old.union(bounds)));
            }
        }
    }

    fn json(self, width: f64, height: f64) -> String {
        use std::fmt::Write;

        let page = Rect::new(0., 0., width, height);
        let mut out = String::from("[");
        let mut text = String::new();
        let mut bounds = Rect::ZERO;
        let mut prev: Option<&PositionedGlyph> = None;
        let mut emit = |text: &str, bounds: Rect| {
            let line = text.trim_matches(' ');
            if line.trim().is_empty() || bounds.is_zero_area() {
                return;
            }
            if out.len() > 1 {
                out.push(',');
            }
            out.push_str("{\"text\":");
            push_json_str(&mut out, line);
            let _ = write!(
                out,
                ",\"x\":{:.5},\"y\":{:.5},\"w\":{:.5},\"h\":{:.5}}}",
                bounds.x0 / width,
                bounds.y0 / height,
                bounds.width() / width,
                bounds.height() / height
            );
        };

        for g in &self.glyphs {
            if g.text.is_empty() {
                continue;
            }
            let visible = g.bounds.intersect(page);
            if visible.is_zero_area() {
                continue;
            }
            let gap = prev.and_then(|last| last.gap(g));
            if gap.is_none() {
                emit(&text, bounds);
                text.clear();
            }
            // Normalize ordinary layout whitespace, preserving deliberate
            // nonbreaking and ideographic spaces in Unicode font mappings.
            if !g.substituted && g.text.bytes().all(|b| b.is_ascii_whitespace()) {
                if !text.is_empty() && !text.ends_with(' ') {
                    text.push(' ');
                }
            } else {
                if gap.is_some_and(|v| v > WORD_GAP)
                    && !text.is_empty()
                    && !text.ends_with(char::is_whitespace)
                    && !g.text.starts_with(char::is_whitespace)
                {
                    text.push(' ');
                }
                bounds = if text.is_empty() {
                    visible
                } else {
                    bounds.union(visible)
                };
                text.push_str(&g.text);
            }
            prev = Some(g);
        }
        emit(&text, bounds);
        out.push(']');
        out
    }
}

impl<'a> crate::pdf::markup::AppearanceDevice<'a> for TextCollector {}

impl<'a> Device<'a> for TextCollector {
    fn draw_glyph_run(&mut self, run: &GlyphRun<'_, 'a>, props: DrawProps<'a>, mode: &DrawMode) {
        #[cfg(feature = "unicode-fallback")]
        self.text_clip.glyphs(run, props.transform, mode);
        let grouped = self
            .replacements
            .showing(!matches!(mode, DrawMode::Invisible));
        if grouped
            && (props.soft_mask.is_some()
                || !matches!(&props.paint, Paint::Color(c) if c.to_rgba().components()[3] > 0.))
        {
            self.replacements.cancel();
        }
        let vertical = run.writing_mode() == WritingMode::Vertical;
        let start = self.glyphs.len();
        for positioned in run.glyphs() {
            if self.visited >= MAX_GLYPHS || self.bytes >= MAX_TEXT_BYTES {
                self.replacements.cancel();
                break;
            }
            self.visited += 1;
            let glyph: &Glyph<'a> = positioned;
            let text = match glyph.as_unicode() {
                Some(BfString::Char(c)) => c.to_string(),
                Some(BfString::String(s)) => s,
                None if self.replacement.is_some() || grouped => String::new(),
                None => continue,
            };
            let advance = match glyph {
                Glyph::Outline(g) => g.advance_width(),
                Glyph::Type3(g) => g.advance_width(),
            }
            .map(f64::from)
            .unwrap_or(600.);
            let transform = props.transform * positioned.transform();
            let [a, b, c, d, x, y] = transform.as_coeffs();
            let axis = if vertical {
                Vec2::new(-c, -d)
            } else {
                Vec2::new(a, b)
            };
            let scale = axis.hypot();
            let em = c.hypot(d) * UNITS_PER_EM;
            if !transform.is_finite() || !em.is_finite() || em <= 0. || scale <= 0. {
                self.replacements.cancel();
                continue;
            }
            let advance = if vertical { UNITS_PER_EM } else { advance };
            // Only join tracked word characters when Tc alone exceeds
            // the word threshold. Punctuation can be intentionally spaced.
            let tracking = if !vertical
                && scale * self.tracking > WORD_GAP * em
                && text.ends_with(char::is_alphanumeric)
            {
                self.tracking
            } else {
                0.
            };
            let origin = Point::new(x, y);
            let bounds = transform.transform_rect_bbox(Rect::new(0., -200., advance.max(1.), 800.));
            if !bounds.is_finite() {
                self.replacements.cancel();
                continue;
            }
            let Some(visible) = self.clips.visible(bounds) else {
                self.replacements.cancel();
                continue;
            };
            // A crop can leave some of a glyph selectable without
            // revealing the complete word described by its owner.
            if grouped && visible != bounds {
                self.replacements.cancel();
            }
            if text.len() > MAX_TEXT_BYTES.saturating_sub(self.bytes) {
                self.replacements.cancel();
                break;
            }
            self.bytes += text.len();
            self.glyphs.push(PositionedGlyph {
                origin,
                end: origin + axis * (advance + tracking),
                along: axis / scale,
                em,
                bounds: visible,
                text,
                vertical,
                substituted: false,
            });
        }

        // Reverse character codes, keeping each code's Unicode expansion
        // together and the selection geometry in visual order (§14.8.2.3.3).
        if self.reversed != 0 && self.replacement.is_none() {
            let slice = &mut self.glyphs[start..];
            let (left, right) = slice.split_at_mut(slice.len() / 2);
            for (a, b) in left.iter_mut().zip(right.iter_mut().rev()) {
                std::mem::swap(&mut a.text, &mut b.text);
            }
        }

        // Fill-and-stroke text is dispatched twice. Only combine two
        // consecutive, identical runs at precisely the same positions.
        if matches!(mode, DrawMode::Stroke(_)) {
            let count = self.glyphs.len() - start;
            if start >= count && self.glyphs[start - count..start] == self.glyphs[start..] {
                self.glyphs.truncate(start);
            }
        }
    }

    fn draw_path(&mut self, path: &BezPath, props: DrawProps<'a>, mode: &DrawMode) {
        self.replacements.cancel();
        if self.replacement.is_some() {
            self.draw_rect(&path.bounding_box(), props, mode);
        }
    }
    fn push_clip_path(&mut self, clip: &ClipPath) {
        #[cfg(feature = "unicode-fallback")]
        let updated = self.text_clip.take();
        #[cfg(feature = "unicode-fallback")]
        let clip = updated.as_ref().unwrap_or(clip);
        self.clips.push(clip);
    }
    fn push_clip_rect(&mut self, rect: &Rect) {
        self.clips.push_rect(*rect);
    }
    fn pop_clip(&mut self) {
        self.clips.pop();
    }

    fn begin_marked_content(&mut self, tag: &[u8], props: Option<&Dict<'_>>) {
        #[cfg(feature = "unicode-fallback")]
        self.text_clip.begin(tag);
        if let Some(advance) = tracking::value(tag, props) {
            self.tracking = advance;
        }
        let inline = if self.replacement.is_none() {
            props.and_then(|p| p.get::<PdfString<'_>>(keys::ACTUAL_TEXT))
        } else {
            None
        };
        let blocked = self.replacement.is_some() || inline.is_some();
        let left = MAX_TEXT_BYTES.saturating_sub(self.bytes);
        let label = self
            .replacements
            .begin(tag, props, self.glyphs.len(), blocked, left);
        if self.reversed != 0 || tag == b"ReversedChars" {
            self.saw_reversed = true;
            self.reversed += 1;
        }
        if let Some(span) = &mut self.replacement {
            span.nested += 1;
            return;
        }
        let text = if let Some(raw) = inline {
            if raw.len() > left {
                return;
            }
            text_string(&raw)
        } else {
            label
        };
        if let Some(text) = text.filter(|s| s.len() <= left) {
            self.bytes += text.len();
            self.replacement = Some(Replacement {
                first: self.glyphs.len(),
                nested: 0,
                artwork: None,
                text,
            });
        }
    }

    fn end_marked_content(&mut self) {
        #[cfg(feature = "unicode-fallback")]
        self.text_clip.end();
        self.tracking = 0.;
        self.replacements.end(self.glyphs.len());
        self.reversed = self.reversed.saturating_sub(1);
        let Some(mut span) = self.replacement.take() else {
            return;
        };
        if span.nested > 0 {
            span.nested -= 1;
            self.replacement = Some(span);
            return;
        }
        if span.text.is_empty() {
            // An empty replacement consumes its glyphs' advances without
            // introducing a synthetic word gap in the surrounding text.
            let (before, hidden) = self.glyphs.split_at_mut(span.first);
            PositionedGlyph::omit(before, hidden);
            self.glyphs.truncate(span.first);
            return;
        }
        let glyphs = &mut self.glyphs[span.first..];
        if span.artwork.is_none() && PositionedGlyph::replace_lines(glyphs, &span.text) {
            return;
        }
        if let Some((first, rest)) = glyphs.split_first_mut() {
            first.combine(rest, span.text);
            if let Some(bounds) = span.artwork {
                first.bounds = first.bounds.union(bounds);
            }
            self.glyphs.truncate(span.first + 1);
        } else if let Some(bounds) = span.artwork {
            if self.visited >= MAX_GLYPHS {
                return;
            }
            self.visited += 1;
            self.glyphs.push(PositionedGlyph {
                origin: Point::new(bounds.x0, bounds.y1),
                end: Point::new(bounds.x1, bounds.y1),
                along: Vec2::new(1., 0.),
                em: bounds.height(),
                text: span.text,
                bounds,
                vertical: false,
                substituted: true,
            });
        }
    }
    fn push_transparency_group(
        &mut self,
        _: f32,
        _: Option<SoftMask<'a>>,
        _: BlendMode,
        _: bool,
        _: bool,
    ) {
    }
    fn draw_image(&mut self, _: Image<'a, '_>, props: ImageDrawProps<'a>) {
        self.replacements.cancel();
        if self.replacement.is_some() {
            self.artwork(
                props
                    .transform
                    .transform_rect_bbox(Rect::new(0., 0., 1., 1.)),
            );
        }
    }
    fn pop_transparency_group(&mut self) {}
    fn draw_rect(&mut self, rect: &Rect, props: DrawProps<'a>, mode: &DrawMode) {
        self.replacements.cancel();
        if self.replacement.is_none() {
            return;
        }
        let pad = match mode {
            DrawMode::Stroke(s) | DrawMode::FillAndStroke(_, s) => {
                f64::from(s.line_width).abs() * 0.5
            }
            DrawMode::Invisible => return,
            _ => 0.,
        };
        self.artwork(props.transform.transform_rect_bbox(rect.inflate(pad, pad)));
    }
}
