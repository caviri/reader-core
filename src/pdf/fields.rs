//! Static appearances for variable text and buttons without /AP (ISO 32000-1
//! §§12.5.6.6, 12.7.3–4). The reader never updates the document or runs
//! field actions. Only typed style operands enter the drawing program.

mod button;
mod layout;
mod rich;
pub(crate) use rich::standard_face;
#[cfg(test)]
mod tests;

use super::markup::{border::Border, color, inner_rect};
use super::text_string;
use hayro::hayro_interpret::{
    interpret, BlendMode, Context, Device, InterpreterCache, InterpreterSettings,
};
use hayro::hayro_syntax::content::TypedIter;
use hayro::hayro_syntax::object::{
    dict::keys, Array, Dict, FromBytes, Name, Object, String as PdfString,
};
use hayro::hayro_syntax::page::{Page, Resources};
use hayro::kurbo::{Affine, Rect};
use layout::{Fonts, Row, Style};
use std::collections::HashSet;
use std::fmt::Write;

const MULTILINE: u32 = 1 << 12;
const PASSWORD: u32 = 1 << 13;
const RADIO: u32 = 1 << 15;
const PUSH_BUTTON: u32 = 1 << 16;
const COMBO: u32 = 1 << 17;
const FILE_SELECT: u32 = 1 << 20;
const MULTI_SELECT: u32 = 1 << 21;
const COMB: u32 = 1 << 24;
const RICH_TEXT: u32 = 1 << 25;

pub(super) fn is_variable(a: &Dict<'_>) -> bool {
    matches!(
        a.get::<Name<'_>>(keys::SUBTYPE).as_deref(),
        Some(b"Widget" | b"FreeText")
    )
}

struct Field<'a>(Vec<Dict<'a>>);

impl<'a> Field<'a> {
    fn new(widget: &Dict<'a>, free_text: bool) -> Option<Self> {
        let mut chain = vec![widget.clone()];
        // Do not infer defaults from a partially resolved (e.g. cyclic)
        // parent chain. A missing flag could expose a password field.
        if !free_text {
            while let Some(parent) = chain.last()?.get::<Dict<'_>>(keys::PARENT) {
                if chain.len() >= 64 {
                    return None;
                }
                chain.push(parent);
            }
        }
        Some(Self(chain))
    }

    fn get<T: TryFrom<Object<'a>>>(&self, key: &[u8]) -> Option<T> {
        self.0
            .iter()
            .find_map(|d| d.get::<Object<'_>>(key)?.try_into().ok())
    }
}

// A shared value/option table can occur on every widget on the page.
struct Budget {
    bytes: usize,
    options: usize,
    dash_steps: usize,
    #[cfg(feature = "unicode-fallback")]
    shaping: layout::ShapingBudget,
}

impl Budget {
    fn decode(&mut self, s: PdfString<'_>) -> Option<String> {
        let raw = s.as_bytes();
        if raw.len() > 65536 {
            return None;
        }
        self.bytes = self.bytes.checked_sub(raw.len())?;
        text_string(raw)
    }

    fn text(&mut self, object: Object<'_>) -> Option<String> {
        match object {
            Object::String(value) => self.decode(value),
            Object::Stream(stream) => {
                let raw = crate::pdf_fast::limited_bytes(stream, self.bytes.min(65536))?;
                self.bytes -= raw.len();
                text_string(&raw)
            }
            _ => None,
        }
    }

    fn rich(&mut self, dict: &Dict<'_>, key: &[u8]) -> Option<(String, rich::Format)> {
        let xml = self.text(dict.get(key)?)?;
        let ds = dict
            .get::<PdfString<'_>>(b"DS")
            .and_then(|s| self.decode(s));
        rich::read(&xml, ds.as_deref().unwrap_or_default())
    }

    fn annotation(&mut self, dict: &Dict<'_>) -> Option<(String, rich::Format)> {
        self.rich(dict, b"RC").or_else(|| {
            let text = match dict.get::<PdfString<'_>>(keys::CONTENTS) {
                Some(s) => self.decode(s)?,
                None => String::new(),
            };
            Some((text, rich::Format::default()))
        })
    }

    fn variable(&mut self, field: &Field<'_>, flags: u32) -> Option<(String, rich::Format)> {
        // /RV and /DS belong to the terminal field. An unmerged widget
        // gets them from its own parent, never from a named ancestor.
        let widget = &field.0[0];
        let terminal = if widget.contains_key(b"T") || widget.contains_key(b"RV") {
            widget
        } else {
            field.0.get(1).unwrap_or(widget)
        };
        let value = field.get::<Object<'_>>(b"V");
        if flags & RICH_TEXT != 0 || value.is_none() {
            if let Some(rich) = self.rich(terminal, b"RV") {
                return Some(rich);
            }
        }
        let text = match value {
            Some(obj @ (Object::String(_) | Object::Stream(_))) => self.text(obj)?,
            _ => String::new(),
        };
        Some((text, rich::Format::default()))
    }

    fn choices(&mut self, field: &Field<'_>, flags: u32) -> Option<Vec<Row>> {
        let multi = flags & MULTI_SELECT != 0;
        let mut selected = HashSet::new();
        match field.get::<Object<'_>>(b"V") {
            Some(Object::Array(values)) if multi => {
                for v in values.iter::<PdfString<'_>>() {
                    self.options = self.options.checked_sub(1)?;
                    selected.insert(self.decode(v)?);
                }
            }
            Some(Object::String(v)) => {
                selected.insert(self.decode(v)?);
            }
            _ => {}
        }
        // ISO 32000-2 Table 234 also uses /I for a single selection
        // when two display names have the same export value.
        let mut indices = HashSet::new();
        if let Some(array) = field.get::<Array<'_>>(b"I") {
            for i in array.iter::<usize>() {
                self.options = self.options.checked_sub(1)?;
                indices.insert(i);
            }
        }
        let mut rows: Vec<Row> = Vec::new();
        let mut matches = std::collections::HashMap::<String, (usize, bool)>::new();
        if let Some(options) = field.get::<Array<'_>>(b"Opt") {
            for (index, item) in options.iter::<Object<'_>>().enumerate() {
                self.options = self.options.checked_sub(1)?;
                let (value, label) = match item {
                    Object::String(v) => (None, self.decode(v)?),
                    Object::Array(pair) => {
                        let mut pair = pair.iter::<PdfString<'_>>();
                        (Some(self.decode(pair.next()?)?), self.decode(pair.next()?)?)
                    }
                    _ => continue,
                };
                let mut row = Row::plain(label);
                // Accept display names and export values. A stale index
                // never selects an option with a different value.
                let value = value
                    .as_ref()
                    .filter(|v| selected.contains(*v))
                    .unwrap_or(&row.text);
                if selected.contains(value) {
                    let indexed = indices.contains(&index);
                    match matches.get(value).copied() {
                        None => row.selected = true,
                        Some((prev, false)) if indexed => {
                            rows[prev].selected = false;
                            row.selected = true;
                        }
                        Some((_, true)) if indexed && multi => row.selected = true,
                        _ => {}
                    }
                    if row.selected {
                        matches.insert(value.clone(), (rows.len(), indexed));
                    }
                }
                rows.push(row);
            }
        }
        if flags & COMBO != 0 {
            let label = rows
                .into_iter()
                .find(|row| row.selected)
                .map(|row| row.text)
                .or_else(|| selected.into_iter().min())
                .unwrap_or_default();
            return Some(vec![Row::plain(label)]);
        }
        let top = field.get::<usize>(b"TI").unwrap_or(0);
        rows.drain(..top.min(rows.len()));
        Some(rows)
    }
}

pub(super) struct Caption {
    program: String,
    ctm: Affine,
    clip: Rect,
    pub bounds: Rect,
}

pub(super) struct Renderer<'p, 'a> {
    page: &'p Page<'a>,
    viewport: Rect,
    cache: &'p InterpreterCache<'a>,
    form: Dict<'a>,
    defaults: Resources<'a>,
    fallback: Resources<'a>,
    fonts: Fonts<'a>,
    budget: Budget,
}

impl<'p, 'a> Renderer<'p, 'a> {
    pub(super) fn new(page: &'p Page<'a>, viewport: Rect, cache: &'p InterpreterCache<'a>) -> Self {
        let form = super::acro_form(page).unwrap_or_default();
        let defaults = Resources::new(form.get::<Dict<'_>>(b"DR").unwrap_or_default());
        // Free text often has a DA but no AcroForm. A real simple font
        // dictionary keeps non-ASCII WinAnsi codes visible in that case.
        let fallback = rich::fallback();
        Self {
            page,
            viewport,
            cache,
            form,
            defaults,
            fallback,
            fonts: Fonts::default(),
            budget: Budget {
                bytes: 256 * 1024,
                options: 16384,
                dash_steps: 1_000_000,
                #[cfg(feature = "unicode-fallback")]
                shaping: layout::ShapingBudget::default(),
            },
        }
    }

    /// Lines have no field dictionary or default appearance. Lay their
    /// captions out in a local frame centred on the intended position.
    pub(super) fn caption(
        &mut self,
        annot: &Dict<'a>,
        rgb: [f32; 3],
        frame: Affine,
        clip: Rect,
        above: Option<f64>,
        settings: &InterpreterSettings,
    ) -> Option<Caption> {
        let (value, attrs) = self.budget.annotation(annot)?;
        let value = value.replace("\r\n", "\n").replace('\r', "\n");
        if value.trim().is_empty() || !frame.is_finite() {
            return None;
        }
        let mut style = Style::parse(b"/Helvetica 10 Tf", &self.fallback);
        style.rgb = rgb.map(f64::from);
        if let Some(name) = attrs.common.style(&mut style, &self.fallback) {
            style.font = name.to_vec();
        }
        let count = value.split('\n').count();
        // Use two points of clearance on each side of the ink. Without a
        // rich style the reader chooses ten-point type on twelve-point lines.
        let h = 4. + style.size * (1. + 1.2 * (count - 1) as f64);
        let area = frame.inverse().transform_rect_bbox(clip);
        let w = area.width().max(1.) + 4.;
        let bottom = above.unwrap_or(-0.5 * h);
        let ctm = frame * Affine::translate((-0.5 * w, bottom));
        let rows = [Row::plain(value)];
        self.fonts
            .prepare(&self.fallback, &style.font, settings, &rows);
        let metrics = self.fonts.get(&self.fallback, &style.font)?;
        let layout = layout::BoxLayout {
            visible: ctm
                .inverse()
                .transform_rect_bbox(clip.intersect(self.viewport)),
            free_text: false,
            w,
            h,
            border: 0.,
            align: 1,
            cells: None,
            list: false,
            multiline: count > 1,
        };
        let mut program = String::new();
        let advance = layout.write(
            &mut program,
            &style,
            metrics,
            &rows,
            #[cfg(feature = "unicode-fallback")]
            &mut self.budget.shaping,
        )?;
        Some(Caption {
            program,
            ctm,
            clip,
            bounds: Rect::new(-advance * 0.5 - 2., bottom, advance * 0.5 + 2., bottom + h),
        })
    }

    pub(super) fn paint_caption(
        &self,
        text: Caption,
        device: &mut impl Device<'a>,
        settings: &InterpreterSettings,
    ) {
        use hayro::hayro_interpret::{ClipPath, FillRule};
        use hayro::kurbo::Shape;
        device.push_clip_path(&ClipPath {
            path: text.clip.to_path(0.1),
            fill: FillRule::NonZero,
        });
        let mut context = Context::new(
            text.ctm,
            self.viewport,
            self.cache,
            self.page.xref(),
            settings.clone(),
        );
        interpret(
            TypedIter::new(text.program.as_bytes()),
            &self.fallback,
            &mut context,
            device,
        );
        device.pop_clip();
    }

    pub(super) fn draw(
        &mut self,
        widget: &Dict<'a>,
        rect: Rect,
        base: Affine,
        opacity: f32,
        device: &mut impl Device<'a>,
        settings: &InterpreterSettings,
    ) -> Option<()> {
        let free_text = widget.get::<Name<'_>>(keys::SUBTYPE)?.as_ref() == b"FreeText";
        let field = Field::new(widget, free_text)?;
        let kind = field.get::<Name<'_>>(b"FT");
        let kind = if free_text {
            b"Tx".as_slice()
        } else {
            kind.as_deref()?
        };
        if !matches!(kind, b"Tx" | b"Btn" | b"Ch") {
            return None;
        }

        let mk = widget.get::<Dict<'_>>(b"MK").unwrap_or_default();
        let outer = rect;
        let (rect, rotation, bg, stroke) = if free_text {
            (
                inner_rect(widget, rect),
                widget.get::<i32>(keys::ROTATE),
                color(widget, b"C", None),
                Some([0.; 3]),
            )
        } else {
            (
                rect,
                mk.get::<i32>(b"R"),
                color(&mk, b"BG", None),
                color(&mk, b"BC", None),
            )
        };
        let (w, h) = (rect.width(), rect.height());
        if !rect.is_finite() || w.min(h) <= 0. || w.max(h) > 1e7 {
            return None;
        }
        let (matrix, w, h) = match rotation.unwrap_or(0).rem_euclid(360) {
            90 => (Affine::new([0., 1., -1., 0., w, 0.]), h, w),
            180 => (Affine::new([-1., 0., 0., -1., w, h]), w, h),
            270 => (Affine::new([0., -1., 1., 0., 0., h]), h, w),
            _ => (Affine::IDENTITY, w, h),
        };
        let local = Affine::translate(rect.origin().to_vec2()) * matrix;
        let ctm = base * local;
        let scale = crate::pdf_fast::max_scale_factor(ctm);
        let mut program = String::new();
        let mut pen = stroke.map(|_| Border::read(widget)).unwrap_or_default();
        pen.width = pen.width.min(0.5 * w.min(h));
        if free_text && pen.width > 0. && widget.contains_key(b"CL") {
            pen.write_callout(
                &mut program,
                widget,
                outer,
                local.inverse(),
                scale,
                &mut self.budget.dash_steps,
            )?;
        }
        write!(program, "0 0 {w} {h} re W n ").ok()?;
        if let Some([r, g, b]) = bg {
            write!(program, "{r} {g} {b} rg 0 0 {w} {h} re f ").ok()?;
        }
        let mut border = 0.;
        if let Some(rgb) = stroke {
            if pen.width > 0. {
                border = pen.write(
                    &mut program,
                    Rect::new(0., 0., w, h),
                    rgb,
                    bg,
                    scale,
                    &mut self.budget.dash_steps,
                )?;
            }
        }
        let flags = field.get::<u32>(b"Ff").unwrap_or(0);
        let da = field
            .get::<PdfString<'_>>(b"DA")
            .or_else(|| self.form.get::<PdfString<'_>>(b"DA"));
        let da = da.as_ref().map_or(&[][..], |s| s.as_bytes());
        let mut resources = &self.defaults;
        if kind == b"Btn" && flags & PUSH_BUTTON == 0 {
            let state = widget.get::<Name<'_>>(keys::AS).or_else(|| {
                // A group's /V alone cannot identify which radio is on.
                (flags & RADIO == 0)
                    .then(|| field.get::<Name<'_>>(b"V"))
                    .flatten()
            });
            if state.as_deref().is_some_and(|s| s != b"Off") {
                let caption = mk
                    .get::<PdfString<'_>>(b"CA")
                    .filter(|s| s.as_bytes().len() <= 8)
                    .and_then(|s| self.budget.decode(s));
                button::mark(
                    &mut program,
                    caption.as_deref(),
                    flags & RADIO != 0,
                    Rect::new(0., 0., w, h).inset(-border),
                    Style::parse(da, resources).rgb,
                )?;
            }
        } else {
            let list = kind == b"Ch" && flags & COMBO == 0;
            let multiline = free_text || (kind == b"Tx" && flags & MULTILINE != 0);
            let mut attrs = rich::Format::default();
            let rows = if kind == b"Ch" {
                self.budget.choices(&field, flags)?
            } else {
                let mut value = if kind == b"Btn" {
                    match mk.get::<PdfString<'_>>(b"CA") {
                        Some(s) => self.budget.decode(s)?,
                        None => String::new(),
                    }
                } else {
                    let (text, style) = if free_text {
                        self.budget.annotation(widget)?
                    } else {
                        self.budget.variable(&field, flags)?
                    };
                    attrs = style;
                    text
                };
                if kind == b"Tx" && flags & PASSWORD != 0 {
                    value = "*".repeat(value.chars().count());
                    attrs = rich::Format::default();
                }
                vec![Row::plain(value)]
            };
            if !rows.iter().all(|r| r.text.is_empty()) {
                let mut style = Style::parse(da, resources);
                if free_text && self.page.resources().fonts.contains_key(&style.font) {
                    resources = self.page.resources();
                    style = Style::parse(da, resources);
                }
                let align = attrs
                    .common
                    .align
                    .or_else(|| field.get::<u32>(b"Q"))
                    .or_else(|| (!free_text).then(|| self.form.get::<u32>(b"Q")).flatten())
                    .unwrap_or(u32::from(kind == b"Btn"));
                let cells = (kind == b"Tx"
                    && flags & (COMB | MULTILINE | PASSWORD | FILE_SELECT) == COMB)
                    .then(|| field.get::<usize>(b"MaxLen"))
                    .flatten()
                    .filter(|&n| n > 0);
                // Table 174 places FreeText inside /RD, with the border
                // on that rectangle. Clip oversized type to the ink-free
                // interior too, including when it is rotated.
                let mut clip = Rect::new(0., 0., w, h);
                if free_text && border > 0. {
                    clip = clip.inset(-border);
                    write!(
                        program,
                        "{border} {border} {} {} re W n ",
                        clip.width(),
                        clip.height()
                    )
                    .ok()?;
                }
                let layout = layout::BoxLayout {
                    // Project the page crop into the rotated widget before
                    // deriving replacement text for a group of glyphs.
                    visible: ctm
                        .inverse()
                        .transform_rect_bbox(self.viewport)
                        .intersect(clip),
                    free_text,
                    w,
                    h,
                    border,
                    align,
                    cells,
                    list,
                    multiline,
                };
                let styled = layout::Styled {
                    runs: &attrs.runs,
                    base: &style,
                    resources,
                    fallback: &self.fallback,
                    settings,
                };
                if let Some((text, source)) = styled.layout(&layout, &mut self.fonts, &rows) {
                    program.push_str(&text);
                    resources = source;
                } else {
                    if let Some(name) = attrs.common.style(&mut style, resources) {
                        if let Some(key) = rich::resource_name(resources, name) {
                            style.font = key;
                        } else {
                            style.font = name.to_vec();
                            resources = &self.fallback;
                        }
                    }
                    if !self.fonts.prepare(resources, &style.font, settings, &rows) {
                        resources = &self.fallback;
                        style.font = b"Helvetica".to_vec();
                        self.fonts.prepare(resources, &style.font, settings, &rows);
                    }
                    let metrics = self.fonts.get(resources, &style.font)?;
                    layout.write(
                        &mut program,
                        &style,
                        metrics,
                        &rows,
                        #[cfg(feature = "unicode-fallback")]
                        &mut self.budget.shaping,
                    )?;
                }
            }
        }
        if opacity < 1. {
            device.push_transparency_group(opacity, None, BlendMode::Normal, true, false);
        }
        let mut context = Context::new(
            ctm,
            self.viewport,
            self.cache,
            self.page.xref(),
            settings.clone(),
        );
        interpret(
            TypedIter::new(program.as_bytes()),
            resources,
            &mut context,
            device,
        );
        if opacity < 1. {
            device.pop_transparency_group();
        }
        Some(())
    }
}
