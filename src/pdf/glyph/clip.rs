//! ISO 32000-1 §9.3.6. The interpreter accumulates its own outlines for
//! clipping before it calls a device. For a text object containing a
//! substitute, collect the actual positioned outlines in a text-only pass.
//! Keep every original show and advance, then intersect once at ET.
mod live;
pub(crate) use live::Live;

use super::{Selector, Source};
use hayro::hayro_interpret::font::{Glyph, GlyphRun};
use hayro::hayro_interpret::{
    interpret, BlendMode, ClipPath, Context, Device, DrawMode, DrawProps, Image, ImageDrawProps,
    InterpreterCache, InterpreterSettings, SoftMask,
};
use hayro::hayro_syntax::content::{TypedIter, UntypedIter};
use hayro::hayro_syntax::object::{Dict, Object};
use hayro::hayro_syntax::page::Resources;
use hayro::hayro_syntax::xref::XRef;
use hayro::kurbo::{Affine, BezPath, PathEl, Point, Rect};
use std::io::Write;
use std::ops::Range;

const MAX_STREAM: usize = 16 << 20;
const MAX_ELEMENTS: usize = 1 << 17;
const TAG: &[u8] = b"ReaderClipShow";

struct Show {
    bytes: Range<usize>,
    mode: u8,
    block: usize,
}

#[derive(Default)]
struct Block {
    end: usize,
    path: BezPath,
    changed: bool,
}

impl Block {
    fn append(&mut self, run: &GlyphRun<'_, '_>, transform: Affine, remaining: &mut Option<usize>) {
        if remaining.is_none() {
            return;
        }
        let selector = Selector::new(run);
        for positioned in run.glyphs() {
            let Glyph::Outline(glyph) = &**positioned else {
                continue;
            };
            let selected = selector.select(glyph);
            let path = selected.outline();
            *remaining = remaining.and_then(|n| n.checked_sub(1 + path.elements().len()));
            if remaining.is_none() {
                return;
            }
            self.changed |= !matches!(selected.source, Source::Original);
            if path.segments().next().is_some() {
                self.path
                    .extend(transform * (positioned.transform() * path));
            }
        }
    }
}

#[derive(Default)]
struct Plan {
    shows: Vec<Show>,
    blocks: Vec<Block>,
    program: Vec<u8>,
}

impl Plan {
    fn read(data: &[u8]) -> Option<Self> {
        let mut plan = Self::default();
        let mut ops = UntypedIter::new(data);
        let mut previous = 0;
        let mut mode = 0;
        let mut stack = Vec::new();
        let mut inside = false;
        while let Some(op) = ops.next() {
            let name: &[u8] = op.operator;
            let pos = (name.as_ptr() as usize).checked_sub(data.as_ptr() as usize)?;
            let end = pos.checked_add(name.len())?;
            let span = previous..end;
            let bytes = data.get(span.clone())?;
            previous = end;
            match name {
                b"BI" => {
                    // The operator precedes its inline image, including ID and EI.
                    let Object::Stream(stream) = op.operands().next()? else {
                        return None;
                    };
                    let raw = stream.raw_data();
                    let offset = (raw.as_ptr() as usize).checked_sub(data.as_ptr() as usize)?;
                    previous = offset.checked_add(raw.len())?.checked_add(2)?;
                    continue;
                }
                b"q" if stack.len() < 1024 => stack.push(mode),
                b"q" => return None,
                b"Q" => mode = stack.pop()?,
                b"BT" if !inside => inside = true,
                b"ET" if inside => {
                    inside = false;
                    if plan
                        .shows
                        .last()
                        .is_some_and(|s| s.block == plan.blocks.len())
                    {
                        plan.blocks.push(Block {
                            end,
                            ..Block::default()
                        });
                    }
                }
                b"BT" | b"ET" => return None,
                b"Tr" => {
                    let Object::Number(n) = op.operands().next()? else {
                        return None;
                    };
                    mode = u8::try_from(n.as_i64()).ok()?;
                    if mode > 7 {
                        return None;
                    }
                    continue;
                }
                b"Tj" | b"TJ" | b"'" | b"\"" if inside && mode >= 4 => {
                    if plan.shows.len() >= 8192 {
                        return None;
                    }
                    plan.shows.push(Show {
                        bytes: span,
                        mode,
                        block: plan.blocks.len(),
                    });
                    // Run each show only once, even for combined fill and stroke.
                    plan.program
                        .extend_from_slice(b" /ReaderClipShow BMC 3 Tr ");
                    plan.program.extend_from_slice(bytes);
                    plan.program.extend_from_slice(b" EMC ");
                    continue;
                }
                b"BDC" | b"BMC" => {
                    if matches!(op.operands().next(), Some(Object::Name(n)) if n.as_ref() == TAG) {
                        return None;
                    }
                }
                // Preserve all operators affecting text position and font,
                // including shows before a switch to a clipping mode.
                b"EMC" | b"gs" | b"Tf" | b"TL" | b"Ts" | b"Tz" | b"Tw" | b"Tc" | b"Tm" | b"Td"
                | b"TD" | b"T*" | b"Tj" | b"TJ" | b"'" | b"\"" => {}
                _ => continue,
            }
            plan.program.push(b' ');
            plan.program.extend_from_slice(bytes);
        }
        (!inside && !plan.blocks.is_empty()).then_some(plan)
    }

    fn apply(&self, data: &[u8]) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        let mut copied = 0;
        let mut shows = self.shows.iter().peekable();
        for (index, block) in self.blocks.iter().enumerate() {
            let edit = block.changed;
            let prefix = live::PREFIX.as_str();
            let mut mark = "First";
            while let Some(show) = shows.next_if(|s| s.block == index) {
                if edit {
                    out.extend_from_slice(data.get(copied..show.bytes.start)?);
                    write!(out, " /{prefix}{mark} BMC {} Tr ", show.mode - 4).ok()?;
                    mark = "Next";
                    out.extend_from_slice(data.get(show.bytes.clone())?);
                    write!(out, " {} Tr EMC ", show.mode).ok()?;
                    copied = show.bytes.end;
                }
            }
            if edit {
                out.extend_from_slice(data.get(copied..block.end)?);
                // Like a space, an empty .notdef contributes no clipping path.
                write!(out, " /{prefix}Apply BMC ").ok()?;
                if !block.path.is_empty() {
                    write_clip(&mut out, &block.path)?;
                }
                out.extend_from_slice(b" EMC ");
                copied = block.end;
            }
        }
        if copied == 0 {
            return None;
        }
        out.extend_from_slice(data.get(copied..)?);
        Some(out)
    }
}

pub(crate) fn resolve<'a>(
    resources: &Resources<'a>,
    xref: &'a XRef,
    settings: &InterpreterSettings,
    data: &[u8],
) -> Option<Vec<u8>> {
    // Avoid parsing ordinary pages whose strings merely contain "Tr".
    if data.len() > MAX_STREAM
        || !memchr::memmem::find_iter(data, b"Tr").any(|pos| {
            pos > 0
                && matches!(data[pos - 1], 0 | 9 | 10 | 12 | 13 | 32)
                && !data.get(pos + 2).is_some_and(u8::is_ascii_alphanumeric)
        })
    {
        return None;
    }
    let mut plan = Plan::read(data)?;
    let cache = InterpreterCache::new();
    let mut context = Context::new(
        Affine::IDENTITY,
        Rect::new(0., 0., 1., 1.),
        &cache,
        xref,
        settings.clone(),
    );
    let mut probe = Probe {
        shows: plan.shows.iter(),
        blocks: &mut plan.blocks,
        current: None,
        remaining: Some(MAX_ELEMENTS),
    };
    interpret(
        TypedIter::new(&plan.program),
        resources,
        &mut context,
        &mut probe,
    );
    probe.remaining?;
    if probe.shows.next().is_some() {
        return None;
    }
    plan.apply(data)
}

struct Probe<'a> {
    shows: std::slice::Iter<'a, Show>,
    blocks: &'a mut [Block],
    current: Option<usize>,
    remaining: Option<usize>,
}

impl<'a> Device<'a> for Probe<'_> {
    fn begin_marked_content(&mut self, tag: &[u8], _: Option<&Dict<'_>>) {
        if tag == TAG {
            self.current = self.shows.next().map(|show| show.block);
            if self.current.is_none() {
                self.remaining = None;
            }
        }
    }
    fn end_marked_content(&mut self) {
        self.current = None;
    }

    fn draw_glyph_run(&mut self, run: &GlyphRun<'_, 'a>, _: DrawProps<'a>, _: &DrawMode) {
        let Some(block) = self.current.and_then(|i| self.blocks.get_mut(i)) else {
            return;
        };
        block.append(run, Affine::IDENTITY, &mut self.remaining);
    }

    fn draw_path(&mut self, _: &BezPath, _: DrawProps<'a>, _: &DrawMode) {}
    fn push_clip_path(&mut self, _: &ClipPath) {}
    fn push_transparency_group(
        &mut self,
        _: f32,
        _: Option<SoftMask<'a>>,
        _: BlendMode,
        _: bool,
        _: bool,
    ) {
    }
    fn draw_image(&mut self, _: Image<'a, '_>, _: ImageDrawProps<'a>) {}
    fn pop_clip(&mut self) {}
    fn pop_transparency_group(&mut self) {}
}

// PDF path syntax has only cubic curves. Keep the exact quadratic geometry.
fn write_clip(out: &mut Vec<u8>, path: &BezPath) -> Option<()> {
    let mut from = Point::ZERO;
    for &el in path.elements() {
        let start = from;
        let mut emit = |p: Point| {
            if !p.is_finite() || p.x.abs().max(p.y.abs()) > 1e9 {
                return None;
            }
            write!(out, " {} {}", p.x, p.y).ok()?;
            from = p;
            Some(())
        };
        match el {
            PathEl::MoveTo(p) | PathEl::LineTo(p) => {
                emit(p)?;
                out.extend_from_slice(if matches!(el, PathEl::MoveTo(_)) {
                    b" m"
                } else {
                    b" l"
                });
            }
            PathEl::QuadTo(ctrl, end) => {
                emit(start.lerp(ctrl, 2. / 3.))?;
                emit(end.lerp(ctrl, 2. / 3.))?;
                emit(end)?;
                out.extend_from_slice(b" c");
            }
            PathEl::CurveTo(a, b, c) => {
                emit(a)?;
                emit(b)?;
                emit(c)?;
                out.extend_from_slice(b" c");
            }
            PathEl::ClosePath => out.extend_from_slice(b" h"),
        }
        if out.len() > 2 * MAX_STREAM {
            return None;
        }
    }
    out.extend_from_slice(b" W n ");
    Some(())
}
