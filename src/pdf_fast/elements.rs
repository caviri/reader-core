//! Parts of a page that a renderer of plain geometry hands to another one.
//!
//! The fast readers understand paths, text and device colours. A page of
//! those often has a few things more: a gradient, a picture, something
//! translucent. Each such element is written out as a small program of its
//! own, with the graphics state in force, and painted over what the page
//! already holds, in its place in the order. The specialised renderers are
//! tried first, for the elements they were written for.

use std::io::Write;

use hayro::hayro_interpret::font::GlyphRun;
use hayro::hayro_interpret::{
    interpret, BlendMode, ClipPath, Context, Device, DrawMode, DrawProps, Image, ImageDrawProps,
    InterpreterCache, InterpreterSettings, SoftMask,
};
use hayro::hayro_syntax::content::TypedIter;
use hayro::hayro_syntax::object::dict::keys;
use hayro::hayro_syntax::object::{Dict, Name, Object, Stream};
use hayro::hayro_syntax::page::Resources;
use hayro::hayro_syntax::xref::XRef;
use hayro::vello_cpu::kurbo::{Affine, BezPath, Cap, Join, PathEl, Rect};
use hayro::vello_cpu::Pixmap;

use super::{shading, tiling, FormIdentity, GState};
use crate::Result;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// Anything the interpreter can draw in reasonable time.
    General,
    /// `sh` with a function of two variables, or with a long lattice.
    Shading,
    /// A path filled with a pattern that is made of patterns.
    Tiling,
    /// A form that places other forms over and over.
    Graph,
}

/// One element, or several of a kind that follow each other.
pub(super) struct Element {
    pub kind: Kind,
    pub program: Vec<u8>,
    /// The initial matrix of the content stream it stands in, which is what
    /// the matrix of a pattern is relative to (§8.7.3.1).
    pub origin: Affine,
}

impl Element {
    /// Paint onto the opaque `pixels`. `false` leaves them as they were.
    pub(super) fn paint<'a>(
        &self,
        resources: &Resources<'a>,
        scope: (&'a XRef, &InterpreterCache<'a>, &InterpreterSettings),
        pixels: &mut Pixmap,
    ) -> Result<bool> {
        let size = (pixels.width().into(), pixels.height().into());
        let (xref, _, settings) = scope;
        let special = match self.kind {
            Kind::General => None,
            Kind::Shading => {
                let ops = || TypedIter::new(&self.program);
                let rgba = pixels.data_as_u8_slice_mut();
                if shading::paint_over(ops(), resources, self.origin, size, rgba)? {
                    return Ok(true);
                }
                crate::gouraud_mesh::render_content(
                    ops(),
                    resources,
                    self.origin,
                    size,
                    Some(rgba),
                )?
            }
            Kind::Tiling => {
                return super::paint_nested_tiling(
                    &self.program,
                    resources,
                    xref,
                    self.origin,
                    settings,
                    pixels,
                )
            }
            Kind::Graph => crate::form_cache::render_content(
                &self.program,
                resources,
                xref,
                self.origin,
                size,
                settings,
                Some(pixels.data_as_u8_slice()),
            )?,
        };
        if let Some(raster) = special {
            pixels.data_as_u8_slice_mut().copy_from_slice(&raster.rgba);
            return Ok(true);
        }
        Ok(
            crate::groups::paint_over(&self.program, resources, scope, self.origin, pixels)
                .is_some(),
        )
    }
}

/// Elements painted apart, each at the cost of compositing a page.
const MAX_LOANS: usize = 512;
const MAX_PROGRAM: usize = 1024 * 1024;

/// Elements waiting to be painted. Those of a kind go together, and nothing
/// else may be painted until they are.
#[derive(Default)]
pub(super) struct Loans {
    waiting: Option<Element>,
    count: usize,
}

impl Loans {
    pub(super) fn is_empty(&self) -> bool {
        self.waiting.is_none()
    }

    /// Whether an element can join the ones that wait.
    pub(super) fn accepts(&self, kind: Kind, origin: Affine) -> bool {
        self.waiting.as_ref().is_none_or(|last| {
            last.kind == kind && last.origin == origin && last.program.len() <= MAX_PROGRAM
        })
    }

    /// Add an element: the operators that paint it, in the state they need.
    pub(super) fn push(&mut self, kind: Kind, state: &Borrowed, style: &GState, paint: &[u8]) {
        let program = &mut self
            .waiting
            .get_or_insert_with(|| Element {
                kind,
                program: Vec::new(),
                origin: state.origin,
            })
            .program;
        program.extend_from_slice(b"q\n");
        state.write(style, program);
        program.extend_from_slice(paint);
        program.extend_from_slice(b"\nQ\n");
    }

    /// The elements to paint now, or `Err` if the page has too many.
    pub(super) fn take(&mut self) -> std::result::Result<Option<Element>, ()> {
        let element = self.waiting.take();
        self.count += usize::from(element.is_some());
        (self.count <= MAX_LOANS).then_some(element).ok_or(())
    }
}

/// Whether `gs` with this dictionary changes only what a fast reader does not
/// keep itself, so that repeating it is all there is to do.
pub(super) fn can_repeat_state(dict: &Dict<'_>) -> bool {
    dict.keys().all(|key| {
        !matches!(
            key.as_ref(),
            b"LW" | b"LC" | b"LJ" | b"ML" | b"D" | b"Font" | b"TR" | b"TR2"
        )
    })
}

/// Whether a shading is one that a specialised renderer was written for.
fn is_heavy_shading(shading: &Object<'_>) -> bool {
    match shading {
        Object::Dict(dict) => dict.get::<i32>(keys::SHADING_TYPE) == Some(1),
        Object::Stream(stream) => crate::gouraud_mesh::is_streamed(stream.dict()),
        _ => false,
    }
}

const MAX_KEYS: usize = 256;
const MAX_DEPTH: usize = 4;

/// Whether these resources hold anything heavy besides graphs of forms.
/// Reads dictionaries alone, and no more of them than an ordinary page has.
pub(super) fn holds_heavy_paint(resources: &Resources<'_>, depth: usize, left: &mut usize) -> bool {
    let mut take = || {
        *left = left.saturating_sub(1);
        *left > 0
    };
    for key in resources.shadings.keys() {
        if !take() {
            return false;
        }
        if resources
            .shadings
            .get::<Object<'_>>(key.as_ref())
            .is_some_and(|shading| is_heavy_shading(&shading))
        {
            return true;
        }
    }
    for key in resources.patterns.keys() {
        if !take() {
            return false;
        }
        if resources
            .patterns
            .get::<Stream<'_>>(key.as_ref())
            .is_some_and(|pattern| tiling::nested(pattern.dict()))
        {
            return true;
        }
    }
    if depth == MAX_DEPTH {
        return false;
    }
    for key in resources.x_objects.keys() {
        if *left == 0 {
            return false;
        }
        *left -= 1;
        let inside = resources
            .x_objects
            .get::<Stream<'_>>(key.as_ref())
            .filter(|form| super::plain_form(form.dict()).is_some())
            .and_then(|form| form.dict().get::<Dict<'_>>(keys::RESOURCES));
        if let Some(inside) = inside {
            if holds_heavy_paint(&Resources::new(inside), depth + 1, left) {
                return true;
            }
        }
    }
    false
}

/// [`holds_heavy_paint`] for a page, within a budget.
pub(super) fn page_holds_heavy_paint(resources: &Resources<'_>) -> bool {
    holds_heavy_paint(resources, 0, &mut { MAX_KEYS })
}

/// The colour a colour space other than DeviceGray or DeviceRGB, or a
/// pattern, was last given: the operators that choose it, as written.
#[derive(Clone, Default)]
pub(super) struct Ink {
    space: Vec<u8>,
    color: Vec<u8>,
}

impl Ink {
    pub(super) fn is_set(&self) -> bool {
        !self.space.is_empty()
    }

    /// The name of the pattern, as written, if that is what it is.
    fn pattern(&self) -> Option<&[u8]> {
        let name = self.color.split(|&b| b == b'/').nth(1)?;
        let end = name.iter().position(|b| b.is_ascii_whitespace());
        Some(&name[..end.unwrap_or(name.len())])
    }

    pub(super) fn set_space(&mut self, raw: &[u8]) {
        self.space.clear();
        self.space.extend_from_slice(raw);
        self.color.clear();
    }

    pub(super) fn set_color(&mut self, raw: &[u8]) {
        self.color.clear();
        self.color.extend_from_slice(raw);
    }

    pub(super) fn clear(&mut self) {
        self.space.clear();
        self.color.clear();
    }

    fn write(&self, out: &mut Vec<u8>) {
        for raw in [&self.space, &self.color] {
            out.extend_from_slice(raw);
            out.push(b'\n');
        }
    }
}

/// What a fast reader keeps of the graphics state only to pass it on.
#[derive(Clone)]
pub(super) struct Borrowed {
    pub origin: Affine,
    /// Every `cm` since the origin.
    pub user: Affine,
    pub fill: Ink,
    pub stroke: Ink,
    /// Each `gs` that changes the picture, and the matrix it was made
    /// under, to which a soft mask belongs (§11.6.5.3).
    states: Vec<(Affine, Vec<u8>)>,
    /// Whether one of them does more than set the constant opacities, which
    /// the reader keeps as well.
    complex: bool,
    /// The text rendering mode (§9.3.6).
    pub mode: f64,
}

impl Borrowed {
    pub(super) fn new(origin: Affine) -> Self {
        Self {
            origin,
            user: Affine::IDENTITY,
            fill: Ink::default(),
            stroke: Ink::default(),
            states: Vec::new(),
            complex: false,
            mode: 0.,
        }
    }

    pub(super) fn has_states(&self) -> bool {
        !self.states.is_empty()
    }

    pub(super) fn is_complex(&self) -> bool {
        self.complex
    }

    pub(super) fn is_plain(&self) -> bool {
        !self.has_states() && !self.fill.is_set() && !self.stroke.is_set()
    }

    /// How to paint a path that this ink fills.
    pub(super) fn fill_kind(&self, resources: &Resources<'_>) -> Kind {
        let nested = self
            .fill
            .pattern()
            .and_then(Name::new)
            .and_then(|name| resources.patterns.get::<Stream<'_>>(name.as_ref()))
            .is_some_and(|pattern| tiling::nested(pattern.dict()));
        if nested {
            Kind::Tiling
        } else {
            Kind::General
        }
    }

    /// `None` if there are too many to carry along.
    pub(super) fn push_state(&mut self, raw: &[u8], complex: bool) -> Option<()> {
        self.complex |= complex;
        if self.states.len() >= 64 || raw.len() > 256 {
            return None;
        }
        // The same state again under the same matrix changes nothing.
        if self
            .states
            .last()
            .is_none_or(|(user, last)| *user != self.user || last != raw)
        {
            self.states.push((self.user, raw.to_vec()));
        }
        Some(())
    }

    /// The program that brings a fresh interpreter to this state.
    pub(super) fn write(&self, style: &GState, out: &mut Vec<u8>) {
        let mut at = Affine::IDENTITY;
        let mut move_to = |out: &mut Vec<u8>, to: Affine| {
            if to != at {
                write_matrix(out, at.inverse() * to);
                at = to;
            }
        };
        for (user, raw) in &self.states {
            move_to(out, *user);
            out.extend_from_slice(raw);
            out.push(b'\n');
        }
        move_to(out, self.user);
        for (ink, rgb, op) in [
            (&self.fill, style.fill_rgb, "rg"),
            (&self.stroke, style.stroke_rgb, "RG"),
        ] {
            if ink.is_set() {
                ink.write(out);
            } else {
                let [r, g, b] = rgb;
                let _ = writeln!(out, "{r} {g} {b} {op}");
            }
        }
        let cap = match style.line_cap {
            Cap::Butt => 0,
            Cap::Round => 1,
            Cap::Square => 2,
        };
        let join = match style.line_join {
            Join::Miter => 0,
            Join::Round => 1,
            Join::Bevel => 2,
        };
        let (width, limit) = (style.line_width, style.miter_limit);
        let _ = writeln!(out, "{width} w {cap} J {join} j {limit} M");
        out.push(b'[');
        for dash in &style.dash_array {
            let _ = write!(out, "{dash} ");
        }
        let _ = writeln!(out, "] {} d", style.dash_offset);
        if self.mode != 0. {
            let _ = writeln!(out, "{} Tr", self.mode);
        }
    }
}

fn write_matrix(out: &mut Vec<u8>, matrix: Affine) {
    for v in matrix.as_coeffs() {
        let _ = write!(out, "{v} ");
    }
    out.extend_from_slice(b"cm\n");
}

/// A path in the operators that would make it.
pub(super) fn write_path(out: &mut Vec<u8>, path: impl Iterator<Item = PathEl>) {
    for el in path {
        let _ = match el {
            PathEl::MoveTo(p) => writeln!(out, "{} {} m", p.x, p.y),
            PathEl::LineTo(p) => writeln!(out, "{} {} l", p.x, p.y),
            PathEl::CurveTo(a, b, c) => {
                writeln!(out, "{} {} {} {} {} {} c", a.x, a.y, b.x, b.y, c.x, c.y)
            }
            PathEl::QuadTo(a, b) => writeln!(out, "{} {} {} {} v", a.x, a.y, b.x, b.y),
            PathEl::ClosePath => writeln!(out, "h"),
        };
    }
}

/// Asks the interpreter what an operator would do, by watching it.
#[derive(Default)]
pub(super) struct Probe {
    paths: usize,
    clips: Vec<ClipPath>,
}

impl Probe {
    fn run<'a>(
        program: &[u8],
        resources: &Resources<'a>,
        (xref, cache, settings): (&'a XRef, &InterpreterCache<'a>, &InterpreterSettings),
        matrix: Affine,
        bounds: Rect,
    ) -> Self {
        let mut probe = Self::default();
        let mut context = Context::new(matrix, bounds, cache, xref, settings.clone());
        interpret(TypedIter::new(program), resources, &mut context, &mut probe);
        probe
    }

    /// Whether marked content that begins with `begin` shows. It may belong
    /// to a layer, or to one of a set of layers under some policy (§8.11).
    pub(super) fn shows<'a>(
        begin: &[u8],
        resources: &Resources<'a>,
        scope: (&'a XRef, &InterpreterCache<'a>, &InterpreterSettings),
    ) -> bool {
        let program = [begin, b" 0 0 1 1 re f EMC"].concat();
        let bounds = Rect::new(0., 0., 1., 1.);
        Self::run(&program, resources, scope, Affine::IDENTITY, bounds).paths > 0
    }

    /// The clip that a text object leaves behind, in device space.
    pub(super) fn text_clip<'a>(
        program: &[u8],
        resources: &Resources<'a>,
        scope: (&'a XRef, &InterpreterCache<'a>, &InterpreterSettings),
        origin: Affine,
        bounds: Rect,
    ) -> Vec<ClipPath> {
        Self::run(program, resources, scope, origin, bounds).clips
    }
}

impl<'a> Device<'a> for Probe {
    fn draw_path(&mut self, _: &BezPath, _: DrawProps<'a>, _: &DrawMode) {
        self.paths += 1;
    }
    fn push_clip_path(&mut self, clip: &ClipPath) {
        self.clips.push(clip.clone());
    }
    fn pop_clip(&mut self) {}
    fn push_transparency_group(
        &mut self,
        _: f32,
        _: Option<SoftMask<'a>>,
        _: BlendMode,
        _: bool,
        _: bool,
    ) {
    }
    fn pop_transparency_group(&mut self) {}
    fn draw_glyph_run(&mut self, _: &GlyphRun<'_, 'a>, _: DrawProps<'a>, _: &DrawMode) {}
    fn draw_image(&mut self, _: Image<'a, '_>, _: ImageDrawProps<'a>) {}
}

/// The end of an inline image whose `BI` ends at `from`. `Some(None)` if there
/// is more of it to come, `None` if that is not what this is. With `whole`,
/// `data` is all there is.
///
/// Nothing states the length of the data, and `EI` can occur in it (§8.9.7).
/// What follows the real one is a content stream again.
pub(super) fn inline_image_end(data: &[u8], from: usize, whole: bool) -> Option<Option<usize>> {
    const LOOK_AHEAD: usize = 24;
    let white = |b: &u8| matches!(b, 0 | 9 | 10 | 12 | 13 | 32);
    let token = |at: usize, name: &[u8]| {
        data[at..].starts_with(name)
            && at > 0
            && white(&data[at - 1])
            && data.get(at + 2).is_none_or(white)
    };
    let find = |from: usize, name: &[u8]| {
        memchr::memmem::find_iter(&data[from..], name)
            .map(|at| from + at)
            .find(|&at| token(at, name))
    };
    let Some(start) = find(from, b"ID") else {
        return (data.len() - from < 64 * 1024).then_some(None);
    };
    let mut at = start + 3;
    while let Some(end) = data.get(at..).and_then(|_| find(at, b"EI")) {
        let after = &data[end + 2..];
        if after.len() < LOOK_AHEAD && !whole {
            return Some(None);
        }
        let after = &after[..after.len().min(LOOK_AHEAD)];
        if after.iter().all(|b| white(b) || (32..127).contains(b)) {
            return Some(Some(end + 2));
        }
        at = end + 2;
    }
    Some(None)
}

/// How many placements each form amounts to, counted once.
#[derive(Default)]
pub(super) struct Graphs(std::collections::HashMap<(FormIdentity, usize), u64>);

/// How to paint a named shading. `None` if there is no such thing.
pub(super) fn shading_kind(resources: &Resources<'_>, name: &Name<'_>) -> Option<Kind> {
    Some(if is_heavy_shading(&resources.get_shading(name)?) {
        Kind::Shading
    } else {
        Kind::General
    })
}

impl Graphs {
    pub(super) fn is_graph(&mut self, resources: &Resources<'_>, name: &[u8]) -> bool {
        let before = self.0.len();
        let placements = super::count_form_nodes(resources, name, 0, &mut self.0);
        // Forms already counted for another placement only make this one look
        // more like a graph, and the renderer counts again for itself.
        crate::form_cache::is_shared_graph(placements, self.0.len() - before)
    }
}

#[cfg(test)]
mod tests;
