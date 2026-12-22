//! Knockout and non-isolated transparency groups (ISO 32000-1 §11.4).
//!
//! `hayro` draws every group as if it were isolated and not a knockout: into
//! a transparent layer, each element over the ones before it. Most groups
//! look the same either way. Two kinds do not:
//!
//! - In a *non-isolated* group, the default, the elements blend with what is
//!   beneath the group (§11.4.5). That shows only where one of them uses a
//!   blend mode other than Normal.
//! - In a *knockout* group each element composites with the group's initial
//!   backdrop and replaces the elements before it (§11.4.6). That shows only
//!   where one of them is translucent.
//!
//! [`page_needs_groups`] finds the pages with such a group, from their
//! dictionaries alone, and [`try_render`] draws them.
//!
//! # Compositing
//!
//! With `P0` the group's initial backdrop, `Pn` what has accumulated on top
//! of it after the last element, both premultiplied, and `k` the opacity the
//! group is painted with in Normal mode, removing the backdrop from the
//! group's result and compositing that with the backdrop again (§11.4.8)
//! reduces to
//!
//! ```text
//! P = (1 - k) P0 + k Pn
//! ```
//!
//! With `k = 1` that is `Pn`: the group is painted straight onto the page.
//!
//! An element of a knockout group with shape `f`, opacity `a` and colour `C`
//! turns `P` into
//!
//! ```text
//! (1 - f) P + f ((1 - a) P0 + a C)
//! ```
//!
//! in Normal mode. The shape is taken out of the group, and the backdrop and
//! the colour are each added in proportion.
//!
//! # Telling groups apart
//!
//! The interpreter announces a group to its device without saying of which
//! kind, and announces an image in the same words. So the page is walked
//! beforehand and the groups and images it will announce are written down in
//! order. The device checks each announcement against that list. Should the
//! two ever disagree the page is declined, as it is for anything met on the
//! way that is not modelled here: soft masks, shadings, optional content.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use hayro::hayro_interpret::font::Glyph;
use hayro::hayro_interpret::{
    interpret, BlendMode, ClipPath, Context, Device, FillRule, GlyphDrawMode, Image,
    InterpreterCache, InterpreterSettings, Paint, PathDrawMode, SoftMask,
};
use hayro::hayro_syntax::content::ops::TypedInstruction;
use hayro::hayro_syntax::content::TypedIter;
use hayro::hayro_syntax::object::dict::keys;
use hayro::hayro_syntax::object::{Array, Dict, Name, Object, Stream};
use hayro::hayro_syntax::page::{Page, Resources};
use hayro::hayro_syntax::xref::XRef;
use hayro::vello_cpu::color::{AlphaColor, PremulRgba8, Srgb};
use hayro::vello_cpu::kurbo::{self, Affine, BezPath, Rect, Shape};
use hayro::vello_cpu::peniko::{
    BlendMode as VelloBlend, Compose, Fill, ImageQuality, ImageSampler, Mix,
};
use hayro::vello_cpu::{Image as VelloImage, ImageSource, PaintType, Pixmap, RenderContext};

use crate::pdf_fast::{
    collect_stream_names, push_crop_clip_if_needed, to_peniko_blend, DeepPatternDevice,
};
use crate::raster::Raster;

/// How deep forms may nest before the page is declined.
const MAX_FORM_DEPTH: usize = 24;
/// Forms opened, counting each time one is painted.
const MAX_FORMS: usize = 4096;
/// Content decoded while walking the forms.
const MAX_FORM_BYTES: usize = 256 * 1024 * 1024;
/// Page-sized buffers alive at once: backdrops, and groups with their own.
const MAX_BUFFERS: usize = 8;
/// Pixels copied between buffers over the whole page.
const MAX_COPIED_PIXELS: u64 = 1 << 31;

// ----------------------------------------------------------------------------
// Which pages
// ----------------------------------------------------------------------------

/// What the content reachable from a resource dictionary may do.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Traits {
    /// Use a blend mode other than Normal.
    blends: bool,
    /// Paint something that is not opaque.
    translucent: bool,
    /// Paint a group whose kind makes a difference.
    special: bool,
}

impl Traits {
    fn merge(&mut self, other: Self) {
        self.blends |= other.blends;
        self.translucent |= other.translucent;
        self.special |= other.special;
    }
}

/// The attributes of a group, with those that make no difference dropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GroupKind {
    isolated: bool,
    knockout: bool,
}

impl GroupKind {
    /// Reads `/Group` of a form whose content has the given traits.
    fn of(form: &Dict<'_>, content: Traits) -> Option<Self> {
        let group = form.get::<Dict<'_>>(keys::GROUP)?;
        let flag = |key: &[u8]| group.get::<bool>(key).unwrap_or(false);
        Some(Self {
            // Without a blend mode the backdrop cancels out of the result.
            isolated: flag(b"I") || !content.blends,
            // An opaque element replaces what it covers in any group.
            knockout: flag(b"K") && content.translucent,
        })
    }

    /// Whether drawing it isolated and without knockout would be wrong.
    fn is_special(self) -> bool {
        self.knockout || !self.isolated
    }
}

/// Reads resource dictionaries, each form once.
#[derive(Default)]
struct Survey {
    forms: HashMap<usize, Traits>,
}

impl Survey {
    fn resources(&mut self, resources: &Resources<'_>, depth: usize) -> Traits {
        let mut traits = Traits::default();
        for key in resources.ext_g_states.keys() {
            if let Some(state) = resources.ext_g_states.get::<Dict<'_>>(key.as_ref()) {
                traits.merge(state_traits(&state));
            }
        }
        for key in resources.x_objects.keys() {
            if let Some(stream) = resources.x_objects.get::<Stream<'_>>(key.as_ref()) {
                traits.merge(self.x_object(&stream, resources, depth));
            }
        }
        traits
    }

    fn x_object(&mut self, stream: &Stream<'_>, parent: &Resources<'_>, depth: usize) -> Traits {
        let dict = stream.dict();
        match dict.get::<Name<'_>>(keys::SUBTYPE).as_deref() {
            Some(b"Image") => Traits {
                translucent: dict.contains_key(keys::SMASK)
                    || dict
                        .get::<i32>(b"SMaskInData")
                        .is_some_and(|mode| mode != 0),
                ..Traits::default()
            },
            Some(b"Form") => self.form(dict, parent, depth),
            _ => Traits::default(),
        }
    }

    /// The traits of a form's content, and whether it or a form inside it is
    /// a special group.
    fn form(&mut self, dict: &Dict<'_>, parent: &Resources<'_>, depth: usize) -> Traits {
        let id = dict.data().as_ptr() as usize;
        if let Some(&known) = self.forms.get(&id) {
            return known;
        }
        // A form that invokes itself adds nothing the second time.
        self.forms.insert(id, Traits::default());
        if depth >= MAX_FORM_DEPTH {
            return Traits::default();
        }
        let mut traits = match dict.get::<Dict<'_>>(keys::RESOURCES) {
            Some(own) => self.resources(&Resources::from_parent(own, parent.clone()), depth + 1),
            // It uses its parent's, which hold this very form.
            None => self.resources(parent, depth + 1),
        };
        traits.special |= GroupKind::of(dict, traits).is_some_and(GroupKind::is_special);
        self.forms.insert(id, traits);
        traits
    }
}

fn state_traits(state: &Dict<'_>) -> Traits {
    let faint = |key: &[u8]| state.get::<f64>(key).is_some_and(|alpha| alpha < 1.);
    let masked = !matches!(
        state.get::<Object<'_>>(keys::SMASK),
        None | Some(Object::Name(_))
    );
    let blends = match state.get::<Object<'_>>(b"BM") {
        None => false,
        Some(Object::Name(mode)) => !matches!(mode.as_ref(), b"Normal" | b"Compatible"),
        // The first mode known to the reader counts, whichever that is.
        Some(_) => true,
    };
    Traits {
        blends,
        translucent: blends || masked || faint(b"ca") || faint(b"CA"),
        special: false,
    }
}

/// The resources a page names things in, which it may inherit.
fn page_resources<'p, 'a>(page: &'p Page<'a>) -> &'p Resources<'a> {
    let mut resources = page.resources();
    while resources.x_objects.keys().next().is_none() {
        let Some(parent) = resources.parent() else {
            break;
        };
        resources = parent;
    }
    resources
}

/// Whether `page` paints a group that has to be drawn as the kind it is.
///
/// Reads dictionaries only, and none at all on a page without XObjects.
pub(crate) fn page_needs_groups(page: &Page<'_>) -> bool {
    let resources = page_resources(page);
    let mut survey = Survey::default();
    // The pages of a document commonly share one long list of XObjects, of
    // which each paints a few.
    if resources.x_objects.keys().nth(24).is_some() {
        if let Some(names) = page.page_stream().and_then(collect_stream_names) {
            return names.into_iter().any(|name| {
                resources
                    .x_objects
                    .get::<Stream<'_>>(name)
                    .is_some_and(|stream| survey.x_object(&stream, resources, 0).special)
            });
        }
    }
    let special = resources.x_objects.keys().any(|key| {
        resources
            .x_objects
            .get::<Stream<'_>>(key.as_ref())
            .is_some_and(|stream| survey.x_object(&stream, resources, 0).special)
    });
    special
}

// ----------------------------------------------------------------------------
// The groups of a page, in order
// ----------------------------------------------------------------------------

/// What the interpreter announces with `push_transparency_group`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Announcement {
    Image,
    Group {
        kind: GroupKind,
        /// A group inside it needs to see what this one has painted.
        holds_non_isolated: bool,
    },
}

/// Walks the content the way the interpreter will.
struct Itinerary {
    announcements: VecDeque<Announcement>,
    survey: Survey,
    forms_left: usize,
    bytes_left: usize,
}

impl Itinerary {
    fn of(page: &Page<'_>) -> Option<VecDeque<Announcement>> {
        // Appearances are drawn after the content, by rules of their own.
        let annotations = page.raw().get::<Array<'_>>(keys::ANNOTS);
        if annotations.is_some_and(|a| a.iter::<Dict<'_>>().any(|a| a.contains_key(keys::AP))) {
            return None;
        }
        let mut walk = Self {
            announcements: VecDeque::new(),
            survey: Survey::default(),
            forms_left: MAX_FORMS,
            bytes_left: MAX_FORM_BYTES,
        };
        walk.content(page.typed_operations(), page.resources(), 0)?;
        Some(walk.announcements)
    }

    /// Returns whether a non-isolated group was met, or `None` to decline.
    fn content(
        &mut self,
        mut ops: TypedIter<'_>,
        resources: &Resources<'_>,
        depth: usize,
    ) -> Option<bool> {
        let mut non_isolated = false;
        while let Some(op) = ops.next() {
            match op {
                TypedInstruction::XObject(x) => {
                    let Some(stream) = resources.get_x_object(x.0) else {
                        continue;
                    };
                    let dict = stream.dict();
                    match dict.get::<Name<'_>>(keys::SUBTYPE).as_deref() {
                        Some(b"Image") => self.image(dict)?,
                        Some(b"Form") => non_isolated |= self.form(&stream, resources, depth)?,
                        _ => {}
                    }
                }
                TypedInstruction::InlineImage(image) => self.image(image.0.dict())?,
                // Optional content may be hidden, and then is not announced.
                TypedInstruction::BeginMarkedContentWithProperties(bdc) => {
                    let layer = match bdc.1 {
                        Object::Dict(inline) => inline.contains_key(b"OC"),
                        Object::Name(name) => resources
                            .properties
                            .get::<Dict<'_>>(name.as_ref())
                            .is_none_or(|properties| {
                                properties.contains_key(b"OCGs")
                                    || matches!(
                                        properties.get::<Name<'_>>(keys::TYPE).as_deref(),
                                        Some(b"OCG" | b"OCMD")
                                    )
                            }),
                        _ => true,
                    };
                    if layer || bdc.0.as_ref() == b"OC" {
                        return None;
                    }
                }
                _ => {}
            }
        }
        Some(non_isolated)
    }

    fn image(&mut self, dict: &Dict<'_>) -> Option<()> {
        if dict.contains_key(keys::OC) {
            return None;
        }
        // The interpreter skips an image without a size.
        let sized = |short: &[u8], long: &[u8]| {
            dict.get::<u32>(short)
                .or_else(|| dict.get::<u32>(long))
                .is_some_and(|length| length > 0)
        };
        if sized(b"W", b"Width") && sized(b"H", b"Height") {
            self.announcements.push_back(Announcement::Image);
        }
        Some(())
    }

    fn form(&mut self, stream: &Stream<'_>, parent: &Resources<'_>, depth: usize) -> Option<bool> {
        let dict = stream.dict();
        if dict.contains_key(keys::OC) || depth >= MAX_FORM_DEPTH {
            return None;
        }
        self.forms_left = self.forms_left.checked_sub(1)?;
        let content = stream.decoded().ok()?;
        self.bytes_left = self.bytes_left.checked_sub(content.len())?;
        dict.get::<[f32; 4]>(keys::BBOX)?;

        let traits = self.survey.form(dict, parent, 0);
        let kind = GroupKind::of(dict, traits);
        let index = self.announcements.len();
        if let Some(kind) = kind {
            self.announcements.push_back(Announcement::Group {
                kind,
                holds_non_isolated: false,
            });
        }
        let own = dict.get::<Dict<'_>>(keys::RESOURCES).unwrap_or_default();
        let resources = Resources::from_parent(own, parent.clone());
        let inside = self.content(TypedIter::new(&content), &resources, depth + 1)?;
        if let Some(Announcement::Group {
            holds_non_isolated, ..
        }) = kind.and(self.announcements.get_mut(index))
        {
            *holds_non_isolated = inside;
        }
        Some(inside || kind.is_some_and(|kind| !kind.isolated))
    }
}

// ----------------------------------------------------------------------------
// Drawing them
// ----------------------------------------------------------------------------

/// Draw `page`, or `None` if it holds something this device does not model.
pub(crate) fn try_render<'a>(
    page: &Page<'a>,
    xref: &'a XRef,
    cache: &InterpreterCache<'a>,
    base: Affine,
    width: u32,
    height: u32,
) -> Option<Raster> {
    let (w, h) = (u16::try_from(width).ok()?, u16::try_from(height).ok()?);
    if w == 0 || h == 0 {
        return None;
    }
    let mut device = GroupDevice::new(w, h, base, Itinerary::of(page)?);
    let mut context = Context::new(
        base,
        Rect::new(0., 0., f64::from(w), f64::from(h)),
        cache,
        xref,
        InterpreterSettings::default(),
    );
    let cropped = push_crop_clip_if_needed(page, base, width, height, &mut device);
    interpret(
        page.typed_operations(),
        page.resources(),
        &mut context,
        &mut device,
    );
    if cropped {
        device.pop_clip_path();
    }
    device.finish()
}

/// The page as it was when a group began, which its elements see through it.
type Backdrop = Arc<Pixmap>;

/// What becomes of the elements of a group.
#[derive(Clone)]
enum Knockout {
    /// Each is painted over the ones before it.
    No,
    /// Each replaces the ones before it, over nothing.
    Isolated,
    /// Each replaces the ones before it, over the initial backdrop.
    Over(Backdrop),
}

/// Where the elements of a group are painted, and what happens at its end.
enum Target {
    /// What is beneath it. Nothing.
    Beneath,
    /// A layer of the current context, which knows how to composite it.
    Layer,
    /// Settled by [`GroupDevice::draw_image`], since an image is all there is
    /// in one of these.
    Image { opacity: f32, blend: BlendMode },
    /// What is beneath it. Fade the difference from the backdrop.
    Faded { backdrop: Backdrop, opacity: f32 },
    /// A context of its own, because a group inside has to read it back.
    /// Composite the result with the one set aside here.
    Buffer {
        beneath: DeepPatternDevice<'static>,
        clip_base: usize,
        opacity: f32,
        blend: BlendMode,
    },
}

struct OpenGroup {
    target: Target,
    knockout: Knockout,
}

/// The call that must follow an announcement for it to have been understood.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Expected {
    Anything,
    /// A form clips to its bounding box.
    Clip,
    Image,
}

struct GroupDevice {
    width: u16,
    height: u16,
    base: Affine,
    /// Draws paths, glyphs and images onto the buffer in use.
    painter: DeepPatternDevice<'static>,
    itinerary: VecDeque<Announcement>,
    expected: Expected,
    groups: Vec<OpenGroup>,
    clips: Vec<ClipPath>,
    /// The clips before this one apply to a buffer that was set aside.
    clip_base: usize,
    blend: BlendMode,
    /// See [`Self::thinned`].
    thinned: Option<(Backdrop, u8, Backdrop)>,
    copied_pixels: u64,
    declined: bool,
}

/// A painter with nothing on it. No tiling pattern gets special treatment here.
///
/// Everything is drawn into a layer. At the root of a context `vello_cpu`
/// takes an opaque fill across a whole tile to replace what the tile holds,
/// whatever the blend mode.
fn painter(width: u16, height: u16, base: Affine) -> DeepPatternDevice<'static> {
    static NONE: std::sync::OnceLock<HashMap<u128, crate::pdf_fast::DeepTilingEntry>> =
        std::sync::OnceLock::new();
    let mut painter =
        DeepPatternDevice::transparent(width, height, base, NONE.get_or_init(HashMap::new));
    push_layer(&mut painter.ctx, VelloBlend::default(), 1.);
    painter
}

impl GroupDevice {
    fn new(width: u16, height: u16, base: Affine, itinerary: VecDeque<Announcement>) -> Self {
        Self {
            width,
            height,
            base,
            // Transparent, and laid on paper at the end: the page is itself
            // an isolated group (§11.4.7).
            painter: painter(width, height, base),
            itinerary,
            expected: Expected::Anything,
            groups: Vec::new(),
            clips: Vec::new(),
            clip_base: 0,
            blend: BlendMode::Normal,
            thinned: None,
            copied_pixels: 0,
            declined: false,
        }
    }

    fn finish(mut self) -> Option<Raster> {
        self.declined |= self.painter.hit_unsupported
            || self.expected != Expected::Anything
            || !self.itinerary.is_empty()
            || !self.groups.is_empty()
            || !self.clips.is_empty();
        if self.declined {
            return None;
        }
        let pixels = self.take_pixels();
        Some(Raster::from_rgba(
            self.width.into(),
            self.height.into(),
            crate::pdf::opaque_pixmap_to_rgba(&pixels),
        ))
    }

    /// Whether to draw what the interpreter sent, which has to be `call`.
    fn accepts(&mut self, call: Expected) -> bool {
        let expected = std::mem::replace(&mut self.expected, Expected::Anything);
        self.declined |= expected != Expected::Anything && expected != call;
        self.declined |= self.painter.hit_unsupported;
        !self.declined
    }

    fn knockout(&self) -> Knockout {
        self.groups
            .last()
            .map_or(Knockout::No, |group| group.knockout.clone())
    }

    // --- buffers ------------------------------------------------------------

    fn count_copy(&mut self) {
        self.copied_pixels += u64::from(self.width) * u64::from(self.height);
        self.declined |= self.copied_pixels > MAX_COPIED_PIXELS;
    }

    /// Empties the buffer in use, which must have no other layer open. Its clips
    /// are left off.
    fn take_pixels(&mut self) -> Pixmap {
        self.count_copy();
        let ctx = &mut self.painter.ctx;
        for _ in self.clip_base..self.clips.len() {
            ctx.pop_clip_path();
        }
        ctx.pop_layer();
        ctx.flush();
        let mut pixels = Pixmap::new(self.width, self.height);
        ctx.render_to_pixmap(&mut hayro::vello_cpu::Resources::new(), &mut pixels);
        ctx.reset();
        push_layer(ctx, VelloBlend::default(), 1.);
        pixels
    }

    /// Fills the emptied buffer and puts its clips back.
    fn put_pixels(&mut self, pixels: Backdrop) {
        paint_pixels(&mut self.painter.ctx, pixels, VelloBlend::default());
        for clip in &self.clips[self.clip_base..] {
            push_clip(&mut self.painter.ctx, clip);
        }
    }

    fn backdrop(&mut self) -> Backdrop {
        let pixels = Arc::new(self.take_pixels());
        self.put_pixels(pixels.clone());
        pixels
    }

    fn buffers(&self) -> usize {
        let extra = |group: &OpenGroup| {
            usize::from(matches!(
                group.target,
                Target::Faded { .. } | Target::Buffer { .. }
            )) + usize::from(matches!(group.knockout, Knockout::Over(_)))
        };
        self.groups.iter().map(extra).sum()
    }

    // --- groups -------------------------------------------------------------

    fn open_group(&mut self, announced: Announcement, opacity: f32, blend: BlendMode) {
        let around = self.knockout();
        let (kind, holds_non_isolated) = match announced {
            Announcement::Image => {
                self.expected = Expected::Image;
                self.groups.push(OpenGroup {
                    target: Target::Image { opacity, blend },
                    knockout: around,
                });
                return;
            }
            Announcement::Group {
                kind,
                holds_non_isolated,
            } => (kind, holds_non_isolated),
        };
        self.expected = Expected::Clip;
        // As an element of a knockout group, a group has a shape of its own
        // to keep track of.
        if !matches!(around, Knockout::No) || self.buffers() >= MAX_BUFFERS {
            self.declined = true;
            return;
        }

        if kind.isolated {
            let target = if holds_non_isolated {
                let own = painter(self.width, self.height, self.base);
                let clip_base = std::mem::replace(&mut self.clip_base, self.clips.len());
                Target::Buffer {
                    beneath: std::mem::replace(&mut self.painter, own),
                    clip_base,
                    opacity,
                    blend,
                }
            } else {
                push_layer(&mut self.painter.ctx, to_peniko_blend(blend), opacity);
                Target::Layer
            };
            let knockout = if kind.knockout {
                Knockout::Isolated
            } else {
                Knockout::No
            };
            self.groups.push(OpenGroup { target, knockout });
            return;
        }

        // The backdrop is only easy to remove when the group is composited in
        // Normal mode.
        if blend != BlendMode::Normal {
            self.declined = true;
            return;
        }
        let fades = opacity < 1.;
        let backdrop = (fades || kind.knockout).then(|| self.backdrop());
        let target = match &backdrop {
            Some(backdrop) if fades => Target::Faded {
                backdrop: backdrop.clone(),
                opacity,
            },
            _ => Target::Beneath,
        };
        let knockout = match backdrop {
            Some(backdrop) if kind.knockout => Knockout::Over(backdrop),
            _ => Knockout::No,
        };
        self.groups.push(OpenGroup { target, knockout });
    }

    fn close_group(&mut self) {
        let Some(group) = self.groups.pop() else {
            self.declined = true;
            return;
        };
        match group.target {
            Target::Beneath | Target::Image { .. } => {}
            Target::Layer => self.painter.ctx.pop_layer(),
            Target::Faded { backdrop, opacity } => {
                let mut pixels = self.take_pixels();
                fade(&mut pixels, &backdrop, opacity);
                self.put_pixels(Arc::new(pixels));
            }
            Target::Buffer {
                beneath,
                clip_base,
                opacity,
                blend,
            } => {
                let mut pixels = self.take_pixels();
                if opacity < 1. {
                    pixels.multiply_alpha(level(opacity));
                }
                self.declined |= self.painter.hit_unsupported;
                self.painter = beneath;
                self.clip_base = clip_base;
                let blend = to_peniko_blend(blend);
                paint_pixels(&mut self.painter.ctx, Arc::new(pixels), blend);
            }
        }
    }

    // --- elements of a knockout group ---------------------------------------

    /// Paint one element, given in device space, in place of those before it.
    ///
    /// `coverage` thins the shape itself, unlike the alpha of `color`.
    fn knock_out(
        &mut self,
        outline: &BezPath,
        rule: Fill,
        coverage: f32,
        color: AlphaColor<Srgb>,
        backdrop: Option<Backdrop>,
    ) {
        let blended = self.blend != BlendMode::Normal;
        // Blending needs the whole backdrop in place of the shape. A blend
        // mode is defined for whole colours, so along the edge of the shape
        // this is exact only up to its antialiasing.
        let showing = if blended {
            1.
        } else {
            1. - color.components[3]
        };
        let isolated = backdrop.is_none();
        let backdrop = backdrop.and_then(|pixels| self.thinned(&pixels, level(showing * coverage)));

        let plus = VelloBlend::new(Mix::Normal, Compose::Plus);
        let ctx = &mut self.painter.ctx;
        ctx.set_transform(Affine::IDENTITY);
        ctx.set_paint_transform(Affine::IDENTITY);
        ctx.set_fill_rule(rule);
        cut_out(ctx, outline, coverage);
        ctx.set_blend_mode(plus);
        if let Some(backdrop) = backdrop {
            ctx.set_paint(pixels_paint(backdrop));
            ctx.fill_path(outline);
        }
        // Over nothing there is nothing to blend with.
        if blended && !isolated {
            ctx.set_blend_mode(to_peniko_blend(self.blend));
        }
        ctx.set_paint(PaintType::Solid(color.multiply_alpha(coverage)));
        ctx.fill_path(outline);
        ctx.set_blend_mode(VelloBlend::default());
    }

    /// `pixels` at a fraction of its opacity, or `None` for nothing at all.
    ///
    /// The elements of a group tend to share one opacity, so the last copy is
    /// kept.
    fn thinned(&mut self, pixels: &Backdrop, opacity: u8) -> Option<Backdrop> {
        match opacity {
            0 => return None,
            255 => return Some(pixels.clone()),
            _ => {}
        }
        if let Some((of, at, copy)) = &self.thinned {
            if Arc::ptr_eq(of, pixels) && *at == opacity {
                return Some(copy.clone());
            }
        }
        self.count_copy();
        let mut copy = Pixmap::clone(pixels);
        copy.multiply_alpha(opacity);
        let copy = Arc::new(copy);
        self.thinned = Some((pixels.clone(), opacity, copy.clone()));
        Some(copy)
    }

    /// The initial backdrop to knock out to, or `None` when elements simply
    /// accumulate.
    fn knockout_backdrop(&self) -> Option<Option<Backdrop>> {
        match self.knockout() {
            Knockout::No => None,
            Knockout::Isolated => Some(None),
            Knockout::Over(backdrop) => Some(Some(backdrop)),
        }
    }

    fn solid(&mut self, paint: &Paint<'_>) -> Option<AlphaColor<Srgb>> {
        let Paint::Color(color) = paint else {
            self.declined = true;
            return None;
        };
        let [r, g, b, a] = color.to_rgba().to_rgba8();
        Some(AlphaColor::from_rgba8(r, g, b, a))
    }

    fn knock_out_stroke(
        &mut self,
        path: &BezPath,
        transform: Affine,
        props: &hayro::hayro_interpret::StrokeProps,
        is_text: bool,
        color: AlphaColor<Srgb>,
        backdrop: Option<Backdrop>,
    ) {
        let (stroke, coverage) = DeepPatternDevice::apply_stroke_props(props, transform, is_text);
        let scale = crate::pdf_fast::max_scale_factor(transform).max(1e-12);
        let options = kurbo::StrokeOpts::default();
        let outline = transform * kurbo::stroke(path.iter(), &stroke, &options, 0.1 / scale);
        self.knock_out(&outline, Fill::NonZero, coverage, color, backdrop);
    }
}

impl<'a> Device<'a> for GroupDevice {
    fn set_soft_mask(&mut self, mask: Option<SoftMask<'a>>) {
        self.declined |= mask.is_some();
    }

    fn set_blend_mode(&mut self, blend_mode: BlendMode) {
        self.blend = blend_mode;
    }

    fn draw_path(
        &mut self,
        path: &BezPath,
        transform: Affine,
        paint: &Paint<'a>,
        draw_mode: &PathDrawMode,
    ) {
        if !self.accepts(Expected::Anything) || path.elements().is_empty() {
            return;
        }
        let Some(backdrop) = self.knockout_backdrop() else {
            self.painter.ctx.set_blend_mode(to_peniko_blend(self.blend));
            self.painter.draw_path(path, transform, paint, draw_mode);
            return;
        };
        let Some(color) = self.solid(paint) else {
            return;
        };
        match draw_mode {
            PathDrawMode::Fill(rule) => {
                let outline = transform * path;
                self.knock_out(&outline, fill_rule(rule), 1., color, backdrop);
            }
            PathDrawMode::Stroke(props) => {
                self.knock_out_stroke(path, transform, props, false, color, backdrop);
            }
        }
    }

    fn draw_glyph(
        &mut self,
        glyph: &Glyph<'a>,
        transform: Affine,
        glyph_transform: Affine,
        paint: &Paint<'a>,
        draw_mode: &GlyphDrawMode,
    ) {
        if !self.accepts(Expected::Anything) || matches!(draw_mode, GlyphDrawMode::Invisible) {
            return;
        }
        let Glyph::Outline(outline) = glyph else {
            self.declined = true;
            return;
        };
        let Some(backdrop) = self.knockout_backdrop() else {
            self.painter.ctx.set_blend_mode(to_peniko_blend(self.blend));
            self.painter
                .draw_glyph(glyph, transform, glyph_transform, paint, draw_mode);
            return;
        };
        let Some(color) = self.solid(paint) else {
            return;
        };
        let outline = glyph_transform * outline.outline();
        match draw_mode {
            GlyphDrawMode::Fill => {
                self.knock_out(&(transform * outline), Fill::NonZero, 1., color, backdrop);
            }
            GlyphDrawMode::Stroke(props) => {
                self.knock_out_stroke(&outline, transform, props, true, color, backdrop);
            }
            GlyphDrawMode::Invisible => {}
        }
    }

    fn draw_image(&mut self, image: Image<'a, '_>, transform: Affine) {
        self.declined |= self.expected != Expected::Image;
        if !self.accepts(Expected::Image) {
            return;
        }
        let Some(&OpenGroup {
            target: Target::Image { opacity, blend },
            ..
        }) = self.groups.last()
        else {
            self.declined = true;
            return;
        };
        let mut blend = to_peniko_blend(blend);
        if let Some(backdrop) = self.knockout_backdrop() {
            // The shape of an image is its rectangle, less what a stencil or
            // an explicit mask leaves out (§11.6.4.2). Only the first is
            // drawn here.
            let whole = matches!(&image, Image::Raster(raster)
                if !raster.stream().dict().contains_key(b"Mask"));
            if !whole {
                self.declined = true;
                return;
            }
            let (w, h) = (f64::from(image.width()), f64::from(image.height()));
            let outline = transform * Rect::new(0., 0., w, h).to_path(0.1);
            let ctx = &mut self.painter.ctx;
            ctx.set_transform(Affine::IDENTITY);
            ctx.set_paint_transform(Affine::IDENTITY);
            ctx.set_fill_rule(Fill::NonZero);
            cut_out(ctx, &outline, 1.);
            let plus = VelloBlend::new(Mix::Normal, Compose::Plus);
            match backdrop {
                Some(backdrop) => {
                    ctx.set_blend_mode(plus);
                    ctx.set_paint(pixels_paint(backdrop));
                    ctx.fill_path(&outline);
                }
                None => blend = plus,
            }
        }
        self.painter.ctx.set_blend_mode(VelloBlend::default());
        push_layer(&mut self.painter.ctx, blend, opacity);
        self.painter.draw_image(image, transform);
        self.painter.ctx.pop_layer();
    }

    fn push_clip_path(&mut self, clip_path: &ClipPath) {
        if !self.accepts(Expected::Clip) {
            return;
        }
        push_clip(&mut self.painter.ctx, clip_path);
        self.clips.push(clip_path.clone());
    }

    fn pop_clip_path(&mut self) {
        if !self.accepts(Expected::Anything) {
            return;
        }
        if self.clips.len() <= self.clip_base {
            self.declined = true;
            return;
        }
        self.clips.pop();
        self.painter.ctx.pop_clip_path();
    }

    fn push_transparency_group(
        &mut self,
        opacity: f32,
        mask: Option<SoftMask<'a>>,
        blend_mode: BlendMode,
    ) {
        self.declined |= mask.is_some();
        if !self.accepts(Expected::Anything) {
            return;
        }
        match self.itinerary.pop_front() {
            Some(announced) => self.open_group(announced, opacity.clamp(0., 1.), blend_mode),
            None => self.declined = true,
        }
    }

    fn pop_transparency_group(&mut self) {
        if self.accepts(Expected::Anything) {
            self.close_group();
        }
    }
}

// ----------------------------------------------------------------------------
// Pixels
// ----------------------------------------------------------------------------

fn fill_rule(rule: &FillRule) -> Fill {
    match rule {
        FillRule::NonZero => Fill::NonZero,
        FillRule::EvenOdd => Fill::EvenOdd,
    }
}

fn push_clip(ctx: &mut RenderContext, clip: &ClipPath) {
    ctx.set_transform(Affine::IDENTITY);
    ctx.set_fill_rule(fill_rule(&clip.fill));
    ctx.push_clip_path(&clip.path);
}

fn push_layer(ctx: &mut RenderContext, blend: VelloBlend, opacity: f32) {
    ctx.push_layer(None, Some(blend), Some(opacity), None, None);
}

/// Remove what is painted inside `outline` from the current layer.
fn cut_out(ctx: &mut RenderContext, outline: &BezPath, coverage: f32) {
    ctx.set_blend_mode(VelloBlend::new(Mix::Normal, Compose::DestOut));
    ctx.set_paint(PaintType::Solid(AlphaColor::new([0., 0., 0., coverage])));
    ctx.fill_path(outline);
}

/// A page-sized buffer as a paint, pixel for pixel in device space.
fn pixels_paint(pixels: Backdrop) -> PaintType {
    PaintType::Image(VelloImage {
        image: ImageSource::Pixmap(pixels),
        sampler: ImageSampler {
            quality: ImageQuality::Low,
            ..ImageSampler::default()
        },
    })
}

/// An opacity as `vello_cpu` holds it.
fn level(opacity: f32) -> u8 {
    (opacity.clamp(0., 1.) * 255. + 0.5) as u8
}

/// Composite a page-sized buffer under the current clips.
fn paint_pixels(ctx: &mut RenderContext, pixels: Backdrop, blend: VelloBlend) {
    let page = Rect::new(
        0.,
        0.,
        f64::from(pixels.width()),
        f64::from(pixels.height()),
    );
    ctx.set_transform(Affine::IDENTITY);
    ctx.set_paint_transform(Affine::IDENTITY);
    ctx.set_paint(pixels_paint(pixels));
    ctx.set_blend_mode(blend);
    ctx.fill_path(&page.to_path(0.1));
    ctx.set_blend_mode(VelloBlend::default());
}

/// `(1 - opacity) * backdrop + opacity * pixels`
fn fade(pixels: &mut Pixmap, backdrop: &Pixmap, opacity: f32) {
    let mix = |to: u8, from: u8| {
        let (to, from) = (f32::from(to), f32::from(from));
        (from + (to - from) * opacity + 0.5) as u8
    };
    for (to, from) in pixels.data_mut().iter_mut().zip(backdrop.data()) {
        *to = PremulRgba8 {
            r: mix(to.r, from.r),
            g: mix(to.g, from.g),
            b: mix(to.b, from.b),
            a: mix(to.a, from.a),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf_fast::test_pdf::{document, stream};
    use crate::pdf_fast::{FastPdf, FastSessionCache, RenderPath};

    /// The side of the page, in points.
    const SIDE: u32 = 100;
    /// Pixels to a point. `vello_cpu` treats a fill across a whole tile of 256
    /// pixels in its own way, and the edges of a fill are not part of one, so
    /// the page has to be wider than two.
    const SCALE: u32 = 7;

    /// A form 100 units square, as the entries of its dictionary and content.
    struct Form<'s>(&'s str, &'s str);

    const STATES: &str = "/Half << /ca .5 >> /Mul << /BM /Multiply >> \
         /MulHalf << /BM /Multiply /ca .5 >> /Plain << /ca 1 /BM /Normal >> \
         /Masked << /SMask << /S /Luminosity /G 5 0 R >> >>";

    /// A 100 by 100 page. The forms are objects 5 onwards, `/F0` onwards in
    /// the resources, which the page and every form have a copy of.
    fn page(states: &str, content: &str, forms: &[Form<'_>]) -> Vec<u8> {
        let names: String = (0..forms.len())
            .map(|i| format!("/F{i} {} 0 R ", i + 5))
            .collect();
        let resources =
            format!("/Resources << /ExtGState << {states} >> /XObject << {names} >> >>");
        let mut objects = vec![
            "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".to_owned(),
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {SIDE} {SIDE}] /Contents 4 0 R \
                 {resources} >>"
            ),
            stream("", content),
        ];
        for Form(entries, content) in forms {
            let form =
                format!("/Type /XObject /Subtype /Form /BBox [0 0 {SIDE} {SIDE}] {resources}");
            objects.push(if entries.contains("/Image") {
                stream(entries, content)
            } else {
                stream(&format!("{form} {entries}"), content)
            });
        }
        document(&objects)
    }

    struct Drawn {
        raster: Raster,
        path: Option<RenderPath>,
    }

    impl Drawn {
        /// The pixel in the middle of a point of the page, whose origin is
        /// bottom left.
        fn at(&self, x: u32, y: u32) -> [u8; 4] {
            let (x, y) = (x * SCALE + 3, (SIDE - 1 - y) * SCALE + 3);
            let i = (y * SIDE * SCALE + x) as usize * 4;
            self.raster.rgba[i..i + 4].try_into().unwrap()
        }
    }

    fn draw(content: &str, forms: &[Form<'_>]) -> Drawn {
        let doc = FastPdf::open(page(STATES, content, forms)).unwrap();
        let mut session = FastSessionCache::new();
        let side = SIDE * SCALE;
        let raster = doc.render_fit_with_session(0, side, &mut session).unwrap();
        assert_eq!((raster.width, raster.height), (side, side));
        let path = session.last_path();
        Drawn { raster, path }
    }

    fn draw_groups(content: &str, forms: &[Form<'_>]) -> Drawn {
        let drawn = draw(content, forms);
        assert_eq!(drawn.path, Some(RenderPath::Groups));
        drawn
    }

    /// Within the one level that rounding an 8-bit blend may cost.
    #[track_caller]
    fn assert_rgba(actual: [u8; 4], expected: [u8; 4]) {
        let close = actual
            .iter()
            .zip(expected)
            .all(|(&a, e)| a.abs_diff(e) <= 1);
        assert!(close && actual[3] == 255, "{actual:?} is not {expected:?}");
    }

    const ISOLATED: &str = "/Group << /S /Transparency /I true >>";
    const NON_ISOLATED: &str = "/Group << /S /Transparency /I false /K false >>";
    const KNOCKOUT: &str = "/Group << /S /Transparency /I true /K true >>";
    const NON_ISOLATED_KNOCKOUT: &str = "/Group << /S /Transparency /K true >>";

    // Colours whose components are whole levels: .2 is 51, .4 is 102, .6 is
    // 153 and .8 is 204.
    const PAPER: &str = "0 0 1 rg 0 0 100 100 re f ";
    /// Yellow on the left three quarters, green on the right three quarters.
    const TWO: &str = "1 1 0 rg 0 0 75 100 re f 0 .8 0 rg 25 0 75 100 re f";

    #[test]
    fn a_knockout_group_replaces_earlier_elements() {
        let form = format!("/Half gs {TWO}");
        let drawn = draw_groups(&format!("{PAPER} /F0 Do"), &[Form(KNOCKOUT, &form)]);
        // Half yellow on blue, and half green on blue where green came last.
        assert_rgba(drawn.at(10, 50), [128, 128, 128, 255]);
        assert_rgba(drawn.at(50, 50), [0, 102, 128, 255]);
        assert_rgba(drawn.at(90, 50), [0, 102, 128, 255]);
    }

    #[test]
    fn the_same_group_without_knockout_accumulates() {
        let form = format!("/Half gs {TWO}");
        let drawn = draw(&format!("{PAPER} /F0 Do"), &[Form(ISOLATED, &form)]);
        assert_ne!(drawn.path, Some(RenderPath::Groups));
        // A quarter blue, a quarter yellow and a half green.
        assert_rgba(drawn.at(50, 50), [64, 166, 64, 255]);
    }

    #[test]
    fn a_non_isolated_group_blends_with_the_page() {
        let drawn = draw_groups(
            ".8 .6 .4 rg 0 0 100 100 re f /F0 Do",
            &[Form(NON_ISOLATED, "/Mul gs .4 1 .6 rg 0 0 50 100 re f")],
        );
        assert_rgba(drawn.at(25, 50), [82, 153, 61, 255]);
        assert_rgba(drawn.at(75, 50), [204, 153, 102, 255]);
    }

    #[test]
    fn groups_are_not_isolated_unless_they_say_so() {
        let content = ".8 .6 .4 rg 0 0 100 100 re f /F0 Do";
        let form = "/Mul gs .4 1 .6 rg 0 0 100 100 re f";
        let default = draw_groups(content, &[Form("/Group << /S /Transparency >>", form)]);
        assert_rgba(default.at(50, 50), [82, 153, 61, 255]);
        let isolated = draw(content, &[Form(ISOLATED, form)]);
        assert_ne!(isolated.path, Some(RenderPath::Groups));
        assert_rgba(isolated.at(50, 50), [102, 255, 153, 255]);
    }

    #[test]
    fn a_non_isolated_group_can_be_faded() {
        let drawn = draw_groups(
            ".8 .6 .4 rg 0 0 100 100 re f q /Half gs /F0 Do Q",
            &[Form(NON_ISOLATED, "/Mul gs .4 1 .6 rg 0 0 50 100 re f")],
        );
        // Halfway from the page to the product.
        assert_rgba(drawn.at(25, 50), [143, 153, 82, 255]);
        assert_rgba(drawn.at(75, 50), [204, 153, 102, 255]);
    }

    #[test]
    fn a_non_isolated_knockout_group_blends_with_its_initial_backdrop() {
        let paper = ".8 .6 .4 rg 0 0 100 100 re f /F0 Do";
        let form = "/Mul gs .2 .2 .2 rg 0 0 75 100 re f .4 1 .6 rg 25 0 75 100 re f";
        let drawn = draw_groups(paper, &[Form(NON_ISOLATED_KNOCKOUT, form)]);
        assert_rgba(drawn.at(10, 50), [41, 31, 20, 255]);
        // The first element is gone, rather than multiplied as well.
        assert_rgba(drawn.at(50, 50), [82, 153, 61, 255]);
        assert_rgba(drawn.at(90, 50), [82, 153, 61, 255]);
    }

    #[test]
    fn opacity_and_blending_combine_in_a_knockout_group() {
        let form = "/Mul gs 0 g 0 0 100 100 re f /MulHalf gs .4 1 .6 rg 0 0 100 100 re f \
                    /Plain gs /Half gs 1 1 0 rg 0 0 25 100 re f";
        let drawn = draw_groups(
            ".8 .6 .4 rg 0 0 100 100 re f /F0 Do",
            &[Form(NON_ISOLATED_KNOCKOUT, form)],
        );
        assert_rgba(drawn.at(50, 50), [143, 153, 82, 255]);
        assert_rgba(drawn.at(10, 50), [230, 204, 51, 255]);
    }

    #[test]
    fn a_stroke_knocks_out_what_it_covers() {
        let form = "/Half gs 1 1 0 rg 0 0 100 100 re f /Half gs 0 .8 0 RG 20 w 0 50 m 100 50 l S";
        let drawn = draw_groups(&format!("{PAPER} /F0 Do"), &[Form(KNOCKOUT, form)]);
        // `/Half` leaves strokes opaque.
        assert_rgba(drawn.at(50, 50), [0, 204, 0, 255]);
        assert_rgba(drawn.at(50, 80), [128, 128, 128, 255]);
    }

    #[test]
    fn an_image_knocks_out_its_rectangle() {
        let image = Form(
            "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
             /ColorSpace /DeviceGray",
            "f", // 0x66, or 102
        );
        for kind in [KNOCKOUT, NON_ISOLATED_KNOCKOUT] {
            let form = "/Half gs 1 1 0 rg 0 0 100 100 re f q 50 0 0 100 0 0 cm /F1 Do Q";
            let forms = [Form(kind, form), Form(image.0, image.1)];
            let drawn = draw_groups(&format!("{PAPER} /F0 Do"), &forms);
            assert_rgba(drawn.at(25, 50), [51, 51, 179, 255]);
            assert_rgba(drawn.at(75, 50), [128, 128, 128, 255]);
        }
    }

    #[test]
    fn a_group_inside_a_plain_form_is_found() {
        let inner = format!("/Half gs {TWO}");
        let drawn = draw_groups(
            &format!("{PAPER} /F0 Do"),
            &[
                Form("", "q .5 0 0 .5 0 0 cm /F1 Do Q"),
                Form(KNOCKOUT, &inner),
            ],
        );
        assert_rgba(drawn.at(25, 25), [0, 102, 128, 255]);
        assert_rgba(drawn.at(75, 75), [0, 0, 255, 255]);
    }

    #[test]
    fn a_non_isolated_group_sees_no_further_than_an_isolated_one_around_it() {
        let inner = Form(NON_ISOLATED, "/Mul gs .4 1 .6 rg 0 0 100 100 re f");
        // The outer group paints its left half only.
        let outer = Form(ISOLATED, ".8 .6 .4 rg 0 0 50 100 re f q /Half gs /F1 Do Q");
        let drawn = draw_groups(&format!("{PAPER} /F0 Do"), &[outer, inner]);
        assert_rgba(drawn.at(25, 50), [143, 153, 82, 255]);
        // Nothing to multiply with there: half the colour itself, on blue.
        assert_rgba(drawn.at(75, 50), [51, 128, 204, 255]);
    }

    #[test]
    fn clips_are_applied_once_around_a_group() {
        // The clip ends in the middle of a column of pixels.
        let clip = "q 0 0 50.5 100 re W n ";
        for (gs, whole, edge) in [
            ("", [82, 153, 61, 255], [143, 153, 82, 255]),
            ("/Half gs", [143, 153, 82, 255], [173, 153, 92, 255]),
        ] {
            let drawn = draw_groups(
                &format!(".8 .6 .4 rg 0 0 100 100 re f {clip} {gs} /F0 Do Q"),
                &[Form(NON_ISOLATED, "/Mul gs .4 1 .6 rg 0 0 100 100 re f")],
            );
            assert_rgba(drawn.at(49, 50), whole);
            assert_rgba(drawn.at(50, 50), edge);
            assert_rgba(drawn.at(51, 50), [204, 153, 102, 255]);
        }
    }

    #[test]
    fn an_unpainted_page_is_nothing_to_blend_with() {
        let form = Form(NON_ISOLATED, "/Mul gs .4 1 .6 rg 0 0 50 100 re f");
        let drawn = draw_groups("/F0 Do", &[form]);
        assert_rgba(drawn.at(25, 50), [102, 255, 153, 255]);
        assert_rgba(drawn.at(75, 50), [255, 255, 255, 255]);
    }

    #[test]
    fn groups_whose_kind_does_not_show_are_left_alone() {
        let needs = |states: &str, group: &str| {
            let forms = [Form(group, "/A gs 1 0 0 rg 0 0 50 100 re f")];
            let doc = FastPdf::open(page(states, "/F0 Do", &forms)).unwrap();
            let needs = page_needs_groups(&doc.pdf().pages()[0]);
            needs
        };
        // Opaque elements hide what they knock out, and without a blend mode
        // the backdrop does not matter.
        for (states, isolated, non_isolated, knockout) in [
            ("/A << /ca 1 /BM /Normal >>", false, false, false),
            ("/A << /ca .5 >>", false, false, true),
            ("/A << /BM /Multiply >>", false, true, true),
        ] {
            assert_eq!(needs(states, ISOLATED), isolated, "{states}");
            assert_eq!(needs(states, NON_ISOLATED), non_isolated, "{states}");
            assert_eq!(needs(states, KNOCKOUT), knockout, "{states}");
            assert!(!needs(states, ""), "{states}");
        }
    }

    #[test]
    fn what_is_not_modelled_is_declined() {
        let half = format!("/Half gs {TWO}");
        let gray = Form(
            "/Group << /S /Transparency /CS /DeviceGray >>",
            "1 g 0 0 100 100 re f",
        );
        for (content, forms) in [
            // A soft mask, on the group and inside it.
            ("/Masked gs /F1 Do", vec![gray, Form(KNOCKOUT, &half)]),
            // Optional content.
            ("/OC /Layer BDC /F0 Do EMC", vec![Form(KNOCKOUT, &half)]),
            // A group as an element of a knockout group.
            (
                "/F0 Do",
                vec![Form(KNOCKOUT, "/F1 Do"), Form(ISOLATED, &half)],
            ),
            // A non-isolated group composited in another mode.
            (
                "/Mul gs /F0 Do",
                vec![Form(NON_ISOLATED, "/Mul gs 0 0 9 9 re f")],
            ),
        ] {
            let drawn = draw(content, &forms);
            assert_ne!(drawn.path, Some(RenderPath::Groups), "{content}");
        }
    }
}
