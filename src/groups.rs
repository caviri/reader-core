//! Knockout and non-isolated transparency groups (ISO 32000-1 §11.4)
//! and paths painted with a single fill-and-stroke operator (§11.7.4.4).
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
//! [`page_needs`] finds the pages with such a group, from their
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
//! A group soft mask multiplies `k` separately at every pixel. Multiplying
//! each element instead would change the result where elements overlap.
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
//! The interpreter announces an image like an isolated group and splits a
//! combined paint into two calls. Walk the content beforehand to tell those
//! apart and to find groups that need their outer backdrop. The device
//! checks each announcement against that list. Should the
//! two ever disagree the page is declined, as it is for anything met on the
//! way that is not modelled here, such as nested soft masks.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use hayro::hayro_interpret::encode::{texture_dimensions, EncodedShadingType};
use hayro::hayro_interpret::font::{Glyph, GlyphRun};
use hayro::hayro_interpret::pattern::{Pattern, ShadingPattern};
use hayro::hayro_interpret::{
    interpret_page, BlendMode, ClipPath, Context, Device, DrawMode, DrawProps, FillRule, Image,
    ImageDrawProps, InterpreterCache, InterpreterSettings, MaskType, Paint, SoftMask,
};
use hayro::hayro_syntax::content::ops::TypedInstruction;
use hayro::hayro_syntax::content::TypedIter;
use hayro::hayro_syntax::object::dict::keys;
use hayro::hayro_syntax::object::{Dict, Name, Object, Stream};
use hayro::hayro_syntax::page::{Page, Resources};
use hayro::hayro_syntax::xref::XRef;
use hayro::vello_cpu::color::{AlphaColor, PremulRgba8, Srgb};
use hayro::vello_cpu::kurbo::{self, Affine, BezPath, Rect, Shape};
use hayro::vello_cpu::peniko::{
    BlendMode as VelloBlend, Compose, Fill, ImageQuality, ImageSampler, Mix,
};
use hayro::vello_cpu::{Image as VelloImage, ImageSource, Mask, PaintType, Pixmap, RenderContext};

use crate::pdf_fast::{
    changes_color_state, collect_stream_names, push_crop_clip_if_needed, to_peniko_blend,
    DeepPatternDevice, PageColors,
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
/// The shading sampler uses one temporary RGBA float canvas. Retained
/// textures use at most four bytes per pixel. Charge masks against both.
const MAX_TEXTURE_PIXELS: usize = 8 * 1024 * 1024;
const MAX_PAGE_TEXTURE_PIXELS: usize = 32 * 1024 * 1024;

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
    /// A stroke may show the paint underneath it.
    stroke_alpha: bool,
    /// Paint a group whose kind makes a difference.
    special: bool,
    paired_image: bool,
    calibrated: bool,
    fonts: bool,
}

impl Traits {
    fn merge(&mut self, other: Self) {
        self.blends |= other.blends;
        self.translucent |= other.translucent;
        self.stroke_alpha |= other.stroke_alpha;
        self.special |= other.special;
        self.paired_image |= other.paired_image;
        self.calibrated |= other.calibrated;
        self.fonts |= other.fonts;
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
        let mut traits = Traits {
            fonts: !resources.fonts.is_empty(),
            ..Traits::default()
        };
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
                paired_image: crate::pdf_fast::uses_paired_grid(dict),
                calibrated: PageColors::needed(dict, &parent.color_spaces),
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
            Some(own) => self.resources(&Resources::new(own), depth + 1),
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
        stroke_alpha: faint(b"CA"),
        fonts: state.contains_key(keys::FONT),
        ..Traits::default()
    }
}

/// A masked raster can use the session device unless the page needs
/// compositing. Keep this independent of group eligibility. In particular,
/// an ordinary opaque fill-and-stroke next to an image is still ordinary.
#[derive(Default)]
pub(crate) struct PageNeeds {
    pub(crate) groups: bool,
    pub(crate) paired_images: bool,
    pub(crate) calibrated: bool,
    pub(crate) fonts: bool,
}

impl PageNeeds {
    fn include(&mut self, traits: Traits) {
        self.groups |= traits.special || traits.stroke_alpha;
        self.paired_images |= traits.paired_image;
        self.calibrated |= traits.calibrated;
        self.fonts |= traits.fonts;
    }
}

pub(crate) fn page_needs(page: &Page<'_>) -> PageNeeds {
    let resources = page.resources();
    let mut needs = PageNeeds {
        fonts: !resources.fonts.is_empty(),
        ..PageNeeds::default()
    };
    for key in resources.ext_g_states.keys() {
        if let Some(state) = resources.ext_g_states.get::<Dict<'_>>(key.as_ref()) {
            needs.include(state_traits(&state));
        }
    }
    let mut survey = Survey::default();
    // Highlight appearances commonly use a non-isolated Multiply group
    // so the ink on the page remains legible beneath the colour.
    for appearance in crate::pdf::normal_appearances(page) {
        needs.include(survey.form(appearance.dict(), resources, 0));
    }
    let mut inspect = |name: &[u8]| {
        if let Some(stream) = resources.x_objects.get::<Stream<'_>>(name) {
            needs.include(survey.x_object(&stream, resources, 0));
        }
    };
    // The pages of a document commonly share one long list of XObjects, of
    // which each paints a few.
    if resources.x_objects.keys().nth(24).is_some() {
        if let Some(names) = page.page_stream().and_then(collect_stream_names) {
            for name in names {
                inspect(name);
            }
            return needs;
        }
    }
    for key in resources.x_objects.keys() {
        inspect(key.as_ref());
    }
    needs
}

// ----------------------------------------------------------------------------
// The groups of a page, in order
// ----------------------------------------------------------------------------

/// What the interpreter announces with `push_transparency_group`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Announcement {
    Image {
        colors: Option<usize>,
    },
    Group {
        kind: GroupKind,
        /// A group inside it needs to see what this one has painted.
        holds_non_isolated: bool,
    },
}

#[derive(Default)]
struct DrawPlan<'a> {
    // The same image object can have different defaults each time it is
    // painted. Record the active resource scope at each Do or BI operator.
    colors: HashMap<usize, PageColors<'a>>,
    announcements: VecDeque<Announcement>,
    /// Only combined operations need a marker. Ordinary fills and strokes
    /// cost one count even on pages containing many thousands of paths.
    combined: VecDeque<usize>,
    paths: usize,
    sample_textures: bool,
}

/// Walks the content the way the interpreter will.
struct Itinerary<'a> {
    plan: DrawPlan<'a>,
    allow_colors: bool,
    survey: Survey,
    forms_left: usize,
    bytes_left: usize,
    visible_layers: bool,
    paired_image: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Visit {
    Groups,
    GroupsAndImages,
    Colors,
    AppearancesOnly,
}

impl<'a> Itinerary<'a> {
    fn new(xref: &'a XRef) -> Self {
        Self {
            plan: DrawPlan::default(),
            allow_colors: true,
            paired_image: false,
            survey: Survey::default(),
            forms_left: MAX_FORMS,
            bytes_left: MAX_FORM_BYTES,
            // Only direct OCGs in a configuration with every layer enabled
            // can be counted without evaluating membership policies.
            visible_layers: xref.has_optional_content_groups()
                && xref
                    .get::<Dict<'_>>(xref.root_id())
                    .and_then(|r| r.get::<Dict<'_>>(keys::OCPROPERTIES))
                    .and_then(|p| p.get::<Dict<'_>>(keys::D))
                    .is_some_and(|d| {
                        !d.contains_key(keys::OFF)
                            && d.get::<Name<'_>>(keys::BASE_STATE).as_deref() != Some(b"OFF")
                    }),
        }
    }

    fn of(page: &Page<'a>, visit: Visit) -> Option<DrawPlan<'a>> {
        let mut walk = Self::new(page.xref());
        let mut needs_backdrop = visit == Visit::AppearancesOnly
            || walk.content(page.typed_operations(), page.resources(), 0)?;
        for appearance in crate::pdf::normal_appearances(page) {
            needs_backdrop |= walk.form(&appearance, page.resources(), 0)?;
        }
        walk.plan.sample_textures = needs_backdrop
            || visit == Visit::Colors
            || (walk.paired_image && visit == Visit::GroupsAndImages);
        let special =
            walk.plan.announcements.iter().any(
                |entry| matches!(entry, Announcement::Group { kind, .. } if kind.is_special()),
            );
        (matches!(visit, Visit::AppearancesOnly | Visit::Colors)
            || special
            || (walk.paired_image && visit == Visit::GroupsAndImages)
            || !walk.plan.combined.is_empty())
        .then_some(walk.plan)
    }

    /// Returns whether a non-isolated group was met, or `None` to decline.
    fn content(
        &mut self,
        mut ops: TypedIter<'_>,
        resources: &Resources<'a>,
        depth: usize,
    ) -> Option<bool> {
        let mut non_isolated = false;
        let inherited = self.allow_colors;
        self.allow_colors &= !changes_color_state(resources);
        while let Some(op) = ops.next() {
            match op {
                TypedInstruction::FillAndStrokeEvenOdd(_)
                | TypedInstruction::FillAndStrokeNonZero(_)
                | TypedInstruction::CloseFillAndStrokeEvenOdd(_)
                | TypedInstruction::CloseFillAndStrokeNonZero(_) => {
                    if self.plan.combined.len() >= 1 << 20 {
                        return None;
                    }
                    self.plan.combined.push_back(self.plan.paths);
                    self.plan.paths += 2;
                }
                TypedInstruction::FillPathEvenOdd(_)
                | TypedInstruction::FillPathNonZero(_)
                | TypedInstruction::FillPathNonZeroCompatibility(_)
                | TypedInstruction::StrokePath(_)
                | TypedInstruction::CloseAndStrokePath(_)
                | TypedInstruction::Shading(_) => self.plan.paths += 1,
                TypedInstruction::XObject(x) => {
                    let Some(stream) = resources.get_x_object(x.0) else {
                        continue;
                    };
                    let dict = stream.dict();
                    match dict.get::<Name<'_>>(keys::SUBTYPE).as_deref() {
                        Some(b"Image") => self.image(dict, resources)?,
                        Some(b"Form") => non_isolated |= self.form(&stream, resources, depth)?,
                        _ => {}
                    }
                }
                TypedInstruction::InlineImage(image) => self.image(image.0.dict(), resources)?,
                // Optional content may be hidden, and then is not announced.
                TypedInstruction::BeginMarkedContentWithProperties(bdc) => {
                    let layer = match bdc.1 {
                        Object::Dict(inline) => inline.contains_key(b"OC"),
                        Object::Name(name) => {
                            let properties = resources.properties.get::<Dict<'_>>(name.as_ref())?;
                            let kind = properties.get::<Name<'_>>(keys::TYPE);
                            if self.visible_layers
                                && bdc.0.as_ref() == keys::OC
                                && kind.as_deref() == Some(b"OCG")
                            {
                                continue;
                            }
                            properties.contains_key(keys::OCGS)
                                || matches!(kind.as_deref(), Some(b"OCG" | b"OCMD"))
                        }
                        _ => true,
                    };
                    if layer || bdc.0.as_ref() == b"OC" {
                        return None;
                    }
                }
                _ => {}
            }
        }
        self.allow_colors = inherited;
        Some(non_isolated)
    }

    fn image(&mut self, dict: &Dict<'_>, resources: &Resources<'a>) -> Option<()> {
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
            self.paired_image |= crate::pdf_fast::uses_paired_grid(dict);
            if self.plan.announcements.len() >= 1 << 20 {
                return None;
            }
            let spaces = &resources.color_spaces;
            let colors = (self.allow_colors && PageColors::needed(dict, spaces)).then(|| {
                let key = spaces.data().as_ptr() as usize;
                self.plan
                    .colors
                    .entry(key)
                    .or_insert_with(|| PageColors::new(spaces));
                key
            });
            self.plan
                .announcements
                .push_back(Announcement::Image { colors });
        }
        Some(())
    }

    fn form(&mut self, stream: &Stream<'a>, parent: &Resources<'a>, depth: usize) -> Option<bool> {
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
        let index = self.plan.announcements.len();
        if let Some(kind) = kind {
            self.plan.announcements.push_back(Announcement::Group {
                kind,
                holds_non_isolated: false,
            });
        }
        let own = dict.get::<Dict<'_>>(keys::RESOURCES).map(Resources::new);
        let resources = own.as_ref().unwrap_or(parent);
        let inside = self.content(TypedIter::new(&content), resources, depth + 1)?;
        if let Some(Announcement::Group {
            holds_non_isolated, ..
        }) = kind.and(self.plan.announcements.get_mut(index))
        {
            *holds_non_isolated = inside;
        }
        Some(inside || kind.is_some_and(|kind| !kind.isolated))
    }
}

// ----------------------------------------------------------------------------
// Drawing them
// ----------------------------------------------------------------------------

pub(crate) struct PagePaint<'b> {
    pub ordered: bool,
    pub tints: Option<&'b [u8]>,
    pub with_colors: bool,
    pub with_images: bool,
}

/// Draw `page`, or `None` if it holds something this device does not model.
pub(crate) fn try_render<'a>(
    page: &Page<'a>,
    xref: &'a XRef,
    cache: &InterpreterCache<'a>,
    settings: &InterpreterSettings,
    base: Affine,
    (width, height): (u32, u32),
    paint: PagePaint<'_>,
) -> Option<Raster> {
    let (w, h) = (u16::try_from(width).ok()?, u16::try_from(height).ok()?);
    if w == 0 || h == 0 {
        return None;
    }
    let visit = if paint.with_colors {
        Visit::Colors
    } else if paint.with_images {
        Visit::GroupsAndImages
    } else {
        Visit::Groups
    };
    let mut device = GroupDevice::new(w, h, base, Itinerary::of(page, visit)?);
    let mut context = Context::new(
        base,
        Rect::new(0., 0., f64::from(w), f64::from(h)),
        cache,
        xref,
        settings.clone(),
    );
    let cropped = push_crop_clip_if_needed(page, base, width, height, &mut device);
    if paint.ordered || paint.tints.is_some() {
        let ops = paint
            .tints
            .map(TypedIter::new)
            .unwrap_or_else(|| page.typed_operations());
        hayro::hayro_interpret::interpret(ops, page.resources(), &mut context, &mut device);
        if paint.ordered {
            crate::pdf::markup::draw_ordered(
                page,
                base,
                Rect::new(0., 0., width.into(), height.into()),
                cache,
                settings,
                &mut device,
            )?;
        }
    } else {
        interpret_page(page, &mut context, &mut device);
    }
    if cropped {
        device.pop_clip();
    }
    device.finish()
}

/// Paint content over an opaque backdrop, which it replaces. `None`, with the
/// backdrop as it was, if the content holds something not modelled here.
///
/// Unlike a whole page, a part of one is not a group (§11.4.7): its elements
/// blend with what the page already has beneath them.
pub(crate) fn paint_over<'a>(
    content: &[u8],
    resources: &Resources<'a>,
    (xref, cache, settings): (&'a XRef, &InterpreterCache<'a>, &InterpreterSettings),
    base: Affine,
    backdrop: &mut Pixmap,
) -> Option<()> {
    let (w, h) = (backdrop.width(), backdrop.height());
    let mut walk = Itinerary::new(xref);
    walk.content(TypedIter::new(content), resources, 0)?;
    walk.plan.sample_textures = true;
    let mut device = GroupDevice::new(w, h, base, walk.plan);
    device.put_pixels(Arc::new(backdrop.clone()));
    let mut context = Context::new(
        base,
        Rect::new(0., 0., f64::from(w), f64::from(h)),
        cache,
        xref,
        settings.clone(),
    );
    hayro::hayro_interpret::interpret(
        TypedIter::new(content),
        resources,
        &mut context,
        &mut device,
    );
    *backdrop = device.finish_pixels()?;
    Some(())
}

/// A normal appearance may use blends or gradients even when it has
/// no Group dictionary. Keep the page renderer for the underlying art.
/// Interpret only the appearances here, in visibility and placement order.
pub(crate) fn over_page<'a>(
    page: &Page<'a>,
    cache: &InterpreterCache<'a>,
    settings: &InterpreterSettings,
    base: Affine,
    (w, h): (u16, u16),
    render_page: impl FnOnce(&mut RenderContext),
) -> Option<Raster> {
    let plan = Itinerary::of(page, Visit::AppearancesOnly)?;
    let mut device = GroupDevice::new(w, h, base, plan);
    render_page(&mut device.painter.ctx);
    crate::pdf::markup::draw_ordered(
        page,
        base,
        Rect::new(0., 0., w.into(), h.into()),
        cache,
        settings,
        &mut device,
    )?;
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
    Image {
        opacity: f32,
        blend: BlendMode,
        colors: Option<usize>,
    },
    /// What is beneath it. Fade the difference from the backdrop.
    Faded {
        backdrop: Backdrop,
        opacity: f32,
        mask: Option<Mask>,
    },
    /// A context of its own, because a group inside has to read it back.
    /// Composite the result with the one set aside here.
    Buffer {
        beneath: Box<DeepPatternDevice<'static>>,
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
    Stroke,
}

struct GroupDevice<'a> {
    width: u16,
    height: u16,
    base: Affine,
    /// Draws paths, glyphs and images onto the buffer in use.
    painter: DeepPatternDevice<'static>,
    #[cfg(feature = "unicode-fallback")]
    text_clip: crate::pdf::glyph::clip::Live,
    plan: DrawPlan<'a>,
    paths: usize,
    expected: Expected,
    groups: Vec<OpenGroup>,
    clips: Vec<ClipPath>,
    /// The clips before this one apply to a buffer that was set aside.
    clip_base: usize,
    blend: BlendMode,
    /// See [`Self::thinned`].
    thinned: Option<(Backdrop, u8, Backdrop)>,
    copied_pixels: u64,
    in_mask: bool,
    texture_pixels: usize,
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

impl<'doc> GroupDevice<'doc> {
    fn new(width: u16, height: u16, base: Affine, plan: DrawPlan<'doc>) -> Self {
        Self {
            width,
            height,
            base,
            // Transparent, and laid on paper at the end: the page is itself
            // an isolated group (§11.4.7).
            #[cfg(feature = "unicode-fallback")]
            text_clip: Default::default(),
            painter: painter(width, height, base),
            plan,
            paths: 0,
            expected: Expected::Anything,
            groups: Vec::new(),
            clips: Vec::new(),
            clip_base: 0,
            blend: BlendMode::Normal,
            thinned: None,
            copied_pixels: 0,
            in_mask: false,
            texture_pixels: 0,
            declined: false,
        }
    }

    fn finish(self) -> Option<Raster> {
        let (width, height) = (self.width.into(), self.height.into());
        let pixels = self.finish_pixels()?;
        Some(Raster::from_rgba(
            width,
            height,
            crate::pdf::opaque_pixmap_to_rgba(&pixels),
        ))
    }

    fn finish_pixels(mut self) -> Option<Pixmap> {
        self.declined |= self.painter.hit_unsupported
            || self.expected != Expected::Anything
            || !self.plan.announcements.is_empty()
            || !self.plan.combined.is_empty()
            || self.paths != self.plan.paths
            || !self.groups.is_empty()
            || !self.clips.is_empty();
        if self.declined {
            return None;
        }
        Some(self.take_pixels())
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
            ctx.pop_clip();
        }
        ctx.pop_layer();
        ctx.flush();
        let mut pixels = Pixmap::new(self.width, self.height);
        ctx.render(&mut pixels, &mut hayro::vello_cpu::Resources::new());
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

    /// Reserve space before sampling. The sampler temporarily holds four
    /// floats per pixel and the painter retains one RGBA texture.
    fn reserve_texture(&mut self, w: u16, h: u16) -> Option<()> {
        let n = usize::from(w) * usize::from(h);
        self.texture_pixels = self.texture_pixels.checked_add(n)?;
        (n <= MAX_TEXTURE_PIXELS && self.texture_pixels <= MAX_PAGE_TEXTURE_PIXELS).then_some(())
    }

    fn shade(
        &mut self,
        path: &BezPath,
        transform: Affine,
        shading: &ShadingPattern,
        rule: &FillRule,
    ) -> Option<()> {
        // A group can require its own backdrop or image sampling rules.
        // Keep neighboring shadings in the same device pixel coordinates.
        let inverse = transform.inverse();
        if !(self.plan.sample_textures || self.in_mask)
            || shading.shading.clip_path.is_some()
            || !inverse.is_finite()
        {
            return None;
        }
        let viewport = Rect::new(0., 0., self.width.into(), self.height.into());
        let mut bbox = transform
            .transform_rect_bbox(path.bounding_box())
            .intersect(viewport);
        for clip in &self.clips {
            bbox = bbox.intersect(clip.path.bounding_box());
        }
        if bbox.is_zero_area() {
            return Some(());
        }
        let bbox = bbox.expand();
        let (w, h) = texture_dimensions(bbox, 1.);
        let (w, h) = (u16::try_from(w).ok()?, u16::try_from(h).ok()?);
        self.reserve_texture(w, h)?;
        let encoded = shading.encode();
        if !matches!(
            &encoded.shading_type,
            EncodedShadingType::RadialAxial(_) | EncodedShadingType::Mesh(_)
        ) {
            return None;
        }
        let mut pixmap = Pixmap::new(w, h);
        let mut dest = pixmap.data_mut().iter_mut();
        let (_, _, texture) = encoded.sample_texture(bbox, 1., |sample| {
            if let Some(next) = dest.next() {
                *next = AlphaColor::<Srgb>::new(sample).premultiply().to_rgba8();
            }
        });
        let ctx = &mut self.painter.ctx;
        ctx.set_transform(transform);
        ctx.set_fill_rule(fill_rule(rule));
        ctx.set_paint_transform(inverse * texture);
        ctx.set_paint(pixels_paint(Arc::new(pixmap)));
        ctx.fill_path(path);
        Some(())
    }

    /// Within a normal, fully opaque mask group no readback is needed.
    /// Only simple vector fills are handled. More elaborate masks are
    /// left to the general renderer along with the rest of the page.
    fn render_mask(&mut self, mask: &SoftMask<'_>) -> Option<Mask> {
        if !self.plan.sample_textures
            || mask.transfer_function().is_some()
            || mask.background_color().to_rgba().to_rgba8() != [0, 0, 0, 255]
        {
            return None;
        }
        self.reserve_texture(self.width, self.height)?;
        let mut device = Self::new(self.width, self.height, self.base, DrawPlan::default());
        device.in_mask = true;
        device.texture_pixels = self.texture_pixels;
        mask.interpret(&mut device);
        if device.declined || device.painter.hit_unsupported || !device.clips.is_empty() {
            return None;
        }
        self.texture_pixels = device.texture_pixels;
        let pixmap = device.take_pixels();
        Some(match mask.mask_type() {
            MaskType::Luminosity => Mask::new_luminance(&pixmap),
            MaskType::Alpha => Mask::new_alpha(&pixmap),
        })
    }

    /// Open a layer that shows through the soft mask of one element, and take
    /// the mask and the blend mode over from the element.
    fn open_mask(&mut self, props: &mut DrawProps<'_>) -> bool {
        if self.in_mask
            || self.expected != Expected::Anything
            || !matches!(self.knockout(), Knockout::No)
        {
            return false;
        }
        let Some(mask) = props.soft_mask.take() else {
            return false;
        };
        let Some(coverage) = self.render_mask(&mask) else {
            props.soft_mask = Some(mask);
            return false;
        };
        let blend = std::mem::replace(&mut props.blend_mode, BlendMode::Normal);
        let blend = Some(to_peniko_blend(blend));
        self.painter
            .ctx
            .push_layer(None, blend, None, Some(coverage), None);
        true
    }

    // --- groups -------------------------------------------------------------

    fn open_group(
        &mut self,
        announced: Announcement,
        opacity: f32,
        blend: BlendMode,
        mask: Option<Mask>,
    ) {
        let around = self.knockout();
        let (kind, holds_non_isolated) = match announced {
            Announcement::Image { colors } => {
                self.declined |= mask.is_some();
                self.expected = Expected::Image;
                self.groups.push(OpenGroup {
                    target: Target::Image {
                        opacity,
                        blend,
                        colors,
                    },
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
        if !matches!(around, Knockout::No)
            || self.buffers() >= MAX_BUFFERS
            || (mask.is_some() && (kind.knockout || holds_non_isolated))
        {
            self.declined = true;
            return;
        }

        if kind.isolated {
            let target = if holds_non_isolated {
                let own = painter(self.width, self.height, self.base);
                let clip_base = std::mem::replace(&mut self.clip_base, self.clips.len());
                Target::Buffer {
                    beneath: Box::new(std::mem::replace(&mut self.painter, own)),
                    clip_base,
                    opacity,
                    blend,
                }
            } else {
                self.painter.ctx.push_layer(
                    None,
                    Some(to_peniko_blend(blend)),
                    Some(opacity),
                    mask,
                    None,
                );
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
        let fades = opacity < 1. || mask.is_some();
        let backdrop = (fades || kind.knockout).then(|| self.backdrop());
        let target = match &backdrop {
            Some(backdrop) if fades => Target::Faded {
                backdrop: backdrop.clone(),
                opacity,
                mask,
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
            Target::Faded {
                backdrop,
                opacity,
                mask,
            } => {
                let mut pixels = self.take_pixels();
                fade(&mut pixels, &backdrop, opacity, mask.as_ref());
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
                self.painter = *beneath;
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
        color: AlphaColor<Srgb>,
        backdrop: Option<Backdrop>,
    ) {
        let (path, transform, stroke, coverage) = DeepPatternDevice::stroke_geometry(
            path,
            transform,
            props,
            Rect::new(0., 0., self.width.into(), self.height.into()),
        );
        let scale = crate::pdf_fast::max_scale_factor(transform).max(1e-12);
        let options = kurbo::StrokeOpts::default();
        let outline = transform
            * crate::pdf_fast::polygons::broad_outline(&path, &stroke, transform)
                .unwrap_or_else(|| kurbo::stroke(path.iter(), &stroke, &options, 0.1 / scale));
        self.knock_out(&outline, Fill::NonZero, coverage, color, backdrop);
    }
}

impl<'a> crate::pdf::markup::AppearanceDevice<'a> for GroupDevice<'_> {
    fn canvas(&mut self) -> Option<&mut RenderContext> {
        Some(&mut self.painter.ctx)
    }
}

impl<'a> Device<'a> for GroupDevice<'_> {
    fn draw_path(&mut self, path: &BezPath, mut props: DrawProps<'a>, draw_mode: &DrawMode) {
        if self.plan.combined.front() != Some(&self.paths) && self.open_mask(&mut props) {
            self.draw_path(path, props, draw_mode);
            self.painter.ctx.pop_layer();
            return;
        }
        self.declined |= self.in_mask
            && (props.blend_mode != BlendMode::Normal || !matches!(draw_mode, DrawMode::Fill(_)));
        self.declined |= props.soft_mask.is_some();
        self.blend = props.blend_mode;
        let transform = props.transform;
        let paint = &props.paint;
        let combined = self.plan.combined.front() == Some(&self.paths);
        self.paths += 1;
        if combined {
            self.plan.combined.pop_front();
        }
        if self.expected == Expected::Stroke {
            let DrawMode::Stroke(stroke) = draw_mode else {
                self.declined = true;
                return;
            };
            if self.accepts(Expected::Stroke) {
                if let Some(color) = self.solid(paint) {
                    self.knock_out_stroke(path, transform, stroke, color, None);
                }
            }
            self.painter.ctx.pop_layer();
            return;
        }
        if !self.accepts(Expected::Anything) || path.elements().is_empty() {
            return;
        }
        let Some(backdrop) = self.knockout_backdrop() else {
            if combined {
                // B, B*, b and b* paint one object. Within a private layer
                // remove the stroke's shape from the fill before adding its
                // colour. The original backdrop then shows through the
                // whole border. A knockout group already does this itself.
                if !matches!(draw_mode, DrawMode::Fill(_)) {
                    self.declined = true;
                    return;
                }
                self.painter.ctx.set_blend_mode(VelloBlend::default());
                push_layer(&mut self.painter.ctx, to_peniko_blend(self.blend), 1.);
                self.expected = Expected::Stroke;
            } else {
                self.painter.ctx.set_blend_mode(to_peniko_blend(self.blend));
            }
            if let (Paint::Pattern(p), DrawMode::Fill(rule)) = (paint, draw_mode) {
                if let Pattern::Shading(shading) = p.as_ref() {
                    self.declined |=
                        combined || self.shade(path, transform, shading, rule).is_none();
                    return;
                }
            }
            self.painter.draw_path(
                path,
                DrawProps {
                    blend_mode: BlendMode::Normal,
                    ..props
                },
                draw_mode,
            );
            return;
        };
        let Some(color) = self.solid(paint) else {
            return;
        };
        match draw_mode {
            DrawMode::Fill(rule) => {
                let outline = transform * path;
                self.knock_out(&outline, fill_rule(rule), 1., color, backdrop);
            }
            DrawMode::Stroke(props) => {
                self.knock_out_stroke(path, transform, props, color, backdrop);
            }
            DrawMode::Invisible => {}
            DrawMode::FillAndStroke(..) => self.declined = true,
        }
    }

    fn draw_glyph_run(
        &mut self,
        run: &GlyphRun<'_, 'a>,
        mut props: DrawProps<'a>,
        draw_mode: &DrawMode,
    ) {
        if self.open_mask(&mut props) {
            self.draw_glyph_run(run, props, draw_mode);
            self.painter.ctx.pop_layer();
            return;
        }
        #[cfg(feature = "unicode-fallback")]
        self.text_clip.glyphs(run, props.transform, draw_mode);
        self.declined |= self.in_mask || props.soft_mask.is_some();
        self.blend = props.blend_mode;
        if !self.accepts(Expected::Anything) || matches!(draw_mode, DrawMode::Invisible) {
            return;
        }
        let Some(backdrop) = self.knockout_backdrop() else {
            self.painter.ctx.set_blend_mode(to_peniko_blend(self.blend));
            self.painter.draw_glyph_run(
                run,
                DrawProps {
                    blend_mode: BlendMode::Normal,
                    ..props
                },
                draw_mode,
            );
            return;
        };
        let Some(color) = self.solid(&props.paint) else {
            return;
        };
        let transform = props.transform;

        let selector = crate::pdf::glyph::Selector::new(run);
        for positioned in run.glyphs() {
            let glyph_transform = positioned.transform();
            let glyph: &Glyph<'a> = positioned;

            let Glyph::Outline(outline) = glyph else {
                self.declined = true;
                return;
            };
            let backdrop = backdrop.clone();
            let outline = glyph_transform * selector.select(outline).outline();
            match draw_mode {
                DrawMode::Fill(_) => {
                    self.knock_out(&(transform * outline), Fill::NonZero, 1., color, backdrop);
                }
                DrawMode::Stroke(props) => {
                    self.knock_out_stroke(&outline, transform, props, color, backdrop);
                }
                DrawMode::Invisible => {}
                DrawMode::FillAndStroke(..) => self.declined = true,
            }
        }
    }

    fn draw_image(&mut self, image: Image<'a, '_>, props: ImageDrawProps<'a>) {
        self.declined |= props.soft_mask.is_some();
        self.blend = props.blend_mode;
        let transform = props.transform;
        self.declined |= self.expected != Expected::Image;
        if !self.accepts(Expected::Image) {
            return;
        }
        let Some(&OpenGroup {
            target:
                Target::Image {
                    opacity,
                    blend,
                    colors,
                },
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
        let scope = colors.and_then(|key| self.plan.colors.get(&key));
        self.painter.paint_image(image, transform, scope);
        self.painter.ctx.pop_layer();
    }

    #[cfg(feature = "unicode-fallback")]
    fn begin_marked_content(&mut self, tag: &[u8], _: Option<&Dict<'_>>) {
        self.text_clip.begin(tag);
    }
    #[cfg(feature = "unicode-fallback")]
    fn end_marked_content(&mut self) {
        self.text_clip.end();
    }

    fn push_clip_path(&mut self, clip_path: &ClipPath) {
        #[cfg(feature = "unicode-fallback")]
        let updated = self.text_clip.take();
        #[cfg(feature = "unicode-fallback")]
        let clip_path = updated.as_ref().unwrap_or(clip_path);
        if !self.accepts(Expected::Clip) {
            return;
        }
        push_clip(&mut self.painter.ctx, clip_path);
        self.clips.push(clip_path.clone());
    }

    fn pop_clip(&mut self) {
        if !self.accepts(Expected::Anything) {
            return;
        }
        if self.clips.len() <= self.clip_base {
            self.declined = true;
            return;
        }
        self.clips.pop();
        self.painter.ctx.pop_clip();
    }

    fn push_transparency_group(
        &mut self,
        opacity: f32,
        mask: Option<SoftMask<'a>>,
        blend_mode: BlendMode,
        _isolated: bool,
        knockout: bool,
    ) {
        if self.in_mask {
            self.declined |=
                knockout || mask.is_some() || opacity != 1. || blend_mode != BlendMode::Normal;
            return;
        }
        if !self.accepts(Expected::Anything) {
            return;
        }
        let mask = match mask {
            None => None,
            Some(mask) => {
                let Some(mask) = self.render_mask(&mask) else {
                    self.declined = true;
                    return;
                };
                Some(mask)
            }
        };
        match self.plan.announcements.pop_front() {
            Some(announced) => self.open_group(announced, opacity.clamp(0., 1.), blend_mode, mask),
            None => self.declined = true,
        }
    }

    fn pop_transparency_group(&mut self) {
        if !self.in_mask && self.accepts(Expected::Anything) {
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
fn fade(pixels: &mut Pixmap, backdrop: &Pixmap, opacity: f32, mask: Option<&Mask>) {
    let width = pixels.width() as usize;
    for (i, (to, from)) in pixels
        .data_mut()
        .iter_mut()
        .zip(backdrop.data())
        .enumerate()
    {
        let alpha = mask.map_or(opacity, |m| {
            opacity * m.sample((i % width) as u16, (i / width) as u16) as f32 / 255.
        });
        let mix = |to: u8, from: u8| {
            let (to, from) = (f32::from(to), f32::from(from));
            (from + (to - from) * alpha + 0.5) as u8
        };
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
        draw_with_states(STATES, content, forms)
    }

    fn draw_with_states(states: &str, content: &str, forms: &[Form<'_>]) -> Drawn {
        let doc = FastPdf::open(page(states, content, forms)).unwrap();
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

    const INKS: &str = "/Ink << /CA .5 /ca .75 >> /Clear << /CA 0 /ca 1 >>";
    const BOX: &str = "1 0 0 rg 0 1 0 RG 12 w 20 20 60 60 re";

    #[test]
    fn a_transparent_border_replaces_the_fill_of_its_own_object() {
        for op in ["B", "b", "B*", "b*"] {
            let drawn = draw_with_states(
                INKS,
                &format!("{PAPER} q /Ink gs {BOX} 40 40 20 20 re {op} Q"),
                &[],
            );
            // A green stroke over blue on both sides of the red fill's edge.
            for x in [17, 22] {
                assert_rgba(drawn.at(x, 50), [0, 128, 127, 255]);
            }
            assert_rgba(drawn.at(30, 50), [191, 0, 64, 255]);
            let center = if op.ends_with('*') {
                [0, 0, 255, 255]
            } else {
                [191, 0, 64, 255]
            };
            assert_rgba(drawn.at(50, 50), center);
        }
    }

    #[test]
    fn separate_paints_still_accumulate_beside_a_combined_paint() {
        let drawn = draw_with_states(
            INKS,
            &format!("{PAPER} /Ink gs {BOX} f 20 20 60 60 re S q 50 0 50 100 re W n /F0 Do Q"),
            &[Form("", &format!("/Clear gs {BOX} B"))],
        );
        // The left edge is painted in two operations, the right in one
        // inside a clipped form. A zero-opacity stroke still has a shape.
        assert_rgba(drawn.at(22, 50), [95, 128, 32, 255]);
        assert_rgba(drawn.at(32, 50), [191, 0, 64, 255]);
        assert_rgba(drawn.at(65, 50), [255, 0, 0, 255]);
        assert_rgba(drawn.at(77, 50), [95, 128, 32, 255]);
    }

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
            let needs = page_needs(&doc.pdf().pages()[0]).groups;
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
    fn masked_non_isolated_paints_share_a_backdrop_and_fade_once() {
        // Two opaque inks overlap. The group carries both the mask and
        // constant opacity. Its elements each paint at full opacity.
        for blend in ["Screen", "Multiply"] {
            for (mask, content) in [
                ("Alpha", "1 g 20 0 60 100 re f"),
                ("Luminosity", "/Ramp sh"),
            ] {
                let bytes = document(&[
                    "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [7 0 R] /D << /ON [7 0 R] >> >> >>".into(),
                    "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
                    format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
                    /Resources << /XObject << /Inks 5 0 R >> /Properties << /Layer 7 0 R >> \
                    /ExtGState << /Fade << /ca .75 /SMask << /S /{mask} /G 6 0 R >> >> >> >> >>"),
                    stream("", ".2 .4 .8 rg 0 0 100 100 re f /OC /Layer BDC /Fade gs /Inks Do EMC"),
                    stream(&format!("/Subtype /Form /BBox [0 0 100 100] {NON_ISOLATED} \
                        /Resources << /ExtGState << /Tint << /ca 1 /BM /{blend} >> >> >>"),
                        "/Tint gs 1 0 0 rg 10 0 50 100 re f 0 1 0 rg 40 0 50 100 re f"),
                    stream("/Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency /I true /CS /DeviceGray >> \
                        /Resources << /Shading << /Ramp << /ShadingType 2 /ColorSpace /DeviceGray /Coords [0 0 100 0] \
                        /Function << /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [1] /N 1 >> >> >> >>", content),
                    "<< /Type /OCG /Name (Ink) >>".into(),
                ]);
                let doc = FastPdf::open(bytes).unwrap();
                let mut session = FastSessionCache::new();
                let image = doc.render_fit_with_session(0, 100, &mut session).unwrap();
                assert_eq!(session.last_path(), Some(RenderPath::Groups));
                let paper = [51., 102., 204.];
                for x in [14, 25, 50, 75, 87] {
                    let ink = match (blend, x) {
                        ("Screen", 0..40) => [255., 102., 204.],
                        ("Screen", 40..60) => [255., 255., 204.],
                        ("Screen", _) => [51., 255., 204.],
                        (_, 0..40) => [51., 0., 0.],
                        (_, 40..60) => [0., 0., 0.],
                        _ => [0., 102., 0.],
                    };
                    let k = 0.75
                        * if mask == "Alpha" {
                            f64::from((20..80).contains(&x))
                        } else {
                            (x as f64 + 0.5) / 100.
                        };
                    for c in 0..3 {
                        let expected = paper[c] + k * (ink[c] - paper[c]);
                        let got = image.rgba[(5000 + x) * 4 + c];
                        assert!(
                            (f64::from(got) - expected).abs() <= 2.,
                            "{blend} {mask} x={x}, expected {expected}, got {got}"
                        );
                    }
                }
            }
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
