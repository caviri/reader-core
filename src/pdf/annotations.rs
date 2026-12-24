//! Which annotations belong to the initial screen view (ISO 32000-1
//! 8.11 and 12.5). Preflight, text selection and painting must agree.

use hayro::hayro_interpret::RectExt;
use hayro::hayro_syntax::object::{
    dict::keys, Array, Dict, MaybeRef, Name, ObjRef, Object, Rect as PdfRect, Stream,
};
use hayro::hayro_syntax::page::{Page, Rotation};
use hayro::hayro_syntax::xref::XRef;
use hayro::kurbo::{Affine, Point, Rect};
use std::collections::HashSet;

const INVISIBLE: u32 = 1;
const HIDDEN: u32 = 2;
const NO_ZOOM: u32 = 8;
const NO_ROTATE: u32 = 16;
const NO_VIEW: u32 = 32;

pub(super) struct Annotation<'a> {
    pub dict: Dict<'a>,
    pub rect: Rect,
    pub appearance: Option<Stream<'a>>,
    // A null entry is absent (§7.3.9). A dictionary with no active
    // appearance can intentionally leave this annotation blank.
    pub has_appearance: bool,
    flags: u32,
}

impl Annotation<'_> {
    /// Both flags fix the upper left of the unrotated rectangle. Account
    /// for the magnification of each screen axis independently. At 100%
    /// a point is one pixel, matching FastPdf::render(page, 1.0).
    pub fn transform(&self, base: Affine, unit: f64) -> Affine {
        let fixed = self.flags & NO_ZOOM != 0;
        let upright = self.flags & NO_ROTATE != 0;
        if !fixed && !upright {
            return base;
        }
        let origin = Point::new(self.rect.x0, self.rect.y1);
        let anchor = base * origin;
        let [a, b, c, d, _, _] = base.as_coeffs();
        let (sx, sy) = (a.hypot(c), b.hypot(d));
        let axes = if upright {
            if fixed {
                Affine::scale_non_uniform(unit, -unit)
            } else {
                Affine::scale_non_uniform(sx, -sy)
            }
        } else {
            Affine::scale_non_uniform(unit / sx, unit / sy) * Affine::new([a, b, c, d, 0., 0.])
        };
        Affine::translate(anchor.to_vec2()) * axes * Affine::translate(-origin.to_vec2())
    }

    fn suppressed(&self) -> bool {
        // Invisible only suppresses types unknown to the reader. Hidden
        // and NoView apply to every type and are handled in entries().
        self.flags & INVISIBLE != 0
            && !matches!(
                self.dict.get::<Name<'_>>(keys::SUBTYPE).as_deref(),
                Some(
                    b"Text"
                        | b"Link"
                        | b"FreeText"
                        | b"Line"
                        | b"Square"
                        | b"Circle"
                        | b"Polygon"
                        | b"PolyLine"
                        | b"Highlight"
                        | b"Underline"
                        | b"Squiggly"
                        | b"StrikeOut"
                        | b"Stamp"
                        | b"Caret"
                        | b"Ink"
                        | b"Popup"
                        | b"FileAttachment"
                        | b"Sound"
                        | b"Movie"
                        | b"Widget"
                        | b"Screen"
                        | b"PrinterMark"
                        | b"TrapNet"
                        | b"Watermark"
                        | b"3D"
                        | b"Redact"
                        | b"Projection"
                        | b"RichMedia"
                )
            )
    }
}

/// A widget's normal appearance may be a dictionary of named states.
fn normal<'a>(annot: &Dict<'a>, ap: &Dict<'a>) -> Option<Stream<'a>> {
    match ap.get::<Object<'_>>(keys::N)? {
        Object::Stream(stream) => Some(stream),
        Object::Dict(states) => annot
            .get::<Name<'_>>(keys::AS)
            .and_then(|key| states.get::<Stream<'_>>(key))
            .or_else(|| states.get::<Stream<'_>>(b"Off")),
        _ => None,
    }
}

fn entries<'a>(page: &Page<'a>) -> impl Iterator<Item = Annotation<'a>> + 'a {
    page.raw()
        .get::<Array<'_>>(keys::ANNOTS)
        .into_iter()
        .flat_map(|a| a.raw_iter())
        .filter_map({
            let xref = page.xref();
            move |item| match item {
                MaybeRef::NotRef(object) => object.into_dict(),
                MaybeRef::Ref(id) => xref.get::<Dict<'_>>(id.into()),
            }
        })
        .filter_map(|dict| {
            let mut flags = dict.get::<u32>(keys::F).unwrap_or(0);
            if flags & (HIDDEN | NO_VIEW) != 0 {
                return None;
            }
            let rect = dict.get::<PdfRect>(keys::RECT)?.to_kurbo();
            if dict.get::<Name<'_>>(keys::SUBTYPE).as_deref() == Some(b"Text") {
                flags |= NO_ZOOM | NO_ROTATE;
            }
            let ap = dict.get::<Dict<'_>>(keys::AP);
            Some(Annotation {
                appearance: ap.as_ref().and_then(|a| normal(&dict, a)),
                has_appearance: ap.is_some(),
                dict,
                rect,
                flags,
            })
        })
}

/// The stock interpreter paints all embedded appearances after page
/// content. Interleave generated ones when their order matters and take
/// over placement and visibility where the stock defaults would differ.
pub(crate) fn needs_ordered_appearances(page: &Page<'_>) -> bool {
    let rotated = !matches!(page.rotation(), Rotation::None);
    let mut generated = false;
    entries(page).any(|a| {
        if let Some(stream) = a.appearance.as_ref() {
            generated
                || a.suppressed()
                || a.flags & NO_ZOOM != 0
                || (rotated && a.flags & NO_ROTATE != 0)
                || a.dict.contains_key(keys::OC)
                || stream.dict().contains_key(keys::OC)
                // An appearance may supply different default image colors
                // even when the page has no color spaces of its own.
                || stream.dict().get::<Dict<'_>>(keys::RESOURCES)
                    .is_some_and(|r| r.contains_key(keys::COLORSPACE))
        } else if !a.has_appearance {
            generated |= super::markup::is_markup(&a.dict);
            super::fields::is_variable(&a.dict) || super::markup::has_caption(&a.dict)
        } else {
            false
        }
    })
}

pub(crate) fn has_filtered_appearances(page: &Page<'_>) -> bool {
    entries(page).filter(|a| a.appearance.is_some()).count()
        != super::normal_appearances(page).count()
}

pub(super) fn visible<'a>(page: &Page<'a>) -> impl Iterator<Item = Annotation<'a>> + 'a {
    let xref = page.xref();
    let mut layers = None;
    let mut allows = move |dict: &Dict<'a>| {
        let Some(oc) = dict.get::<Dict<'a>>(keys::OC) else {
            return true;
        };
        layers
            .get_or_insert_with(|| Layers::initial(xref))
            .allows(&oc, dict.get_ref(keys::OC))
    };
    entries(page).filter(move |a| {
        !a.suppressed() && allows(&a.dict) && a.appearance.as_ref().is_none_or(|s| allows(s.dict()))
    })
}

/// §8.11.2.3 /Intent controls whether a group participates at all.
/// It is independent of /AS usage recommendations and the /ON state.
#[derive(Default)]
pub(crate) struct Intent {
    // Keep the two standard names allocation-free. A private name
    // matches only that same name or the configuration wildcard /All.
    standard: u8,
    other: Vec<Vec<u8>>,
}

impl Intent {
    pub const VIEW: Self = Self {
        standard: 1,
        other: Vec::new(),
    };
    const DESIGN: u8 = 2;
    const ALL: u8 = 4;

    pub(crate) fn name(name: &[u8]) -> Self {
        let standard = match name {
            b"View" => return Self::VIEW,
            b"Design" => Self::DESIGN,
            b"All" => Self::ALL,
            _ if name.len() <= 127 => {
                return Self {
                    standard: 0,
                    other: vec![name.to_vec()],
                }
            }
            _ => return Self::default(),
        };
        Self {
            standard,
            other: Vec::new(),
        }
    }

    pub(crate) fn read(
        value: Option<Object<'_>>,
        mut indirect: impl FnMut(ObjRef) -> Option<Self>,
    ) -> Self {
        match value {
            Some(Object::Name(name)) => Self::name(&name),
            Some(Object::Array(array)) => {
                let mut set = Self::default();
                for (i, item) in array.raw_iter().enumerate() {
                    if i >= 16 {
                        return Self::VIEW;
                    }
                    let intent = match item {
                        MaybeRef::NotRef(Object::Name(name)) => Self::name(&name),
                        MaybeRef::Ref(id) => indirect(id).unwrap_or(Self::VIEW),
                        _ => return Self::VIEW,
                    };
                    set.standard |= intent.standard;
                    set.other.extend(intent.other);
                }
                set
            }
            _ => Self::VIEW,
        }
    }

    pub(crate) fn matches(&self, group: Self) -> bool {
        if self.standard & Self::ALL != 0 {
            return group.standard != 0 || !group.other.is_empty();
        }
        self.standard & group.standard != 0
            || self.other.iter().any(|name| group.other.contains(name))
    }

    pub(crate) fn pdf(&self) -> String {
        use std::fmt::Write;
        if self.standard & Self::ALL != 0 {
            return "/All".into();
        }
        if self.standard == Self::VIEW.standard && self.other.is_empty() {
            return "/View".into();
        }
        let mut out = String::from("[");
        if self.standard & Self::VIEW.standard != 0 {
            out.push_str("/View ");
        }
        if self.standard & Self::DESIGN != 0 {
            out.push_str("/Design ");
        }
        for name in &self.other {
            out.push('/');
            for byte in name {
                let _ = write!(out, "#{byte:02X}");
            }
            out.push(' ');
        }
        out.push(']');
        out
    }
}

pub(crate) struct Layers<'a> {
    intent: Intent,
    xref: &'a XRef,
    off: HashSet<ObjRef>,
}

impl<'a> Layers<'a> {
    pub(crate) fn initial(xref: &'a XRef) -> Self {
        let mut layers = Self {
            xref,
            off: HashSet::new(),
            intent: Intent::VIEW,
        };
        let Some(props) = xref
            .get::<Dict<'_>>(xref.root_id())
            .and_then(|catalog| catalog.get::<Dict<'_>>(keys::OCPROPERTIES))
        else {
            return layers;
        };
        let Some(config) = props.get::<Dict<'_>>(keys::D) else {
            return layers;
        };
        layers.intent = layers.intent_of(&config);
        let mut set = |dict: &Dict<'_>, key: &[u8], on| {
            if let Some(array) = dict.get::<Array<'_>>(key) {
                for id in array.raw_iter().filter_map(|item| item.as_obj_ref()) {
                    if on {
                        layers.off.remove(&id);
                    } else {
                        layers.off.insert(id);
                    }
                }
            }
        };
        if config.get::<Name<'_>>(keys::BASE_STATE).as_deref() == Some(b"OFF") {
            set(&props, keys::OCGS, false);
        }
        set(&config, keys::ON, true);
        set(&config, keys::OFF, false);
        layers
    }

    fn intent_of(&self, dict: &Dict<'_>) -> Intent {
        Intent::read(dict.get::<Object<'_>>(b"Intent"), |id| {
            self.xref
                .get::<Name<'_>>(id.into())
                .map(|v| Intent::name(&v))
        })
    }

    fn applies(&self, group: &Dict<'_>) -> bool {
        self.intent.matches(self.intent_of(group))
    }

    fn allows(&self, oc: &Dict<'a>, id: Option<ObjRef>) -> bool {
        if oc.get::<Name<'_>>(keys::TYPE).as_deref() != Some(keys::OCMD) {
            return id.is_none_or(|id| !self.off.contains(&id)) || !self.applies(oc);
        }
        let mut budget = usize::MAX;
        self.by_expression(oc, &mut 16_384)
            .unwrap_or_else(|| self.by_policy(oc, &mut budget).0)
    }

    fn by_expression(&self, oc: &Dict<'a>, left: &mut usize) -> Option<bool> {
        let ve = oc.get::<Array<'_>>(keys::VE)?;
        expression(
            &ve,
            &|id| self.xref.get::<Object<'_>>(id.into()),
            &mut |id, group| {
                Some(if self.applies(group) {
                    Visibility::State(!self.off.contains(&id))
                } else {
                    Visibility::Ignored
                })
            },
            0,
            left,
        )
        .map(Visibility::shown)
    }

    pub(crate) fn needs_policy(&self, oc: &Dict<'a>, left: &mut usize) -> bool {
        if *left == 0 {
            return false;
        }
        match oc.get::<Name<'_>>(keys::TYPE).as_deref() {
            Some(b"OCG") => return !self.applies(oc),
            Some(keys::OCMD) => {}
            _ => return false,
        }
        let mut budget = (*left).min(16_384);
        let before = budget;
        let value = self.by_expression(oc, &mut budget);
        *left -= before - budget;
        let (policy, ignored) = self.by_policy(oc, left);
        ignored || value.is_some_and(|on| on != policy)
    }

    pub(crate) fn differs(&self, id: ObjRef, state: bool) -> bool {
        self.off.contains(&id) == state
    }

    // Return both the screen result and whether we omitted an
    // out-of-scope group that the stock interpreter would count.
    fn by_policy(&self, oc: &Dict<'a>, left: &mut usize) -> (bool, bool) {
        let mut ignored = false;
        let mut any_on = false;
        let mut any_off = false;
        let mut count = |id: ObjRef| {
            if let Some(group) = self.xref.get::<Dict<'_>>(id.into()) {
                if !self.applies(&group) {
                    ignored = true;
                } else if self.off.contains(&id) {
                    any_off = true;
                } else {
                    any_on = true;
                }
            }
        };
        if let Some(list) = oc.get::<Array<'_>>(keys::OCGS) {
            for entry in list.raw_iter() {
                if *left == 0 {
                    break;
                }
                *left -= 1;
                if let Some(id) = entry.as_obj_ref() {
                    count(id);
                }
            }
        } else if let Some(id) = oc.get_ref(keys::OCGS) {
            count(id);
        }
        if !any_on && !any_off {
            return (true, ignored);
        }
        let visible = match oc.get::<Name<'_>>(keys::P).as_deref() {
            Some(b"AllOn") => !any_off,
            Some(b"AnyOff") => any_off,
            Some(b"AllOff") => !any_on,
            _ => any_on,
        };
        (visible, ignored)
    }
}

/// A group with no matching intent does not vote in a visibility
/// expression, including under Not. With no remaining operands, the
/// membership has no effect (§8.11.2.3).
pub(crate) enum Visibility {
    Ignored,
    State(bool),
}

impl Visibility {
    fn shown(self) -> bool {
        !matches!(self, Self::State(false))
    }
}

/// Evaluate ISO 32000-1 §8.11.2.2 for either the document xref or a
/// streaming page's already-collected dependency graph.
pub(crate) fn expression<'a>(
    expr: &Array<'a>,
    resolve: &impl Fn(ObjRef) -> Option<Object<'a>>,
    visible: &mut impl FnMut(ObjRef, &Dict<'a>) -> Option<Visibility>,
    depth: usize,
    left: &mut usize,
) -> Option<Visibility> {
    if depth >= 32 {
        return None;
    }
    let mut items = expr.raw_iter();
    let op = match items.next()? {
        MaybeRef::NotRef(Object::Name(n)) => n,
        MaybeRef::Ref(id) => resolve(id)?.into_name()?,
        _ => return None,
    };
    if !matches!(op.as_ref(), b"Not" | b"And" | b"Or") {
        return None;
    }
    let mut any = false;
    let mut result = None;
    for entry in items {
        if any && op.as_ref() == b"Not" {
            return None;
        }
        any = true;
        *left = left.checked_sub(1)?;
        let state = match entry {
            MaybeRef::NotRef(Object::Array(a)) => {
                expression(&a, resolve, visible, depth + 1, left)?
            }
            MaybeRef::Ref(id) => match resolve(id)? {
                Object::Array(a) => expression(&a, resolve, visible, depth + 1, left)?,
                Object::Dict(group) => visible(id, &group)?,
                _ => return None,
            },
            _ => return None,
        };
        let Visibility::State(state) = state else {
            continue;
        };
        result = Some(match op.as_ref() {
            b"Not" => !state,
            b"And" => result.unwrap_or(true) && state,
            b"Or" => result.unwrap_or(false) || state,
            _ => return None,
        });
    }
    any.then_some(result.map_or(Visibility::Ignored, Visibility::State))
}
