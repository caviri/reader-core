//! Optional content for a static initial screen view (ISO 32000-1 §8.11).
//! The stock interpreter can track group states and membership policies,
//! including nested marked content and XObjects. Give it the effective
//! default states and a policy equivalent to each visibility expression.
//! Suppressing painting in the interpreter preserves text advancement,
//! clipping and other state changes inside hidden marked content.

use super::{dictionary_entries, StreamingPdf};
use crate::pdf::annotations::{expression, Intent, Layers, Visibility};
use hayro::hayro_syntax::object::{
    dict::keys, Array, Dict, FromBytes, MaybeRef, Name, ObjRef, Object, Stream,
};
use hayro::hayro_syntax::page::{Page, Resources};
use std::collections::{HashMap, HashSet};

/// Avoid materialization for ordinary documents and legacy policies.
pub(crate) fn requires_view(page: &Page<'_>) -> bool {
    let xref = page.xref();
    if !xref.has_optional_content_groups() {
        return false;
    }
    let mut scopes = Scopes::default();
    let top = page.resources();
    if top.properties.is_empty()
        && top.x_objects.is_empty()
        && !page.raw().contains_key(keys::ANNOTS)
    {
        // Only private resources can contain optional content here.
        // Ordinary fonts and graphics states need no materialization.
        scopes.private(top);
        if scopes.pending.is_empty() {
            return false;
        }
    } else {
        scopes.pending.push(top.clone());
    }
    let layers = std::cell::LazyCell::new(|| Layers::initial(xref));
    if let Some(rules) = xref
        .get::<Dict<'_>>(xref.root_id())
        .and_then(|c| c.get::<Dict<'_>>(keys::OCPROPERTIES))
        .and_then(|oc| oc.get::<Dict<'_>>(keys::D))
        .and_then(|d| d.get::<Array<'_>>(keys::AS))
    {
        let mut left = 16_384usize;
        for item in rules.raw_iter() {
            if left == 0 {
                break;
            }
            left -= 1;
            let rule = match item {
                MaybeRef::NotRef(Object::Dict(dict)) => dict,
                MaybeRef::Ref(id) => {
                    let Some(dict) = xref.get::<Dict<'_>>(id.into()) else {
                        continue;
                    };
                    dict
                }
                _ => continue,
            };
            if rule.get::<Name<'_>>(b"Event").as_deref() != Some(b"View") {
                continue;
            }
            let Some(categories) = rule.get::<Array<'_>>(b"Category").map(|a| {
                category_flags(&a, |id| {
                    xref.get::<Name<'_>>(id.into()).map(|n| category(&n))
                })
            }) else {
                continue;
            };
            if categories == 0 || categories & EXTERNAL != 0 {
                continue;
            }
            let Some(groups) = rule.get::<Array<'_>>(keys::OCGS) else {
                continue;
            };
            for item in groups.raw_iter() {
                if left == 0 {
                    break;
                }
                left -= 1;
                let Some(id) = item.as_obj_ref() else {
                    continue;
                };
                let Some(usage) = xref
                    .get::<Dict<'_>>(id.into())
                    .and_then(|o| o.get::<Dict<'_>>(b"Usage"))
                else {
                    continue;
                };
                // Dynamic recommendations are resolved once in the
                // projection shared by appearance and text extraction.
                if (categories & ZOOM != 0 && usage.contains_key(b"Zoom"))
                    || (categories & PRINT != 0 && usage.contains_key(b"Print"))
                    || (categories & EXPORT != 0 && usage.contains_key(b"Export"))
                {
                    return true;
                }
                if categories & VIEW == 0 {
                    continue;
                }
                let state = usage
                    .get::<Dict<'_>>(b"View")
                    .and_then(|v| v.get::<Name<'_>>(b"ViewState"));
                if let Some(value) = view_state(state.as_deref()) {
                    if layers.differs(id, value) {
                        return true;
                    }
                }
            }
        }
    }
    let mut operands = 65_536;
    let mut needs_policy = |dict: &Dict<'_>| layers.needs_policy(dict, &mut operands);
    let mut seen = HashSet::new();
    let mut left = 8192usize;
    // A visible annotation's appearance is a Form with a private resource
    // scope. Include nested forms and only the selected normal appearance.
    for stream in crate::pdf::normal_appearances(page) {
        if left == 0 {
            return false;
        }
        left -= 1;
        scopes.add(stream.dict());
    }
    while let Some(res) = scopes.pending.pop() {
        for name in res.properties.keys() {
            if left == 0 {
                return false;
            }
            left -= 1;
            let Some(props) = res.properties.get::<Dict<'_>>(&name) else {
                continue;
            };
            if needs_policy(&props)
                || (res.properties.get_ref(name).is_none()
                    && props.get::<Name<'_>>(keys::TYPE).as_deref() == Some(keys::OCMD))
            {
                return true;
            }
        }
        for name in res.x_objects.keys() {
            if left == 0 {
                return false;
            }
            left -= 1;
            let Some(object) = res.x_objects.get::<Stream<'_>>(name) else {
                continue;
            };
            let dict = object.dict();
            if let Some(id) = dict.obj_id() {
                if !seen.insert(id) {
                    continue;
                }
            }
            if dict
                .get::<Dict<'_>>(keys::OC)
                .is_some_and(|oc| needs_policy(&oc))
            {
                return true;
            }
            scopes.add(dict);
        }
        scopes.private(&res);
    }
    false
}

// §8.11.3.2 also covers patterns and Type 3 glyphs. Soft mask groups
// are Forms reached through an ExtGState rather than /XObject. Visit
// each private dictionary once, even when it aliases an ancestor.
#[derive(Default)]
struct Scopes<'a> {
    pending: Vec<Resources<'a>>,
    seen: HashSet<usize>,
    inspected: usize,
}

impl<'a> Scopes<'a> {
    fn add(&mut self, owner: &Dict<'a>) {
        if let Some(scope) = owner.get::<Dict<'a>>(keys::RESOURCES) {
            if self.seen.insert(scope.data().as_ptr() as usize) {
                self.pending.push(Resources::new(scope));
            }
        }
    }

    fn private(&mut self, res: &Resources<'a>) {
        // Keep a separate limit. Unrelated fonts should not consume
        // the allowance for /Properties and /XObject entries.
        let count = res.patterns.len() + res.ext_g_states.len() + res.fonts.len();
        if count > 8192 - self.inspected {
            return;
        }
        self.inspected += count;
        for name in res.patterns.keys() {
            if let Some(pattern) = res.patterns.get::<Stream<'a>>(&name) {
                self.add(pattern.dict());
            }
        }
        for name in res.fonts.keys() {
            if let Some(font) = res.get_font(&name) {
                self.add(&font);
            }
        }
        for name in res.ext_g_states.keys() {
            let Some(state) = res.get_ext_g_state(&name) else {
                continue;
            };
            if let Some(group) = state
                .get::<Dict<'_>>(keys::SMASK)
                .and_then(|mask| mask.get::<Stream<'a>>(b"G"))
            {
                self.add(group.dict());
            }
            if let Some(font) = state
                .get::<Array<'_>>(keys::FONT)
                .and_then(|a| a.flex_iter().next::<Dict<'a>>())
            {
                self.add(&font);
            }
        }
    }
}

const VIEW: u8 = 1;
const ZOOM: u8 = 2;
const PRINT: u8 = 4;
const EXPORT: u8 = 8;
const EXTERNAL: u8 = 16;

fn category(name: &[u8]) -> u8 {
    match name {
        b"View" => VIEW,
        b"Zoom" => ZOOM,
        b"Print" => PRINT,
        b"Export" => EXPORT,
        _ => EXTERNAL,
    }
}

fn category_flags(array: &Array<'_>, mut resolve: impl FnMut(ObjRef) -> Option<u8>) -> u8 {
    let mut flags = 0;
    for (i, item) in array.raw_iter().enumerate() {
        if i >= 16 {
            return EXTERNAL;
        }
        flags |= match item {
            MaybeRef::NotRef(Object::Name(name)) => category(&name),
            MaybeRef::Ref(id) => resolve(id).unwrap_or(EXTERNAL),
            _ => return EXTERNAL,
        };
    }
    flags
}

#[derive(Clone, Copy)]
pub(super) struct ViewRule {
    categories: u8,
    initial: bool,
}

fn view_state(value: Option<&[u8]>) -> Option<bool> {
    match value? {
        b"ON" => Some(true),
        b"OFF" => Some(false),
        _ => None,
    }
}

impl StreamingPdf {
    /// Collect recommendations for the View event only. A group may
    /// occur in several rules. Its recommendations are conjunctive.
    /// Locale and user-dependent rules keep the configured state.
    pub(super) fn read_view_rules(&mut self, defaults: &[u8]) {
        let Some(bytes) = self.resolved_entry(defaults, keys::AS) else {
            return;
        };
        let Some(rules) = Array::from_bytes(bytes.trim_ascii()) else {
            return;
        };
        let mut requested = HashMap::new();
        let mut left = 16384usize;
        for item in rules.raw_iter() {
            if left == 0 {
                return;
            }
            left -= 1;
            let saved;
            let rule = match item {
                MaybeRef::NotRef(Object::Dict(d)) => d,
                MaybeRef::Ref(id) => {
                    let Ok(raw) = self.read_object(id.obj_number) else {
                        continue;
                    };
                    saved = raw.body;
                    let Some(d) = Dict::from_bytes(saved.trim_ascii()) else {
                        continue;
                    };
                    d
                }
                _ => continue,
            };
            let data = rule.data();
            let Some(event) = self.resolved_entry(data, b"Event") else {
                continue;
            };
            if Name::from_bytes(event.trim_ascii()).as_deref() != Some(b"View") {
                continue;
            }
            let Some(categories) = self.resolved_entry(data, b"Category") else {
                continue;
            };
            let Some(names) = Array::from_bytes(categories.trim_ascii()) else {
                continue;
            };
            let flags = category_flags(&names, |id| {
                let bytes = self.read_object(id.obj_number).ok()?.body;
                Some(category(&Name::from_bytes(bytes.trim_ascii())?))
            });
            let Some(groups) = self.resolved_entry(data, keys::OCGS) else {
                continue;
            };
            let Some(groups) = Array::from_bytes(groups.trim_ascii()) else {
                continue;
            };
            for item in groups.raw_iter() {
                if left == 0 {
                    return;
                }
                left -= 1;
                let Some(id) = item.as_obj_ref() else {
                    continue;
                };
                // Multiple rules for the same group must all recommend ON.
                *requested.entry(id.obj_number).or_insert(0u8) |= flags;
            }
        }
        self.view_groups
            .extend(requested.into_iter().filter_map(|(id, flags)| {
                if flags == 0 || flags & EXTERNAL != 0 {
                    return None;
                }
                let initial = *self.layer_visibility.get(&id)?;
                Some((
                    id,
                    ViewRule {
                        categories: flags,
                        initial,
                    },
                ))
            }));
    }

    pub(super) fn intent(&mut self, dict: &[u8]) -> Intent {
        let Some(raw) = self.resolved_entry(dict, b"Intent") else {
            return Intent::VIEW;
        };
        Intent::read(Object::from_bytes(raw.trim_ascii()), |id| {
            let value = self.read_object(id.obj_number).ok()?;
            Some(Intent::name(&Name::from_bytes(value.body.trim_ascii())?))
        })
    }

    pub(super) fn apply_view(&mut self, id: u32, group: &[u8], ignored: &mut HashSet<u32>) {
        if !self.layer_visibility.contains_key(&id) {
            return;
        }
        let intent = self.intent(group);
        if !self.layer_intent.matches(intent) {
            // A direct reference must not hide content. Memberships
            // must omit the group instead of counting it as on.
            self.layer_visibility.insert(id, true);
            ignored.insert(id);
            return;
        }
        let Some(rule) = self.view_groups.get(&id).copied() else {
            return;
        };
        let value = self.recommendation(group, rule).unwrap_or(rule.initial);
        self.layer_visibility.insert(id, value);
        if rule.categories & ZOOM == 0 {
            self.view_groups.remove(&id);
        }
    }

    fn recommendation(&mut self, group: &[u8], rule: ViewRule) -> Option<bool> {
        let usage = self.resolved_entry(group, b"Usage")?;
        let mut shown = true;
        let mut found = false;
        for (flag, key, state) in [
            (VIEW, b"View".as_slice(), b"ViewState".as_slice()),
            (PRINT, b"Print", b"PrintState"),
            (EXPORT, b"Export", b"ExportState"),
        ] {
            if rule.categories & flag == 0 {
                continue;
            }
            let Some(dict) = self.resolved_entry(&usage, key) else {
                continue;
            };
            let Some(value) = self.resolved_entry(&dict, state) else {
                // PrintState is optional. Its absence cannot switch on
                // a group that was disabled by the configuration.
                if flag == PRINT {
                    shown &= rule.initial;
                    found = true;
                }
                continue;
            };
            shown &= view_state(Name::from_bytes(value.trim_ascii()).as_deref())?;
            found = true;
        }
        if rule.categories & ZOOM != 0 {
            if let Some(range) = self.resolved_entry(&usage, b"Zoom") {
                let mut limit = |key: &[u8], default: f64| -> Option<f64> {
                    let Some(data) = self.resolved_entry(&range, key) else {
                        return Some(default);
                    };
                    if data.trim_ascii() == b"null" {
                        return Some(default);
                    }
                    let n = std::str::from_utf8(data.trim_ascii())
                        .ok()?
                        .parse::<f64>()
                        .ok()?;
                    (n.is_finite() && n >= 0.).then_some(n)
                };
                let low = limit(b"min", 0.)?;
                let high = limit(b"max", f64::INFINITY)?;
                shown &= (low..high).contains(&self.layer_zoom);
                found = true;
            }
        }
        found.then_some(shown)
    }
}

/// Hayro looks up a named /OC property by reference. An optional content
/// group must be indirect, but a membership dictionary in /Properties
/// need only be named (§8.11.3.2). Give inline memberships private IDs in
/// the transient page. All original references have already been checked
/// against the source xref, so IDs starting at its length are unused.
pub(super) struct Memberships {
    ignored: HashSet<u32>,
    first: u32,
    objects: Vec<Vec<u8>>,
    entries: usize,
    operands: usize,
}

impl Memberships {
    pub fn new(xref_len: usize, ignored: HashSet<u32>) -> Self {
        Self {
            ignored,
            first: xref_len as u32,
            objects: Vec::new(),
            entries: 65_536,
            operands: 65_536,
        }
    }

    // Keep the original /P policy but remove non-participating groups.
    // Empty memberships are always visible, including for /AnyOff.
    fn filter_policy<'a>(
        &mut self,
        dict: &Dict<'_>,
        lookup: impl Fn(u32) -> Option<&'a [u8]>,
    ) -> Option<Vec<u8>> {
        if self.ignored.is_empty() {
            return None;
        }
        let list = match dict.get_raw::<Array<'_>>(keys::OCGS)? {
            MaybeRef::NotRef(list) => list,
            MaybeRef::Ref(id) => {
                let raw = lookup(id.obj_number)?;
                let Some(array) = Array::from_bytes(raw.trim_ascii()) else {
                    return self
                        .ignored
                        .contains(&id.obj_number)
                        .then(|| super::strip_dict_key(dict.data(), keys::OCGS));
                };
                array
            }
        };
        let mut changed = false;
        let mut refs = String::from(" /OCGs [");
        for item in list.raw_iter() {
            self.operands = self.operands.checked_sub(1)?;
            let Some(id) = item.as_obj_ref() else {
                continue;
            };
            if self.ignored.contains(&id.obj_number) {
                changed = true;
            } else {
                use std::fmt::Write;
                write!(refs, "{id} ").ok()?;
            }
        }
        if !changed {
            return None;
        }
        refs.push(']');
        let mut body = super::strip_dict_key(dict.data(), keys::OCGS);
        super::inject_before_dict_end(&mut body, refs.as_bytes());
        Some(body)
    }

    pub fn into_objects(self) -> impl Iterator<Item = (u32, Vec<u8>)> {
        (self.first..).zip(self.objects)
    }

    /// Visit dictionary values only. Neither strings nor stream bytes are
    /// scanned as syntax. Bound work across the whole extracted page.
    pub fn normalize<'a>(
        &mut self,
        body: &[u8],
        groups: &HashMap<u32, bool>,
        lookup: impl Fn(u32) -> Option<&'a [u8]> + Copy,
        remaining: &mut usize,
    ) -> Option<Vec<u8>> {
        let body = body.trim_ascii();
        if groups.is_empty()
            || body.len() > 4 << 20
            || !body.starts_with(b"<<")
            || (!body.contains(&b'#')
                && memchr::memmem::find(body, b"OCMD").is_none()
                && memchr::memmem::find(body, b"/VE").is_none()
                && memchr::memmem::find(body, b"/OCGs").is_none())
        {
            return None;
        }
        let mut pending = vec![(body, 0, 0)];
        let mut edits = Vec::new();
        let mut extra = 0usize;
        let mut added = Vec::new();
        while let Some((bytes, offset, depth)) = pending.pop() {
            self.entries = self.entries.checked_sub(1)?;
            let dict = Dict::from_bytes(bytes)?;
            let kind = dict.get::<Name<'_>>(keys::TYPE).or_else(|| {
                Name::from_bytes(lookup(dict.get_ref(keys::TYPE)?.obj_number)?.trim_ascii())
            });
            if kind.as_deref() == Some(keys::OCMD) {
                let compat =
                    legacy_policy(&dict, groups, &self.ignored, lookup, &mut self.operands)
                        .or_else(|| self.filter_policy(&dict, lookup));
                if depth == 0 {
                    let updated = compat?;
                    *remaining =
                        remaining.checked_sub(updated.len().saturating_sub(bytes.len()))?;
                    return Some(updated);
                }
                let count = self.objects.len() + added.len();
                if count >= 8192 {
                    return None;
                }
                let id = self.first.checked_add(count as u32)?;
                let reference = format!("{id} 0 R");
                extra += 64
                    + reference.len()
                    + compat
                        .as_ref()
                        .map_or(0, |v| v.len().saturating_sub(bytes.len()));
                if extra > *remaining {
                    return None;
                }
                added.push(compat.unwrap_or_else(|| bytes.to_vec()));
                edits.push((offset, offset + bytes.len(), reference));
            } else if depth < 16 {
                for (_, _, start, end) in dictionary_entries(bytes) {
                    self.entries = self.entries.checked_sub(1)?;
                    let value = &bytes[start..end];
                    if value.starts_with(b"<<") {
                        pending.push((value, offset + start, depth + 1));
                    }
                }
            }
        }
        if edits.is_empty() {
            return None;
        }
        edits.sort_unstable_by_key(|e| e.0);
        let mut out = Vec::with_capacity(body.len());
        let mut pos = 0;
        for (start, end, reference) in edits {
            out.extend_from_slice(body.get(pos..start)?);
            out.extend_from_slice(reference.as_bytes());
            pos = end;
        }
        out.extend_from_slice(&body[pos..]);
        self.objects.extend(added);
        *remaining -= extra;
        Some(out)
    }
}

/// Supply the compatibility policy described in §8.11.2.2, Note 2.
/// For a fixed view a single expression operand suffices. Equal visibility
/// maps to AnyOn and its complement to AnyOff, even with all groups on.
fn legacy_policy<'a>(
    dict: &Dict<'_>,
    groups: &HashMap<u32, bool>,
    ignored: &HashSet<u32>,
    lookup: impl Fn(u32) -> Option<&'a [u8]>,
    left: &mut usize,
) -> Option<Vec<u8>> {
    if *left == 0 {
        return None;
    }
    let resolve = |id: ObjRef| Object::from_bytes(lookup(id.obj_number)?.trim_ascii());
    let array = match dict.get_raw::<Array<'_>>(keys::VE)? {
        MaybeRef::NotRef(a) => a,
        MaybeRef::Ref(id) => resolve(id)?.into_array()?,
    };
    let mut first = None;
    let mut state = |id: ObjRef, _: &Dict<'_>| {
        if ignored.contains(&id.obj_number) {
            return Some(Visibility::Ignored);
        }
        let value = *groups.get(&id.obj_number)?;
        first.get_or_insert((id, value));
        Some(Visibility::State(value))
    };
    let mut remaining = (*left).min(16384);
    let before = remaining;
    let shown = expression(&array, &resolve, &mut state, 0, &mut remaining);
    *left -= before - remaining;
    let mut compat = if let Visibility::State(shown) = shown? {
        let (id, value) = first?;
        let policy = if shown == value { "AnyOn" } else { "AnyOff" };
        format!("<< /Type /OCMD /OCGs [{id}] /P /{policy}").into_bytes()
    } else {
        b"<< /Type /OCMD /OCGs []".to_vec()
    };
    // Keep any additional marked-content properties, e.g. /ActualText.
    for (key, start, _, end) in dictionary_entries(dict.data()) {
        if !matches!(key.as_ref(), b"Type" | b"OCGs" | b"P" | b"VE") {
            compat.push(b' ');
            compat.extend_from_slice(&dict.data()[start..end]);
        }
    }
    compat.extend_from_slice(b" >>");
    Some(compat)
}
