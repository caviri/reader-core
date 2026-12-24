//! The page's StructParents key selects one array in the document
//! parent tree (ISO 32000-1 §14.7.4.4). Array indices are local MCIDs.

use hayro::hayro_syntax::object::{
    dict::keys, Array, Dict, MaybeRef, Name, Number, ObjRef, Object, Stream, String as PdfString,
};
use hayro::hayro_syntax::page::Page;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};

use super::{text_string, MAX_GLYPHS, MAX_TEXT_BYTES};

// The syntax reader's generic integer conversion truncates real numbers.
// A fractional value cannot identify an existing marked-content sequence.
fn index(number: Number) -> Option<u32> {
    let id = i32::try_from(number.as_i64()).ok()?;
    (id >= 0 && number == Number::from_i32(id)).then_some(id as u32)
}

fn parent_array<'a>(page: &Page<'a>) -> Option<Array<'a>> {
    let key = index(page.raw().get::<Number>(keys::STRUCT_PARENTS)?)?;
    let root = page.xref().get::<Dict<'_>>(page.xref().root_id())?;
    let structure = root.get::<Dict<'_>>(keys::STRUCT_TREE_ROOT)?;
    let mut node = structure.get::<Dict<'_>>(keys::PARENT_TREE)?;
    // Number-tree children have disjoint Limits. Descend a single path
    // and stop on malformed deep or cyclic trees.
    for _ in 0..32 {
        if let Some(pairs) = node.get::<Array<'_>>(keys::NUMS) {
            let mut pairs = pairs.flex_iter();
            for _ in 0..MAX_GLYPHS {
                let number = index(pairs.next::<Number>()?)?;
                let value = pairs.next::<Object<'_>>()?;
                if number == key {
                    return value.into_array();
                }
                if number > key {
                    break;
                }
            }
            return None;
        }
        node = node
            .get::<Array<'_>>(keys::KIDS)?
            .filter_iter::<Dict<'_>>()
            .take(MAX_GLYPHS)
            .find(|child| {
                child
                    .get::<[u32; 2]>(keys::LIMITS)
                    .is_some_and(|[lo, hi]| lo <= key && key <= hi)
            })?;
    }
    None
}

/// The graphics interpreter enters a Form without issuing a special
/// event. An inline property and an unescaped tag borrow bytes from the
/// content stream currently being interpreted. Named property values
/// instead borrow their resource dictionary. Use the tag in that case.
/// All recorded ranges stay alive until interpretation ends. No pointer
/// is dereferenced, and an unknown range never inherits a page MCID.
#[derive(Default)]
pub(super) struct Replacements {
    scopes: BTreeMap<usize, (usize, HashMap<u32, Label>)>,
    groups: Vec<Group>,
    active: Option<Active>,
    bytes: usize,
    entries: usize,
    children: usize,
}

enum Label {
    Single(String),
    Part { group: usize, index: usize },
}

// Defer a multi-item substitution until all occurrences on the page are
// known. A repeated MCID must also invalidate an already completed group.
pub(super) struct Group {
    pub text: String,
    pub range: std::ops::Range<usize>,
    count: usize,
    // None means the observed sequence was ambiguous or incomplete.
    next: Option<usize>,
}

struct Active {
    group: usize,
    first: usize,
    open: bool,
    nested: usize,
}

impl Replacements {
    fn get(&self, tag: &[u8], properties: &Dict<'_>) -> Option<&Label> {
        let id = index(properties.get::<Number>(keys::MCID)?)?;
        for input in [tag, properties.data()] {
            let at = input.as_ptr() as usize;
            if let Some((_, (end, labels))) = self.scopes.range(..=at).next_back() {
                if !input.is_empty() && at < *end {
                    return labels.get(&id);
                }
            }
        }
        None
    }

    pub fn cancel(&mut self) {
        if let Some(a) = self.active.take() {
            self.groups[a.group].next = None;
        }
    }

    pub fn begin(
        &mut self,
        tag: &[u8],
        props: Option<&Dict<'_>>,
        first: usize,
        blocked: bool,
        left: usize,
    ) -> Option<String> {
        // Plain inner markup changes neither ownership nor reading order.
        // Inline replacements and optional content must be observed separately.
        if let Some(active) = self.active.as_mut() {
            if active.open
                && !blocked
                && tag != b"OC"
                && !props.is_some_and(|p| p.contains_key(keys::MCID) || p.contains_key(b"OC"))
            {
                active.nested += 1;
                return None;
            }
        }
        let (group, index) = match props.and_then(|p| self.get(tag, p)) {
            Some(Label::Part { group, index }) => (*group, *index),
            other => {
                let one = match other {
                    Some(Label::Single(s)) if !blocked && s.len() <= left => Some(s.clone()),
                    _ => None,
                };
                self.cancel();
                return one;
            }
        };
        let nested = self.active.as_ref().is_some_and(|a| a.open);
        if self
            .active
            .as_ref()
            .is_some_and(|a| a.open || a.group != group)
        {
            self.cancel();
        }
        let g = &mut self.groups[group];
        if blocked || nested || g.next != Some(index) || (index != 0 && self.active.is_none()) {
            g.next = None;
            self.active = None;
            return None;
        }
        if index == 0 {
            g.range.start = first;
        }
        self.active = Some(Active {
            group,
            first,
            open: true,
            nested: 0,
        });
        None
    }

    pub fn end(&mut self, end: usize) {
        let Some(a) = &mut self.active else { return };
        if a.nested != 0 {
            a.nested -= 1;
            return;
        }
        if !a.open || a.first >= end {
            self.cancel();
            return;
        }
        let g = &mut self.groups[a.group];
        g.next = g.next.map(|n| n + 1);
        if g.next == Some(g.count) {
            g.range.end = end;
            self.active = None;
        } else {
            a.open = false;
        }
    }

    pub fn showing(&mut self, visible: bool) -> bool {
        if !visible || self.active.as_ref().is_some_and(|a| !a.open) {
            self.cancel();
        }
        self.active.is_some()
    }

    pub fn complete(mut self) -> Vec<Group> {
        // Work backwards so an empty owner can transfer its advance to
        // the last original glyph of the preceding owner before it merges.
        self.groups.retain(|g| g.next == Some(g.count));
        self.groups
            .sort_unstable_by_key(|g| std::cmp::Reverse(g.range.start));
        self.groups
    }

    fn record(&mut self, span: &[u8], ids: &[u32], text: PdfString<'_>) {
        let left = MAX_TEXT_BYTES.saturating_sub(self.bytes);
        if span.is_empty() || text.len() > left {
            return;
        }
        let Some(value) = text_string(&text) else {
            return;
        };
        let cost = value.len().max(text.len());
        if cost > left {
            return;
        }
        self.bytes += cost;
        let start = span.as_ptr() as usize;
        let labels = &mut self
            .scopes
            .entry(start)
            .or_insert_with(|| (start + span.len(), HashMap::new()))
            .1;
        if let [id] = ids {
            labels.insert(*id, Label::Single(value));
        } else {
            let group = self.groups.len();
            self.groups.push(Group {
                text: value,
                range: 0..0,
                count: ids.len(),
                next: Some(0),
            });
            for (index, &id) in ids.iter().enumerate() {
                labels.insert(id, Label::Part { group, index });
            }
        }
    }

    fn collect(
        &mut self,
        page: &Page<'_>,
        parents: &Array<'_>,
        page_span: Option<&[u8]>,
        form_key: Option<u32>,
    ) {
        let left = MAX_GLYPHS - self.entries;
        let mut counts = HashMap::new();
        let parents_by_id: Vec<_> = parents
            .raw_iter()
            .take(left)
            .map(|o| {
                let r = o.as_obj_ref()?;
                *counts.entry(r).or_insert(0usize) += 1;
                Some(r)
            })
            .collect();
        self.entries += parents_by_id.len();
        for (index, item) in parents.raw_iter().take(left).enumerate() {
            if self.children >= MAX_GLYPHS {
                break;
            }
            let reference = item.as_obj_ref();
            let (owner, count) = match item {
                MaybeRef::NotRef(obj) => (obj.into_dict(), 1),
                MaybeRef::Ref(id) => {
                    let Some(count) = counts.remove(&id) else {
                        continue;
                    };
                    (page.xref().get::<Dict<'_>>(id.into()), count)
                }
            };
            let Some(owner) = owner else { continue };
            if owner.contains_key(keys::TYPE)
                && owner.get::<Name<'_>>(keys::TYPE).as_deref() != Some(b"StructElem")
            {
                continue;
            }
            let Some(text) = owner.get::<PdfString<'_>>(keys::ACTUAL_TEXT) else {
                continue;
            };
            let Some((span, ids)) = self.kids(page, &owner, page_span, form_key) else {
                continue;
            };
            // Every child must point back to this exact owner, once.
            if count != ids.len()
                || ids.iter().copied().min() != Some(index as u32)
                || (count > 1
                    && !ids
                        .iter()
                        .all(|&i| parents_by_id.get(i as usize) == Some(&reference)))
            {
                continue;
            }
            self.record(span, &ids, text);
        }
    }

    fn kids<'a>(
        &mut self,
        page: &Page<'a>,
        owner: &Dict<'a>,
        page_span: Option<&'a [u8]>,
        form_key: Option<u32>,
    ) -> Option<(&'a [u8], Vec<u32>)> {
        let mut ids = Vec::new();
        let mut span = page_span;
        let mut seen = HashSet::new();
        let current = page.raw().obj_id().map(ObjRef::from);
        let mut explicit = true;
        let mut add = |kid: Object<'a>| -> Option<()> {
            self.children += 1;
            if self.children > MAX_GLYPHS {
                return None;
            }
            let mut pg = owner;
            let id = match &kid {
                Object::Number(n) if page_span.is_some() => index(*n)?,
                Object::Dict(d) => {
                    explicit &= d.contains_key(keys::TYPE);
                    if d.contains_key(keys::TYPE)
                        && d.get::<Name<'_>>(keys::TYPE).as_deref() != Some(b"MCR")
                    {
                        return None;
                    }
                    if d.contains_key(b"Pg") {
                        pg = d;
                    }
                    if let Some(key) = form_key {
                        let stream = d.get::<Stream<'_>>(b"Stm")?;
                        if stream.dict().get::<u32>(keys::STRUCT_PARENTS) != Some(key)
                            || !stream.filters().is_empty()
                        {
                            return None;
                        }
                        let Cow::Borrowed(bytes) = stream.raw_data() else {
                            return None;
                        };
                        if span.is_some_and(|old| !std::ptr::eq(old, bytes)) {
                            return None;
                        }
                        span = Some(bytes);
                    } else if d.contains_key(b"Stm") {
                        return None;
                    }
                    index(d.get::<Number>(keys::MCID)?)?
                }
                _ => return None,
            };
            explicit &= pg.contains_key(b"Pg");
            if pg.contains_key(b"Pg") && Some(pg.get_ref(b"Pg")?) != current {
                return None;
            }
            if id as usize >= MAX_GLYPHS || !seen.insert(id) {
                return None;
            }
            ids.push(id);
            Some(())
        };
        match owner.get::<Object<'_>>(keys::K)? {
            Object::Array(a) => {
                for raw in a.raw_iter() {
                    let kid = match raw {
                        MaybeRef::NotRef(obj) => obj,
                        MaybeRef::Ref(id) => page.xref().get::<Object<'_>>(id.into())?,
                    };
                    add(kid)?;
                }
            }
            kid => add(kid)?,
        }
        if ids.len() > 1 && !explicit {
            return None;
        }
        Some((span?, ids))
    }
}

pub(super) fn replacements(page: &Page<'_>, bytes: &[u8], projected: bool) -> Replacements {
    let mut out = Replacements::default();
    if let Some(parents) = parent_array(page) {
        out.collect(page, &parents, Some(bytes), None);
    }
    if projected {
        // The projected number tree is flat and contains only the few
        // marked streams on this page. Never scan an original tree here.
        let xref = page.xref();
        let nums = xref
            .get::<Dict<'_>>(xref.root_id())
            .and_then(|d| d.get::<Dict<'_>>(keys::STRUCT_TREE_ROOT))
            .and_then(|d| d.get::<Dict<'_>>(keys::PARENT_TREE))
            .and_then(|d| d.get::<Array<'_>>(keys::NUMS));
        if let Some(nums) = nums {
            let mut iter = nums.flex_iter();
            let parent = page.raw().get::<u32>(keys::STRUCT_PARENTS);
            while let (Some(k), Some(owners)) = (iter.next::<u32>(), iter.next::<Array<'_>>()) {
                if Some(k) != parent {
                    out.collect(page, &owners, None, Some(k));
                }
            }
        }
    }
    out
}
