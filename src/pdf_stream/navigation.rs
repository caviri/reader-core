//! Document version (§§7.5.2, 7.5.6 and 7.7.2) and the page-label
//! number tree (§§7.9.7 and 12.4.2). Read ranges lazily and retain the
//! range starts, never a label per physical page.

use super::{ObjectRef, StreamingPdf};
use crate::{FastPdf, ReaderError, Result};
use hayro::hayro_syntax::{
    object::{dict::keys, Dict, FromBytes, MaybeRef, Name, Object},
    xref::XRef,
};
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};

const MAX_LABEL_BYTES: usize = 4096;
const PREFIX_WINDOW: usize = 64 << 10;

fn version(raw: &[u8]) -> Option<&'static str> {
    [
        "1.0", "1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "1.7", "2.0",
    ]
    .into_iter()
    .find(|s| s.as_bytes() == raw)
}

fn header(bytes: &[u8]) -> Option<&'static str> {
    let bytes = &bytes[..bytes.len().min(PREFIX_WINDOW)];
    let pos = memchr::memmem::find(bytes, b"%PDF-")? + 5;
    let raw = bytes.get(pos..pos + 3)?;
    bytes.get(pos + 3).filter(|b| b.is_ascii_whitespace())?;
    version(raw)
}

pub(crate) struct Labels(BTreeMap<usize, Range>);

struct Range {
    style: u8,
    first: u32,
    prefix: String,
}

impl Range {
    fn label(&self, offset: usize) -> Option<String> {
        let mut result = self.prefix.clone();
        if self.style == 0 {
            return Some(result);
        }
        let mut n = self.first.checked_add(u32::try_from(offset).ok()?)?;
        let left = MAX_LABEL_BYTES.checked_sub(result.len())?;
        match self.style {
            b'D' => result.push_str(&n.to_string()),
            b'A' | b'a' => {
                // A ... Z, AA, BB ... ZZ, AAA. This is not base 26.
                let c = char::from(self.style + ((n - 1) % 26) as u8);
                let count = n.div_ceil(26) as usize;
                if count > left {
                    return None;
                }
                result.extend(std::iter::repeat_n(c, count));
            }
            b'R' | b'r' => {
                if n / 1000 > left as u32 {
                    return None;
                }
                let start = result.len();
                for (value, digits) in [
                    (1000, "M"),
                    (900, "CM"),
                    (500, "D"),
                    (400, "CD"),
                    (100, "C"),
                    (90, "XC"),
                    (50, "L"),
                    (40, "XL"),
                    (10, "X"),
                    (9, "IX"),
                    (5, "V"),
                    (4, "IV"),
                    (1, "I"),
                ] {
                    while n >= value {
                        result.push_str(digits);
                        n -= value;
                    }
                }
                if self.style == b'r' {
                    result[start..].make_ascii_lowercase();
                }
            }
            _ => return None,
        }
        (result.len() <= MAX_LABEL_BYTES).then_some(result)
    }
}

impl Labels {
    fn at(&self, index: usize) -> String {
        self.0
            .range(..=index)
            .next_back()
            .and_then(|(first, range)| range.label(index - first))
            .unwrap_or_else(|| (index + 1).to_string())
    }
}

enum Source<'a> {
    Memory(&'a XRef),
    File(&'a mut StreamingPdf),
}

struct Tree<'a> {
    source: Source<'a>,
    labels: Labels,
    objects: usize,
    bytes: usize,
    values: usize,
}

impl<'a> Tree<'a> {
    fn read(source: Source<'a>, catalog: &Dict<'_>) -> Labels {
        let mut tree = Self {
            source,
            labels: Labels(BTreeMap::new()),
            objects: 16384,
            bytes: 16 << 20,
            values: 400_000,
        };
        let valid = catalog
            .get_raw(keys::PAGE_LABELS)
            .and_then(|value| tree.node(value, 0));
        if valid.is_none() || !tree.labels.0.contains_key(&0) {
            // A partial number tree could continue the wrong section.
            tree.labels.0.clear();
        }
        tree.labels
    }

    /// Invoke the visitor while an indirect value is alive. The streaming
    /// reader can release each object immediately after its subtree.
    fn value<T>(
        &mut self,
        v: MaybeRef<Object<'_>>,
        visit: impl FnOnce(&mut Self, Object<'_>) -> Option<T>,
    ) -> Option<T> {
        self.values = self.values.checked_sub(1)?;
        let id = match v {
            MaybeRef::NotRef(obj) => return visit(self, obj),
            MaybeRef::Ref(id) => id,
        };
        self.objects = self.objects.checked_sub(1)?;
        match &mut self.source {
            Source::Memory(xref) => {
                let xref = *xref;
                let obj = xref.get::<Object<'_>>(id.into())?;
                let cost = match &obj {
                    Object::Dict(d) => d.data().len(),
                    Object::Array(a) => a.data().len(),
                    Object::String(s) => s.len(),
                    Object::Stream(_) => return None,
                    _ => 0,
                };
                self.bytes = self.bytes.checked_sub(cost)?;
                visit(self, obj)
            }
            Source::File(pdf) => {
                let number = ObjectRef {
                    id: id.obj_number,
                    generation: id.gen_number.try_into().ok()?,
                }
                .resolve(&pdf.xref)?;
                let raw = pdf.read_object(number).ok()?;
                if raw.stream_len.is_some() {
                    return None;
                }
                self.bytes = self.bytes.checked_sub(raw.body.len())?;
                visit(self, Object::from_bytes(raw.body.trim_ascii())?)
            }
        }
    }

    fn node(&mut self, value: MaybeRef<Object<'_>>, depth: u8) -> Option<()> {
        if depth >= 32 {
            return None;
        }
        self.value(value, |tree, obj| {
            let node = obj.into_dict()?;
            if let Some(nums) = node.get_raw(keys::NUMS) {
                tree.value(nums, |tree, arr| {
                    let nums = arr.into_array()?;
                    let mut pairs = nums.raw_iter();
                    while let Some(index) = pairs.next() {
                        let index = tree.value(index, |_, n| u32::try_from(n).ok())? as usize;
                        let label =
                            tree.value(pairs.next()?, |tree, v| tree.range(&v.into_dict()?))?;
                        tree.labels.0.insert(index, label);
                    }
                    Some(())
                })
            } else {
                tree.value(node.get_raw(keys::KIDS)?, |tree, arr| {
                    for child in arr.into_array()?.raw_iter() {
                        tree.node(child, depth + 1)?;
                    }
                    Some(())
                })
            }
        })
    }

    fn range(&mut self, d: &Dict<'_>) -> Option<Range> {
        let style = if let Some(raw) = d.get_raw(keys::S) {
            self.value(raw, |_, obj| match obj {
                Object::Name(n) if matches!(n.as_ref(), b"A" | b"a" | b"D" | b"R" | b"r") => {
                    Some(n[0])
                }
                Object::Null(_) => Some(0),
                _ => None,
            })?
        } else {
            0
        };
        let prefix = if let Some(raw) = d.get_raw(keys::P) {
            self.value(raw, |_, obj| match obj {
                Object::String(s) if s.len() <= MAX_LABEL_BYTES => crate::pdf::text_string(&s),
                Object::Null(_) => Some(String::new()),
                _ => None,
            })?
        } else {
            String::new()
        };
        if prefix.len() > MAX_LABEL_BYTES {
            return None;
        }
        self.bytes = self.bytes.checked_sub(prefix.len())?;
        let first = if let Some(raw) = d.get_raw(b"St") {
            self.value(raw, |_, n| match n {
                Object::Null(_) => Some(1),
                _ => u32::try_from(n).ok().filter(|n| *n > 0),
            })?
        } else {
            1
        };
        Some(Range {
            style,
            first,
            prefix,
        })
    }
}

fn check(index: usize, total: usize) -> Result<()> {
    if index >= total {
        return Err(ReaderError::PageOutOfRange {
            requested: index,
            total,
        });
    }
    Ok(())
}

impl FastPdf {
    /// Display label for a zero-based page. See [crate::EngineDoc::page_label].
    pub fn page_label(&self, index: usize) -> Result<String> {
        check(index, self.page_count())?;
        let labels = self.labels.get_or_init(|| {
            let xref = self.pdf().xref();
            match xref.get::<Dict<'_>>(xref.root_id()) {
                Some(catalog) => Tree::read(Source::Memory(xref), &catalog),
                None => Labels(BTreeMap::new()),
            }
        });
        Ok(labels.at(index))
    }

    /// Effective declared version in the header and the active catalog.
    pub fn pdf_version(&self) -> Option<&'static str> {
        let xref = self.pdf().xref();
        let catalog = xref
            .get::<Dict<'_>>(xref.root_id())
            .and_then(|d| d.get::<Name<'_>>(keys::VERSION))
            .and_then(|name| version(&name));
        header(self.pdf().data().as_ref()).max(catalog)
    }
}

impl StreamingPdf {
    /// Display label for a zero-based page. See [crate::EngineDoc::page_label].
    pub fn page_label(&mut self, index: usize) -> Result<String> {
        check(index, self.page_count())?;
        if self.labels.is_none() {
            let root = self.read_object(self.catalog_id)?;
            let catalog = Dict::from_bytes(root.body.trim_ascii()).unwrap_or_default();
            self.labels = Some(Tree::read(Source::File(self), &catalog));
        }
        Ok(self.labels.as_ref().unwrap().at(index))
    }

    /// Effective declared version in the header and the active catalog.
    pub fn pdf_version(&mut self) -> Option<&'static str> {
        let mut data = vec![0; self.file_len.min(PREFIX_WINDOW as u64) as usize];
        self.file.seek(SeekFrom::Start(0)).ok()?;
        self.file.read_exact(&mut data).ok()?;
        let root = self.read_object(self.catalog_id).ok()?;
        let catalog = self
            .resolved_entry(&root.body, keys::VERSION)
            .and_then(|raw| version(&Name::from_bytes(raw.trim_ascii())?));
        header(&data).max(catalog)
    }
}

#[cfg(test)]
mod tests;
