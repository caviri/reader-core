//! Project the ActualText owners reachable from the
//! selected page (ISO 32000-1 §§14.7.4.4, 14.9.4). Following the ordinary
//! /P, /Pg and /K links would pull in unrelated pages and their content.

use super::{
    extract_dict_name, extract_dict_value_bytes, parse_plain_int, parse_reference, skip_pdf_value,
    skip_ws, StreamingPdf,
};
use hayro::hayro_syntax::object::{FromBytes, String as PdfString};
use std::collections::{BTreeMap, HashMap};
use std::io::Write;

fn items(data: &[u8]) -> impl Iterator<Item = &[u8]> {
    let mut rest = data.trim_ascii().strip_prefix(b"[").unwrap_or_default();
    std::iter::from_fn(move || {
        rest = rest.get(skip_ws(rest, 0)..)?;
        if rest.first()? == &b']' {
            return None;
        }
        let end = skip_pdf_value(rest, 0);
        if end == 0 {
            return None;
        }
        let (value, next) = rest.split_at(end);
        rest = next;
        Some(value)
    })
}

pub(super) struct Catalog {
    pub entry: Vec<u8>,
    pub owners: Vec<Vec<u8>>,
}

struct Tree<'a> {
    pdf: &'a mut StreamingPdf,
    page: u32,
    first_owner: u32,
    owners: Vec<Vec<u8>>,
    remaining: usize,
    reads: usize,
    bytes: usize,
    entries: usize,
}

impl Tree<'_> {
    fn value(&mut self, raw: &[u8]) -> Option<Vec<u8>> {
        if self.bytes == 0 {
            return None;
        }
        let data = if let Some(reference) = parse_reference(raw) {
            let id = reference.resolve(&self.pdf.xref)?;
            self.reads = self.reads.checked_sub(1)?;
            self.pdf.read_object(id).ok()?.body
        } else {
            raw.to_vec()
        };
        if data.len() > self.bytes {
            self.bytes = 0;
            return None;
        }
        self.bytes -= data.len();
        Some(data)
    }

    fn get(&mut self, dict: &[u8], key: &[u8]) -> Option<Vec<u8>> {
        self.value(&extract_dict_value_bytes(dict, key)?)
    }

    fn number(&mut self, dict: &[u8], key: &[u8]) -> Option<u32> {
        u32::try_from(parse_plain_int(&self.get(dict, key)?)?).ok()
    }

    // Number tree limits let us visit just the branches for these scoped
    // IDs. A corrupt cycle or overly wide node cannot trigger a full walk.
    fn visit(
        &mut self,
        node: &[u8],
        wanted: &BTreeMap<u32, Option<(u32, u32)>>,
        out: &mut BTreeMap<u32, Vec<u8>>,
        depth: u32,
    ) -> Option<()> {
        if depth >= 32 || self.entries == 0 || out.len() == wanted.len() {
            return None;
        }
        if let Some(nums) = self.get(node, b"Nums") {
            let mut entries = items(&nums);
            while let Some(key) = entries.next() {
                self.entries = self.entries.checked_sub(1)?;
                if out.len() == wanted.len() {
                    break;
                }
                let raw = entries.next()?;
                let key = u32::try_from(parse_plain_int(key)?).ok()?;
                if let Some(&scope) = wanted.get(&key) {
                    if let Some(owners) = self.value(raw).and_then(|data| self.owners(&data, scope))
                    {
                        out.insert(key, owners);
                    }
                }
            }
            return Some(());
        }
        let kids = self.get(node, b"Kids")?;
        for child in items(&kids) {
            if out.len() == wanted.len() {
                break;
            }
            self.entries = self.entries.checked_sub(1)?;
            let node = self.value(child)?;
            let limits = self.get(&node, b"Limits")?;
            let mut range = items(&limits);
            let lo = u32::try_from(parse_plain_int(range.next()?)?).ok()?;
            let hi = u32::try_from(parse_plain_int(range.next()?)?).ok()?;
            if lo <= hi && wanted.range(lo..=hi).next().is_some() {
                self.visit(&node, wanted, out, depth + 1);
            }
        }
        Some(())
    }

    fn reference(&self, raw: &[u8]) -> Option<u32> {
        parse_reference(raw)?.resolve(&self.pdf.xref)
    }

    fn owners(&mut self, data: &[u8], scope: Option<(u32, u32)>) -> Option<Vec<u8>> {
        // Keep the original parent slots, including holes. Preserve shared
        // ownership with one indirect dictionary per source and scope, even
        // when the page is projected again for a Form clipping operation.
        let mut known = HashMap::new();
        let mut entries = Vec::new();
        let mut next = 0;
        for (index, item) in items(data).enumerate() {
            self.entries = self.entries.checked_sub(1)?;
            if item == b"null" {
                continue;
            }
            let target = if let Some(source) = self.reference(item) {
                *known
                    .entry(source)
                    .or_insert_with(|| self.owner(item, scope))
            } else {
                self.owner(item, scope)
            };
            let Some(target) = target else { continue };
            for _ in next..index {
                entries.extend_from_slice(b"null ");
            }
            next = index + 1;
            write!(entries, "{target} 0 R ").ok()?;
        }
        (!entries.is_empty()).then_some(entries)
    }

    fn owner(&mut self, item: &[u8], scope: Option<(u32, u32)>) -> Option<u32> {
        let owner = self.value(item)?;
        if super::find_top_level_dict_entry(&owner, b"Type").is_some()
            && extract_dict_name(&owner, b"Type").as_deref() != Some(b"StructElem")
        {
            return None;
        }
        let text = self.get(&owner, b"ActualText")?;
        let raw = text.trim_ascii();
        if !(raw.starts_with(b"(") || (raw.starts_with(b"<") && !raw.starts_with(b"<<")))
            || skip_pdf_value(raw, 0) != raw.len()
        {
            return None;
        }
        let default_page = extract_dict_value_bytes(&owner, b"Pg");
        let mut ids = Vec::new();
        let mut explicit = true;
        let mut add = |this: &mut Self, kid: &[u8]| -> Option<()> {
            this.entries = this.entries.checked_sub(1)?;
            let mut page = None;
            let id = if kid.starts_with(b"<<") {
                let typed = super::find_top_level_dict_entry(kid, b"Type").is_some();
                explicit &= typed;
                if typed && extract_dict_name(kid, b"Type").as_deref() != Some(b"MCR") {
                    return None;
                }
                page = extract_dict_value_bytes(kid, b"Pg");
                match (extract_dict_value_bytes(kid, b"Stm"), scope) {
                    (None, None) => {}
                    (Some(raw), Some((source, _))) if this.reference(&raw) == Some(source) => {}
                    _ => return None,
                }
                this.number(kid, b"MCID")?
            } else if scope.is_none() {
                u32::try_from(parse_plain_int(kid)?).ok()?
            } else {
                return None;
            };
            if let Some(pg) = page.as_ref().or(default_page.as_ref()) {
                if this.reference(pg) != Some(this.page) {
                    return None;
                }
            } else {
                explicit = false;
            }
            ids.push(id);
            Some(())
        };
        let kids = self.get(&owner, b"K")?;
        if kids.starts_with(b"[") {
            for kid in items(&kids) {
                let value = self.value(kid)?;
                add(self, &value)?;
            }
        } else {
            add(self, &kids)?;
        }
        if ids.is_empty() || (ids.len() > 1 && !explicit) {
            return None;
        }
        let value = PdfString::from_bytes(raw)?;
        if value.len() > 4 << 20 || value.len().saturating_mul(2) > self.remaining {
            return None;
        }
        // Never interpolate the source's string or dictionary syntax into
        // the new catalog. Only validated local IDs and hex bytes are used.
        let mut body = b"<< /Type /StructElem /S /Span /Pg 3 0 R /ActualText <".to_vec();
        const HEX: &[u8] = b"0123456789ABCDEF";
        for &b in value.iter() {
            body.push(HEX[usize::from(b >> 4)]);
            body.push(HEX[usize::from(b & 15)]);
        }
        body.extend_from_slice(b"> /K [");
        for id in ids {
            if let Some((_, target)) = scope {
                write!(body, "<< /Type /MCR /MCID {id} /Stm {target} 0 R >> ").ok()?;
            } else {
                write!(body, "{id} ").ok()?;
            }
        }
        body.extend_from_slice(b"] >>");
        // Include the indirect object header, end marker and xref row.
        self.remaining = self.remaining.checked_sub(body.len() + 48)?;
        let target = self.first_owner.checked_add(self.owners.len() as u32)?;
        self.owners.push(body);
        Some(target)
    }
}

pub(super) fn catalog<'a>(
    pdf: &mut StreamingPdf,
    page_id: u32,
    page: &[u8],
    streams: impl Iterator<Item = (u32, u32, &'a [u8])>,
    remaining: usize,
    first_owner: u32,
) -> Option<Catalog> {
    let root = pdf.catalog_id;
    let mut tree = Tree {
        pdf,
        page: page_id,
        first_owner,
        remaining,
        owners: Vec::new(),
        reads: 8192,
        bytes: 32 << 20,
        entries: 400_000,
    };
    let mut wanted = BTreeMap::new();
    if let Some(key) = tree.number(page, b"StructParents") {
        wanted.insert(key, None);
    }
    for (source, target, dict) in streams.take(4096) {
        if let Some(key) = tree.number(dict, b"StructParents") {
            wanted.entry(key).or_insert(Some((source, target)));
        }
    }
    if wanted.is_empty() {
        return None;
    }
    let catalog = tree.pdf.read_object(root).ok()?.body;
    let structure = tree.get(&catalog, b"StructTreeRoot")?;
    let parent = tree.get(&structure, b"ParentTree")?;
    let mut scopes = BTreeMap::new();
    tree.visit(&parent, &wanted, &mut scopes, 0);
    if scopes.is_empty() {
        return None;
    }
    let mut output = b" /StructTreeRoot << /Type /StructTreeRoot /ParentTree << /Nums [".to_vec();
    for (key, owners) in scopes {
        write!(&mut output, "{key} [").ok()?;
        output.extend_from_slice(&owners);
        output.extend_from_slice(b"] ");
    }
    output.extend_from_slice(b"] >> >>");
    (output.len() <= tree.remaining).then_some(Catalog {
        entry: output,
        owners: tree.owners,
    })
}

impl StreamingPdf {
    /// Keep a distinct, stable span of operator bytes for each marked Form
    /// so that a local MCID cannot alias an ID on the enclosing page.
    /// For reversed text, retain string boundaries before interpretation.
    pub(super) fn selection_form(
        &mut self,
        obj: &super::RawObj,
        body: &mut Vec<u8>,
        decoded: Option<Vec<u8>>,
        left: &mut usize,
    ) -> Option<Vec<u8>> {
        let data = match decoded {
            // A previously removed filter may leave another decoder in
            // the chain. Do not reinterpret that decoder's *input*.
            Some(bytes)
                if bytes.len() > *left
                    || super::find_top_level_dict_entry(body, b"Filter").is_some() =>
            {
                return Some(bytes)
            }
            Some(bytes) => {
                *left -= bytes.len();
                bytes
            }
            None => self.read_decoded_stream_bounded(obj, left)?,
        };
        let data = crate::wasm::split_arrays(&data).unwrap_or(data);
        super::set_decoded_length(body, data.len());
        Some(data)
    }
}
