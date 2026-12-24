//! The parser does not treat comments between the parts of an indirect
//! reference as whitespace. Replace comments in arrays and dictionaries
//! with spaces without moving any xref offsets. Count page tree nodes in
//! the same pass so a deeply nested file can take the iterative reader.

use std::ops::Range;

use hayro::hayro_syntax::object::{dict::keys, Dict, FromBytes, MaybeRef, Name, ObjRef, Object};
use hayro::hayro_syntax::Pdf;
use memchr::{memchr, memchr2, memmem};

const MAX_PAGE_NODES: usize = 2_000;

/// Most filters are direct names. Resolve indirect names and arrays only
/// after the ordinary xref is available, including names in object streams.
#[derive(Default)]
pub(crate) struct Preparation {
    pub iterative: bool,
    filters: Vec<ObjRef>,
}

impl Preparation {
    pub fn needs_brotli(&self, pdf: &Pdf) -> bool {
        self.filters
            .iter()
            .any(|id| match pdf.xref().get::<Object<'_>>((*id).into()) {
                Some(Object::Name(n)) => n.as_ref() == b"BrotliDecode",
                Some(Object::Array(a)) => a
                    .filter_iter::<Name<'_>>()
                    .any(|n| n.as_ref() == b"BrotliDecode"),
                _ => false,
            })
    }

    fn check_filter(&mut self, dict: &[u8]) {
        let Some(filter) =
            Dict::from_bytes(dict).and_then(|d| d.get_raw::<Object<'_>>(keys::FILTER))
        else {
            return;
        };
        let mut check = |item| match item {
            MaybeRef::NotRef(Object::Name(n)) => self.iterative |= n.as_ref() == b"BrotliDecode",
            MaybeRef::Ref(id) if self.filters.len() < 16_384 => self.filters.push(id),
            _ => {}
        };
        match filter {
            MaybeRef::NotRef(Object::Array(a)) => a.raw_iter().for_each(check),
            item => check(item),
        }
    }
}

pub(crate) fn prepare_document(data: &mut [u8]) -> Preparation {
    let mut scan = Scanner::default();
    while let Some(comment) = scan.next_comment(data, MAX_PAGE_NODES) {
        data[comment].fill(b' ');
    }
    scan.prepared.iterative |= scan.nodes > MAX_PAGE_NODES;
    scan.prepared
}

/// Conservatively estimate page-tree depth from the number of /Pages
/// dictionaries. Ignore apparent nodes inside strings, comments or streams.
pub fn has_deep_page_tree(data: &[u8], max_nodes: usize) -> bool {
    let mut scan = Scanner::default();
    while scan.next_comment(data, max_nodes).is_some() {}
    scan.nodes > max_nodes
}

fn white(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0 | 12)
}

fn delimiter(b: u8) -> bool {
    white(b) || b"()<>[]{}/%".contains(&b)
}

fn line_end(data: &[u8], i: usize) -> usize {
    memchr2(b'\n', b'\r', &data[i..]).map_or(data.len(), |n| i + n)
}

fn skip_gap(data: &[u8], mut i: usize) -> usize {
    while let Some(&b) = data.get(i) {
        if white(b) {
            i += 1;
        } else if b == b'%' {
            i = line_end(data, i);
        } else {
            break;
        }
    }
    i
}

fn direct_length(data: &[u8], i: usize) -> Option<usize> {
    let mut pos = skip_gap(data, i);
    if data.get(pos) == Some(&b'+') {
        pos += 1;
    }
    let mut end = pos;
    while data.get(end).is_some_and(u8::is_ascii_digit) {
        end += 1;
    }
    // If another number follows, this is the object number of an indirect length.
    if !matches!(data.get(skip_gap(data, end)), Some(b'/' | b'>')) {
        return None;
    }
    std::str::from_utf8(&data[pos..end]).ok()?.parse().ok()
}

fn after_stream(data: &[u8], after_dict: usize, length: Option<usize>) -> usize {
    let keyword = skip_gap(data, after_dict);
    if !data[keyword..].starts_with(b"stream") {
        return after_dict;
    }
    let mut start = keyword + 6;
    while matches!(data.get(start), Some(b' ' | b'\t')) {
        start += 1;
    }
    if data.get(start) == Some(&b'\r') {
        start += 1;
    }
    if data.get(start) == Some(&b'\n') {
        start += 1;
    }
    // Direct lengths are both faster and unambiguous when the payload
    // itself contains the word endstream. Verify the marker before using it.
    if let Some(end) = length
        .and_then(|n| start.checked_add(n))
        .filter(|&n| n <= data.len())
    {
        let end = skip_gap(data, end);
        if data[end..].starts_with(b"endstream") {
            return end + 9;
        }
    }
    // Indirect or malformed lengths need a delimiter search. Do not let a
    // stray marker in image or font data make the remaining bytes editable.
    for offset in memmem::find_iter(&data[start..], b"endstream") {
        let end = start + offset + 9;
        if data[skip_gap(data, end)..].starts_with(b"endobj") {
            return end;
        }
    }
    data.len()
}

#[derive(Default)]
struct Scanner {
    pos: usize,
    dicts: usize,
    arrays: usize,
    nodes: usize,
    after_type: bool,
    length: Option<usize>,
    dict_start: usize,
    candidate: bool,
    prepared: Preparation,
}

impl Scanner {
    // Return one span at a time. The caller can then edit it in place,
    // with no need to retain a list of all the comments in a large file.
    fn next_comment(&mut self, data: &[u8], limit: usize) -> Option<Range<usize>> {
        while let Some(&b) = data.get(self.pos) {
            let at = self.pos;
            self.pos += 1;
            if white(b) {
                continue;
            }
            if b == b'%' {
                self.pos = line_end(data, self.pos);
                if self.dicts != 0 || self.arrays != 0 {
                    return Some(at..self.pos);
                }
                continue;
            }
            let after_type = std::mem::take(&mut self.after_type);
            match b {
                b'/' => {
                    let start = self.pos;
                    while data.get(self.pos).is_some_and(|&c| !delimiter(c)) {
                        self.pos += 1;
                    }
                    let raw = &data[start..self.pos];
                    let name = if raw.contains(&b'#') {
                        let Some(name) = Name::new_escaped(raw) else {
                            continue;
                        };
                        name
                    } else {
                        Name::new_unescaped(raw)
                    };
                    match name.as_ref() {
                        b"BrotliDecode" if self.dicts == 1 => self.candidate = true,
                        b"Filter" if self.dicts == 1 && self.arrays == 0 => {
                            // Parse the dictionary only for a possible Brotli
                            // name, filter array or indirect filter reference.
                            self.candidate |= data.get(skip_gap(data, self.pos)) != Some(&b'/');
                        }
                        b"Type" => self.after_type = true,
                        b"Pages" if after_type => {
                            self.nodes += 1;
                            if self.nodes > limit {
                                return None;
                            }
                        }
                        b"Length" if self.dicts == 1 && self.arrays == 0 => {
                            self.length = direct_length(data, self.pos);
                        }
                        _ => {}
                    }
                }
                b'(' => {
                    let mut depth = 1;
                    while let Some(&c) = data.get(self.pos) {
                        self.pos += 1;
                        match c {
                            b'\\' => self.pos += 1,
                            b'(' => depth += 1,
                            b')' => {
                                depth -= 1;
                                if depth == 0 {
                                    break;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                b'<' if data.get(self.pos) == Some(&b'<') => {
                    if self.dicts == 0 {
                        self.length = None;
                        self.dict_start = at;
                        self.candidate = false;
                    }
                    self.dicts += 1;
                    self.pos += 1;
                }
                b'<' => {
                    self.pos =
                        memchr(b'>', &data[self.pos..]).map_or(data.len(), |n| self.pos + n + 1);
                }
                b'>' if data.get(self.pos) == Some(&b'>') => {
                    self.pos += 1;
                    self.dicts = self.dicts.saturating_sub(1);
                    if self.dicts == 0 && self.arrays == 0 {
                        let end = self.pos;
                        self.pos = after_stream(data, end, self.length);
                        if self.pos != end && self.candidate && !self.prepared.iterative {
                            self.prepared.check_filter(&data[self.dict_start..end]);
                        }
                    }
                }
                b'[' => self.arrays += 1,
                b']' => self.arrays = self.arrays.saturating_sub(1),
                // Recover from an unterminated structure in a previous object.
                b'e' if data[at..].starts_with(b"endobj") => {
                    self.pos = at + 6;
                    self.dicts = 0;
                    self.arrays = 0;
                }
                _ => {}
            }
        }
        None
    }
}
