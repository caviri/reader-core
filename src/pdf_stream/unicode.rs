//! Complete a temporary Type 0 font dictionary only if the author omitted
//! ToUnicode. Share one code-to-Unicode stream per encoding on this page.

use super::{parse_single_ref, raw_dictionary_entries};
use crate::fonts::kr::Encoding;
use hayro::hayro_syntax::object::Name;

pub(super) struct Maps {
    first: u32,
    streams: Vec<(Encoding, &'static [u8])>,
    remaining: usize,
}

impl Maps {
    pub const RESERVED: usize = 3;

    pub fn new(first: usize) -> Self {
        Self {
            first: first as u32,
            streams: Vec::new(),
            remaining: 65536,
        }
    }

    pub fn objects(self) -> impl Iterator<Item = (u32, &'static [u8])> {
        self.streams
            .into_iter()
            .enumerate()
            .map(move |(i, (_, data))| (self.first + i as u32, data))
    }

    pub fn normalize<'a>(
        &mut self,
        body: &[u8],
        lookup: impl Fn(u32) -> Option<&'a [u8]>,
        budget: &mut usize,
    ) -> Option<Vec<u8>> {
        if body.len() > 4 << 20
            || !body.starts_with(b"<<")
            || (!body.contains(&b'#') && memchr::memmem::find(body, b"/Encoding").is_none())
        {
            return None;
        }
        let mut todo = vec![(0, body, 0)];
        let mut edits = Vec::new();
        let mut streams = self.streams.clone();
        let mut left = *budget;
        while let Some((offset, dict, depth)) = todo.pop() {
            let mut font = false;
            let mut encoding = None;
            let mut author = false;
            let mut last = 0;
            let mut null = None;
            for (k, key, start, end) in raw_dictionary_entries(dict) {
                self.remaining = self.remaining.checked_sub(1)?;
                let value = &dict[start..end];
                last = end;
                if depth < 16 && value.starts_with(b"<<") {
                    todo.push((offset + start, value, depth + 1));
                }
                let source = || parse_single_ref(value).and_then(&lookup).unwrap_or(value);
                let name = || Name::new(source().strip_prefix(b"/")?);
                match k.as_ref() {
                    b"ToUnicode" if source().trim_ascii() == b"null" => null = Some(key..end),
                    b"ToUnicode" => author = true,
                    b"Subtype" => font = name().as_deref() == Some(b"Type0"),
                    b"Encoding" => encoding = name().and_then(|n| Encoding::parse(n.as_ref())),
                    _ => {}
                }
            }
            if !font || author {
                continue;
            }
            let Some(enc) = encoding else { continue };
            let i = match streams.iter().position(|(e, _)| *e == enc) {
                Some(i) => i,
                None => {
                    let data = enc.unicode()?;
                    left = left.checked_sub(data.len() + 128)?;
                    streams.push((enc, data));
                    streams.len() - 1
                }
            };
            let entry = format!(" /ToUnicode {} 0 R ", self.first + i as u32);
            left = left.checked_sub(entry.len())?;
            let range = null.unwrap_or(last..last);
            edits.push((offset + range.start, offset + range.end, entry));
        }
        if edits.is_empty() {
            return None;
        }
        edits.sort_unstable_by_key(|(at, _, _)| *at);
        let mut out = Vec::with_capacity(body.len());
        let mut prev = 0;
        for (at, end, entry) in edits {
            out.extend_from_slice(&body[prev..at]);
            out.extend_from_slice(entry.as_bytes());
            prev = end;
        }
        out.extend_from_slice(&body[prev..]);
        *budget = left;
        self.streams = streams;
        Some(out)
    }
}
