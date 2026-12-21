//! Decode page contents in order with bounded read-ahead. A buffer boundary
//! has no meaning to the PDF parser. An array of streams gets the same
//! separating whitespace as hayro's page stream.
//!
//! The larger work budget applies only while streaming. If the consumer
//! declines, the ordinary preflight still runs before anyone can materialize
//! the contents. Other filters and predictors belong to the general decoder.

use std::borrow::Cow;

use flate2::{Decompress, FlushDecompress, Status};
use hayro::hayro_syntax::object::dict::keys;
use hayro::hayro_syntax::object::{Name, Object, Stream};
use hayro::hayro_syntax::page::Page;

use super::{
    effective_flate_stream_limit, FLATE_EXPANSION_BOUND, MASSIVE_STREAM_BYTES,
    MAX_SAFE_CONTENT_STREAM_BYTES,
};
use crate::{ReaderError, Result};

const WINDOW: usize = 256 * 1024;
const MAX_PARTS: usize = 4096;

struct Part<'a> {
    data: Cow<'a, [u8]>,
    flate: bool,
}

impl<'a> Part<'a> {
    fn new(stream: Stream<'a>) -> Option<Self> {
        let dict = stream.dict();
        if dict.get::<Object<'_>>(b"F").is_some() {
            return None;
        }
        let is_flate = |name: &Name<'_>| matches!(name.as_ref(), b"FlateDecode" | b"Fl");
        let flate = match dict.get::<Object<'_>>(keys::FILTER) {
            None => false,
            Some(Object::Name(n)) if is_flate(&n) => true,
            Some(Object::Array(a)) => {
                let mut filters = a.iter::<Object<'_>>();
                if !matches!(filters.next(), Some(Object::Name(n)) if is_flate(&n))
                    || filters.next().is_some()
                {
                    return None;
                }
                true
            }
            _ => return None,
        };
        // A single filter can have a parallel, one-element parameter
        // array. With the default predictor the inflated bytes are the
        // page program itself, regardless of Columns or Colors.
        let params = match dict.get::<Object<'_>>(keys::DECODE_PARMS) {
            Some(Object::Array(a)) if flate => {
                let mut items = a.iter::<Object<'_>>();
                let first = items.next()?;
                if items.next().is_some() {
                    return None;
                }
                Some(first)
            }
            other => other,
        };
        match params {
            None | Some(Object::Null(_)) => {}
            Some(Object::Dict(d)) if flate => match d.get::<Object<'_>>(b"Predictor") {
                None | Some(Object::Null(_)) => {}
                Some(Object::Number(n)) if n.as_f64() == 1. => {}
                _ => return None,
            },
            _ => return None,
        }
        Some(Self {
            data: stream.raw_data(),
            flate,
        })
    }
}

pub(super) struct Input<'a> {
    parts: Vec<Part<'a>>,
    limit: u64,
}

impl<'a> Input<'a> {
    pub(super) fn render_path(&self) -> crate::RenderPath {
        if self.parts.iter().any(|part| part.flate) {
            crate::RenderPath::MassiveFlate
        } else {
            crate::RenderPath::TrueCoverage
        }
    }

    pub(super) fn large(page: &Page<'a>) -> Option<Self> {
        let mut parts = Vec::new();
        match page.raw().get::<Object<'_>>(keys::CONTENTS)? {
            Object::Stream(s) => parts.push(Part::new(s)?),
            Object::Array(a) => {
                for item in a.iter::<Object<'_>>() {
                    let Object::Stream(s) = item else {
                        return None;
                    };
                    if parts.len() == MAX_PARTS {
                        return None;
                    }
                    parts.push(Part::new(s)?);
                }
            }
            _ => return None,
        }
        let size = parts.iter().map(|p| p.data.len() as u64).sum::<u64>();
        // Stream before preflight whenever preflight would itself have
        // to inflate the data to prove it fits. This includes highly
        // compressed graphics, regardless of the compressed file size.
        let upper = parts.iter().fold(0u64, |n, p| {
            let ratio = if p.flate { FLATE_EXPANSION_BOUND } else { 1 };
            n.saturating_add(1 + p.data.len() as u64 * ratio)
        });
        if size < MASSIVE_STREAM_BYTES as u64 / 2 && upper <= MAX_SAFE_CONTENT_STREAM_BYTES {
            return None;
        }

        // Allow extra work on substantial inputs without giving a tiny
        // compressed file a multi-gigabyte expansion budget.
        // This is a work allowance, never an allocation size. The sequential
        // WebAssembly decoder has the same fixed-size window as native.
        let limit = if parts.iter().any(|p| p.flate) {
            effective_flate_stream_limit(size.min(usize::MAX as u64) as usize, 2 << 30)
        } else {
            size.max(MAX_SAFE_CONTENT_STREAM_BYTES).min(2 << 30)
        };
        Some(Self { parts, limit })
    }

    /// The consumer returns false as soon as it needs the general renderer.
    /// No task ever waits for another job on the same Rayon pool. Drop the
    /// receiver before joining, including on an early return.
    pub(super) fn read(&self, consume: impl FnMut(&[u8]) -> bool) -> Result<bool> {
        #[cfg(not(target_arch = "wasm32"))]
        if self.parts.iter().any(|p| p.flate) {
            let mut consume = consume;
            return std::thread::scope(|scope| {
                let (tx, rx) = std::sync::mpsc::sync_channel(2);
                let worker = std::thread::Builder::new().spawn_scoped(scope, move || {
                    self.decode(|slice| tx.send(slice.to_vec()).is_ok())
                });
                let Ok(worker) = worker else {
                    return self.decode(consume);
                };
                let accepted = rx.into_iter().all(|chunk| consume(&chunk));
                let decoded = worker
                    .join()
                    .map_err(|_| ReaderError::Pdf("content decoder stopped".into()))??;
                Ok(accepted && decoded)
            });
        }
        self.decode(consume)
    }

    fn decode(&self, mut consume: impl FnMut(&[u8]) -> bool) -> Result<bool> {
        let mut window = vec![0; WINDOW];
        let mut remaining = self.limit;
        let mut send = |bytes: &[u8]| -> Result<bool> {
            remaining = remaining
                .checked_sub(bytes.len() as u64)
                .ok_or_else(|| ReaderError::Pdf("page content exceeds streaming budget".into()))?;
            Ok(consume(bytes))
        };
        for (index, part) in self.parts.iter().enumerate() {
            if index != 0 && !send(b" ")? {
                return Ok(false);
            }
            if !part.flate {
                for chunk in part.data.chunks(WINDOW) {
                    if !send(chunk)? {
                        return Ok(false);
                    }
                }
                continue;
            }
            let mut zlib = Decompress::new(true);
            loop {
                let (start, before) = (zlib.total_in(), zlib.total_out());
                let status = zlib.decompress(
                    &part.data[start as usize..],
                    &mut window,
                    FlushDecompress::None,
                );
                // A damaged stream may be recoverable by the general reader.
                // Never accept a valid-looking prefix as a complete page.
                let Ok(status) = status else {
                    return Ok(false);
                };
                let n = (zlib.total_out() - before) as usize;
                if n > 0 && !send(&window[..n])? {
                    return Ok(false);
                }
                if status == Status::StreamEnd {
                    break;
                }
                if n == 0 && start == zlib.total_in() {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::{write::ZlibEncoder, Compression};
    use std::io::Write;

    fn compressed(bytes: &[u8]) -> Part<'static> {
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
        encoder.write_all(bytes).unwrap();
        Part {
            data: Cow::Owned(encoder.finish().unwrap()),
            flate: true,
        }
    }

    #[test]
    fn predictors_and_filter_chains_stay_with_the_general_decoder() {
        use hayro::hayro_syntax::Pdf;
        for spec in [
            "/Filter /FlateDecode /DecodeParms << /Predictor 2 >>",
            "/Filter [/FlateDecode] /DecodeParms [<< /Predictor 12 >>]",
            "/Filter [/ASCII85Decode /FlateDecode] /DecodeParms [null null]",
        ] {
            let bytes = format!(
                "%PDF-1.7
1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj
3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 40 40] /Contents 4 0 R >> endobj
4 0 obj << {spec} /Length 3 >> stream
abc
endstream
endobj
trailer << /Root 1 0 R /Size 5 >>
%%EOF"
            );
            let pdf = Pdf::new(std::sync::Arc::new(bytes.into_bytes())).unwrap();
            let stream = pdf.pages()[0]
                .raw()
                .get::<Stream<'_>>(keys::CONTENTS)
                .unwrap();
            assert!(Part::new(stream).is_none(), "{spec}");
        }
    }

    #[test]
    fn streams_share_one_budget_including_separator() {
        let mut input = Input {
            parts: vec![
                compressed(b"1 0"),
                Part {
                    data: Cow::Borrowed(b"0 rg"),
                    flate: false,
                },
                compressed(b"20 20 4 4 re f"),
            ],
            limit: 23,
        };
        let mut bytes = Vec::new();
        assert!(input
            .read(|chunk| {
                bytes.extend_from_slice(chunk);
                true
            })
            .unwrap());
        assert_eq!(bytes, b"1 0 0 rg 20 20 4 4 re f");
        input.limit -= 1;
        assert!(input.read(|_| true).is_err());
    }

    #[test]
    fn early_decline_and_truncation_do_not_accept_a_partial_page() {
        let mut input = Input {
            parts: vec![compressed(&vec![b' '; 8 * WINDOW])],
            limit: MAX_SAFE_CONTENT_STREAM_BYTES,
        };
        assert!(!input.read(|_| false).unwrap());
        input.parts[0].data.to_mut().pop();
        assert!(!input.read(|_| true).unwrap());
    }
}
