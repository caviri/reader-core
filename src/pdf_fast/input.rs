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
use hayro::hayro_syntax::object::{Array, MaybeRef, Name, Object, Stream};
use hayro::hayro_syntax::page::Page;
use hayro::hayro_syntax::xref::XRef;

use super::{
    effective_flate_stream_limit, FLATE_EXPANSION_BOUND, MASSIVE_STREAM_BYTES,
    MAX_SAFE_CONTENT_STREAM_BYTES,
};
use crate::{ReaderError, Result};

/// A page program is required to interpret every subsequent graphics
/// operation. The general decoder drops unknown names from a filter
/// chain, which could make encoded bytes look like a drawing program.
/// Check the declared stages against the same decoder before use. This
/// does not require decoding unrelated streams (e.g. metadata).
pub(super) fn check_content_filters(stream: &Stream<'_>) -> Result<()> {
    let dict = stream.dict();
    let entry = dict
        .get::<Object<'_>>(keys::F)
        .filter(|o| !matches!(o, Object::Null(_)))
        .or_else(|| dict.get::<Object<'_>>(keys::FILTER));
    let invalid = || ReaderError::Pdf("unsupported page content filter chain".into());
    let count = match entry {
        None | Some(Object::Null(_)) => return Ok(()),
        // Avoid collecting parameters for the most common case.
        Some(Object::Name(name)) if matches!(name.as_ref(), b"Fl" | b"FlateDecode") => {
            return Ok(())
        }
        Some(Object::Name(name)) => {
            if stream.filters().len() != 1 {
                // Keep document-supplied bytes out of log control sequences.
                if name.len() <= 64
                    && name
                        .iter()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.'))
                {
                    return Err(ReaderError::Pdf(format!(
                        "unsupported page content filter {name}"
                    )));
                }
                return Err(invalid());
            }
            return Ok(());
        }
        Some(Object::Array(array)) => array.raw_iter().take(33).count(),
        _ => return Err(invalid()),
    };
    if count > 32 || stream.filters().len() != count {
        return Err(invalid());
    }
    Ok(())
}

// Resolving an array with a typed iterator can stop at the first
// unreadable member. A prefix is never a complete page. Keep explicit
// nulls harmless, but signal an unresolved object to the caller.
pub(super) fn members<'a>(
    array: &Array<'a>,
    xref: &'a XRef,
) -> impl Iterator<Item = Option<Stream<'a>>> + 'a {
    array.raw_iter().filter_map(move |object| {
        let resolved = match object {
            MaybeRef::NotRef(value) => Some(value),
            MaybeRef::Ref(id) => xref.get::<Object<'_>>(id.into()),
        };
        match resolved {
            Some(Object::Null(_)) => None,
            Some(Object::Stream(s)) => Some(Some(s)),
            _ => Some(None),
        }
    })
}

const WINDOW: usize = 256 * 1024;
const MAX_PARTS: usize = 4096;
pub(super) const MIN_PIPELINED_FLATE_BYTES: usize = 8 * 1024 * 1024;

pub(super) struct Part<'a> {
    pub(super) data: Cow<'a, [u8]>,
    pub(super) flate: bool,
}

impl<'a> Part<'a> {
    fn new(stream: Stream<'a>) -> Option<Self> {
        let dict = stream.dict();
        // The decoder accepts abbreviated filter names as well. Do not
        // ignore a predictor or external-file filter it would have used.
        if dict.contains_key(keys::F) || dict.contains_key(keys::DP) {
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

/// Decode a byte-valued object without first allocating its entire
/// expansion. Use the page reader's filter checks and checksum handling.
pub(crate) fn limited_bytes(stream: Stream<'_>, limit: usize) -> Option<Vec<u8>> {
    let part = Part::new(stream)?;
    if !part.flate {
        return (part.data.len() <= limit).then(|| part.data.into_owned());
    }
    let source = Input {
        parts: vec![part],
        limit: limit as u64,
    };
    let mut bytes = Vec::new();
    source
        .decode(|chunk| {
            bytes.extend_from_slice(chunk);
            true
        })
        .ok()?
        .then_some(bytes)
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
                for item in members(&a, page.xref()) {
                    let s = item?;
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
        let large_array = parts.len() > 1 && size >= MIN_PIPELINED_FLATE_BYTES as u64;
        if !large_array
            && size < MASSIVE_STREAM_BYTES as u64 / 2
            && upper <= MAX_SAFE_CONTENT_STREAM_BYTES
        {
            return None;
        }

        // Allow extra work on substantial inputs without giving a tiny
        // compressed file a multi-gigabyte expansion budget.
        // This is a work allowance, never an allocation size. The sequential
        // WebAssembly decoder has the same fixed-size window as native.
        let limit = if parts.iter().any(|p| p.flate) {
            effective_flate_stream_limit(size.min(usize::MAX as u64) as usize, 2 << 30)
        } else {
            // The decoder emits one space between adjacent members, even
            // if the same stream object occurs more than once.
            size.saturating_add(parts.len().saturating_sub(1) as u64)
                .clamp(MAX_SAFE_CONTENT_STREAM_BYTES, 2 << 30)
        };
        Some(Self { parts, limit })
    }

    /// The parallel decoder and its sequential fallback must agree on the
    /// filters, predictor and order of every part of the same page program.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn parallel_parts(&self) -> Option<&[Part<'a>]> {
        if matches!(self.parts.as_slice(), [part] if !part.flate) {
            return None;
        }
        let bytes = self.parts.iter().map(|p| p.data.len() as u64).sum::<u64>();
        (bytes >= MIN_PIPELINED_FLATE_BYTES as u64).then_some(&self.parts)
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

    fn content_document(contents: &str, filters: &str, raw: &str) -> Vec<u8> {
        use crate::pdf_fast::test_pdf::{document, stream};
        document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Count 2 /Kids [3 0 R 8 0 R] /MediaBox [0 0 40 40] /Resources << >> >>".into(),
            format!("<< /Type /Page /Parent 2 0 R /Contents {contents} >>"),
            stream(filters,raw),
            stream("", "0 0 1 rg 0 0 40 40 re f"),
            "[ /ASCIIHexDecode 7 0 R ]".into(),
            "/Future#44ecode".into(),
            "<< /Type /Page /Parent 2 0 R /Contents 5 0 R /Metadata 4 0 R >>".into(),
        ])
    }

    #[test]
    fn unknown_filters_do_not_turn_encoded_data_into_a_valid_page_program() {
        for (contents, filters) in [
            ("4 0 R", "/Filter /Future#44ecode"),
            ("[5 0 R 4 0 R]", "/Filter 6 0 R"),
            ("[4 0 R 5 0 R]", "/Filter [/Unknown /ASCIIHexDecode]"),
            ("4 0 R", "/Filter /Unsupported#0AName"),
        ] {
            let bytes = content_document(contents, filters, "0 0 40 40 re f");
            let mut ordinary = crate::EngineDoc::from_bytes(bytes.clone()).unwrap();
            let mut streamed = crate::pdf_stream::StreamingPdf::from_bytes(bytes).unwrap();
            let mut check = |page| [ordinary.render_fit(page, 80), streamed.render_fit(page, 80)];
            for result in check(0) {
                let message = result
                    .err()
                    .expect("unknown drawing filter was ignored")
                    .to_string();
                assert!(
                    message.contains("unsupported") && message.contains("filter"),
                    "{message}"
                );
                assert!(!message.contains('\n'));
                if filters.contains("Future") {
                    assert!(message.ends_with("filter /FutureDecode"));
                }
            }
            for result in check(1) {
                let image = result.unwrap();
                assert_eq!(&image.rgba[..4], [0, 0, 255, 255]);
            }
        }
    }

    #[test]
    fn only_null_or_undefined_contents_mean_no_drawing_program() {
        for contents in ["4 0 R", "[5 0 R 4 0 R]"] {
            // A truncated stream dictionary at a valid xref location.
            // Keep all offsets intact, including the next page's objects.
            let mut bytes = content_document(contents, "/Filter /FlateDecode", "abcdefgh");
            let offset = memchr::memmem::find(&bytes, b">>\nstream").unwrap();
            bytes[offset] = b' ';
            let mut ordinary = crate::EngineDoc::from_bytes(bytes.clone()).unwrap();
            let mut streamed = crate::pdf_stream::StreamingPdf::from_bytes(bytes).unwrap();
            assert!(ordinary.render_fit(0, 80).is_err(), "direct {contents}");
            assert!(streamed.render_fit(0, 80).is_err(), "streamed {contents}");
            assert_eq!(
                &ordinary.render_fit(1, 80).unwrap().rgba[..4],
                [0, 0, 255, 255]
            );
        }
        for contents in [
            "null",
            "99 0 R",
            "4 1 R",
            "[null]",
            "[99 0 R]",
            "[99 0 R 5 0 R]",
        ] {
            let bytes = content_document(contents, "", "");
            let mut ordinary = crate::EngineDoc::from_bytes(bytes.clone()).unwrap();
            let mut streamed = crate::pdf_stream::StreamingPdf::from_bytes(bytes).unwrap();
            let expected = if contents.contains("5 0 R") {
                [0, 0, 255, 255]
            } else {
                [255; 4]
            };
            for r in [ordinary.render_fit(0, 80), streamed.render_fit(0, 80)] {
                assert_eq!(&r.unwrap().rgba[..4], expected, "{contents}");
            }
        }
    }

    #[test]
    fn null_and_known_filters_preserve_contents_and_blank_pages() {
        for (spec, body) in [
            ("", "0 0 40 40 re f"),
            ("/Filter null", "0 0 40 40 re f"),
            ("/Filter /AHx", "3020302034302034302072652066>"),
            ("/Filter [/ASCIIHexDecode]", "3020302034302034302072652066>"),
        ] {
            let pdf = content_document("4 0 R", spec, body);
            let r = crate::FastPdf::open(pdf)
                .unwrap()
                .render_fit(0, 80)
                .unwrap();
            assert_eq!(&r.rgba[..4], [0, 0, 0, 255]);
        }
        let pdf = content_document("[]", "/Filter /IgnoreMe", "");
        let r = crate::FastPdf::open(pdf)
            .unwrap()
            .render_fit(0, 80)
            .unwrap();
        assert!(r.rgba.iter().all(|&v| v == 255));
    }

    #[test]
    fn predictors_and_filter_chains_stay_with_the_general_decoder() {
        use hayro::hayro_syntax::Pdf;
        for spec in [
            "/Filter /FlateDecode /DecodeParms << /Predictor 2 >>",
            "/Filter /FlateDecode /DP << /Predictor 15 /Columns 4 >>",
            "/F /Fl /Filter /FlateDecode",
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
    fn iso_sequential_reader_keeps_instructions_across_filters_and_parts() {
        // Split the colour operands, rectangle, clip, close-and-stroke,
        // text object and TJ array, always between complete lexical tokens.
        let program = [
            "q /DeviceRGB cs 1 0",
            "0 scn 10 10 20",
            "20 re W*",
            "n 0 0 100 100 re f",
            "Q 2 w 50 50 m 80 50 l 80 80 l",
            "s BT /F",
            "9 Tf 10 80 Td [(A)",
            "-25 (B)] TJ ET",
        ];
        let whole = program.join(" ");
        let source = format!(
            "%PDF-1.7\n\
             1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n\
             2 0 obj << /Type /Pages /Count 1 /Kids [3 0 R] >> endobj\n\
             3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100]\n\
             /Resources << /Font << /F 5 0 R >> >> /Contents 4 0 R >> endobj\n\
             4 0 obj << /Length {} >> stream\n{whole}\nendstream\nendobj\n\
             5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n\
             trailer << /Root 1 0 R >>\n%%EOF",
            whole.len()
        );
        let pdf = hayro::hayro_syntax::Pdf::new(source.into_bytes()).unwrap();
        let input = Input {
            parts: program
                .iter()
                .enumerate()
                .map(|(i, part)| {
                    if i % 2 == 0 {
                        compressed(part.as_bytes())
                    } else {
                        Part {
                            data: Cow::Borrowed(part.as_bytes()),
                            flate: false,
                        }
                    }
                })
                .collect(),
            limit: whole.len() as u64,
        };
        let render = |source| {
            let page = &pdf.pages()[0];
            let base = super::super::page_to_device_affine(page, 1., 1.);
            super::super::graphics::render(
                page,
                base,
                (100, 100),
                source,
                &crate::fonts::settings(),
                false,
            )
            .unwrap()
            .unwrap()
            .rgba
        };
        let actual = render(Some(&input));
        assert!(actual == render(None));
        let pixel = |x, y| {
            let offset = (y * 100usize + x) * 4;
            &actual[offset..offset + 3]
        };
        assert_eq!(pixel(20, 80), [255, 0, 0]);
        assert_eq!(pixel(40, 60), [255; 3]);
        assert_eq!(pixel(65, 34), [0; 3]);
    }

    #[test]
    fn iso_reused_raw_parts_budget_includes_each_separator() {
        // Reuse a single borrowed stream to exercise the large-page allowance
        // without materialising the combined page.
        let len = 640 * 1024;
        let count = 1024;
        let data = " ".repeat(len);
        let refs = "4 0 R ".repeat(count);
        let source = format!(
            "%PDF-1.7\n\
             1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n\
             2 0 obj << /Type /Pages /Count 1 /Kids [3 0 R] >> endobj\n\
             3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100]\n\
             /Resources << >> /Contents [{refs}] >> endobj\n\
             4 0 obj << /Length {len} >> stream\n{data}\nendstream\nendobj\n\
             trailer << /Root 1 0 R >>\n%%EOF"
        );
        let pdf = hayro::hayro_syntax::Pdf::new(source.into_bytes()).unwrap();
        let input = Input::large(&pdf.pages()[0]).unwrap();
        assert_eq!(input.limit, (count * len + count - 1) as u64);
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
