//! Adobe-KR-9 (§9.7.5.2). The KR collection is distinct from Korea1.

use hayro::hayro_syntax::object::{dict::keys, Dict, Name, Object};
use hayro_font::hayro_cmap::{BfString, CMap};
use std::io::Write;
use std::sync::LazyLock;

fn decompress(mut data: &[u8]) -> Option<Vec<u8>> {
    let mut output = Vec::new();
    brotli_decompressor::BrotliDecompress(&mut data, &mut output).ok()?;
    Some(output)
}

// Trusted data shipped with the library, never a document's byte stream.
// Allocate space only for the encodings this process actually uses.
static UTF8: LazyLock<Option<Vec<u8>>> =
    LazyLock::new(|| decompress(include_bytes!("kr/UniAKR-UTF8-H.br")));
static UTF16: LazyLock<Option<Vec<u8>>> =
    LazyLock::new(|| decompress(include_bytes!("kr/UniAKR-UTF16-H.br")));
static UTF32: LazyLock<Option<Vec<u8>>> =
    LazyLock::new(|| decompress(include_bytes!("kr/UniAKR-UTF32-H.br")));
static UCS2: LazyLock<Option<Vec<u8>>> =
    LazyLock::new(|| decompress(include_bytes!("kr/Adobe-KR-UCS2.br")));

pub(super) fn resolve(name: &[u8]) -> Option<&'static [u8]> {
    match name {
        b"UniAKR-UTF8-H" => UTF8.as_deref(),
        b"UniAKR-UTF16-H" => UTF16.as_deref(),
        b"UniAKR-UTF32-H" => UTF32.as_deref(),
        b"Adobe-KR-UCS2" => UCS2.as_deref(),
        _ => None,
    }
}

/// A null map is equivalent to an absent one (§7.3.9). Never supersede
/// a supplied stream, even if a particular mapping cannot be decoded.
pub(crate) fn needs_map(font: &Dict<'_>) -> bool {
    font.get::<Name<'_>>(keys::ENCODING)
        .is_some_and(|name| Encoding::parse(name.as_ref()).is_some())
        && font.get::<Name<'_>>(keys::SUBTYPE).as_deref() == Some(b"Type0")
        && matches!(
            font.get::<Object<'_>>(keys::TO_UNICODE),
            None | Some(Object::Null(_))
        )
}

/// The form defaults belong to the whole document. If they are unusually
/// large, let page projection select only resources named by its fields.
pub(crate) fn defaults_need_map(fonts: &Dict<'_>) -> bool {
    fonts.len() > 4096
        || fonts
            .keys()
            .any(|key| fonts.get::<Dict<'_>>(key).as_ref().is_some_and(needs_map))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Encoding {
    Utf8,
    Utf16,
    Utf32,
}

impl Encoding {
    pub fn parse(name: &[u8]) -> Option<Self> {
        match name {
            b"UniAKR-UTF8-H" => Some(Self::Utf8),
            b"UniAKR-UTF16-H" => Some(Self::Utf16),
            b"UniAKR-UTF32-H" => Some(Self::Utf32),
            _ => None,
        }
    }

    pub fn unicode(self) -> Option<&'static [u8]> {
        static U8: LazyLock<Option<Vec<u8>>> = LazyLock::new(|| unicode_map(UTF8.as_deref()?));
        static U16: LazyLock<Option<Vec<u8>>> = LazyLock::new(|| unicode_map(UTF16.as_deref()?));
        static U32: LazyLock<Option<Vec<u8>>> = LazyLock::new(|| unicode_map(UTF32.as_deref()?));
        match self {
            Self::Utf8 => U8.as_deref(),
            Self::Utf16 => U16.as_deref(),
            Self::Utf32 => U32.as_deref(),
        }
    }
}

/// ISO 32000 §9.10.2. With no /ToUnicode, look up the character code
/// in the predefined CMap, then the resulting CID in Adobe-KR-UCS2.
/// Make a code-indexed ToUnicode stream for the page interpreter so both
/// substitute font selection and extraction use the same Unicode text.
fn unicode_map(encoding: &[u8]) -> Option<Vec<u8>> {
    let codes = CMap::parse(encoding, |_| None)?;
    let unicode = CMap::parse(UCS2.as_deref()?, |_| None)?;
    let mut out = b"/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
        /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
        /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
        .to_vec();
    writeln!(
        out,
        "{} begincodespacerange",
        codes.codespace_ranges().len()
    )
    .ok()?;
    for r in codes.codespace_ranges() {
        let n = 2 * usize::from(r.byte_len());
        writeln!(out, "<{:0n$X}> <{:0n$X}>", r.low(), r.high()).ok()?;
    }
    out.extend_from_slice(b"endcodespacerange\n");
    let mut entries = Vec::new();
    for len in 1..=4 {
        for range in codes.cid_ranges(len) {
            for code in range.start()..=range.end() {
                let cid = range.cid_start() + (code - range.start());
                if let Some(value) = unicode.lookup_bf_string(cid) {
                    entries.push((code, 2 * usize::from(len), value));
                }
            }
        }
    }
    for chunk in entries.chunks(100) {
        writeln!(out, "{} beginbfchar", chunk.len()).ok()?;
        for (code, n, value) in chunk {
            write!(out, "<{code:0n$X}> <").ok()?;
            let mut buf = [0; 4];
            let text: &str = match value {
                BfString::Char(c) => c.encode_utf8(&mut buf),
                BfString::String(s) => s,
            };
            for unit in text.encode_utf16() {
                write!(out, "{unit:04X}").ok()?;
            }
            out.extend_from_slice(b">\n");
        }
        out.extend_from_slice(b"endbfchar\n");
    }
    out.extend_from_slice(b"endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n");
    Some(out)
}

#[cfg(test)]
mod tests {
    use crate::fonts::settings;
    use hayro_font::hayro_cmap::{BfString, CMap, CMapName};

    #[test]
    fn unicode_encodings_agree_on_korean_cids() {
        let resolve = settings().cmap_resolver;
        let get = |name| resolve(CMapName::from_bytes(name));
        for (name, bytes, codes) in [
            (b"UniAKR-UTF8-H".as_slice(), 3, [0xed959c, 0xeab880]),
            (b"UniAKR-UTF16-H", 2, [0xd55c, 0xae00]),
            (b"UniAKR-UTF32-H", 4, [0xd55c, 0xae00]),
        ] {
            let cmap = CMap::parse(get(name).unwrap(), |_| None).unwrap();
            assert_eq!(
                cmap.metadata()
                    .character_collection
                    .as_ref()
                    .unwrap()
                    .supplement,
                9
            );
            assert_eq!(cmap.lookup_cid_code(codes[0], bytes), Some(2835));
            assert_eq!(cmap.lookup_cid_code(codes[1], bytes), Some(392));
        }
        let u = CMap::parse(get(b"Adobe-KR-UCS2").unwrap(), |_| None).unwrap();
        assert_eq!(u.lookup_bf_string(2835), Some(BfString::Char('한')));
        assert_eq!(u.lookup_bf_string(392), Some(BfString::Char('글')));
        assert!(get(b"UniKS-UTF16-H").is_some());
        assert!(get(b"UniAKR-unknown").is_none());
    }
}

#[cfg(all(feature = "wasm", test))]
#[test]
fn copy_korean_text_with_and_without_author_mappings() {
    use crate::pdf_fast::test_pdf::{page, stream};
    use crate::wasm::WasmDoc;
    for (encoding, code) in [
        ("UniAKR-UTF8-H", "ed959ceab880"),
        ("UniAKR-UTF16-H", "d55cae00"),
        ("UniAKR-UTF32-H", "0000d55c0000ae00"),
    ] {
        let file = |unicode: &str, via_state| {
            let (resources, select) = if via_state {
                (
                    "/ExtGState << /Style << /Font [5 0 R 20] >> >>",
                    "/Style gs",
                )
            } else {
                ("/Font << /T 5 0 R >>", "/T 20 Tf")
            };
            page(
                resources,
                &format!("BT {select} 10 50 Td <{code}> Tj ET"),
                &[
                    format!(
                        "<< /Type /Font /Subtype /Type0 /BaseFont /Publisher \
                    /Encoding /{encoding} /DescendantFonts [6 0 R] {unicode} >>"
                    ),
                    "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Publisher /DW 1000 \
                    /CIDSystemInfo << /Registry (Adobe) /Ordering (KR) /Supplement 9 >> >>"
                        .into(),
                    stream(
                        "",
                        &format!(
                            "begincmap 1 begincodespacerange <{low}> <{high}> endcodespacerange \
                    2 beginbfchar <{a}> <0041> <{b}> <0042> endbfchar endcmap",
                            low = "0".repeat(code.len() / 2),
                            high = "F".repeat(code.len() / 2),
                            a = &code[..code.len() / 2],
                            b = &code[code.len() / 2..]
                        ),
                    ),
                    "null".into(),
                ],
            )
        };
        for (unicode, expected) in [
            ("/ToUnicode 7 0 R", "AB"),
            ("", "한글"),
            ("/ToUnicode null", "한글"),
            ("/To#55nicode 8 0 R", "한글"),
        ] {
            for via_state in [false, true] {
                let pdf = file(unicode, via_state);
                let direct = WasmDoc::open(&pdf).unwrap().page_text(0);
                assert!(
                    direct.contains(expected),
                    "{encoding} {unicode} {via_state}: {direct}"
                );
            }
        }
    }
}
