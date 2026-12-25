//! Explicit local font substitution for non-embedded CID fonts (§9.7).
//! The PDF's CMap and widths remain authoritative for glyph selection
//! and positioning. The application supplies a face for missing outlines.

#[cfg(feature = "unicode-fallback")]
mod bundled;
pub(crate) mod kr;
#[cfg(feature = "unicode-fallback")]
mod outline;
#[cfg(feature = "unicode-fallback")]
pub(crate) mod substitute;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod system;
#[cfg(feature = "unicode-fallback")]
pub(crate) mod vertical;

use crate::{ReaderError, Result};
use hayro::hayro_interpret::InterpreterSettings;
use hayro_font::{hayro_cmap::CidFamily, FontData, FontQuery};
use read_fonts::{FontRef, TableProvider};
use std::sync::{Arc, LazyLock};

#[cfg(feature = "unicode-fallback")]
pub(crate) use bundled::SANS as UNICODE_FONT;

/// A reusable, application-supplied substitute for CJK fonts that were
/// left out of a PDF. Choose a face with the character coverage and
/// regional glyph forms appropriate to the document.
#[derive(Clone)]
#[cfg_attr(feature = "wasm", wasm_bindgen::prelude::wasm_bindgen)]
pub struct CjkFont {
    face: Arc<Face>,
}

struct Face {
    data: FontData,
    index: u32,
    #[cfg(feature = "unicode-fallback")]
    font: std::sync::OnceLock<Option<harfrust::Font>>,
}

impl CjkFont {
    /// Use a TrueType or OpenType font, or one face in a font collection.
    /// The face index is zero for a standalone font. Limit input to 64 MiB.
    /// The reader never downloads fonts. It looks for installed ones only when
    /// asked to with [`EngineDoc::with_system_fonts`](crate::EngineDoc::with_system_fonts).
    pub fn new(data: Vec<u8>, index: u32) -> Result<Self> {
        if data.len() > 64 << 20 {
            return Err(ReaderError::Other("substitute font exceeds 64 MiB".into()));
        }
        let valid = FontRef::from_index(&data, index).is_ok_and(|f| {
            f.head()
                .is_ok_and(|h| (16..=16384).contains(&h.units_per_em()))
                && f.maxp().is_ok_and(|v| v.num_glyphs() > 1)
                && f.hmtx().is_ok()
                && f.cmap().is_ok_and(|m| {
                    m.best_subtable()
                        .is_some_and(|(_, r, _)| !r.is_symbol() && !r.is_mac_roman())
                })
                && ((f.loca(None).is_ok() && f.glyf().is_ok())
                    || f.cff().is_ok()
                    || f.cff2().is_ok())
        });
        if !valid {
            return Err(ReaderError::Other(
                "expected a Unicode outline font and a valid face index".into(),
            ));
        }
        let face = Arc::new(Face {
            data: Arc::new(data),
            index,
            #[cfg(feature = "unicode-fallback")]
            font: std::sync::OnceLock::new(),
        });
        #[cfg(feature = "unicode-fallback")]
        vertical::track(&face);
        Ok(Self { face })
    }
}

pub(crate) fn settings() -> InterpreterSettings {
    static DEFAULT: LazyLock<InterpreterSettings> = LazyLock::new(|| {
        let mut settings = InterpreterSettings::default();
        let ordinary = settings.cmap_resolver;
        settings.cmap_resolver =
            Arc::new(move |name| ordinary(name).or_else(|| kr::resolve(name.to_bytes())));
        settings
    });
    DEFAULT.clone()
}

impl CjkFont {
    pub(crate) fn settings(&self) -> InterpreterSettings {
        let mut settings = settings();
        let ordinary = settings.font_resolver;
        let face = self.face.clone();
        settings.font_resolver = Arc::new(move |query| {
            if let FontQuery::Fallback(f) = query {
                if let Some(collection) = &f.character_collection {
                    let standard = match &collection.family {
                        CidFamily::AdobeJapan1
                        | CidFamily::AdobeGB1
                        | CidFamily::AdobeCNS1
                        | CidFamily::AdobeKorea1 => true,
                        CidFamily::Custom { registry, ordering } => {
                            registry == b"Adobe" && ordering == b"KR"
                        }
                        _ => false,
                    };
                    if standard {
                        return Some((face.data.clone(), face.index));
                    }
                }
            }
            ordinary(query)
        });
        settings
    }
}

#[cfg(all(test, feature = "unicode-fallback"))]
mod tests {
    use super::*;
    use crate::pdf_fast::test_pdf::{page, stream};
    use crate::{EngineDoc, StreamingPdf};

    fn fallback() -> CjkFont {
        // Keep the application face distinct from the built-in fallback.
        CjkFont::new(dejavu::serif::regular().to_vec(), 0).unwrap()
    }

    #[test]
    fn invalid_faces_are_rejected() {
        assert!(CjkFont::new(vec![0; 200], 0).is_err());
        assert!(CjkFont::new(dejavu::sans::regular().to_vec(), 1).is_err());
    }

    fn cid_page(collection: &str, encoding: &str) -> Vec<u8> {
        // A synthetic publisher mapping lets the small test font stand in
        // for a full regional face. Widths are given by the descendant.
        let mapping = "begincmap 1 begincodespacerange <0000> <FFFF> endcodespacerange \
            2 beginbfchar <0041> <03A9> <0042> <03B2> endbfchar endcmap";
        page(
            "/Font << /T 5 0 R >>",
            "BT /T 30 Tf 8 40 Td <00410042> Tj ET",
            &[
                format!(
                    "<< /Type /Font /Subtype /Type0 /BaseFont /ReaderSample \
                /Encoding /{encoding} /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>"
                ),
                format!(
                    "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /ReaderSample /DW 1200 \
                /CIDSystemInfo << /Registry (Adobe) /Ordering ({collection}) /Supplement 0 >> \
                /FontDescriptor << /Type /FontDescriptor /FontName /ReaderSample /Flags 4 \
                /Ascent 880 /Descent -120 /FontBBox [0 -120 1000 880] /ItalicAngle 0 \
                /StemV 80 /CapHeight 750 >> >>"
                ),
                stream("", mapping),
            ],
        )
    }

    fn draw(mut doc: EngineDoc) -> Vec<u8> {
        let mut session = doc.session();
        let a = session.render_fit(0, 240).unwrap().rgba;
        assert_eq!(a, session.render_fit(0, 240).unwrap().rgba);
        a
    }

    #[test]
    fn a_local_substitute_is_scoped_to_missing_cid_fonts_and_their_document() {
        let font = fallback();
        for (collection, encoding) in [
            ("Japan1", "UniJIS-UTF16-H"),
            ("GB1", "UniGB-UTF16-H"),
            ("CNS1", "UniCNS-UTF16-H"),
            ("Korea1", "UniKS-UTF16-H"),
        ] {
            let pdf = cid_page(collection, encoding);
            let open = || EngineDoc::from_bytes(pdf.clone()).unwrap();
            let old = draw(open());
            let local = draw(open().with_cjk_font(&font));
            assert!(local != old, "{collection}");
            let ink = |x: usize| {
                local
                    .chunks_exact(4)
                    .enumerate()
                    .filter(|(i, p)| (x..x + 72).contains(&(i % 240)) && p[0] < 100)
                    .count()
            };
            assert!(ink(14) > 150 && ink(102) > 150, "{collection}");
            assert!(
                draw(
                    EngineDoc::Streaming(StreamingPdf::from_bytes(pdf.clone()).unwrap())
                        .with_cjk_font(&font)
                ) == local
            );
            assert!(draw(open()) == old);
        }
    }

    // Give a small local substitute distinct outlines for a character and
    // its vertical presentation form. Tests never require a system CJK font.
    fn presentation_font() -> CjkFont {
        let mut data = dejavu::sans::regular().to_vec();
        let font = harfrust::Font::new(dejavu::sans::regular(), 0).unwrap();
        let gid = |c: char| font.charmap().map_unicode(c).unwrap().to_u32();
        let items = [
            (0x300c_u32, gid('A')),
            (0x30fc, gid('-')),
            (0xfe41, gid('O')),
        ];
        let length = 16 + items.len() as u32 * 12;
        let mut cmap = vec![0, 0, 0, 1, 0, 3, 0, 10, 0, 0, 0, 12, 0, 12, 0, 0];
        for v in [length, 0, items.len() as u32] {
            cmap.extend_from_slice(&v.to_be_bytes());
        }
        for (u, gid) in items {
            for v in [u, u, gid] {
                cmap.extend_from_slice(&v.to_be_bytes());
            }
        }
        let offset = data.len() as u32;
        let rec = data[12..]
            .chunks_exact_mut(16)
            .find(|r| &r[..4] == b"cmap")
            .unwrap();
        rec[8..12].copy_from_slice(&offset.to_be_bytes());
        rec[12..16].copy_from_slice(&(cmap.len() as u32).to_be_bytes());
        data.extend_from_slice(&cmap);
        CjkFont::new(data, 0).unwrap()
    }

    fn punctuation_pdf(mapped: &str, horizontal: bool) -> Vec<u8> {
        let stream_data = format!(
            "begincmap 1 begincodespacerange <0000> <FFFF> endcodespacerange \
            1 beginbfchar <0041> <{mapped}> endbfchar endcmap"
        );
        let encoding = if horizontal {
            "Identity-H"
        } else {
            "Identity-V"
        };
        page(
            "/Font << /T 5 0 R >>",
            "BT /T 40 Tf 40 65 Td <0041> Tj ET",
            &[
                format!(
                    "<< /Type /Font /Subtype /Type0 /BaseFont /Regional \
                    /Encoding /{encoding} /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>"
                ),
                "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Regional /DW 1000 \
                    /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 0 >> \
                    /FontDescriptor << /Type /FontDescriptor /FontName /Regional /Flags 4 \
                    /Ascent 880 /Descent -120 /FontBBox [0 -120 1000 880] /ItalicAngle 0 \
                    /StemV 80 /CapHeight 750 >> >>"
                    .into(),
                stream("", &stream_data),
            ],
        )
    }

    #[test]
    fn vertical_substitution_selects_the_vertical_form_only_in_vertical_writing() {
        let font = presentation_font();
        let paint = |mapped, horizontal| {
            draw(
                EngineDoc::from_bytes(punctuation_pdf(mapped, horizontal))
                    .unwrap()
                    .with_cjk_font(&font),
            )
        };
        let vertical = paint("300C", false);
        assert!(vertical.iter().any(|&b| b < 100));
        assert!(vertical == paint("FE41", false));
        assert!(paint("300C", true) != paint("FE41", true));
        let owned = EngineDoc::from_bytes(punctuation_pdf("300C", false))
            .unwrap()
            .with_cjk_font(&presentation_font());
        assert!(draw(owned) == vertical);
        let streamed =
            EngineDoc::Streaming(StreamingPdf::from_bytes(punctuation_pdf("300C", false)).unwrap());
        assert!(draw(streamed.with_cjk_font(&font)) == vertical);
    }

    #[test]
    fn fallback_prolonged_sound_mark_keeps_its_cell_and_turns_upright() {
        let font = presentation_font();
        let glyph = draw(
            EngineDoc::from_bytes(punctuation_pdf("30FC", false))
                .unwrap()
                .with_cjk_font(&font),
        );
        let mut bounds = (240, 240, 0, 0);
        for (i, dot) in glyph.chunks_exact(4).enumerate() {
            if dot[0] < 128 {
                bounds.0 = bounds.0.min(i % 240);
                bounds.1 = bounds.1.min(i / 240);
                bounds.2 = bounds.2.max(i % 240);
                bounds.3 = bounds.3.max(i / 240);
            }
        }
        let (left, top, right, bottom) = bounds;
        assert!(
            right > left && bottom > top && bottom - top > right - left,
            "{bounds:?}"
        );
    }

    #[test]
    fn standard_fonts_and_unrelated_collections_keep_their_normal_resolver() {
        let font = fallback();
        for pdf in [
            page(
                "/Font << /T << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >>",
                "BT /T 20 Tf 10 50 Td (ABC) Tj ET",
                &[],
            ),
            cid_page("Identity", "Identity-H"),
        ] {
            let open = || EngineDoc::from_bytes(pdf.clone()).unwrap();
            assert!(draw(open()) == draw(open().with_cjk_font(&font)));
        }
    }
}
