use super::{document, stream, FastPdf};
use crate::{CjkFont, EngineDoc, StreamingPdf};
use read_fonts::{FontRef, TableProvider};

const WIDGET: &str = "/Subtype /Widget /FT /Tx /T (Name) /V <FEFF03A9002003B2>";
const NOTE: &str = "/Subtype /FreeText /Contents <FEFF03A9002003B2>";

// Character codes, Unicode scalars and embedded glyph IDs are deliberately
// different. Code 0020 takes its /W width, never the DA's word spacing.
fn embedded(annot: &str, encoding: &str, extra: &str, reference: Option<&str>) -> Vec<u8> {
    let bytes = dejavu::serif::regular();
    let font = FontRef::new(bytes).unwrap();
    let cmap = font.cmap().unwrap().best_subtable().unwrap().2;
    let mut ids = vec![0u8; 2 * 182];
    for (cid, ch) in [
        (32, ' '),
        (42, '*'),
        (175, '𝐴'),
        (176, ' '),
        (177, 'Ω'),
        (178, 'β'),
        (179, 'Ω'),
        (180, 'A'),
        (181, 'B'),
    ] {
        let gid = cmap.map_codepoint(ch).unwrap().to_u32() as u16;
        ids[cid * 2..][..2].copy_from_slice(&gid.to_be_bytes());
    }
    let map = format!(
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
        /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def \
        /CMapName /Test-UCS def /CMapType 2 def \
        1 begincodespacerange <0000> <FFFF> endcodespacerange \
        3 beginbfchar <0020> <0020> <002A> <002A> <00AF> <D835DC34> endbfchar \
        2 beginbfrange <00B1> <00B2> [<03A9> <03B2>] <00B4> <00B5> <0041> endbfrange \
        {extra} endcmap CMapName currentdict /CMap defineresource pop end end"
    );
    let ap = if reference.is_some() {
        "/AP << /N 10 0 R >>"
    } else {
        ""
    };
    let (resources, form) = if annot == NOTE {
        ("/Font << /Body 5 0 R >>", "")
    } else {
        (
            "",
            "/AcroForm << /Fields [4 0 R] /DR << /Font << /Body 5 0 R >> >> >>",
        )
    };
    let mut pdf = document(&[
        format!("<< /Type /Catalog /Pages 2 0 R {form} >>"),
        "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 180 60] /Resources << {resources} >> /Annots [4 0 R] >>"),
        format!("<< {annot} /Rect [0 0 180 60] /Border [0 0 0] /Q 2 /DA (/Body 30 Tf 2 Tc 41 Tw 0 g) {ap} >>"),
        format!("<< /Type /Font /Subtype /Type0 /BaseFont /DejaVuSerif /Encoding /{encoding} /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>"),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /DejaVuSerif /DW 950 /W [32 [400] 177 177 850] \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /CIDToGIDMap 9 0 R \
             /FontDescriptor << /Type /FontDescriptor /FontName /DejaVuSerif /FontFile2 8 0 R /Flags 4 \
             /FontBBox [-770 -350 2100 1120] /Ascent 930 /Descent -230 /ItalicAngle 0 /CapHeight 730 /StemV 80 >> >>".into(),
        stream("", &map),
        stream(&format!("/Length1 {}", bytes.len()), &"z".repeat(bytes.len())),
        stream("", &"j".repeat(ids.len())),
        stream("/Subtype /Form /BBox [0 0 180 60] /Resources << /Font << /Body 5 0 R >> >>", reference.unwrap_or("")),
    ]);
    for (marker, data) in [(b'z', bytes), (b'j', ids.as_slice())] {
        let at = pdf.windows(16).position(|s| s == [marker; 16]).unwrap();
        pdf[at..][..data.len()].copy_from_slice(data);
    }
    pdf
}

fn render(pdf: Vec<u8>) -> Vec<u8> {
    let direct = FastPdf::open(pdf.clone())
        .unwrap()
        .render_fit(0, 360)
        .unwrap();
    let sparse = StreamingPdf::from_bytes(pdf)
        .unwrap()
        .render_fit(0, 360)
        .unwrap();
    assert!(direct.rgba == sparse.rgba);
    direct.rgba
}

#[test]
fn generated_type0_text_matches_an_explicit_appearance_at_cid_widths() {
    // Width is 30 × (.85 + .40 + .95) + 3 × 2 = 72. Only the widget has a 2 pt inset.
    for (annot, x, y) in [(WIDGET, 106, 21), (NOTE, 108, 36)] {
        let reference = format!("BT /Body 30 Tf 2 Tc {x} {y} Td <00B1002000B2> Tj ET");
        let expected = render(embedded(annot, "Identity-H", "", Some(&reference)));
        assert!(expected.chunks_exact(4).filter(|p| p[0] < 90).count() > 500);
        let actual = render(embedded(annot, "Identity-H", "", None));
        assert!(actual == expected, "{annot}");
    }
    let comb = format!("{WIDGET} /Ff 16777216 /MaxLen 3");
    let reference = "BT /Body 30 Tf 16.25 21 Td <00B1> Tj 1 0 0 1 134.75 21 Tm <00B2> Tj ET";
    assert!(
        render(embedded(&comb, "Identity-H", "", None))
            == render(embedded(&comb, "Identity-H", "", Some(reference)))
    );
    let math = "/Subtype /Widget /FT /Tx /T (Variable) /V <FEFFD835DC34>";
    let reference = "BT /Body 30 Tf 147.5 21 Td <00AF> Tj ET";
    assert!(
        render(embedded(math, "Identity-H", "", None))
            == render(embedded(math, "Identity-H", "", Some(reference)))
    );
}

#[test]
fn an_ambiguous_or_missing_cid_mapping_keeps_the_unicode_fallback() {
    let fallback = render(embedded(WIDGET, "Identity-V", "", None));
    let ambiguous = "1 beginbfchar <00B3> <03A9> endbfchar";
    assert!(render(embedded(WIDGET, "Identity-H", ambiguous, None)) == fallback);
    let mut absent = embedded(WIDGET, "Identity-H", "", None);
    let at = absent.windows(10).position(|s| s == b"/ToUnicode").unwrap();
    absent[at..at + 16].fill(b' ');
    assert!(render(absent) == fallback);
    assert!(render(embedded(WIDGET, "Identity-H", "", None)) != fallback);
    let partial = "/Subtype /Widget /FT /Tx /T (Letters) /V (AZ)";
    let fallback = render(embedded(partial, "Identity-V", "", None));
    // Missing Unicode mapping, empty outline and missing glyph ID.
    for extra in [
        "",
        "1 beginbfchar <00B0> <005A> endbfchar",
        "1 beginbfchar <00B6> <005A> endbfchar",
    ] {
        assert!(
            render(embedded(partial, "Identity-H", extra, None)) == fallback,
            "{extra}"
        );
    }
}

#[cfg(feature = "wasm")]
#[test]
fn selection_uses_logical_unicode_and_never_exposes_the_password() {
    let text = |annot: &str| {
        crate::wasm::WasmDoc::open(&embedded(annot, "Identity-H", "", None))
            .unwrap()
            .page_text(0)
    };
    for annot in [WIDGET, NOTE, &format!("{WIDGET} /Ff 16777216 /MaxLen 3")] {
        let lines = text(annot);
        assert!(lines.contains("Ω β"), "{lines}");
    }
    let masked = text(&format!("{WIDGET} /Ff 8192"));
    assert!(masked.contains("***") && !masked.contains('Ω'), "{masked}");
    let math = text("/Subtype /Widget /FT /Tx /T (Variable) /V <FEFFD835DC34>");
    assert!(math.contains('𝐴'), "{math}");
}

#[test]
fn a_registered_horizontal_unicode_cmap_uses_the_supplied_local_face() {
    let face = CjkFont::new(dejavu::serif::regular().to_vec(), 0).unwrap();
    let draw = |encoding: &str, ordering: &str, codes: &str, value: &str, explicit: bool| {
        let ap = if explicit { "/AP << /N 7 0 R >>" } else { "" };
        let pdf = document(&[
            "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] /DR << /Font << /Main 5 0 R >> >> >> >>".into(),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 180 60] /Resources << >> /Annots [4 0 R] >>".into(),
            format!("<< /Subtype /Widget /FT /Tx /T (Title) /V {value} /Rect [0 0 180 60] /DA (/Main 30 Tf 0 g) {ap} >>"),
            format!("<< /Type /Font /Subtype /Type0 /BaseFont /Publisher /Encoding /{encoding} /DescendantFonts [6 0 R] >>"),
            format!("<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Publisher /DW 1200 \
                 /CIDSystemInfo << /Registry (Adobe) /Ordering ({ordering}) /Supplement 9 >> \
                 /FontDescriptor << /Type /FontDescriptor /FontName /Publisher /Flags 4 /Ascent 840 /Descent -160 \
                 /FontBBox [0 -160 1000 900] /CapHeight 720 /StemV 80 /ItalicAngle 0 >> >>"),
            stream("/Subtype /Form /BBox [0 0 180 60] /Resources << /Font << /Main 5 0 R >> >>", &format!("BT /Main 30 Tf 2 21 Td <{codes}> Tj ET")),
        ]);
        let render = |doc: EngineDoc| {
            doc.with_cjk_font(&face)
                .session()
                .render_fit(0, 360)
                .unwrap()
                .rgba
        };
        let direct = render(EngineDoc::from_bytes(pdf.clone()).unwrap());
        assert!(
            direct == render(EngineDoc::Streaming(StreamingPdf::from_bytes(pdf).unwrap())),
            "projection {encoding} {explicit}"
        );
        direct
    };
    for (encoding, ordering, codes) in [
        ("UniGB-UTF16-H", "GB1", "00410062"),
        ("UniJIS-UCS2-H", "Japan1", "00410062"),
        ("UniAKR-UTF8-H", "KR", "4162"),
        ("UniAKR-UTF16-H", "KR", "00410062"),
        ("UniAKR-UTF32-H", "KR", "0000004100000062"),
    ] {
        let reference = draw(encoding, ordering, codes, "(Ab)", true);
        assert!(
            reference.chunks_exact(4).filter(|p| p[0] < 90).count() > 400,
            "{encoding}"
        );
        assert!(
            draw(encoding, ordering, codes, "(Ab)", false) == reference,
            "{encoding}"
        );
    }
    // A full-width exclamation mark is absent from the local face. Its CID
    // must not be used as a glyph index for an unrelated Latin character.
    let missing = |encoding| draw(encoding, "GB1", "", "<FEFFFF01>", false);
    assert!(missing("UniGB-UTF16-H") == missing("UniGB-UTF16-V"));
}
