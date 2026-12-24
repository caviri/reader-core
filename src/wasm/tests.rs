use super::*;
use crate::pdf_fast::test_pdf::{document, page, stream};

mod actual_text;

const FONT: &str = "/Font << /Body 5 0 R >>";
const FACE: &str = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";

fn text(content: &str) -> String {
    let pdf = page(FONT, content, &[FACE.to_owned()]);
    WasmDoc::open(&pdf).unwrap().page_text(0)
}

#[test]
fn copy_preserves_spaces_after_narrow_letters_and_does_not_split_wide_letters() {
    let lines = text("BT /Body 8 Tf 8 70 Td (Wi iii Wide) Tj 0 -20 Td [(Map) -280 (Room)] TJ ET");
    assert!(lines.contains("\"text\":\"Wi iii Wide\""), "{lines}");
    assert!(lines.contains("\"text\":\"Map Room\""), "{lines}");
}

#[test]
fn tracking_is_not_a_word_break_and_real_positioning_still_separates_words() {
    let lines = text(
        "BT /Body 6 Tf 1.5 Tc 3 85 Td (SEA) Tj (SON TWO) Tj \
           0 -14 Td 75 Tz [(N) 40 (orth) -360 (West)] TJ \
           0 -14 Td 100 Tz /ReversedChars BMC [(txeT) -280 (xoB)] TJ EMC \
           0 -14 Td (of) Tj /Span << /ActualText (fi) >> BDC (X) Tj EMC (ce) Tj ET",
    );
    for expected in ["SEASON TWO", "North West", "Text Box", "office"] {
        assert!(lines.contains(expected), "{lines}");
    }
}

#[test]
fn word_gaps_can_be_encoded_by_cancelling_tracking_around_them() {
    let lines = text(
        "BT /Body 9 Tf 2.7 Tc 4 84 Td [(An) 300 (o) 300 (t) 300 (e)] TJ \
         0 -18 Td 2 Tc (A) Tj (B) Tj (.) Tj (. .) Tj ET",
    );
    assert!(lines.contains("A note"), "{lines}");
    assert!(lines.contains("AB"), "{lines}");
    assert!(lines.contains(". . ."), "{lines}");
}

#[test]
fn widely_separated_variables_keep_their_own_word_boundaries() {
    // An equation can place all the variables in one show, then paint
    // the operators with a different font or draw them as paths.
    let lines = text("BT /Body 8 Tf 10 Tc 8 45 Td (xyz) Tj ET");
    assert!(lines.contains("x y z"), "{lines}");
}

#[test]
fn tracking_survives_an_inline_image_and_unrelated_graphics_state() {
    let resources = format!("{FONT} /ExtGState << /Fade << /ca 0.60 >> >>");
    let content = "q BI /W 1 /H 1 /CS /G /BPC 8 ID A EI Q \
                   BT /Body 8 Tf 2 Tc /Fade gs 10 65 Td (Feature) Tj ET";
    let bytes = page(&resources, content, &[FACE.to_owned()]);
    let lines = WasmDoc::open(&bytes).unwrap().page_text(0);
    assert!(lines.contains("Feature"), "{lines}");
}

#[test]
fn tracking_respects_saved_text_state_font_size_and_double_quote() {
    let lines = text(
        "BT /Body 9 Tf 2 Tc 5 85 Td (Top) Tj ET \
         q BT 0 Tc 5 68 Td [(Reset) -280 (Gap)] TJ ET Q \
         BT /Body 5 Tf 5 52 Td (Small) Tj 16 TL 0 1.2 (Next) \" \
            [(One) -300 (Two)] TJ 0 0 (Last) \" ET",
    );
    for expected in ["Top", "Reset Gap", "Small", "NextOne Two", "Last"] {
        assert!(lines.contains(expected), "{lines}");
    }
}

#[test]
fn selection_keeps_ocr_text_without_duplicating_fill_and_stroke() {
    let lines = text("BT /Body 7 Tf 10 85 Td 2 Tr (Overlay) Tj 3 Tr 0 -14 Td (Searchable) Tj ET");
    assert!(lines.contains("\"text\":\"Overlay\""), "{lines}");
    assert!(lines.contains("\"text\":\"Searchable\""), "{lines}");
    assert_eq!(lines.matches("\"text\"").count(), 2, "{lines}");
}

#[test]
fn rotated_pages_keep_whole_words_and_clip_selection_to_visible_text() {
    let pdf = document(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
        format!(
            "<< /Type /Page /Parent 2 0 R /Rotate 90 /MediaBox [0 0 160 100] \
                 /CropBox [40 10 140 90] /Resources << {FONT} >> /Contents 4 0 R >>"
        ),
        stream(
            "",
            "BT /Body 10 Tf 50 30 Td (Book title) Tj 0 75 Td (Off-page) Tj ET",
        ),
        FACE.into(),
    ]);
    let lines = WasmDoc::open(&pdf).unwrap().page_text(0);
    assert!(lines.contains("\"text\":\"Book title\""), "{lines}");
    assert_eq!(lines.matches("\"text\"").count(), 1, "{lines}");
}

#[test]
fn reversed_chars_keep_the_order_of_distinct_strings() {
    for content in ["(olleH) Tj (dlrow ) Tj", "[(olleH) -300 (dlrow)] TJ"] {
        let out = text(&format!(
            "BT /Body 9 Tf 2 40 Td /ReversedChars BMC {content} EMC ET"
        ));
        assert!(out.contains("Hello world"), "{out}");
    }
    // Split on string boundaries, skipping comments, respecting nested
    // marked content and preferring an explicit text replacement.
    let out = text(
        "BT /Body 8 Tf 1 60 Td /ReversedChars BMC /Span BMC \
        [(cba) % (sub)]\n -270 <666564> (ihg)] TJ EMC \
        /Span << /ActualText ( WORD) >> BDC (zzz) Tj EMC EMC ( ok) Tj ET",
    );
    assert!(out.contains("abc defghi WORD ok"), "{out}");
}

#[test]
fn actual_text_empty_spans_and_nonbreaking_spaces_preserve_word_boundaries() {
    let out = text(
        "BT /Body 10 Tf 10 60 Td (some) Tj \
        /Span << /ActualText () >> BDC (X) Tj EMC (one) Tj ET",
    );
    assert!(out.contains("someone"), "{out}");
    let out = text(
        "BT /Body 10 Tf 10 60 Td /Span << /ActualText (A) >> BDC (P) Tj EMC \
        /Span << /ActualText <FEFF00A0> >> BDC (Q) Tj EMC \
        /Span << /ActualText (B) >> BDC (R) Tj EMC ET",
    );
    assert!(out.contains("A\u{a0}B"), "{out}");
}

#[test]
fn selection_respects_clip_winding_and_restores_outer_clips() {
    let out = text(
        "q 0 0 100 100 re 10 10 80 80 re W* n q 0 0 100 70 re W n \
        BT /Body 8 Tf 30 40 Td (Hidden) Tj ET Q \
        /Span << /ActualText (Artwork) >> BDC 20 20 10 10 re f EMC \
        BT /Body 6 Tf 2 94 Td (Seen) Tj ET Q BT /Body 8 Tf 30 40 Td (After) Tj ET",
    );
    assert!(!out.contains("Hidden") && !out.contains("Artwork"), "{out}");
    assert!(out.contains("Seen") && out.contains("After"), "{out}");
    let out = text(
        "q 0 0 100 100 re 10 10 80 80 re W n \
        BT /Body 9 Tf 20 40 Td (Twice) Tj ET Q",
    );
    assert!(out.contains("Twice"), "{out}");
    let out = text(
        "q 0 0 m 100 0 l 0 100 l W n BT /Body 7 Tf 60 60 Td (Hidden) Tj ET \
        BT /Body 8 Tf 10 20 Td (Seen) Tj ET Q",
    );
    assert!(!out.contains("Hidden") && out.contains("Seen"), "{out}");
}

fn cropped_text_field(crop: &str, value: &str, flags: u32) -> WasmDoc {
    let pdf = document(&[
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] \
         /DA (/F 12 Tf 0 g) /DR << /Font << /F 6 0 R >> >> >> >>"
            .into(),
        "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 260 40] /CropBox [{crop}] \
                 /Resources << >> /Contents 4 0 R /Annots [5 0 R] >>"
        ),
        stream("", ""),
        format!(
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T (Sample) /Rect [10 5 250 35] \
                 /MaxLen 5 /Ff {flags} /V {value} >>"
        ),
        FACE.into(),
    ]);
    WasmDoc::open(&pdf).unwrap()
}

#[test]
fn comb_selection_joins_only_visible_cells_and_obeys_max_len() {
    let full = cropped_text_field("0 0 260 40", "(7402100)", 1 << 24).page_text(0);
    assert!(full.contains("\"text\":\"74021\""), "{full}");
    let mid = cropped_text_field("58 0 202 40", "(74021)", 1 << 24).page_text(0);
    assert!(mid.contains("\"text\":\"402\""), "{mid}");
}

#[cfg(feature = "unicode-fallback")]
#[test]
fn unicode_comb_cells_draw_their_own_outlines() {
    let mut greek = cropped_text_field("0 0 260 40", "<FEFF03A9003103B2>", 1 << 24);
    let mut ascii = cropped_text_field("0 0 260 40", "(?1?)", 1 << 24);
    let line = greek.page_text(0);
    assert!(line.contains("\"text\":\"Ω1β\""), "{line}");
    let a = greek.render_page(0, 520).unwrap().take_data();
    let b = ascii.render_page(0, 520).unwrap().take_data();
    assert!(a != b);
}

#[cfg(feature = "unicode-fallback")]
#[test]
fn generated_unicode_appearance_omits_cropped_characters() {
    let doc = cropped_text_field(
        "50 0 260 40",
        "<FEFF00480049004400440045004E03A903A903A903A9>",
        0,
    );
    let line = doc.page_text(0);
    assert!(line.contains('Ω') && !line.contains("HIDDEN"), "{line}");
}

#[test]
fn columns_do_not_share_a_selection_rectangle() {
    let lines = text("BT /Body 6 Tf 3 72 Td (Left) Tj 60 0 Td (Right) Tj ET");
    assert_eq!(lines.matches("\"text\"").count(), 2, "{lines}");
}

#[test]
fn rounded_dimensions_cannot_exceed_the_browser_pixel_budget() {
    use crate::pdf::PageTarget;
    for height in 1..=1000 {
        let edge = render_edge(8192, 1000., f64::from(height));
        let (w, h, _) = PageTarget::Fit(edge)
            .resolve(1000., f64::from(height))
            .unwrap();
        assert!(w.max(h) <= 6400 && w * h <= 32_000_000, "{w}x{h}");
    }
}

#[test]
fn fit_checks_the_actual_aspect_ratio_at_the_pixel_limit() {
    // At 6400 px this page is just over 5000.5 px tall. Rounding
    // the paper size to f32 first would round the height down instead.
    let edge = render_edge(6400, 1001., 782.109454);
    assert_eq!(edge, 6399);
}

#[test]
fn tagged_text_replaces_a_span_once_and_preserves_its_neighbours() {
    let lines = text(
        "BT /Body 9 Tf 7 65 Td (of) Tj \
           /Span << /ActualText <FEFF00660069> >> BDC \
              /Em BMC (x) Tj EMC (y) Tj EMC (ce) Tj \
           /Span << /ActualText () >> BDC (.) Tj EMC ET",
    );
    assert!(lines.contains("\"text\":\"office\""), "{lines}");
    assert_eq!(lines.matches("\"text\"").count(), 1, "{lines}");
}

#[test]
fn replacement_text_understands_pdf_doc_and_unicode_encodings() {
    let lines = text(
        "BT /Body 9 Tf 7 65 Td \
           /Span << /ActualText <8084A0> >> BDC (X) Tj EMC \
           0 -14 Td /Span << /ActualText <EFBBBFC3A9> >> BDC (Y) Tj EMC \
           0 -14 Td /Span << /ActualText <FEFFD83DDE80> >> BDC (Z) Tj EMC ET",
    );
    for word in ["•—€", "é", "🚀"] {
        assert!(lines.contains(word), "{lines}");
    }
}

#[test]
fn adjacent_actual_text_is_a_character_substitution_and_can_contain_language_tags() {
    let lines = text(
        "BT /Body 10 Tf 10 70 Td \
          /Span << /ActualText <FEFF001B656E5553001B0063006F> >> BDC (X) Tj EMC \
          10 0 Td /Span << /ActualText (de) >> BDC (Y) Tj EMC ET",
    );
    assert!(lines.contains("\"text\":\"code\""), "{lines}");
}

#[test]
fn tagged_vector_letters_get_a_selection_rectangle() {
    let lines = text(
        "/Span << /ActualText (L) >> BDC \
         20 40 2 10 re 20 40 7 2 re f EMC \
         /Artifact << /ActualText (.) >> BDC 30 40 2 2 re f EMC",
    );
    assert!(lines.contains("\"text\":\"L.\""), "{lines}");
    assert!(lines.contains("\"x\":0.20000"), "{lines}");
    assert!(lines.contains("\"w\":0.12000"), "{lines}");
}

#[test]
fn visible_replacements_respect_the_page_structure_parent_tree() {
    let pdf = document(&[
        "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R /MarkInfo << /Marked true >> >>"
            .into(),
        "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /StructParents 19 \
           /Contents 4 0 R /Resources << {FONT} >> >>"
        ),
        stream(
            "",
            "/P << /MCID 0 >> BDC BT /Body 9 Tf 10 50 Td (AB) Tj ET EMC",
        ),
        FACE.into(),
        "<< /Type /StructTreeRoot /K [7 0 R] /ParentTree << /Kids [8 0 R] >> >>".into(),
        "<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K 0 /ActualText (Access) >>".into(),
        "<< /Limits [19 19] /Nums [19 [7 0 R]] >>".into(),
    ]);
    let lines = WasmDoc::open(&pdf).unwrap().page_text(0);
    assert!(lines.contains("\"text\":\"Access\""), "{lines}");
}

#[test]
fn selection_respects_local_clip_bounds_and_restoration() {
    let lines = text(
        "q 5 40 50 20 re W n \
           BT /Body 8 Tf 10 50 Td (Seen) Tj 0 -20 Td (Clipped) Tj ET \
         Q BT /Body 8 Tf 10 15 Td (Visible) Tj ET",
    );
    assert!(
        lines.contains("Seen") && lines.contains("Visible"),
        "{lines}"
    );
    assert!(!lines.contains("Clipped"), "{lines}");
}

#[test]
fn preflight_also_applies_to_extraction() {
    let content = "q ".repeat(6000) + "BT /Body 8 Tf 5 70 Td (too deep) Tj ET";
    assert_eq!(text(&content), "[]");
}

#[test]
fn the_browser_can_measure_paint_and_copy_deeply_nested_pages() {
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Count 1 /Kids [3 0 R] /MediaBox [10 -20 110 30] \
           /Resources << /Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>".into(),
    ];
    for id in 3..2400 {
        objects.push(format!(
            "<< /Type /Pages /Parent {} 0 R /Count 1 /Kids [{} 0 R] >>",
            id - 1,
            id + 1
        ));
    }
    objects.push("<< /Type /Page /Parent 2399 0 R /UserUnit 2 /Contents 2401 0 R >>".into());
    objects.push(stream(
        "",
        "0 0 1 rg 10 -20 100 50 re f 1 g BT /F 11 Tf 25 -4 Td (Layered) Tj ET",
    ));
    let mut doc = WasmDoc::open(&document(&objects)).unwrap();
    assert_eq!(
        (doc.page_count(), doc.page_width(0), doc.page_height(0)),
        (1, 200., 100.)
    );
    assert!(doc.page_text(0).contains("Layered"));
    let r = doc.render_page(0, 180).unwrap();
    assert_eq!((r.width, r.height), (180, 90));
    assert_eq!(&r.data[..4], [0, 0, 255, 255]);
    assert!(doc.page_thumb_blob(0, 80, 40).is_none());
    assert_eq!(doc.page_text(1), "[]");
}

#[test]
fn browser_rendering_and_copy_agree_when_layer_expressions_override_policy() {
    let pdf = document(&[
        "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [6 0 R 7 0 R] \
           /D << /ON [6 0 R] /OFF [7 0 R] >> >> >>".into(),
        "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 100] /Contents 4 0 R \
                 /Resources << {FONT} /Properties << /First 8 0 R /Second 9 0 R >> >> >>"),
        stream("", "/OC /First BDC 0 0 1 rg 0 0 120 100 re f BT 1 g /Body 12 Tf 20 40 Td (Visible) Tj ET EMC \
                    /OC /Second BDC 1 0 0 rg 0 0 120 100 re f BT /Body 12 Tf 20 20 Td (Hidden) Tj ET EMC"),
        FACE.into(),
        "<< /Type /OCG /Name (One) >>".into(),
        "<< /Type /OCG /Name (Two) >>".into(),
        "<< /Type /OCMD /OCGs [7 0 R] /VE [/And 6 0 R [/Not 7 0 R]] >>".into(),
        "<< /Type /OCMD /OCGs [6 0 R] /VE [/Not 6 0 R] >>".into(),
    ]);
    let mut doc = WasmDoc::open(&pdf).unwrap();
    for _ in 0..2 {
        let lines = doc.page_text(0);
        assert!(
            lines.contains("Visible") && !lines.contains("Hidden"),
            "{lines}"
        );
        assert_eq!(
            &doc.render_page(0, 120).unwrap().data[..4],
            [0, 0, 255, 255]
        );
    }
}

#[test]
fn copying_a_scan_needs_neither_a_decoded_image_nor_valid_image_pixels() {
    let pdf = page(
        &format!("{FONT} /XObject << /Scan 6 0 R >>"),
        "/Figure << /ActualText (Sketch) >> BDC q 40 0 0 20 20 30 cm /Scan Do Q EMC \
          BT 3 Tr /Body 12 Tf 20 75 Td (Overlay) Tj ET",
        &[
            FACE.into(),
            stream(
                "/Type /XObject /Subtype /Image /Width 20000 /Height 20000 \
          /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode",
                "damaged",
            ),
        ],
    );
    let lines = WasmDoc::open(&pdf).unwrap().page_text(0);
    assert!(
        lines.contains("Overlay") && lines.contains("Sketch"),
        "{lines}"
    );
    assert!(lines.contains("\"w\":0.40000"), "{lines}");
}

#[test]
fn the_same_mcid_belongs_to_different_scopes_on_the_page_and_in_a_form() {
    for compressed in [false, true] {
        for named in [false, true] {
            let props = if named { "/Label" } else { "<< /MCID 0 >>" };
            let form = format!("/Span {props} BDC BT /Body 9 Tf 5 40 Td (FORM) Tj ET EMC");
            let content = if compressed {
                use std::io::Write;
                let mut w =
                    flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
                w.write_all(form.as_bytes()).unwrap();
                w.finish().unwrap()
            } else {
                form.as_bytes().to_vec()
            };
            let filter = if compressed {
                "/Filter /FlateDecode"
            } else {
                ""
            };
            let res = format!("{FONT} /Properties << /Label << /MCID 0 >> >>");
            let mut bytes = document(&[
                "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R >>".into(),
                "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
                format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 120] /StructParents 0 \
                 /Contents 4 0 R /Resources << {res} /XObject << /Stamp 8 0 R /Extra 10 0 R >> >> >>"),
                stream("", &format!("/Span {props} BDC BT /Body 9 Tf 5 80 Td (PAGE) Tj ET EMC /Stamp Do /Extra Do")),
                FACE.into(),
                "<< /Type /StructTreeRoot /K [7 0 R 9 0 R] /ParentTree << /Kids [11 0 R 12 0 R] >> >>".into(),
                "<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K 0 /ActualText (PageLabel) >>".into(),
                stream(&format!("/Type /XObject /Subtype /Form /BBox [0 0 120 120] /StructParents 1 /Resources << {res} >> {filter}"),&"~".repeat(content.len())),
                "<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K [<< /Type /MCR /Pg 3 0 R /Stm 8 0 R /MCID 0 >>] /ActualText (FormLabel) >>".into(),
                stream(&format!("/Type /XObject /Subtype /Form /BBox [0 0 120 120] /Resources << {res} >>"), &format!("/Span {props} BDC BT /Body 9 Tf 5 10 Td (EXTRA) Tj ET EMC")),
                "<< /Limits [0 0] /Nums [0 [7 0 R]] >>".into(),
                "<< /Limits [1 1] /Nums [1 [9 0 R]] >>".into(),
            ]);
            let pos = bytes.iter().position(|b| *b == b'~').unwrap();
            bytes[pos..pos + content.len()].copy_from_slice(&content);
            let direct = WasmDoc::open(&bytes).unwrap().page_text(0);
            let sparse = WasmDoc {
                inner: RefCell::new(EngineDoc::Streaming(
                    crate::StreamingPdf::from_bytes(bytes).unwrap(),
                )),
                persistent: FastPersistentState::new(),
            }
            .page_text(0);
            for out in [&direct, &sparse] {
                assert_eq!(out.matches("PageLabel").count(), 1, "{out}");
                assert_eq!(out.matches("FormLabel").count(), 1, "{out}");
                assert!(out.contains("EXTRA"), "{out}");
                assert!(!out.contains("PAGE") && !out.contains("FORM"), "{out}");
            }
            assert_eq!(direct, sparse);
        }
    }
}

#[test]
fn reversed_strings_keep_their_boundaries_inside_nested_forms() {
    for compressed in [false, true] {
        let source = b"BT /Body 9 Tf 1 40 Td /ReversedChars BMC [(olleH) -300 (dlrow)] TJ EMC ET";
        let mut data = source.to_vec();
        let mut filter = "";
        if compressed {
            use std::io::Write;
            let mut encoder =
                flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
            encoder.write_all(source).unwrap();
            data = encoder.finish().unwrap();
            filter = "/Filter /FlateDecode";
        }
        let form = "/Type /XObject /Subtype /Form /BBox [0 0 100 100]";
        let mut bytes = page(
            "/XObject << /Wrapper 6 0 R >>",
            "/Wrapper Do",
            &[
                FACE.into(),
                stream(
                    &format!("{form} /Resources << /XObject << /Child 7 0 R >> >>"),
                    "/Child Do",
                ),
                stream(
                    &format!("{form} /Resources << {FONT} >> {filter}"),
                    &"~".repeat(data.len()),
                ),
            ],
        );
        let pos = bytes.iter().position(|b| *b == b'~').unwrap();
        bytes[pos..pos + data.len()].copy_from_slice(&data);
        let direct = WasmDoc::open(&bytes).unwrap().page_text(0);
        let sparse = WasmDoc {
            inner: RefCell::new(EngineDoc::Streaming(
                crate::StreamingPdf::from_bytes(bytes).unwrap(),
            )),
            persistent: FastPersistentState::new(),
        }
        .page_text(0);
        assert!(direct.contains("Hello world"), "{direct}");
        assert_eq!(direct, sparse);
    }
}

#[test]
fn vertical_cid_advances_do_not_become_spaces_between_characters() {
    let unicode=stream("","begincmap 1 begincodespacerange <0000> <FFFF> endcodespacerange \
                   4 beginbfchar <0001> <6F22> <0002> <5B57> <0003> <3000> <0004> <00A0> endbfchar endcmap");
    for metrics in [
        "/DW2 [870 -1450]",
        "/DW2 [870 -900] /W2 [1 4 -1500 500 850]",
        "/W2 [1 [-1350 500 880 -1700 500 880]]",
    ] {
        let bytes = page(
            "/Font << /Text 5 0 R >>",
            "BT /Text 10 Tf 74 90 Td <00010002> Tj <00010002> Tj \
            1 0 0 1 44 90 Tm <000100030002> Tj 1 0 0 1 14 90 Tm <000100040002> Tj ET",
            &[
                "<< /Type /Font /Subtype /Type0 /BaseFont /Example /Encoding /Identity-V \
                /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>"
                    .into(),
                format!(
                    "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Example {metrics} \
                /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 0 >> >>"
                ),
                unicode.clone(),
            ],
        );
        let out = WasmDoc::open(&bytes).unwrap().page_text(0);
        for line in ["漢字漢字", "漢\u{3000}字", "漢\u{a0}字"] {
            assert!(out.contains(line), "{metrics} {out}");
        }
        assert_eq!(out.matches("\"text\":").count(), 3, "{out}");
    }
}

#[test]
fn text_on_upright_fixed_stamps_matches_the_raster_at_each_edge() {
    let pdf = document(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 /Rotate 90 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 120] /UserUnit 2 \
         /Resources << >> /Annots [4 0 R] >>"
            .into(),
        "<< /Type /Annot /Subtype /Stamp /F 24 /Rect [30 30 50 45] /AP << /N 5 0 R >> >>".into(),
        stream(
            &format!("/Subtype /Form /BBox [0 0 20 15] /Resources << /Font << /Body {FACE} >> >>"),
            "BT /Body 10 Tf 1 4 Td (H) Tj ET",
        ),
    ]);
    for inner in [
        EngineDoc::from_bytes(pdf.clone()).unwrap(),
        EngineDoc::Streaming(crate::StreamingPdf::from_bytes(pdf).unwrap()),
    ] {
        let mut doc = WasmDoc {
            inner: RefCell::new(inner),
            persistent: FastPersistentState::new(),
        };
        for edge in [360, 240, 600, 360] {
            let r = doc.render_page(0, edge).unwrap();
            let lines = doc.page_text_at_size(0, edge);
            assert!(lines.contains("\"text\":\"H\""), "{lines}");
            let coord = |name| -> f64 {
                let key = format!("\"{name}\":");
                let (_, s) = lines.split_once(key.as_str()).unwrap();
                s.split([',', '}']).next().unwrap().parse::<f64>().unwrap() * f64::from(r.width)
            };
            // The page rotates around the stamp's upper-left anchor.
            // Its text stays horizontal and 20 px high at every edge.
            assert!(
                (coord("x") - (f64::from(edge) * 0.375 + 2.)).abs() < 0.02,
                "{edge} {lines}"
            );
            assert!((coord("h") - 20.).abs() < 0.02, "{lines}");
            let mut count = 0;
            for (i, p) in r.data.chunks_exact(4).enumerate() {
                if p[0] < 180 {
                    count += 1;
                    let x = (i % r.width as usize) as f64 + 0.5;
                    let y = (i / r.width as usize) as f64 + 0.5;
                    assert!(x >= coord("x") - 1. && x <= coord("x") + coord("w") + 1.);
                    assert!(y >= coord("y") - 1. && y <= coord("y") + coord("h") + 1.);
                }
            }
            assert!(count > 15);
        }
    }
}
