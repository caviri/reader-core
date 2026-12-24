use super::*;

fn xml(body: &str) -> String {
    format!(
        r#"<body xmlns="http://www.w3.org/1999/xhtml" xmlns:xfa="http://www.xfa.org/schema/xfa-data/1.0" xfa:contentType="text/html">{body}</body>"#
    )
}

fn rich(body: &str) -> String {
    format!("/FT /Tx /Ff 33554432 /V (stale) /RV ({})", xml(body))
}

#[test]
fn a_rich_field_takes_its_text_and_shared_style_from_xhtml() {
    let field = rich(
        r#"<p style="text-align:right; font-size:14pt; color:rgb(0,128,0)">A <span>&amp;</span> B</p>"#,
    );
    let actual = draw(&field, "");
    let expected = draw(
        "/FT /Tx /V (A & B) /Q 2 /DA (/F#201 14 Tf 0 0.50196078 0 rg)",
        "",
    );
    assert!(actual.rgba == expected.rgba);
    let streamed = crate::StreamingPdf::from_bytes(form(&field, ""))
        .unwrap()
        .render_fit(0, 200)
        .unwrap();
    assert!(actual.rgba == streamed.rgba);
    let plain = format!(
        "{} /DS (color:#008000; font:14pt Courier; text-align:right)",
        rich("<p>A &amp; B</p>")
    );
    assert!(draw(&plain, "").rgba == expected.rgba);
    for flags in ["/F 2", "/AP << /N << >> >>"] {
        assert_eq!(ink(&draw(&field, flags), 0..200, 0..100), 0);
    }
}

#[test]
fn rich_text_streams_on_a_parent_are_preserved_when_extracting_one_page() {
    let mut values = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Annots [5 0 R] /Resources << >> >>".into(),
        "<< /FT /Tx /T (Plant) /Ff 33558528 /Kids [5 0 R] /DA (/Helv 10 Tf 0 g) /DS 7 0 R /RV 6 0 R >>".into(),
        "<< /Type /Annot /Subtype /Widget /Rect [20 20 180 80] /Parent 4 0 R >>".into(),
        stream("",&xml("<p>Part &#35;7</p><p>Second line</p>")),
        "(text-align:center; color:#00ff00)".into(),
    ];
    let pdf = document(&values);
    let direct = FastPdf::open(pdf.clone())
        .unwrap()
        .render_fit(0, 200)
        .unwrap();
    let stream = crate::StreamingPdf::from_bytes(pdf.clone())
        .unwrap()
        .render_fit(0, 200)
        .unwrap();
    assert!(direct.rgba == stream.rgba);
    assert!(ink(&direct, 65..135, 21..34) > 24);
    assert!(ink(&direct, 65..135, 34..48) > 25);
    assert!(direct.rgba.chunks_exact(4).all(|p| p[1] == 255));
    #[cfg(feature = "wasm")]
    {
        let text = crate::wasm::WasmDoc::open(&pdf).unwrap().page_text(0);
        assert!(
            text.contains("Part #7") && text.contains("Second line"),
            "{text}"
        );
    }
    values[3] = values[3].replace("33558528", "33566720");
    let masked = document(&values);
    let hidden = FastPdf::open(masked.clone())
        .unwrap()
        .render_fit(0, 200)
        .unwrap();
    assert!(ink(&hidden, 0..200, 0..100) > 0);
    #[cfg(feature = "wasm")]
    {
        let text = crate::wasm::WasmDoc::open(&masked).unwrap().page_text(0);
        assert!(
            text.contains("****") && !text.contains("Part") && !text.contains("Second"),
            "{text}"
        );
    }
}

#[test]
fn free_text_and_captions_can_use_rich_text_without_a_flat_copy() {
    let source = xml("<p>Detail</p>");
    for subtype in [
        "/FreeText /Border [0 0 0]",
        "/Line /L [10 50 190 50] /Cap true",
    ] {
        let create = |value: &str| {
            document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Resources << >> /Annots [4 0 R] >>".into(),
            format!("<< /Subtype {subtype} /Rect [10 25 190 75] /DA (/Helv 10 Tf 0 g) {value} >>"),
        ])
        };
        let expected = create("/Contents (Detail)");
        let bytes = create(&format!("/RC ({source})"));
        let raster = |b| FastPdf::open(b).unwrap().render_fit(0, 200).unwrap().rgba;
        assert!(raster(expected) == raster(bytes.clone()), "{subtype}");
        #[cfg(feature = "wasm")]
        assert!(crate::wasm::WasmDoc::open(&bytes)
            .unwrap()
            .page_text(0)
            .contains("Detail"));
    }
}

#[test]
fn unknown_markup_entities_and_excessive_nesting_use_the_flat_alternative() {
    let baseline = draw("/FT /Tx /V (stale)", "");
    for bad in [
        xml("<p>text</p><script>bad</script>"),
        xml("<p>bad &x;</p>"),
        format!("<!DOCTYPE body [<!ENTITY x 'bad'>]>{}", xml("<p>&x;</p>")),
        xml("<p>unclosed"),
        xml(&format!("{}x{}", "<span>".repeat(90), "</span>".repeat(90))),
        xml(&"<b>x</b>".repeat(2100)),
        xml(&"<span>word</span>".repeat(5000)),
        xml("<p><bad:span>text</bad:span></p>"),
        xml(r#"<p xmlns="urn:unsupported">text</p>"#),
    ] {
        let field = format!("/FT /Tx /V (stale) /Ff 33554432 /RV ({bad})");
        assert!(draw(&field, "").rgba == baseline.rgba);
    }
}

#[test]
fn mixed_runs_keep_spaces_and_use_the_default_for_unspecified_properties() {
    let markup = xml(r#"
      <p><span style="color:#ff0000">A  &amp; </span><b>B</b></p>
      <p><span xml:space="preserve">  á&#160;β  </span><br/>финал</p>
    "#);
    let (text, attrs) =
        super::super::rich::read(&markup, "text-align:center; color:#00ff00; font-size:12pt")
            .unwrap();
    assert_eq!(text, "A & B\n  á\u{a0}β  \nфинал");
    assert_eq!(attrs.common.align, Some(1));
    assert!(attrs.runs.len() >= 3);
    let field = format!(
        "{} /DS (text-align:center; color:#00ff00; font-size:12pt)",
        rich(r#"<p><span style="color:#ff0000">A  &amp; </span><b>B</b></p>"#)
    );
    let page = draw(&field, "");
    let red = color_bounds(&page, 0);
    let green = color_bounds(&page, 1);
    assert!(
        red.0 > 74 && red.2 < green.0 && green.2 < 125,
        "{red:?} {green:?}"
    );
}

#[test]
fn unicode_rich_values_and_standard_faces_match_explicit_font_resources() {
    let text = "Crédit";
    for (body, face) in [
        (
            format!("<p><i><b>{text}</b></i></p>"),
            "Courier-BoldOblique",
        ),
        (
            format!(r#"<p style="font: italic 12pt Times New Roman">{text}</p>"#),
            "Times-Italic",
        ),
        (
            format!(r#"<p style="font-family:Arial;font-weight:700">{text}</p>"#),
            "Helvetica-Bold",
        ),
    ] {
        let utf16 = |s: &str| {
            let hex: String = s.encode_utf16().map(|v| format!("{v:04X}")).collect();
            format!("<FEFF{hex}>")
        };
        let field = format!("/FT /Tx /Ff 33554432 /V (stale) /RV {}", utf16(&xml(&body)));
        let reference = document(&[
            "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] /NeedAppearances true /DR << /Font << /F 5 0 R >> >> /DA (/F 12 Tf 0 0 1 rg) >> >>".into(),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Resources << >> /Annots [4 0 R] >>".into(),
            format!("<< /Subtype /Widget /T (Account) /FT /Tx /V {} /Rect [20 30 180 70] >>",utf16(text)),
            format!("<< /Type /Font /Subtype /Type1 /BaseFont /{face} /Encoding /WinAnsiEncoding >>"),
        ]);
        let expected = FastPdf::open(reference).unwrap().render(0, 1.).unwrap();
        assert!(ink(&expected, 0..200, 0..100) > 36);
        assert!(draw(&field, "").rgba == expected.rgba, "{face}");
        assert!(
            draw(&field.replace("33554432", "0"), "").rgba == draw("/FT /Tx /V (stale)", "").rgba
        );
    }
}

fn color_bounds(page: &Raster, channel: usize) -> (usize, usize, usize, usize) {
    let mut bounds = (usize::MAX, usize::MAX, 0, 0);
    for (i, px) in page.rgba.chunks_exact(4).enumerate() {
        if px[channel] > 245 && px[(channel + 1) % 3] < 160 && px[(channel + 2) % 3] < 160 {
            let (x, y) = (i % page.width as usize, i / page.width as usize);
            bounds.0 = bounds.0.min(x);
            bounds.1 = bounds.1.min(y);
            bounds.2 = bounds.2.max(x);
            bounds.3 = bounds.3.max(y);
        }
    }
    assert_ne!(bounds.0, usize::MAX, "missing channel {channel}");
    bounds
}

#[test]
fn a_multiline_value_preserves_the_size_and_alignment_of_each_paragraph() {
    let field = rich(
        r##"
        <p style="color:#ff0000; text-align:left; font-size:10pt"><i><b>First</b></i></p>
        <p style="color:#00ff00; text-align:right; font-size:16pt">Next</p>"##,
    )
    .replace("33554432", "33558528");
    let page = draw(&field, "");
    let a = color_bounds(&page, 0);
    let b = color_bounds(&page, 1);
    assert!(
        a.0 < 25 && a.2 < 55 && b.0 > 129 && b.2 > 174,
        "{a:?} {b:?}"
    );
    assert!(a.3 < b.1 && b.3 - b.1 > a.3 - a.1, "{a:?} {b:?}");
    let streamed = crate::StreamingPdf::from_bytes(form(&field, ""))
        .unwrap()
        .render_fit(0, 200)
        .unwrap();
    assert!(page.rgba == streamed.rgba);
    #[cfg(feature = "wasm")]
    {
        let text = crate::wasm::WasmDoc::open(&form(&field, ""))
            .unwrap()
            .page_text(0);
        assert!(text.contains("First") && text.contains("Next"), "{text}");
    }
}

#[test]
fn inline_styles_preserve_the_baseline_shift_ink_and_logical_text() {
    let field = rich(
        r##"<p>CO<span style="color:#ff0000;vertical-align:-4pt;font-size:9pt">2</span> <span style="color:rgb(0,255,0);text-decoration:underline">data</span></p>"##,
    );
    let page = draw(&field, "");
    let base = color_bounds(&page, 2);
    let sub = color_bounds(&page, 0);
    let next = color_bounds(&page, 1);
    assert!(
        base.2 < sub.0 && sub.2 < next.0,
        "{base:?} {sub:?} {next:?}"
    );
    assert!(sub.3 >= base.3 + 3 && sub.1 > base.1, "{base:?} {sub:?}");
    let line_ink = |y| {
        page.rgba
            .chunks_exact(4)
            .skip(y * 200)
            .take(200)
            .filter(|p| p[1] > 240 && p[0] < 200 && p[2] < 200)
            .count()
    };
    assert!((base.3 + 1..=base.3 + 4).any(|y| line_ink(y) >= 25));
    #[cfg(feature = "wasm")]
    {
        let doc = crate::wasm::WasmDoc::open(&form(&field, "")).unwrap();
        let text = doc.page_text(0);
        assert!(text.contains("CO2 data"), "{text}");
    }
}

#[test]
fn styled_text_uses_the_same_font_metrics_after_extracting_the_page() {
    // The bold font is not named by /DA. Its own dictionary supplies
    // different advances, which must be preserved in the single-page view.
    let make = |font: &str, field: &str| {
        document(&[
            format!("<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] /NeedAppearances true /DR 8 0 R /DA (/{font} 18 Tf 0 g) >> >>"),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 220 80] /Resources << >> /Annots [5 0 R] >>".into(),
            format!("<< /FT /Tx /T (Notice) /Kids [5 0 R] /V (ABAB) /Q 2 {field} >>"),
            "<< /Type /Annot /Subtype /Widget /Parent 4 0 R /Rect [10 12 210 68] >>".into(),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>".into(),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding /FirstChar 65 /LastChar 66 /Widths [870 750] /FontDescriptor 10 0 R >>".into(),
            "<< /Font 9 0 R >>".into(),
            "<< /Body 6 0 R /Emph#20Face 7 0 R >>".into(),
            "<< /Type /FontDescriptor /FontName /Helvetica-Bold /FontBBox [-200 -300 1200 950] /Ascent 800 /Descent -200 /CapHeight 740 /Flags 32 /ItalicAngle 0 /StemV 140 >>".into(),
            "(font: bold 18pt Helvetica)".into(),
            stream("", &xml("<p>ABAB</p>")),
        ])
    };
    let draw = |bytes: Vec<u8>, streaming| {
        if streaming {
            crate::StreamingPdf::from_bytes(bytes)
                .unwrap()
                .render_fit(0, 440)
                .unwrap()
                .rgba
        } else {
            FastPdf::open(bytes)
                .unwrap()
                .render_fit(0, 440)
                .unwrap()
                .rgba
        }
    };
    let explicit = make("Emph#20Face", "");
    let expected = draw(explicit.clone(), false);
    assert!(expected.iter().any(|&v| v < 128));
    assert!(expected == draw(explicit, true));
    let tests = [
        "/Ff 33554432 /DS 11 0 R /RV 12 0 R".to_string(),
        format!(
            "/Ff 33554432 /RV ({})",
            xml(r#"<p style="font: bold 18pt Helvetica">ABAB</p>"#)
        ),
        format!(
            "/Ff 33554432 /DS (font: 18pt Helvetica) /RV ({})",
            xml("<p><b>ABAB</b></p>")
        ),
    ];
    for field in tests {
        let bytes = make("Body", &field);
        let direct = draw(bytes.clone(), false);
        let streamed = draw(bytes, true);
        assert!(
            direct == expected,
            "direct page ignored the declared font for {field}"
        );
        let delta = direct.iter().zip(&streamed).filter(|(a, b)| a != b).count();
        assert_eq!(delta, 0, "projection changed {delta} channels in {field}");
    }
}

#[test]
fn collapsed_separator_keeps_the_metrics_of_its_source_span() {
    // One U+0020 between letters is preserved by ordinary white-space
    // collapsing. Its width belongs to the span in which it appeared.
    let paint = |attr: &str| {
        draw(
            &rich(&format!(
                r##"<p><span {attr} style="font-size:10pt;color:#ff0000">A </span><span style="font-size:20pt;color:#00ff00">B</span></p>"##
            )),
            "",
        )
    };
    let explicit = paint(r#"xml:space="preserve""#);
    let plain = paint("");
    assert_eq!(color_bounds(&plain, 0), color_bounds(&explicit, 0));
    assert_eq!(color_bounds(&plain, 1), color_bounds(&explicit, 1));
    assert!(plain.rgba == explicit.rgba);
}

#[test]
fn adding_a_second_color_keeps_the_first_free_text_accent_visible() {
    let render = |style: &str| {
        let markup = xml(&format!(r#"<p>&#201;</p><p {style}>&#201;</p>"#));
        let page=document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 80] /Resources << /Font << /F 5 0 R >> >> /Annots [4 0 R] >>".into(),
            format!("<< /Type /Annot /Subtype /FreeText /Rect [10 10 90 70] /Border [0 0 0] /RC ({markup}) /DS (font-size:10pt) /DA (/F 10 Tf 0 0 1 rg) >>"),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".into()
        ]);
        FastPdf::open(page).unwrap().render_fit(0, 400).unwrap()
    };
    let plain = render("");
    let mixed = render(r##"style="color:#ff0000""##);
    let span = 85 * 400 * 4;
    let ink = |r: &Raster| {
        r.rgba[..span]
            .chunks_exact(4)
            .filter(|px| px[0] < 240)
            .count()
    };
    assert_eq!(
        ink(&plain),
        ink(&mixed),
        "changing the second line cannot clip the first"
    );
    assert!(plain.rgba[..span] == mixed.rgba[..span]);
}

#[test]
fn auto_sized_fields_keep_the_inline_colors_when_they_shrink_to_fit() {
    for (part, size) in [("AB", 36), ("ABCDE", 26)] {
        // With a 2pt inset a 160x40 box allows a 36pt em at most.
        // Ten Courier glyphs occupy 6 em, so the long value fits at 26pt.
        let paint = |n: i32| {
            let body = format!(
                r##"<p><span style="color:#ff0000">{part}</span><span style="color:#00ff00">{part}</span></p>"##
            );
            draw(
                &format!(
                    "{} /DS (font-family:Courier) /DA (/F#201 {n} Tf 0 0 1 rg)",
                    rich(&body)
                ),
                "",
            )
        };
        let expected = paint(size);
        let actual = paint(0);
        assert_eq!(color_bounds(&actual, 0), color_bounds(&expected, 0));
        assert_eq!(color_bounds(&actual, 1), color_bounds(&expected, 1));
        assert!(actual.rgba == expected.rgba);
    }
}

#[test]
fn appending_other_fonts_to_dr_does_not_change_face_choice_when_extracting_a_page() {
    let mut deltas = Vec::new();
    for (count, earlier) in [(32, ""), (16, "/Zz 7 0 R")] {
        let additional = (0..count)
            .map(|i| format!("/S{i} 5 0 R "))
            .collect::<String>();
        let body = xml("<p>ABAB</p>");
        let bytes=document(&[
            format!("<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] /NeedAppearances true /DR << /Font << /Body 5 0 R {earlier} {additional}/Aa 6 0 R >> >> /DA (/Body 17 Tf 0 g) >> >>"),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 220 80] /Resources << >> /Annots [4 0 R] >>".into(),
            format!("<< /Type /Annot /Subtype /Widget /FT /Tx /T (Notice) /Ff 33554432 /Rect [10 12 210 68] /V (ABAB) /Q 2 /DS (font: bold 17pt Helvetica) /RV ({body}) >>"),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>".into(),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding /FirstChar 65 /LastChar 66 /Widths [870 750] /FontDescriptor 8 0 R >>".into(),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>".into(),
            "<< /Type /FontDescriptor /FontName /Helvetica-Bold /FontBBox [-200 -300 1200 950] /Ascent 800 /Descent -200 /CapHeight 740 /Flags 32 /ItalicAngle 0 /StemV 140 >>".into(),
        ]);
        let direct = FastPdf::open(bytes.clone())
            .unwrap()
            .render_fit(0, 440)
            .unwrap();
        let projected = crate::StreamingPdf::from_bytes(bytes)
            .unwrap()
            .render_fit(0, 440)
            .unwrap();
        assert!(direct.rgba.iter().any(|&c| c < 128));
        deltas.push(
            direct
                .rgba
                .iter()
                .zip(&projected.rgba)
                .filter(|(a, b)| a != b)
                .count(),
        );
    }
    assert_eq!(deltas, vec![0, 0]);
}
