#[cfg(feature = "unicode-fallback")]
use super::ink;
use super::{document, stream, FastPdf, Raster};
use crate::StreamingPdf;

// The same font is available to the default appearance and the explicit
// reference. The page uses generous margins to expose any escaped ink.
fn note(font: &str, text: &str, width: u32, style: &str, reference: Option<&str>) -> Vec<u8> {
    let hex: String = text.encode_utf16().map(|u| format!("{u:04X}")).collect();
    let ap = if reference.is_some() {
        "/AP << /N 6 0 R >>"
    } else {
        ""
    };
    document(&[
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [] /DR << /Font << /Face 5 0 R >> >> >> >>".into(),
        "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 80] /Resources << >> /Annots [4 0 R] >>".into(),
        format!("<< /Type /Annot /Subtype /FreeText /Rect [10 10 {} 70] /Contents <FEFF{hex}> /DA (/Face 10 Tf 0 0 1 rg) {style} {ap} >>",10 + width),
        format!("<< /Type /Font /Subtype /Type1 /BaseFont /{font} /Encoding /WinAnsiEncoding >>"),
        stream(&format!("/Type /XObject /Subtype /Form /BBox [0 0 {width} 60] /Resources << /Font << /Face 5 0 R >> >>"),reference.unwrap_or("")),
    ])
}

fn render(pdf: Vec<u8>) -> Raster {
    let direct = FastPdf::open(pdf.clone())
        .unwrap()
        .render_fit(0, 400)
        .unwrap();
    let streamed = StreamingPdf::from_bytes(pdf)
        .unwrap()
        .render_fit(0, 400)
        .unwrap();
    assert!(direct.rgba == streamed.rgba);
    direct
}

#[test]
fn free_text_wraps_at_the_inside_edge_of_its_border() {
    // Six Courier letters at 10 points occupy exactly 36 points.
    for (style, width, x, y) in [
        ("/Border [0 0 0]", 36, 0, 52),
        ("/BS << /W 0 >> /Q 2 /RD [4 6 8 10]", 50, 6, 46),
        ("/BS << /W 2 >> /Q 1 /RD [4 6 8 10]", 52, 6, 44),
    ] {
        let draw = |ap: Option<&str>| render(note("Courier", "ABCDEF", width, style, ap));
        let expected = draw(Some(&format!(
            "BT /Face 10 Tf 0 0 1 rg {x} {y} Td (ABCDEF) Tj ET"
        )));
        // Compare only blue text. The explicit appearance omits the border.
        let text = |r: &Raster| {
            r.rgba
                .chunks_exact(4)
                .map(|p| p[2].saturating_sub(p[0]))
                .collect::<Vec<_>>()
        };
        assert!(text(&draw(None)) == text(&expected), "{style}");
    }
}

#[test]
fn a_separator_after_a_full_line_does_not_create_an_empty_line() {
    let draw = |ap: Option<&str>| render(note("Courier", "ABCD EFGH", 24, "/Border [0 0 0]", ap));
    let expected = draw(Some(
        "BT /Face 10 Tf 0 0 1 rg 0 52 Td (ABCD) Tj 0 -12 Td (EFGH) Tj ET",
    ));
    assert!(draw(None).rgba == expected.rgba);
}

#[cfg(feature = "unicode-fallback")]
#[test]
fn a_missing_letter_keeps_its_neighbours_in_the_selected_face() {
    // Eight Helvetica 'l' advances (8 x 2.22 pt) and a Greek letter in
    // the bundled face (7.64 pt) fit. A whole-line substitution would wrap.
    let draw = |ap: Option<&str>| render(note("Helvetica", "llllΩllll", 26, "/Border [0 0 0]", ap));
    let actual = draw(None);
    assert_eq!(ink(&actual, 0..400, 84..320), 0);
    assert!(ink(&actual, 116..144, 40..84) > 100);
    use read_fonts::{FontRef, TableProvider};
    let face = FontRef::new(dejavu::sans::regular()).unwrap();
    let y = 60.
        - 10. * f64::from(face.os2().unwrap().us_win_ascent())
            / f64::from(face.head().unwrap().units_per_em());
    let prefix = draw(Some(&format!(
        "BT /Face 10 Tf 0 0 1 rg 0 {y} Td (llll) Tj ET"
    )));
    for y in 40..84 {
        let start = (y * 400 + 40) * 4;
        assert!(actual.rgba[start..start + 34 * 4] == prefix.rgba[start..start + 34 * 4]);
    }
}

#[test]
fn nonbreaking_spaces_keep_the_selected_font_advance() {
    let draw = |text| render(note("Courier", text, 36, "/Border [0 0 0]", None));
    assert!(draw("Hi\u{a0}\u{a0}AB").rgba == draw("Hi  AB").rgba);
}

#[cfg(all(feature = "unicode-fallback", feature = "wasm"))]
#[test]
fn mixed_script_free_text_copies_once_in_logical_order() {
    for text in [
        "Číslo 12",
        "Αθήνα – Αθήνα",
        "Журнал 42",
        "سجل 123",
        "A\u{301}bc",
    ] {
        let pdf = note("Times-Roman", text, 80, "/Border [0 0 0]", None);
        let lines = crate::wasm::WasmDoc::open(&pdf).unwrap().page_text(0);
        assert_eq!(lines.matches(text).count(), 1, "{lines}");
    }
}

#[cfg(feature = "unicode-fallback")]
#[test]
fn the_top_line_reserves_room_for_diacritics() {
    for text in ["É\rÉ", "Č\rČ", "أ\rأ"] {
        let r = render(note("Helvetica", text, 60, "/Border [0 0 0]", None));
        // A 12 point line pitch at 4x scale. The top accent must be whole.
        let (y, stride) = (36 * 400 * 4, 48 * 400 * 4);
        assert!(
            r.rgba[y..y + stride] == r.rgba[y + stride..y + 2 * stride],
            "{text}"
        );
    }
}

#[cfg(all(feature = "unicode-fallback", feature = "wasm"))]
#[test]
fn an_overwide_cluster_never_leaves_its_accent_on_a_separate_line() {
    let pdf = note("Helvetica", "A\u{301}B", 6, "/Border [0 0 0]", None);
    let lines = crate::wasm::WasmDoc::open(&pdf).unwrap().page_text(0);
    assert!(lines.contains("A\u{301}"), "{lines}");
}

#[test]
fn an_overwide_glyph_cannot_overpaint_the_border() {
    let r = render(note("Helvetica", "W", 7, "/BS << /W 2 >>", None));
    let mut count = 0;
    for (i, p) in r.rgba.chunks_exact(4).enumerate() {
        if p[2] > p[0] {
            count += 1;
            assert!((48..60).contains(&(i % 400)) && (48..272).contains(&(i / 400)));
        }
    }
    assert!(count > 0);
}

#[test]
fn authored_free_text_ignores_generated_styles_and_opacity() {
    let appearance = "0 1 0 rg 0 0 30 60 re f";
    let r = render(note(
        "Courier",
        "Hidden",
        30,
        "/BS << /W 2 >> /CA 0 /RD [4 6 8 10]",
        Some(appearance),
    ));
    assert_eq!(
        r.rgba
            .chunks_exact(4)
            .filter(|p| p[..3] == [0, 255, 0])
            .count(),
        120 * 240
    );
}

#[test]
fn free_text_callout_uses_the_first_endpoint_in_page_space() {
    // The text rectangle starts at (50,20) in page space. Its left edge
    // is 40 points to the right of the appearance's origin.
    let shape = "/RD [40 10 0 10] /BS << /W 2 >> /IT /FreeTextCallout /LE /Square";
    for (coords, explicit) in [
        ("18 40 50 40", "8 30 m 40 30 l S 2 24 12 12 re S"),
        (
            "18 28 30 40 50 40",
            "8 18 m 20 30 l 40 30 l S 8 9.51472 m 16.48528 18 l 8 26.48528 l -0.48528 18 l h S",
        ),
    ] {
        let reference = format!("2 w {explicit} 41 11 38 38 re S");
        let style = format!("{shape} /CL [{coords}]");
        let expected = render(note("Courier", "", 80, &style, Some(&reference)));
        for rotation in [0, 90, 180, 270] {
            let doc = note(
                "Courier",
                "",
                80,
                &format!("{style} /Rotate {rotation}"),
                None,
            );
            let actual = render(doc);
            let diff = actual
                .rgba
                .iter()
                .zip(&expected.rgba)
                .filter(|(a, b)| a.abs_diff(**b) > 2)
                .count();
            assert!(diff < 20, "{rotation} {coords} {diff}");
        }
    }
}

#[test]
fn callouts_share_opacity_and_leave_unrelated_text_alone() {
    let shape = "/RD [40 10 0 10] /BS << /W 2 >> /CA .5";
    let paint = |style: &str| {
        render(note(
            "Helvetica",
            "Details",
            80,
            &format!("{shape} {style}"),
            None,
        ))
    };
    let ordinary = paint("");
    let details = "/IT /FreeTextCallout /CL [18 40 50 40]";
    for unrelated in [
        "/CL [18 40 50 40]",
        "/IT /FreeText /CL [18 40 50 40]",
        "/IT /FreeTextCallout /CL [18 40 50 40 22]",
        "/IT /FreeTextCallout /CL [18 40 50 40 22 26 18 38]",
    ] {
        assert!(paint(unrelated).rgba == ordinary.rgba);
    }
    let arrow = paint(&format!("{details} /LE /ClosedArrow"));
    let line = paint(details);
    let gray = |r: &Raster, x: usize, y: usize| r.rgba[(4 * (80 - y) * 400 + 4 * x) * 4];
    for x in 19..50 {
        assert!((126..=129).contains(&gray(&arrow, x, 40)), "{x}");
    }
    assert!(gray(&arrow, 26, 44) < 150);
    assert_eq!(gray(&line, 26, 44), 255);
    for y in 0..320 {
        let first = (y * 400 + 201) * 4;
        let end = (y + 1) * 400 * 4;
        assert!(arrow.rgba[first..end] == ordinary.rgba[first..end]);
    }
    let explicit = note(
        "Helvetica",
        "Details",
        80,
        &format!("{shape} {details}"),
        Some(""),
    );
    assert!(render(explicit).rgba.iter().all(|&v| v == 255));
}
