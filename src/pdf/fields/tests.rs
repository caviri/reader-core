use crate::pdf_fast::test_pdf::{document, stream};
use crate::{FastPdf, Raster};

mod composite;
mod free_text;
mod rich;

fn form(parent: &str, widget: &str) -> Vec<u8> {
    document(&[
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] /NeedAppearances true \
           /DR << /Font << /F#201 7 0 R >> >> /DA (/F#201 12 Tf 0 0 1 rg) >> >>"
            .into(),
        "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Resources << >> \
           /Contents 4 0 R /Annots [6 0 R] >>"
            .into(),
        stream("", ""),
        format!("<< /T (Account) /Kids [6 0 R] {parent} >>"),
        format!("<< /Subtype /Widget /Parent 5 0 R /Rect [20 30 180 70] {widget} >>"),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>".into(),
        stream("/Subtype /Form /BBox [0 0 1 1]", "0 1 0 rg 0 0 1 1 re f"),
    ])
}

fn draw(parent: &str, widget: &str) -> Raster {
    FastPdf::open(form(parent, widget))
        .unwrap()
        .render(0, 1.)
        .unwrap()
}

fn ink(r: &Raster, x: std::ops::Range<usize>, y: std::ops::Range<usize>) -> usize {
    r.rgba
        .chunks_exact(4)
        .enumerate()
        .filter(|(i, p)| {
            x.contains(&(i % r.width as usize))
                && y.contains(&(i / r.width as usize))
                && p[..3].iter().any(|&c| c < 235)
        })
        .count()
}

#[test]
fn text_inherits_the_default_font_and_colour_but_can_override_justification() {
    let parent = "/FT /Tx /Q 2 /V (00-42)";
    let right = draw(parent, "");
    assert!(ink(&right, 140..180, 40..60) > 55);
    assert_eq!(ink(&right, 0..130, 0..100), 0);
    assert!(right.rgba.chunks_exact(4).all(|p| p[2] == 255));
    let middle = draw(parent, "/Q 1");
    assert!(ink(&middle, 80..120, 40..60) > 55);
    assert_eq!(ink(&middle, 130..200, 0..100), 0);
}

#[test]
fn synthesized_text_uses_the_selected_default_and_named_colour_spaces() {
    for paint in [
        ".5 g",
        ".5 sc",
        "/DeviceGray cs .5 sc",
        "/Cool#20Gray cs .5 scn",
    ] {
        // A widget uses AcroForm /DR, a FreeText using the page font uses
        // the page's resources. The same names have different gammas.
        let pdf = document(&[
            "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] \
                /NeedAppearances true /DR 7 0 R >> >>"
                .into(),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 60] /Resources \
                << /Font << /Body 6 0 R >> /ColorSpace << /DefaultGray 10 0 R \
                /Cool#20Gray 10 0 R >> >> /Annots [4 0 R 5 0 R] >>"
                .into(),
            format!(
                "<< /Subtype /Widget /FT /Tx /T (Example) /Rect [0 0 100 60] \
                /DA (/Body 36 Tf {paint}) /V (HI) >>"
            ),
            format!(
                "<< /Subtype /FreeText /Rect [100 0 200 60] /Border [0 0 0] \
                /DA (/Body 36 Tf {paint}) /Contents (HI) >>"
            ),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".into(),
            "<< /Font << /Body 6 0 R >> /ColorSpace 8 0 R >>".into(),
            "<< /DefaultGray 9 0 R /Cool#20Gray 9 0 R >>".into(),
            "[/CalGray << /WhitePoint [.95047 1 1.08883] /Gamma 1 >>]".into(),
            "[/CalGray << /WhitePoint [.95047 1 1.08883] /Gamma 2 >>]".into(),
        ]);
        let direct = FastPdf::open(pdf.clone())
            .unwrap()
            .render_fit(0, 400)
            .unwrap();
        let sparse = crate::StreamingPdf::from_bytes(pdf)
            .unwrap()
            .render_fit(0, 400)
            .unwrap();
        for raster in [&direct, &sparse] {
            let darkest = |half| {
                raster
                    .rgba
                    .chunks_exact(4)
                    .enumerate()
                    .filter(|(i, _)| i % 400 / 200 == half)
                    .map(|(_, p)| p[0])
                    .min()
                    .unwrap()
            };
            assert_eq!([darkest(0), darkest(1)], [188, 137], "{paint}");
        }
    }
}

#[test]
fn inherited_appearances_resolve_indirect_strings_and_colour_families() {
    let render = |appearance: &str, space: &str, family: &str| {
        let pdf = document(&[
            "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] /NeedAppearances true \
                /DR << /Font << /Body#20Text 6 0 R >> /ColorSpace 8 0 R >> >> >>"
                .into(),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 160 70] /Resources << >> \
                /Annots [5 0 R] >>"
                .into(),
            "<< /FT /Tx /T (Address) /V (Office) /Kids [5 0 R] /DA 7 0 R >>".into(),
            "<< /Subtype 12 0 R /Parent 4 0 R /Rect [0 0 160 70] /AP 13 0 R >>".into(),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Courier-Bold /Encoding /WinAnsiEncoding >>"
                .into(),
            format!("% text style\n (/Body#20Text 30 Tf {appearance})"),
            "<< /DefaultGray [/CalGray 9 0 R] /Ink 10 0 R >>".into(),
            "<< /WhitePoint [.95047 1 1.08883] >>".into(),
            space.into(),
            family.into(),
            "/Widget".into(),
            "null".into(),
        ]);
        let direct = FastPdf::open(pdf.clone())
            .unwrap()
            .render_fit(0, 320)
            .unwrap();
        let streamed = crate::StreamingPdf::from_bytes(pdf)
            .unwrap()
            .render_fit(0, 320)
            .unwrap();
        assert!(
            direct.rgba == streamed.rgba,
            "{appearance} {space} {family}"
        );
        direct.rgba
    };
    let red = render("1 0 0 rg", "null", "null");
    let gray = render(".5 g", "null", "null");
    assert!(red.chunks_exact(4).any(|p| p == [255, 0, 0, 255]));
    assert!(gray.chunks_exact(4).any(|p| p == [188, 188, 188, 255]));
    for space in ["/DeviceRGB", "[/DeviceRGB]", "[11 0 R]"] {
        assert!(render("/Ink cs 1 0 0 scn", space, "/DeviceRGB") == red);
    }
    assert!(render("/Ink cs 0 1 1 0 sc", "[/DeviceCMYK]", "null") == red);
    assert!(render("/Ink cs .5 sc", "[11 0 R 9 0 R]", "/CalGray") == gray);
    assert!(render("/Ink cs .5 sc", "/DeviceGray", "null") == gray);
}

#[test]
fn device_colour_operators_in_default_appearances_respect_component_counts() {
    let render = |c: &str| draw("/FT /Tx /V (HI)", &format!("/DA (/F#201 30 Tf {c})"));
    let red = render("1 0 0 rg");
    for paint in ["/DeviceRGB cs 1 0 0 sc", "/DeviceCMYK cs 0 1 1 0 scn"] {
        assert!(red.rgba == render(paint).rgba, "{paint}");
    }
    assert!(render(".25 g").rgba == render("/DeviceGray cs .25 sc").rgba);
    assert!(red.rgba == render("1 0 0 rg .5 sc").rgba);
}

#[test]
fn automatic_size_and_comb_positions_respect_the_text_rectangle() {
    let r = draw(
        "/FT /Tx /V (ABCD) /MaxLen 4 /Ff 16777216",
        "/DA (/F#201 0 Tf 0 g)",
    );
    for x in [40, 80, 120, 160] {
        assert!(ink(&r, x - 13..x + 13, 32..68) > 75, "cell {x}");
    }
    assert_eq!(ink(&r, 0..200, 0..30) + ink(&r, 0..200, 70..100), 0);
}

#[test]
fn button_state_and_background_are_separate_from_the_appearance_stream() {
    let on = draw("/FT /Btn /V /Yes", "/AS /Yes");
    assert!(ink(&on, 80..120, 30..70) > 40);
    assert_eq!(ink(&draw("/FT /Btn /V /Off", ""), 0..200, 0..100), 0);
    let off = draw(
        "/FT /Btn /V /Off",
        "/MK << /BG [0.8] /BC [1 0 0] >> /BS << /W 2 >>",
    );
    let at = |x| &off.rgba[(10000 + x) * 4..][..3];
    assert_eq!(at(100usize), [204; 3]);
    assert_eq!(at(20), [255, 0, 0]);
}

#[test]
fn hidden_fields_and_explicit_blank_artwork_never_regenerate() {
    for widget in ["/F 2", "/F 32", "/AP << /N << >> >>"] {
        assert_eq!(
            ink(&draw("/FT /Tx /V (Private)", widget), 0..200, 0..100),
            0
        );
    }
    let r = draw("/FT /Tx /V (Private)", "/AP << /N 8 0 R >>");
    assert_eq!(ink(&r, 0..200, 0..100), 6400);
    assert!(r.rgba.chunks_exact(4).all(|p| p[1] == 255));
}

#[test]
fn text_cannot_escape_the_rectangle_or_supply_a_paint_operator() {
    let r = draw(
        r"/FT /Tx /V (Test\) Tj ET Q 1 0 0 rg 0 0 200 100 re f \()",
        "/DA (/F#201 19 Tf 0 g 1 0 0 rg 0 0 200 100 re f 0 g)",
    );
    assert!(ink(&r, 20..180, 30..70) > 100);
    assert_eq!(ink(&r, 0..200, 0..100), ink(&r, 20..180, 30..70));
    assert!(r.rgba.chunks_exact(4).all(|p| p[0] == p[1]));
}

#[cfg(feature = "wasm")]
fn selection(parent: &str, widget: &str) -> String {
    crate::wasm::WasmDoc::open(&form(parent, widget))
        .unwrap()
        .page_text(0)
}

#[cfg(feature = "wasm")]
#[test]
fn selection_follows_display_names_and_never_includes_password_values() {
    let label = selection(
        "/FT /Ch /Ff 131072 /V (eu) /Opt [[(eu) (Europe)] [(uk) (United Kingdom)]]",
        "",
    );
    assert!(label.contains("\"text\":\"Europe\""), "{label}");
    let password = selection("/FT /Tx /Ff 8192 /V (MySecret)", "");
    assert!(password.contains("********"), "{password}");
    assert!(!password.contains("MySecret"));
    assert_eq!(selection("/FT /Tx /V (Private)", "/F 32"), "[]");
}

#[cfg(feature = "wasm")]
#[test]
fn list_box_shows_options_in_document_order_starting_at_the_top_index() {
    let lines = selection(
        "/FT /Ch /V (a) /TI 1 /Opt [(C) [(b) (Two)] [(a) (One)]] /I [2]",
        "",
    );
    assert!(lines.contains("Two") && lines.contains("One"), "{lines}");
    assert!(lines.find("Two") < lines.find("One"));
    assert!(!lines.contains("\"text\":\"C\""));
}

#[cfg(feature = "wasm")]
#[test]
fn multiline_and_unicode_use_pdf_text_encoding_and_the_font_encoding() {
    let lines = selection("/FT /Tx /V <FEFF00430061006600E9000D000A20AC> /Ff 4096", "");
    assert!(lines.contains("Café") && lines.contains("€"), "{lines}");
    assert_eq!(lines.matches("\"text\"").count(), 2);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn sparse_page_reading_keeps_the_field_hierarchy_and_default_resources() {
    for (field, widget) in [
        ("/FT /Tx /Q 1 /V (Account)", ""),
        ("/FT /Tx /V (masked) /Ff 8192", "/MK << /R 180 >>"),
        ("/FT /Ch /Ff 131072 /V (r) /Opt [[(r) (Received)]]", ""),
    ] {
        let expected = draw(field, widget);
        assert!(ink(&expected, 0..200, 0..100) > 20);
        let actual = crate::pdf_stream::StreamingPdf::from_bytes(form(field, widget))
            .unwrap()
            .render_fit(0, 200)
            .unwrap();
        assert!(actual.rgba == expected.rgba, "{field}");
    }
}

#[cfg(feature = "wasm")]
#[test]
fn matching_indices_disambiguate_duplicate_export_values_but_stale_ones_lose() {
    let field = "/FT /Ch /Ff 131072 /Opt [[(a) (Red)] [(b) (Blue)] [(a) (Rose)]]";
    for (value, label) in [
        ("/V (a) /I [2]", "Rose"),
        ("/V (b) /I [2]", "Blue"),
        ("/V (a)", "Red"),
        ("/V (Red) /I [1]", "Red"),
    ] {
        let lines = selection(field, value);
        assert!(lines.contains(label), "{value} -> {lines}");
    }
}

#[test]
fn a_text_field_accepts_a_stream_value_and_masks_it_before_layout() {
    let pdf = |flags: u32| {
        document(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Resources << >> /Annots [4 0 R] >>".into(),
        format!("<< /Subtype /Widget /FT /Tx /DA (/Helv 12 Tf 0 g) /Ff {flags} /Rect [20 30 180 70] /V 5 0 R >>"),
        stream("", "PIN 607"),
    ])
    };
    let actual = FastPdf::open(pdf(0)).unwrap().render(0, 1.).unwrap();
    assert!(ink(&actual, 20..180, 30..70) > 40);
    #[cfg(feature = "wasm")]
    for (flags, expected) in [(0, "PIN 607"), (8192, "*******")] {
        let lines = crate::wasm::WasmDoc::open(&pdf(flags))
            .unwrap()
            .page_text(0);
        assert!(lines.contains(expected), "{lines}");
    }
}

#[test]
fn free_text_with_insets_clips_to_its_box_and_composites_once() {
    let pdf = document(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Resources << >> /Annots [4 0 R] >>"
            .into(),
        "<< /Subtype /FreeText /DA (/Helv 12 Tf 0 0 1 rg) /CA 0.5 /C [1 1 0] \
           /Border [0 0 0] /Rect [0 0 200 100] /RD [20 30 40 10] /Contents (New note) >>"
            .into(),
    ]);
    let r = FastPdf::open(pdf).unwrap().render(0, 1.).unwrap();
    let pixel = |x: usize, y: usize| &r.rgba[(y * 200 + x) * 4..][..3];
    assert!(matches!(pixel(150, 60), [255, 255, 126..=129]));
    for (x, y) in [(3, 44), (25, 25), (188, 66), (100, 97)] {
        assert_eq!(pixel(x, y), [255; 3]);
    }
    assert!(r.rgba.chunks_exact(4).any(|p| p[0] < 190 && p[2] > 205));
}

#[cfg(feature = "wasm")]
#[test]
fn logical_copy_preserves_unicode_when_the_simple_font_lacks_the_script() {
    let lines = selection("/FT /Tx /V <FEFF06450631062D06280627>", "");
    assert!(lines.contains("مرحبا"), "{lines}");
}

#[cfg(feature = "unicode-fallback")]
fn unicode_value(text: &str) -> String {
    let hex: String = text.encode_utf16().map(|u| format!("{u:04X}")).collect();
    format!("/FT /Tx /V <FEFF{hex}>")
}

#[cfg(feature = "unicode-fallback")]
#[test]
fn missing_letters_use_distinct_outlines_and_join_in_context() {
    let render = |s| draw(&unicode_value(s), "/Q 2 /DA (/F#201 20 Tf 0 0 1 rg)");
    let arabic = render("مرحبا");
    assert!(ink(&arabic, 110..180, 30..70) > 80);
    assert_eq!(ink(&arabic, 0..110, 0..100), 0);
    assert!(arabic.rgba.chunks_exact(4).all(|p| p[2] == 255));
    assert!(arabic.rgba != render("?????").rgba);
    assert!(render("Δ").rgba != render("Ж").rgba);
    // Lam and alef together form one isolated ligature.
    assert!(render("لا").rgba == render("\u{FEFB}").rgba);
}

#[cfg(all(feature = "unicode-fallback", feature = "wasm"))]
#[test]
fn mixed_direction_text_is_copied_in_logical_order_and_clipped() {
    let value = "الإيصال 123";
    let text = selection(&unicode_value(value), "");
    assert!(text.contains(value), "{text}");
    let clipped = selection(&unicode_value(&format!("ΑΒΓ{}TAIL", "Δ".repeat(40))), "");
    assert!(
        clipped.contains("ΑΒΓ") && !clipped.contains("TAIL"),
        "{clipped}"
    );
    let password = selection(&unicode_value(value), "/Ff 8192");
    assert!(
        !password.contains(value) && password.contains("*****"),
        "{password}"
    );
}

#[test]
fn selected_buttons_use_distinct_local_symbols_and_the_default_ink() {
    let check = "/FT /Btn /V /Yes /DA (/ZaDb 0 Tf 0 .5 0 rg)";
    let radio = "/FT /Btn /Ff 32768 /V /A /DA (/ZaDb 0 Tf 0 .5 0 rg)";
    let mark = |field: &str, label: &str| draw(field, &format!("/AS /A /MK << /CA ({label}) >>"));
    let mut found = std::collections::HashSet::new();
    for c in ["4", "5", "8", "H", "N", "l", "n", "u"] {
        let r = mark(check, c);
        assert!(ink(&r, 80..120, 30..70) > 30, "{c}");
        assert!(
            r.rgba
                .chunks_exact(4)
                .any(|p| p[0] == 0 && p[1].abs_diff(128) < 2 && p[2] == 0),
            "{c}"
        );
        assert!(found.insert(r.rgba), "{c}");
    }
    let checked = draw(check, "");
    assert!(mark(check, "4").rgba == checked.rgba);
    let dot = draw(radio, "/AS /A");
    assert!(mark(check, "l").rgba == dot.rgba);
    assert!(checked.rgba != dot.rgba);
    // Do not activate the entire group based solely on the parent's value.
    for widget in [
        "",
        "/AS /Off",
        "/AS /Off /MK << /CA (8) >>",
        "/AS /A /AP << /N << >> >>",
    ] {
        assert_eq!(ink(&draw(radio, widget), 0..200, 0..100), 0);
    }
}

#[test]
fn check_marks_fit_the_interior_and_never_become_selectable_caption_codes() {
    let parent = "/FT /Btn /V /Selected";
    let widget = "/MK << /CA (n) /BC [1 0 0] >> /BS << /S /B /W 5 >>";
    let r = draw(parent, widget);
    let blue = |p: &[u8]| p[0] < 120 && p[1] < 120 && p[2] > 220;
    let mut count = 0;
    for (i, p) in r.rgba.chunks_exact(4).enumerate() {
        if blue(p) {
            assert!((90..110).contains(&(i % 200)) && (40..60).contains(&(i / 200)));
            count += 1;
        }
    }
    assert!(count > 100);
    #[cfg(feature = "wasm")]
    assert!(!selection(parent, widget).contains('n'));
}
