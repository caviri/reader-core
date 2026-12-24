//! The six adjacent plates exercise marked content, inherited state, a
//! Form, an image and a group referenced from inside a nested expression.

use super::{test_pdf, FastPdf, StreamingPdf};
use crate::Raster;

fn plates(view: bool, membership: &str, form: &str) -> Vec<u8> {
    test_pdf(&objects(view, membership, form))
}

fn objects(view: bool, membership: &str, form: &str) -> Vec<Vec<u8>> {
    let stream = |dict: &str, content: &[u8]| {
        [
            format!("<< {dict} /Length {} >>\nstream\n", content.len()).into_bytes(),
            content.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat()
    };
    let mode = if view {
        "/ON [6 0 R] /OFF [5 0 R] /AS 12 0 R"
    } else {
        "/ON [5 0 R] /OFF [6 0 R]"
    };
    vec![
        format!("<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [5 0 R 6 0 R] /D << {mode} >> >> >>").into_bytes(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 20] /Contents 4 0 R \
             /Resources << /Properties << /Front 8 0 R /Back 6 0 R /Screen 5 0 R >> \
             /XObject << /Plate 9 0 R /Swatch 10 0 R >> >> >>".to_vec(),
        stream("", b"/OC /Front BDC 1 0 0 rg 0 0 20 20 re f EMC \
                 /OC /Back BDC 0 1 0 rg 20 0 20 20 re f EMC 40 0 20 20 re f \
                 /Plate Do q 20 0 0 20 80 0 cm /Swatch Do Q \
                 /OC /Screen BDC 0 1 1 rg 100 0 20 20 re f EMC"),
        b"<< /Type /OCG /Name (Screen) /Usage 13 0 R >>".to_vec(),
        b"<< /Type /OCG /Name (Back) /Usage << /View << /ViewState /OFF >> /Print << /PrintState /ON >> >> >>".to_vec(),
        b"[/Not 6 0 R]".to_vec(),
        format!("<< /Type /OCMD {membership} >>").into_bytes(),
        stream(&format!("/Type /XObject /Subtype /Form /BBox [60 0 80 20] /Resources << >> /OC {form}"),
            b"0 0 1 rg 60 0 20 20 re f"),
        stream("/Type /XObject /Subtype /Image /ColorSpace /DeviceRGB /BitsPerComponent 8 /Width 1 /Height 1 /OC 5 0 R",
            &[255, 0, 255]),
        b"<< /Type /OCMD /VE [/Not 5 0 R] /OCGs [5 0 R] >>".to_vec(),
        b"[14 0 R << /Event /Print /Category [/Print] /OCGs [5 0 R 6 0 R] >>]".to_vec(),
        b"<< /View << /ViewState /ON >> /Print << /PrintState /OFF >> >>".to_vec(),
        b"<< /Event /View /Category [/View] /OCGs 15 0 R >>".to_vec(),
        b"[5 0 R 6 0 R]".to_vec(),
    ]
}

fn colors(raster: Raster) -> Vec<[u8; 3]> {
    (0..6)
        .map(|i| {
            let offset = 4 * (10 * 120 + 20 * i + 10);
            raster.rgba[offset..offset + 3].try_into().unwrap()
        })
        .collect()
}

fn screen_check(bytes: Vec<u8>) {
    let expected = [
        [255, 0, 0],
        [255, 255, 255],
        [0, 255, 0],
        [255, 255, 255],
        [255, 0, 255],
        [0, 255, 255],
    ];
    let fast = FastPdf::open(bytes.clone()).unwrap();
    let mut streamed = StreamingPdf::from_bytes(bytes).unwrap();
    assert_eq!(
        colors(fast.render_fit(0, 120).unwrap()),
        expected,
        "in memory"
    );
    assert_eq!(
        colors(streamed.render_fit(0, 120).unwrap()),
        expected,
        "streaming"
    );
}

#[test]
fn expressions_override_policy_for_marks_and_forms() {
    screen_check(plates(
        false,
        "/VE [/And 5 0 R 7 0 R] /P /AnyOn /OCGs [6 0 R]",
        "11 0 R",
    ));
}

#[test]
fn view_rules_apply_to_marks_and_images_and_leave_hidden_state_changes() {
    screen_check(plates(true, "/OCGs [5 0 R]", "6 0 R"));
}

#[test]
fn direct_form_membership_and_legacy_policy_fallback() {
    screen_check(plates(
        false,
        "/VE [/Not 5 0 R 6 0 R] /OCGs [5 0 R]",
        "<< /Type /OCMD /VE [/Not 5 0 R] /OCGs [5 0 R] >>",
    ));
}

#[test]
fn true_and_false_expressions_work_even_with_a_disabled_first_operand() {
    screen_check(plates(
        false,
        "/VE [/Or 6 0 R [/Not 6 0 R]] /OCGs [6 0 R]",
        "<< /Type /OCMD /VE [/And 6 0 R [/Not 6 0 R]] /OCGs [5 0 R] >>",
    ));
}

#[test]
fn legacy_policies_and_equivalent_expressions_need_no_copy() {
    for membership in [
        "/P /AnyOn /OCGs [5 0 R]",
        "/VE [/And 5 0 R 7 0 R] /OCGs [5 0 R]",
    ] {
        let bytes = plates(false, membership, "6 0 R");
        let fast = FastPdf::open(bytes.clone()).unwrap();
        assert!(!super::optional::requires_view(fast.page(0).unwrap()));
        screen_check(bytes);
    }
}

#[test]
fn a_cycle_in_an_indirect_expression_falls_back_to_policy() {
    let mut objects = objects(false, "/VE 7 0 R /OCGs [5 0 R]", "6 0 R");
    objects[6] = b"[/Not 7 0 R]".to_vec();
    screen_check(test_pdf(&objects));
}

#[test]
fn expression_inside_a_form_uses_that_forms_properties() {
    let mut objects = objects(false, "/OCGs [5 0 R]", "5 0 R");
    let ops = "/OC /Hide BDC 0 0 1 rg 60 0 20 20 re f EMC";
    objects[8] = format!(
        "<< /Type /XObject /Subtype /Form /BBox [60 0 80 20] \
        /Resources << /Properties << /Hide 11 0 R >> >> /Length {} >>\nstream\n{ops}\nendstream",
        ops.len()
    )
    .into_bytes();
    screen_check(test_pdf(&objects));
}

fn paired_resources(name: &str, inline: bool, rules: &str, scope: &str) -> Vec<u8> {
    let inner = format!("<< /Type /OCMD {rules} >>");
    let value = if inline { &inner } else { "7 0 R" };
    let resources = format!("/Properties << /Layer {value} >>");
    let marks = "/OC /Layer BDC 1 0 0 rg 0 0 100 100 re f EMC";
    let (page_res, annotation, ops) = match scope {
        "page" => (resources.as_str(), "", marks),
        "form" => ("/XObject << /Form 8 0 R >>", "", "/Form Do"),
        "annotation" => ("", "/Annots [9 0 R]", ""),
        "nested" => ("", "/Annots [10 0 R]", ""),
        "indirect" => ("/Properties 12 0 R", "", marks),
        _ => unreachable!(),
    };
    let form = |res: &str, ops: &str| {
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] \
            /Resources << {res} >> /Length {} >>\nstream\n{ops}\nendstream",
            ops.len()
        )
    };
    let objects = [
        format!("<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [5 0 R 6 0 R] \
                 /D << /Name ({name}) /ON [5 0 R] /OFF [6 0 R] >> >> >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] {annotation} \
                 /Resources << {page_res} >> /Contents 4 0 R >>"),
        format!("<< /Length {} >>\nstream\n{ops}\nendstream", ops.len()),
        "<< /Type /OCG /Name (On) >>".into(),
        "<< /Type /OCG /Name (Off) >>".into(),
        inner.clone(),
        form(&resources, marks),
        "<< /Type /Annot /Subtype /Square /Rect [0 0 100 100] /AP << /N 8 0 R >> >>".into(),
        "<< /Type /Annot /Subtype /Stamp /Rect [0 0 100 100] /AP << /N << /Shown 11 0 R >> >> /AS /Shown >>".into(),
        form("/XObject << /Nested 8 0 R >>", "/Nested Do"),
        format!("<< /Layer {value} >>"),
        "[5 0 R 6 0 R]".into(),
        "[/Not 5 0 R]".into(),
    ];
    test_pdf(
        &objects
            .into_iter()
            .map(String::into_bytes)
            .collect::<Vec<_>>(),
    )
}

#[test]
fn named_membership_uses_the_same_policy_in_all_resource_scopes() {
    for scope in ["page", "form", "annotation", "nested", "indirect"] {
        for inline in [true, false] {
            for (rules, shown) in [
                ("/VE [/Not 5 0 R] /OCGs [5 0 R]", false),
                ("/VE 14 0 R /OCGs [5 0 R]", false),
                ("/VE [/Not 6 0 R] /OCGs [6 0 R]", true),
                ("/P /AllOn /OCGs [5 0 R 6 0 R]", false),
                ("/P /AllOn /OCGs 13 0 R", false),
                ("/P /AnyOn /OCGs 13 0 R", true),
                ("/P /AnyOff /OCGs 5 0 R", false),
                ("/P /AnyOff /OCGs 6 0 R", true),
            ] {
                let data = paired_resources("View", inline, rules, scope);
                let fast = FastPdf::open(data.clone())
                    .unwrap()
                    .render_fit(0, 64)
                    .unwrap();
                let sparse = StreamingPdf::from_bytes(data)
                    .unwrap()
                    .render_fit(0, 64)
                    .unwrap();
                for (kind, result) in [("memory", fast), ("stream", sparse)] {
                    let center = (32 * 64 + 32) * 4;
                    let expected = if shown { [255, 0, 0] } else { [255; 3] };
                    assert_eq!(
                        result.rgba[center..center + 3],
                        expected,
                        "{kind} {scope} direct={inline} {rules}"
                    );
                }
            }
        }
    }
}

#[test]
fn projected_properties_compose_with_transfer_arrays_and_keep_paint_order() {
    let content = b"/Plate gs .2 .4 .6 rg 0 0 100 100 re f \
        /OC /Layer BDC 1 0 0 rg 0 0 100 100 re f EMC";
    let form = b"0 0 1 rg 0 0 20 20 re f";
    let data = test_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [5 0 R] /D << /Name (View) >> >> >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R /Annots [7 0 R 8 0 R] \
            /Resources << /Properties << /Layer << /Type /OCMD /OCGs [5 0 R] /VE [/Not 5 0 R] >> >> \
              /ExtGState << /Plate << /TR [/Identity 6 0 R /Identity /Identity] >> >> >> >>".to_vec(),
        format!("<< /Length {} >>\nstream\n{}\nendstream",content.len(),std::str::from_utf8(content).unwrap()).into_bytes(),
        b"<< /Type /OCG /Name (Print) >>".to_vec(),
        b"<< /FunctionType 2 /Domain [0 1] /C0 [1] /C1 [0] /N 1 >>".to_vec(),
        b"<< /Type /Annot /Subtype /Square /Rect [0 0 20 20] /AP << /N 9 0 R >> >>".to_vec(),
        b"<< /Type /Annot /Subtype /Square /Rect [0 0 100 100] /AP << /N 9 0 R >> /OC << /Type /OCMD /VE [/Not 5 0 R] /OCGs [5 0 R] >> >>".to_vec(),
        format!("<< /Type /XObject /Subtype /Form /BBox [0 0 20 20] /Resources << >> /Length {} >>\nstream\n{}\nendstream", form.len(), std::str::from_utf8(form).unwrap()).into_bytes(),
    ]);
    let fast = FastPdf::open(data.clone())
        .unwrap()
        .render_fit(0, 100)
        .unwrap();
    let sparse = StreamingPdf::from_bytes(data)
        .unwrap()
        .render_fit(0, 100)
        .unwrap();
    for result in [fast, sparse] {
        let backdrop = (50 * 100 + 50) * 4;
        let stamp = (90 * 100 + 10) * 4;
        assert_eq!(&result.rgba[backdrop..backdrop + 3], &[51, 153, 153]);
        assert_eq!(&result.rgba[stamp..stamp + 3], &[0, 0, 255]);
    }
}

#[test]
fn projection_only_changes_memberships_and_commits_within_budget() {
    use super::optional::Memberships;
    let doc = b"\n<< /Layer << /Type /O#43MD /VE [/Not 1 0 R] /ActualText (Proof) >> \
         /Line (<< /Type /OCMD /OCGs [1 0 R] >>) /Tag << /Type /Tag /VE [/Or 1 0 R] >> >>";
    let groups = [(1, true)].into_iter().collect();
    let lookup = |id| (id == 1).then_some(b"<< /Type /OCG /Name (Proof) >>".as_slice());
    let mut projection = Memberships::new(4, Default::default());
    let mut left = 1;
    assert!(projection
        .normalize(doc, &groups, lookup, &mut left)
        .is_none());
    assert_eq!(left, 1);
    let mut left = 2048;
    let result = projection
        .normalize(doc, &groups, lookup, &mut left)
        .unwrap();
    assert!(left < 2048);
    let expected = b"<< /Layer 4 0 R /Line (<< /Type /OCMD /OCGs [1 0 R] >>) /Tag << /Type /Tag /VE [/Or 1 0 R] >> >>";
    assert_eq!(result.trim_ascii(), expected);
    let objects = projection.into_objects().collect::<Vec<_>>();
    assert_eq!(objects.len(), 1);
    assert_eq!(objects[0].0, 4);
    let data = std::str::from_utf8(&objects[0].1).unwrap();
    assert!(data.contains("/P /AnyOff"));
    assert!(data.contains("/ActualText (Proof)"));
}

fn scale_map() -> Vec<u8> {
    let marks = b"/OC /A BDC 1 0 0 rg 0 0 60 60 re f BT /F 9 Tf 3 Tr 2 32 Td (Detail) Tj ET EMC \
        /OC /B BDC 0 0 1 rg 60 0 60 60 re f BT /F 9 Tf 3 Tr 62 32 Td (Overview) Tj ET EMC";
    test_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [5 0 R 6 0 R] /D << /ON [5 0 R] /OFF [6 0 R] /AS [\
        << /Event /View /Category [/Zoom] /OCGs [5 0 R 6 0 R] >> \
        << /Event /View /Category [/View] /OCGs [5 0 R] >> \
        << /Event /Print /Category [/Print] /OCGs [5 0 R] >> ] >> >> >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /MediaBox [0 0 120 60] /Parent 2 0 R /Contents 4 0 R /Thumb 10 0 R \
             /Resources << /Properties << /A 5 0 R /B 6 0 R >> /Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>".to_vec(),
        [format!("<< /Length {} >>\nstream\n",marks.len()).into_bytes(),marks.to_vec(),b"\nendstream".to_vec()].concat(),
        b"<< /Type /OCG /Name (Detail) /Usage << /Zoom 7 0 R /View << /ViewState /ON >> /Print << /PrintState /OFF >> >> >>".to_vec(),
        b"<< /Type /OCG /Name (Overview) /Usage << /Zoom << /max 8 0 R >> >> >>".to_vec(),
        b"<< /min 8 0 R /max 9 0 R >>".to_vec(),
        b"1.75".to_vec(),b"4".to_vec(),
        b"<< /Length 6 /Width 2 /Height 1 /ColorSpace /DeviceRGB /BitsPerComponent 8 >>\nstream\nfoobar\nendstream".to_vec(),
    ])
}

fn check_layers(r: &[u8], width: usize, detail: bool, overview: bool) {
    let left = width / 4 * 4;
    let right = 3 * width / 4 * 4;
    assert_eq!(
        &r[left..left + 3],
        if detail {
            &[255, 0, 0]
        } else {
            &[255, 255, 255]
        }
    );
    assert_eq!(
        &r[right..right + 3],
        if overview {
            &[0, 0, 255]
        } else {
            &[255, 255, 255]
        }
    );
}

#[test]
fn zoom_rules_use_min_inclusive_max_exclusive_and_not_raster_density() {
    use crate::EngineDoc;
    for mut doc in [
        EngineDoc::from_bytes(scale_map()).unwrap(),
        EngineDoc::Streaming(StreamingPdf::from_bytes(scale_map()).unwrap()),
    ] {
        check_layers(&doc.render_fit(0, 600).unwrap().rgba, 600, false, true);
        for (zoom, a, b) in [
            (1.75, true, false),
            (2., true, false),
            (4., false, false),
            (1.74, false, true),
            (1.75, true, false),
        ] {
            doc.set_layer_zoom(zoom).unwrap();
            for w in [2, 120, 240] {
                check_layers(&doc.render_fit(0, w).unwrap().rgba, w as usize, a, b);
            }
        }
        for invalid in [-1., 0., f64::NAN, f64::INFINITY] {
            assert!(doc.set_layer_zoom(invalid).is_err());
        }
        check_layers(&doc.render_fit(0, 120).unwrap().rgba, 120, true, false);
    }
}

#[cfg(feature = "wasm")]
#[test]
fn layer_zoom_and_text_selection_follow_the_same_view() {
    let mut doc = crate::wasm::WasmDoc::open(&scale_map()).unwrap();
    for (zoom, a, b) in [
        (1., false, true),
        (3., true, false),
        (4., false, false),
        (1., false, true),
    ] {
        doc.set_layer_zoom(zoom).unwrap();
        let mut r = doc.render_page(0, 120).unwrap();
        check_layers(&r.take_data(), 120, a, b);
        let lines = doc.page_text(0);
        assert_eq!(lines.contains("Detail"), a, "{lines}");
        assert_eq!(lines.contains("Overview"), b, "{lines}");
    }
}

#[test]
fn view_recommendations_include_indirect_category_names_and_use_all_states() {
    for category in ["/Zoom /Export /Print", "16 0 R /Export /Print"] {
        let mut parts = objects(true, "/OCGs [5 0 R]", "6 0 R");
        parts[13] = format!("<< /Event /View /Category [{category}] /OCGs 15 0 R >>").into_bytes();
        parts[12] =
            b"<< /Zoom << /max 2 >> /Export << /ExportState /ON >> /Print << /PrintState /ON >> >>"
                .to_vec();
        parts[5] = b"<< /Type /OCG /Name (Back) /Usage << /Zoom << /min 1 >> /Export << /ExportState /OFF >> /Print << /PrintState /ON >> >> >>".to_vec();
        parts.push(b"/Zoom".to_vec());
        screen_check(test_pdf(&parts));
    }
}

#[test]
fn view_recommendations_leave_groups_without_matching_usage_alone() {
    for category in ["Zoom", "Language", "User"] {
        let mut parts = objects(false, "/OCGs [5 0 R]", "6 0 R");
        parts[0] = b"<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [5 0 R 6 0 R] /D << /ON [5 0 R] /OFF [6 0 R] /AS 12 0 R >> >> >>".to_vec();
        parts[13] = format!("<< /Event /View /Category [/{category}] /OCGs 15 0 R >>").into_bytes();
        screen_check(test_pdf(&parts));
    }
}

// §8.11.3.2 permits marked content inside private pattern, soft-mask
// and glyph resources, even without /Properties in the page resources.
fn private_layers(scope: &str, local: &str, dynamic: bool) -> Vec<u8> {
    let (resources, ops) = match scope {
        "plain" => ("/Font << /F << /Subtype /Type1 /BaseFont /Helvetica >> >> /ExtGState << /Tone << /ca .3 >> >>", ""),
        "pattern" => (
            "/Pattern << /Tile 7 0 R >>",
            "/Pattern cs /Tile scn 0 0 80 80 re f",
        ),
        "mask" => (
            "/ExtGState << /Alpha << /SMask << /S /Alpha /G 8 0 R >> >> >>",
            "/Alpha gs 1 0 0 rg 0 0 80 80 re f",
        ),
        "font" => ("/Font << /F 9 0 R >>", "BT /F 80 Tf (A) Tj ET"),
        "state" => (
            "/ExtGState << /Face << /Font [9 0 R 80] >> >>",
            "BT /Face gs (A) Tj ET",
        ),
        _ => unreachable!(),
    };
    let stream = |dict: &str, marks: &str| {
        format!(
            "<< {dict} /Length {} >>\nstream\n{marks}\nendstream",
            marks.len()
        )
    };
    let config = if dynamic {
        "/AS [<< /Event /View /Category [/Zoom] /OCGs [5 0 R] >>]"
    } else {
        ""
    };
    let marks = "/OC /Local BDC 1 0 0 rg 0 0 80 80 re f EMC";
    let objects = [
        format!("<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [5 0 R] /D << {config} >> >> >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 80 80] /Resources << {resources} >> /Contents 4 0 R >>"),
        stream("", ops),
        "<< /Type /OCG /Name (Detail) /Usage << /Zoom << /min 1.5 >> >> >>".into(),
        format!("<< /Properties << /Local {local} >> >>"),
        stream("/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 10 10] /XStep 10 /YStep 10 /Resources 6 0 R", marks),
        stream("/Type /XObject /Subtype /Form /BBox [0 0 80 80] /Group << /S /Transparency /I true >> /Resources 6 0 R", marks),
        "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 80 80] /FontMatrix [.0125 0 0 .0125 0 0] /Widths [80] /FirstChar 65 /LastChar 65 /Encoding << /Differences [65 /a] >> /CharProcs << /a 10 0 R >> /Resources 6 0 R >>".into(),
        stream("", &format!("80 0 d0 {marks}")),
    ];
    test_pdf(
        &objects
            .into_iter()
            .map(String::into_bytes)
            .collect::<Vec<_>>(),
    )
}

#[test]
fn zoom_filters_marks_in_private_resource_scopes() {
    use crate::EngineDoc;
    for scope in ["pattern", "mask", "font", "state"] {
        for local in ["5 0 R", "<< /Type /OCMD /VE [/Not 5 0 R] /OCGs [5 0 R] >>"] {
            let data = private_layers(scope, local, true);
            for (mode, mut doc) in [
                (
                    "stream",
                    EngineDoc::Streaming(StreamingPdf::from_bytes(data.clone()).unwrap()),
                ),
                ("direct", EngineDoc::from_bytes(data).unwrap()),
            ] {
                for zoom in [1., 1.5, 0.5] {
                    doc.set_layer_zoom(zoom).unwrap();
                    let r = doc.render_fit(0, 80).unwrap();
                    let shown = (zoom >= 1.5) ^ local.starts_with("<<");
                    let offset = 4 * (34 * 80 + 34);
                    assert_eq!(
                        &r.rgba[offset..offset + 3],
                        if shown { &[255, 0, 0] } else { &[255; 3] },
                        "{mode} {scope} {local} {zoom}"
                    );
                }
            }
        }
    }
}

#[test]
fn expressions_inside_private_resources_do_not_need_a_zoom_rule() {
    for scope in ["pattern", "mask", "font", "state"] {
        let data = private_layers(
            scope,
            "<< /Type /OCMD /VE [/Not 5 0 R] /OCGs [5 0 R] >>",
            false,
        );
        let direct = FastPdf::open(data.clone())
            .unwrap()
            .render_fit(0, 80)
            .unwrap();
        let stream = StreamingPdf::from_bytes(data)
            .unwrap()
            .render_fit(0, 80)
            .unwrap();
        for (mode, raster) in [("stream", stream), ("direct", direct)] {
            assert!(raster.rgba.iter().all(|c| *c == 255), "{mode} {scope}");
        }
    }
}

#[test]
fn ordinary_fonts_and_paints_still_skip_projection_on_layered_documents() {
    let doc = FastPdf::open(private_layers("plain", "5 0 R", true)).unwrap();
    assert!(!super::optional::requires_view(doc.page(0).unwrap()));
}

fn design_view(group: &str, extra: &str, policy: &str) -> Vec<u8> {
    let mut parts = objects(false, policy, "6 0 R");
    parts[0] = format!("<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [5 0 R 6 0 R] /D << /OFF [5 0 R 6 0 R] {extra} >> >> >>").into_bytes();
    parts[5] = format!("<< /Type /OCG /Name (CAD) /Intent {group} >>").into_bytes();
    parts.push(b"/Design".to_vec());
    parts.push(b"[16 0 R]".to_vec());
    test_pdf(&parts)
}

#[test]
fn only_matching_group_intents_participate_in_the_screen_view() {
    // The default configuration uses View. Also recover configurations
    // that set an alternate, combined or empty intent in /D.
    for (group, extra, cad, normal) in [
        ("/Design", "", true, false),
        ("[/Design]", "/Intent /View", true, false),
        ("17 0 R", "/Intent /View", true, false),
        ("[/Design /View]", "", false, false),
        ("[16 0 R /View]", "", false, false),
        ("/View", "", false, false),
        ("/Design", "/Intent /All", false, false),
        ("/CAD#2DLabels", "/Intent /View", true, false),
        ("/CAD-Labels", "/Intent /All", false, false),
        ("/CAD-Labels", "/Intent [/View /Design]", true, false),
        ("[/CAD-Labels /View]", "/Intent /CAD-Labels", false, true),
        ("/CAD#20Labels", "/Intent /CAD#20Labels", false, true),
        ("/CAD#2FLabels", "/Intent /CAD-Labels", true, true),
        ("/Design", "/Intent [/View /Design]", false, false),
        ("/Design", "/Intent []", true, true),
        ("[]", "", true, false),
    ] {
        let data = design_view(group, extra, "/OCGs [6 0 R]");
        let fast = FastPdf::open(data.clone())
            .unwrap()
            .render_fit(0, 120)
            .unwrap();
        let sparse = StreamingPdf::from_bytes(data)
            .unwrap()
            .render_fit(0, 120)
            .unwrap();
        for r in [fast, sparse] {
            let ink = colors(r)
                .into_iter()
                .map(|pixel| pixel != [255; 3])
                .collect::<Vec<_>>();
            assert_eq!(
                ink,
                [cad, cad, true, cad, normal, normal],
                "{group} {extra}"
            );
        }
    }
}

#[test]
fn ignored_groups_are_neither_on_nor_off_in_memberships() {
    for (policy, shown) in [
        ("/OCGs [6 0 R 5 0 R] /P /AnyOn", false),
        ("/OCGs [6 0 R 5 0 R] /P /AllOff", true),
        ("/OCGs 6 0 R /P /AnyOff", true),
        ("/OCGs [6 0 R] /P /AllOn", true),
        ("/OCGs 15 0 R /P /AnyOn", false),
        ("/VE [/Or 6 0 R 5 0 R]", false),
        ("/VE [/Not 6 0 R]", true),
        ("/VE [/Or [/Not 6 0 R] 5 0 R]", false),
        ("/VE [/Not [/Or 5 0 R 6 0 R]]", true),
    ] {
        let data = design_view("/Design", "", policy);
        let fast = FastPdf::open(data.clone())
            .unwrap()
            .render_fit(0, 120)
            .unwrap();
        let sparse = StreamingPdf::from_bytes(data)
            .unwrap()
            .render_fit(0, 120)
            .unwrap();
        for r in [fast, sparse] {
            assert_eq!(colors(r)[0] != [255; 3], shown, "{policy}");
        }
    }
}

#[test]
fn design_only_layers_do_not_hide_screen_labels_or_annotations() {
    let marks =
        "BT /F 10 Tf 5 25 Td /OC /D BDC (Route) Tj EMC 0 -20 Td /OC /V BDC (Transit) Tj EMC ET";
    let bytes = test_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [5 0 R 6 0 R] /D << /Intent /View /OFF [5 0 R 6 0 R] >> >> >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 40] /Annots [7 0 R 8 0 R 9 0 R \
              << /Subtype /Square /Rect [40 0 60 10] /OC << /Type /OCMD /P /AnyOn /OCGs [5 0 R 6 0 R] >> /IC [0 1 0] >>] \
             /Resources << /Properties << /D 5 0 R /V 6 0 R >> /Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> /Contents 4 0 R >>".to_vec(),
        format!("<< /Length {} >>\nstream\n{marks}\nendstream",marks.len()).into_bytes(),
        b"<< /Type /OCG /Name (CAD) /Intent /Design >>".to_vec(),
        b"<< /Type /OCG /Name (Labels) >>".to_vec(),
        b"<< /Subtype /Square /Rect [40 10 60 30] /OC 5 0 R /IC [1 0 0] >>".to_vec(),
        b"<< /Subtype /Square /Rect [60 10 80 30] /OC << /Type /OCMD /P /AnyOn /OCGs [5 0 R 6 0 R] >> /IC [0 1 0] >>".to_vec(),
        b"<< /Subtype /Square /Rect [80 10 100 30] /OC << /Type /OCMD /VE [/Not 5 0 R] >> /IC [0 0 1] >>".to_vec(),
    ]);
    #[cfg(feature = "wasm")]
    {
        let doc = crate::wasm::WasmDoc::open(&bytes).unwrap();
        let text = doc.page_text(0);
        assert!(
            text.contains("Route") && !text.contains("Transit"),
            "{text}"
        );
    }
    let direct = FastPdf::open(bytes.clone())
        .unwrap()
        .render_fit(0, 100)
        .unwrap();
    let sparse = StreamingPdf::from_bytes(bytes)
        .unwrap()
        .render_fit(0, 100)
        .unwrap();
    assert!(direct.rgba == sparse.rgba);
    let inside_inline = (35 * 100 + 50) * 4;
    assert_eq!(&direct.rgba[inside_inline..inside_inline + 3], [255; 3]);
    for (x, rgb) in [(50, [255, 0, 0]), (70, [255; 3]), (90, [0, 0, 255])] {
        let offset = (20 * 100 + x) * 4;
        assert_eq!(&direct.rgba[offset..offset + 3], rgb, "{x}");
    }
}

#[test]
fn unrelated_design_groups_do_not_require_a_new_page() {
    let mut parts = objects(false, "/OCGs [5 0 R]", "6 0 R");
    parts[0] = b"<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [5 0 R 6 0 R 16 0 R] /D << /OFF [6 0 R 16 0 R] >> >> >>".to_vec();
    parts.push(b"<< /Type /OCG /Name (Details) /Intent /Design >>".to_vec());
    let pdf = FastPdf::open(test_pdf(&parts)).unwrap();
    assert!(!super::optional::requires_view(pdf.page(0).unwrap()));
}
