//! Selection through the structure tree, using the same content in both readers.
use super::*;

fn select(bytes: Vec<u8>) -> String {
    let memory = WasmDoc::open(&bytes).unwrap().page_text(0);
    let stream = WasmDoc {
        inner: RefCell::new(EngineDoc::Streaming(
            crate::StreamingPdf::from_bytes(bytes).unwrap(),
        )),
        persistent: FastPersistentState::new(),
    }
    .page_text(0);
    assert_eq!(memory, stream);
    memory
}

fn tagged(body: &str, kids: &str, parents: &str, label: &str) -> String {
    select(document(&[
        "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R >>".into(),
        "<< /Type /Pages /Count 2 /Kids [3 0 R 10 0 R] >>".into(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
                  /StructParents 12 /Resources << {FONT} >> >>"
        ),
        stream("", body),
        FACE.into(),
        format!("<< /Type /StructTreeRoot /K [7 0 R] /ParentTree << /Nums [12 [{parents}]] >> >>"),
        format!(
            "<< /Type /StructElem /S /Span /P 6 0 R /Pg 3 0 R /K {kids} /ActualText {label} >>"
        ),
        "<< /Type /MCR /Pg 3 0 R /MCID 2 >>".into(),
        "[8 0 R 0]".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << >> >>".into(),
    ]))
}

const FIRST: &str = "/Span << /MCID 2 >> BDC (X) Tj EMC";
const SECOND: &str = "/Span << /MCID 0 >> BDC (Y) Tj EMC";
const PARENTS: &str = "7 0 R null 7 0 R";

#[test]
fn one_replacement_uses_the_union_and_preserves_both_neighbours() {
    let content = format!("BT /Body 10 Tf 5 50 Td (of) Tj {FIRST} {SECOND} (ce) Tj ET");
    let literal = text("BT /Body 10 Tf 5 50 Td (ofXYce) Tj ET");
    for kids in ["[2 0]", "9 0 R", "[2 << /Type /MCR /MCID 0 >>]"] {
        let out = tagged(&content, kids, PARENTS, "<FEFF00660069>");
        assert_eq!(out, literal.replace("ofXYce", "office"), "{kids}");
    }
    let nested = content.replace("(X) Tj", "/Em BMC (X) Tj EMC");
    assert_eq!(
        tagged(&nested, "[2 0]", PARENTS, "(fi)"),
        literal.replace("ofXYce", "office")
    );
    let omitted = tagged(&content, "[2 0]", PARENTS, "()");
    assert!(omitted.contains("\"text\":\"ofce\""), "{omitted}");
    let isolated = format!("BT /Body 10 Tf 5 50 Td {FIRST} {SECOND} ET");
    assert_eq!(
        tagged(&isolated, "[2 0]", PARENTS, "(fi)"),
        text("BT /Body 10 Tf 5 50 Td (XY) Tj ET").replace("XY", "fi")
    );
}

#[test]
fn complete_multiline_labels_keep_line_bounds_and_honor_omissions() {
    let body = format!(
        "BT /Body 10 Tf 5 80 Td (Above) Tj \
        0 -16 Td {FIRST} 0 -16 Td {SECOND} 0 -16 Td (Below) Tj ET"
    );
    let visible = text("BT /Body 10 Tf 5 80 Td (Above) Tj 0 -48 Td (Below) Tj ET");
    // Accessible forms can suppress a repeated field label and its
    // format hint with a single whitespace replacement.
    for blank in ["()", "( )", "<FEFF0020>"] {
        assert_eq!(tagged(&body, "[2 0]", PARENTS, blank), visible);
    }
    let original = text(
        "BT /Body 10 Tf 5 80 Td (Above) Tj \
        0 -16 Td (X) Tj 0 -16 Td (Y) Tj 0 -16 Td (Below) Tj ET",
    );
    let two = original.replace('X', "Part").replace('Y', "Two");
    // Do not invent a rectangle spanning multiple lines or columns.
    for label in ["(Part)", r"(Part\nTwo\nExtra)"] {
        assert_eq!(tagged(&body, "[2 0]", PARENTS, label), original);
    }
    for label in [
        r"(Part\r\nTwo)",
        r"(Part\nTwo)",
        r"(Part\rTwo)",
        "<FEFF0050006100720074202800540077006F>",
    ] {
        assert_eq!(tagged(&body, "[2 0]", PARENTS, label), two);
        let inline = format!(
            "BT /Body 10 Tf 5 80 Td (Above) Tj \
            /Span << /ActualText {label} >> BDC 0 -16 Td (X) Tj 0 -16 Td (Y) Tj EMC \
            0 -16 Td (Below) Tj ET"
        );
        assert_eq!(text(&inline), two);
    }
}

#[test]
fn consecutive_owners_keep_the_advance_of_a_removed_word_fragment() {
    let content = format!(
        "BT /Body 10 Tf 5 50 Td (of) Tj {FIRST} {SECOND} \
        /Span << /MCID 3 >> BDC (U) Tj EMC /Span << /MCID 4 >> BDC (V) Tj EMC (ce) Tj ET"
    );
    let out=select(document(&[
        "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R >>".into(),
        "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
                  /StructParents 12 /Resources << {FONT} >> >>"),
        stream("", &content),
        FACE.into(),
        format!("<< /Type /StructTreeRoot /K [7 0 R 8 0 R] /ParentTree << /Nums [12 [{PARENTS} 8 0 R 8 0 R]] >> >>"),
        "<< /Type /StructElem /S /Span /P 6 0 R /Pg 3 0 R /K [2 0] /ActualText (fi) >>".into(),
        "<< /Type /StructElem /S /Span /P 6 0 R /Pg 3 0 R /K [3 4] /ActualText () >>".into(),
    ]));
    assert!(out.contains("office"), "{out}");
}

#[test]
fn ambiguous_owners_keep_visible_glyphs_and_do_not_disclose_a_label() {
    let normal = format!("{FIRST} {SECOND}");
    for (kids, parents, show, raw) in [
        ("[2 0]", PARENTS, FIRST, "X"),
        ("[2 0]", PARENTS, &format!("{SECOND} {FIRST}"), "YX"),
        ("[2 0]", PARENTS, &format!("{FIRST} (.) Tj {SECOND}"), "X.Y"),
        ("[2 0]", PARENTS, &format!("{normal} {FIRST}"), "XYX"),
        ("[2 0]", PARENTS, &format!("{FIRST} 3 Tr {SECOND}"), "XY"),
        ("[2 0]", PARENTS, &format!("{FIRST} 130 0 Td {SECOND}"), "X"),
        (
            "[2 0]",
            PARENTS,
            &format!("{FIRST} /Span << /MCID 0 >> BDC EMC"),
            "X",
        ),
        (
            "[2 0]",
            PARENTS,
            &format!("{FIRST} /Span << /MCID 0 /ActualText (I) >> BDC (Y) Tj EMC"),
            "XI",
        ),
        (
            "[2 0]",
            PARENTS,
            &format!(
                "{FIRST} /Span << /MCID 0 >> BDC /Span << /ActualText (I) >> BDC (Y) Tj EMC EMC"
            ),
            "XI",
        ),
        ("[2 0 0]", PARENTS, &normal, "XY"),
        ("[2 null 0]", PARENTS, &normal, "XY"),
        ("[2 0.5]", PARENTS, &normal, "XY"),
        ("[2 0]", "7 0 R 7 0 R 7 0 R", &normal, "XY"),
        ("[2 0]", PARENTS, &format!("{normal} {normal}"), "XYXY"),
        ("[2 0]", PARENTS, &format!("{FIRST} 56 0 Td {SECOND}"), "X"),
        ("[2 0]", "null null 7 0 R", &normal, "XY"),
        (
            "[2 << /Type /MCR /Pg 10 0 R /MCID 0 >>]",
            PARENTS,
            &normal,
            "XY",
        ),
        (
            "[2 << /Type /MCR /Stm 4 0 R /MCID 0 >>]",
            PARENTS,
            &normal,
            "XY",
        ),
        ("[2 << /Type /OBJR /MCID 0 >>]", PARENTS, &normal, "XY"),
    ] {
        let out = tagged(
            &format!("BT /Body 10 Tf 5 50 Td {show} ET"),
            kids,
            parents,
            "(Secret)",
        );
        assert!(
            out.contains(&format!("\"text\":\"{raw}\"")) && !out.contains("Secret"),
            "{kids} {show} {out}"
        );
    }
}

#[test]
fn partial_clips_and_hidden_layers_cannot_expose_a_complete_label() {
    let cropped = tagged(
        &format!("q 0 0 13 100 re W n BT /Body 10 Tf 5 50 Td {FIRST} {SECOND} ET Q"),
        "[2 0]",
        PARENTS,
        "(Secret)",
    );
    assert!(
        cropped.contains("XY") && !cropped.contains("Secret"),
        "{cropped}"
    );
    for second in [
        format!("/OC /Private BDC {SECOND} EMC"),
        format!("/Fade gs {SECOND}"),
    ] {
        let out = select(document(&[
            "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R \
                /OCProperties << /OCGs [8 0 R] /D << /OFF [8 0 R] >> >> >>"
                .into(),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
                /StructParents 12 /Resources << {FONT} /Properties << /Private 8 0 R >> \
                 /ExtGState << /Fade << /ca 0 >> >> >> >>"
            ),
            stream("", &format!("BT /Body 10 Tf 5 50 Td {FIRST} {second} ET")),
            FACE.into(),
            format!(
                "<< /Type /StructTreeRoot /K [7 0 R] /ParentTree << /Nums [12 [{PARENTS}]] >> >>"
            ),
            "<< /Type /StructElem /S /Span /P 6 0 R /Pg 3 0 R /K [2 0] /ActualText (Secret) >>"
                .into(),
            "<< /Type /OCG /Name (Off) >>".into(),
        ]));
        assert!(out.contains('X') && !out.contains("Secret"), "{out}");
    }
}

#[test]
fn page_and_form_children_share_numbers_but_never_a_replacement() {
    let show = |y| format!("BT /Body 8 Tf 10 {y} Td /Span /Left BDC (X) Tj EMC {SECOND} ET");
    let res = format!("{FONT} /Properties << /Left << /MCID 2 >> >>");
    let mcr = |n| format!("<< /Type /MCR /Stm 8 0 R /MCID {n} >>");
    let pdf=document(&[
        "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /StructParents 2 /Contents 4 0 R \
                  /Resources << {res} /XObject << /Logo 8 0 R >> >> >>"),
        stream("",&format!("{} /Logo Do",show(75))),
        FACE.into(),
        format!("<< /Type /StructTreeRoot /K [7 0 R 9 0 R] /ParentTree << /Nums [2 [{PARENTS}] 6 [9 0 R null 9 0 R]] >> >>"),
        "<< /Type /StructElem /S /Span /P 6 0 R /Pg 3 0 R /K [2 0] /ActualText (PageWord) >>".into(),
        stream(&format!("/Type /XObject /Subtype /Form /BBox [0 0 100 100] /StructParents 6 /Resources << {res} >>"),&show(30)),
        format!("<< /Type /StructElem /S /Span /P 6 0 R /Pg 3 0 R /K [{} {}] /ActualText (FormWord) >>",mcr(2),mcr(0)),
    ]);
    // Clipping can require a second projection of a streaming page.
    let view = crate::StreamingPdf::from_bytes(pdf.clone())
        .unwrap()
        .text_view(0)
        .unwrap();
    let mut twice = EngineDoc::InMemory(view.projected_text(0).unwrap());
    let out = select(pdf);
    assert_eq!(out, super::super::text::lines(&mut twice, 0, None));
    for label in ["PageWord", "FormWord"] {
        assert_eq!(out.matches(label).count(), 1, "{out}");
    }
    assert!(!out.contains("XY"), "{out}");
}
