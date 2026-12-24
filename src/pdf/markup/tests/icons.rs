use super::*;

#[test]
fn a_point_note_has_an_upright_icon_without_enabling_zero_area_art() {
    let icon = |extra: &str, rect: &str, side| {
        draw(
            "",
            "",
            &[&format!(
                "<< /Subtype /Text /Rect [{rect}] /Name /Comment {extra} >>"
            )],
            side,
        )
    };
    for side in [120, 360] {
        let point = icon("", "22 97 22 97", side);
        assert!(point.rgba == icon("", "22 77 42 97", side).rgba);
        assert!(point.rgba.iter().any(|&v| v < 100));
        for hidden in ["/F 2", "/F 32", "/AP << /N << >> >>"] {
            assert!(icon(hidden, "22 97 22 97", side)
                .rgba
                .iter()
                .all(|&v| v == 255));
        }
    }
}

#[test]
fn attachment_and_sound_symbols_are_distinct_and_have_defaults() {
    use std::collections::HashSet;
    for (subtype, names) in [
        (
            "FileAttachment",
            &["PushPin", "Paperclip", "Graph", "Tag"][..],
        ),
        ("Sound", &["Speaker", "Mic"][..]),
    ] {
        let view = |entry: &str| {
            draw(
                "",
                "",
                &[&format!(
                    "<< /Subtype /{subtype} /Rect [10 25 90 105] /C [0 .8 1] {entry} >>"
                )],
                120,
            )
        };
        let mut seen = HashSet::new();
        for &key in names {
            let icon = view(&format!("/Name /{key}"));
            assert!(icon.rgba.iter().any(|&v| v < 180), "{subtype} {key}");
            assert!(seen.insert(icon.rgba));
        }
        assert!(view("").rgba == view(&format!("/Name /{}", names[0])).rgba);
        assert!(view("/AP << /N << >> >>").rgba.iter().all(|&v| v == 255));
    }
}

#[test]
fn paragraph_symbol_uses_the_space_next_to_the_inset_caret() {
    let render = |details: &str| {
        draw(
            "",
            "",
            &[&format!(
                "<< /Subtype /Caret /Rect [20 20 100 90] /RD [10 5 30 15] /C [1 0 0] {details} >>"
            )],
            120,
        )
    };
    let basic = render("");
    let para = render("/Sy /P");
    let mut inside = 0;
    let mut symbol = 0;
    for y in 0..120 {
        for x in 0..120 {
            let a = pixel(&basic, x, y);
            let b = pixel(&para, x, y);
            if a[1] < 120 {
                assert_eq!(a[0], 255);
                assert!((30..70).contains(&x) && (35..85).contains(&y));
                inside += 1;
            }
            if x < 70 {
                assert_eq!(a, b);
            } else if b[1] < 120 {
                assert!(x < 100);
                symbol += 1;
            }
        }
    }
    assert!(inside > 150 && symbol > 30, "{inside}, {symbol}");
}

#[test]
fn an_insertion_mark_stays_local_when_the_subject_occupies_a_column() {
    let render = |rect: &str, extra: &str, side| {
        draw(
            "",
            "",
            &[&format!(
                "<< /Subtype /Caret /Rect [{rect}] /C [0 0 1] {extra} >>"
            )],
            side,
        )
    };
    for side in [120, 360] {
        let normal = render("35 53 55 67", "", side);
        assert!(normal.rgba.iter().any(|&v| v < 200));
        let column = render("8 3 82 117", "", side);
        assert!(normal.rgba == column.rgba);
        let defined = render("8 3 82 117", "/RD [0 0 0 0]", side);
        assert!(defined.rgba != column.rgba);
        let marked = render("8 3 82 117", "/Sy /P", side);
        assert!(marked.rgba != column.rgba);
        for y in 0..side {
            for x in 0..side {
                if !(29 * side / 120..61 * side / 120).contains(&x)
                    || !(52 * side / 120..68 * side / 120).contains(&y)
                {
                    assert_eq!(pixel(&marked, x as usize, y as usize), [255; 4]);
                }
            }
        }
    }
}
