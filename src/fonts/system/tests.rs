use super::*;
use crate::fonts::settings;
use crate::pdf_fast::test_pdf::{page, stream};
use crate::FastPdf;

/// A directory with the faces of a computer, removed when dropped.
struct Computer(PathBuf);

impl Computer {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("reader-fonts-{}-{name}", std::process::id()));
        std::fs::create_dir_all(dir.join("more")).unwrap();
        std::fs::write(dir.join("a.ttf"), dejavu::sans::regular()).unwrap();
        std::fs::write(dir.join("more/b.TTF"), dejavu::serif::bold()).unwrap();
        std::fs::write(dir.join("broken.ttf"), b"not a font").unwrap();
        Self(dir)
    }

    fn installed(&self) -> Installed {
        Installed::scan(&[self.0.join("absent"), self.0.clone()])
    }

    /// Render with the missing fonts filled in, or `None` if none were.
    fn draw(&self, data: Vec<u8>) -> Option<Vec<u8>> {
        let doc = FastPdf::open(data).unwrap();
        let installed = self.installed();
        let copy = embed_from(doc.pdf(), &settings(), || &installed)?;
        let copy = FastPdf::open(copy).unwrap();
        assert_eq!(copy.page_count(), doc.page_count());
        Some(copy.render_fit(0, 200).unwrap().rgba)
    }
}

impl Drop for Computer {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn plain(data: Vec<u8>) -> Vec<u8> {
    FastPdf::open(data)
        .unwrap()
        .render_fit(0, 200)
        .unwrap()
        .rgba
}

const RED: &str = "BT /F 40 Tf 10 30 Td 1 0 0 rg";

fn simple(name: &str, subtype: &str, flags: &str, file: Option<&str>) -> Vec<u8> {
    let link = file.map_or("", |_| "/FontFile2 7 0 R");
    let mut extra = vec![
        format!(
            "<< /Type /Font /Subtype /{subtype} /BaseFont /{name} /Encoding /WinAnsiEncoding \
             /FirstChar 65 /LastChar 66 /Widths [700 700] /FontDescriptor 6 0 R >>"
        ),
        format!("<< /Type /FontDescriptor /FontName /{name} {flags} {link} >>"),
    ];
    extra.extend(file.map(|data| stream("", data)));
    page("/Font << /F 5 0 R >>", &format!("{RED} (AB) Tj ET"), &extra)
}

/// The same page as the document of a producer that embeds its fonts.
fn embedded(name: &str) -> Vec<u8> {
    // The hex filter keeps the fixture a text file.
    let bytes = if name.contains("Serif") {
        dejavu::serif::bold()
    } else {
        dejavu::sans::regular()
    };
    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect::<String>() + ">";
    let extra = [
        format!(
            "<< /Type /Font /Subtype /TrueType /BaseFont /{name} /Encoding /WinAnsiEncoding \
             /FirstChar 65 /LastChar 66 /Widths [700 700] /FontDescriptor 6 0 R >>"
        ),
        format!("<< /Type /FontDescriptor /FontName /{name} /Flags 32 /FontFile2 7 0 R >>"),
        stream("/Filter /ASCIIHexDecode", &hex),
    ];
    page("/Font << /F 5 0 R >>", &format!("{RED} (AB) Tj ET"), &extra)
}

#[test]
fn names_match_across_the_spellings_pdf_producers_use() {
    assert_eq!(key("Arial,Bold"), key("ABCDEF+Arial Bold"));
    assert_eq!(
        key("TimesNewRomanPS-BoldMT").unwrap(),
        "timesnewromanpsboldmt"
    );
    assert_eq!(key("宋体"), None);
    for name in [
        "Helvetica-BoldOblique",
        "Times-Roman",
        "Courier,Bold",
        "Symbol",
    ] {
        assert!(is_standard(&key(name).unwrap()), "{name}");
    }
    for name in ["TimesNewRoman", "CourierNew", "HelveticaNeue", "Arial"] {
        assert!(!is_standard(&key(name).unwrap()), "{name}");
    }
}

#[test]
fn faces_are_found_by_full_postscript_and_family_names() {
    let computer = Computer::new("names");
    let found = computer.installed();
    for name in [
        "DejaVu Sans",
        "DejaVuSans",
        "DejaVuSerif,Bold",
        "DejaVuSerif-Bold",
    ] {
        assert!(found.0.contains_key(&key(name).unwrap()), "{name}");
    }
    // The regular serif is not installed. Its bold is not a stand-in.
    assert!(!found.0.contains_key("dejavuserif"));
}

#[test]
fn a_face_in_a_collection_becomes_a_font_of_its_own() {
    let computer = Computer::new("collection");
    let (a, b) = (dejavu::sans::regular(), dejavu::serif::bold());
    let mut ttc = b"ttcf\0\x01\0\0\0\0\0\x02".to_vec();
    let starts = [20usize, 20 + a.len().next_multiple_of(4)];
    for start in starts {
        ttc.extend((start as u32).to_be_bytes());
    }
    for (face, start) in [(a, starts[0]), (b, starts[1])] {
        ttc.resize(start, 0);
        let mut face = face.to_vec();
        for i in 0..usize::from(face[5]) {
            let at = 12 + 16 * i + 8;
            let offset = be32(&face[at..at + 4]) + start as u32;
            face[at..at + 4].copy_from_slice(&offset.to_be_bytes());
        }
        ttc.extend(face);
    }
    let path = computer.0.join("both.ttc");
    std::fs::write(&path, ttc).unwrap();
    for (index, original) in [a, b].into_iter().enumerate() {
        let bytes = program(&Face {
            path: path.clone(),
            index,
        })
        .unwrap();
        let (font, original) = (
            FontRef::new(&bytes).unwrap(),
            FontRef::new(original).unwrap(),
        );
        assert_eq!(
            font.glyf().unwrap().offset_data().as_bytes(),
            original.glyf().unwrap().offset_data().as_bytes()
        );
    }
}

#[test]
fn a_missing_font_draws_as_if_the_document_had_carried_it() {
    let computer = Computer::new("simple");
    for name in ["DejaVuSans", "DejaVuSerif,Bold"] {
        let expected = plain(embedded(name));
        for (subtype, flags) in [
            ("TrueType", "/Flags 32"),
            ("Type1", "/Flags 4"),
            ("Type1", ""),
        ] {
            let data = simple(name, subtype, flags, None);
            assert!(plain(data.clone()) != expected);
            assert!(
                computer.draw(data) == Some(expected.clone()),
                "{name} {subtype}"
            );
        }
        // The program is there, but is not one that can be read.
        let data = simple(name, "TrueType", "/Flags 32", Some("damaged"));
        assert!(computer.draw(data) == Some(expected));
    }
}

#[test]
fn other_fonts_and_documents_are_left_alone() {
    let computer = Computer::new("alone");
    for name in ["Helvetica", "Times,Bold", "DejaVuSerif", "Unknown"] {
        assert!(computer
            .draw(simple(name, "TrueType", "/Flags 32", None))
            .is_none());
    }
    assert!(computer.draw(embedded("DejaVuSans")).is_none());
    let mut data = simple("DejaVuSans", "TrueType", "/Flags 32", None);
    data.extend(b"\n% /Encrypt\n");
    assert!(computer.draw(data).is_none());
}

#[test]
fn composite_fonts_find_glyphs_by_character_and_then_by_number() {
    let computer = Computer::new("composite");
    let gid = |ch: char| {
        let font = FontRef::new(dejavu::sans::regular()).unwrap();
        font.cmap().unwrap().map_codepoint(ch).unwrap().to_u32()
    };
    let document = |codes: String, unicode: Option<&str>| {
        let link = unicode.map_or("", |_| "/ToUnicode 8 0 R");
        let mut extra = vec![
            format!(
                "<< /Type /Font /Subtype /Type0 /BaseFont /DejaVuSans /Encoding /Identity-H \
                 /DescendantFonts [6 0 R] {link} >>"
            ),
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /DejaVuSans /DW 800 \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
             /FontDescriptor 7 0 R >>"
                .into(),
            "<< /Type /FontDescriptor /FontName /DejaVuSans /Flags 4 >>".into(),
        ];
        extra.extend(unicode.map(|map| stream("", map)));
        page(
            "/Font << /F 5 0 R >>",
            &format!("{RED} <{codes}> Tj ET"),
            &extra,
        )
    };
    let by_number = document(format!("{:04x}{:04x}", gid('Ж'), gid('Q')), None);
    let expected = computer.draw(by_number).unwrap();
    assert!(expected.chunks_exact(4).any(|p| p[0] > 200 && p[1] < 50));
    // The numbers of another version of the font, with its characters.
    let unicode = "begincmap 1 begincodespacerange <0000> <FFFF> endcodespacerange \
                   2 beginbfchar <0001> <0416> <0002> <0051> endbfchar endcmap";
    let by_character = document("00010002".into(), Some(unicode));
    assert!(computer.draw(by_character) == Some(expected));
}

#[test]
fn a_page_says_when_it_lacks_a_font() {
    let lacks = |data| is_missing_font(FastPdf::open(data).unwrap().page(0).unwrap());
    assert!(lacks(simple("Impact", "TrueType", "/Flags 32", None)));
    assert!(!lacks(simple("Helvetica", "Type1", "/Flags 32", None)));
    assert!(!lacks(embedded("DejaVuSans")));
    let form = |inner: &str| {
        let extra = [
            stream("/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << /XObject << /B 6 0 R /A 5 0 R >> >>", "/B Do"),
            stream(&format!("/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << /Font << /F {inner} >> >>"), ""),
        ];
        page("/XObject << /A 5 0 R >>", "/A Do", &extra)
    };
    assert!(lacks(form(
        "<< /Type /Font /Subtype /TrueType /BaseFont /Impact >>"
    )));
    assert!(!lacks(form(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>"
    )));
}
