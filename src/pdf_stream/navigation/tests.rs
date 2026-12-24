use crate::pdf_stream::test_pdf;
use crate::{EngineDoc, ReaderError, StreamingPdf};
use std::io::Write;

fn sample(extra: &str) -> Vec<u8> {
    let ids = (8..=15)
        .map(|n| format!("{n} 0 R"))
        .collect::<Vec<_>>()
        .join(" ");
    let mut objects = vec![
        format!("<< /Type /Catalog /Pages 2 0 R {extra} >>").into_bytes(),
        format!("<< /Type /Pages /Count 8 /Kids [{ids}] /MediaBox [0 0 100 50] >>").into_bytes(),
        b"<< /Kids [4 0 R 5 0 R] >>".to_vec(),
        b"<< /Limits [0 2] /Nums [0 << /S /r /St 4 >> 2 6 0 R] >>".to_vec(),
        b"<< /Limits [4 7] /Nums [4 << /P <FEFF7AE0> /St 4 >> 5 << >> \
             6 << /S /D /P <EFBBBFE280A2> /St 12 >> 7 << /S /R /St 944 >>] >>"
            .to_vec(),
        b"<< /P 7 0 R /S /A /St 26 >>".to_vec(),
        br"(Part\040)".to_vec(),
    ];
    objects.extend((8..=15).map(|_| b"<< /Type /Page /Parent 2 0 R /Resources << >> >>".to_vec()));
    test_pdf(&objects)
}

fn open(data: Vec<u8>) -> [EngineDoc; 2] {
    [
        EngineDoc::from_bytes(data.clone()).unwrap(),
        EngineDoc::Streaming(StreamingPdf::from_bytes(data).unwrap()),
    ]
}

#[test]
fn number_tree_ranges_preserve_non_latin_and_empty_labels() {
    let data = sample("/PageLabels 3 0 R");
    let labels = ["iv", "v", "Part Z", "Part AA", "章", "", "•12", "CMXLIV"];
    for mut doc in open(data.clone()) {
        for i in [2, 5, 6, 7, 0, 1, 3, 4, 3, 0] {
            assert_eq!(doc.page_label(i).unwrap(), labels[i]);
        }
        assert!(matches!(
            doc.page_label(8),
            Err(ReaderError::PageOutOfRange { .. })
        ));
        assert_eq!(doc.session().page_label(3).unwrap(), "Part AA");
    }
    #[cfg(feature = "wasm")]
    {
        let ws = crate::wasm::WasmDoc::open(&data).unwrap();
        for (i, label) in labels.iter().enumerate() {
            assert_eq!(&ws.page_label(i).unwrap(), label);
        }
    }
}

#[test]
fn label_recovery_is_bounded_and_uses_physical_numbering() {
    for entry in [
        "",
        "/PageLabels << /Kids [1 0 R] >>",
        "/PageLabels << /Nums [0 << /S /a /St 2000000000 >>] >>",
        "/PageLabels << /Nums [0 << /S /R /St 2000000000 >>] >>",
        "/PageLabels << /Nums [3 << /S /D /St 43 >>] >>",
    ] {
        for mut doc in open(sample(entry)) {
            assert_eq!(doc.page_label(0).unwrap(), "1");
        }
    }
    for mut doc in open(sample("/PageLabels << /Nums [0 << /S /a /St 51 >>] >>")) {
        for (n, label) in ["yy", "zz", "aaa", "bbb"].iter().enumerate() {
            assert_eq!(doc.page_label(n).unwrap(), *label);
        }
    }
}

#[test]
fn declared_version_uses_the_latest_catalog_and_cannot_lower_the_header() {
    for (version, expected) in [
        ("/2.0", "2.0"),
        ("2.0", "1.7"),
        ("/1.5", "1.7"),
        ("/2#2E0", "2.0"),
    ] {
        for mut doc in open(sample(&format!("/Version {version}"))) {
            assert_eq!(doc.pdf_version(), Some(expected));
        }
    }
    let mut pdf = sample("/Version /1.5");
    pdf[7] = b'4';
    let prev = crate::pdf_stream::find_startxref(&mut std::io::Cursor::new(&pdf), pdf.len() as u64)
        .unwrap();
    let at = pdf.len();
    pdf.extend_from_slice(b"16 0 obj\n<< /Type /Catalog /Pages 2 0 R /Version /1.6 >>\nendobj\n");
    let start = pdf.len();
    write!(pdf,"xref\n16 1\n{at:010} 00000 n \ntrailer\n<< /Size 17 /Root 16 0 R /Prev {prev} >>\nstartxref\n{start}\n%%EOF\n").unwrap();
    for mut doc in open(pdf.clone()) {
        assert_eq!(doc.pdf_version(), Some("1.6"));
    }
    #[cfg(feature = "wasm")]
    assert_eq!(
        crate::wasm::WasmDoc::open(&pdf)
            .unwrap()
            .pdf_version()
            .as_deref(),
        Some("1.6")
    );
}
