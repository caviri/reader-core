//! Independent RFC 7932 stored meta-blocks let tests vary dictionaries,
//! offsets, table rows and stream sizes without depending on an encoder.

use super::*;
use crate::EngineDoc;
use std::io::Write;

const DRAW: &[u8] = b"1 0 0 rg 0 0 64 32 re f";
const PAGE: &[u8] =
    b"<< /Type /Page /Parent 2 0 R /Resources << >> /MediaBox [0 0 64 32] /Contents 4 0 R >>";

fn stored(bytes: &[u8]) -> Vec<u8> {
    assert!((1..=65536).contains(&bytes.len()));
    let header = 0x80_00_0b | ((bytes.len() as u32 - 1) << 7);
    [&header.to_le_bytes()[..3], bytes, b"\x03"].concat()
}

fn stream(entries: &str, bytes: &[u8]) -> Vec<u8> {
    let mut out = format!("<< {entries} /Length {} >>\nstream\n", bytes.len()).into_bytes();
    out.extend_from_slice(bytes);
    out.extend_from_slice(b"\nendstream");
    out
}

fn base() -> [Vec<u8>; 2] {
    [
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
    ]
}

fn classic(filter: &str, bytes: &[u8]) -> Vec<u8> {
    let [root, pages] = base();
    test_pdf(&[
        root,
        pages,
        PAGE.to_vec(),
        stream(filter, bytes),
        b"/BrotliDecode".to_vec(),
    ])
}

fn red(bytes: Vec<u8>) {
    let mut doc = EngineDoc::from_bytes(bytes.clone()).unwrap();
    assert!(matches!(doc, EngineDoc::Streaming(_)));
    assert_eq!(doc.page_count(), 1);
    assert_eq!(doc.page_size(0).unwrap(), (64., 32.));
    let raster = doc.render_fit(0, 64).unwrap();
    assert!(raster.rgba.chunks_exact(4).all(|p| p == [255, 0, 0, 255]));
    let mut direct = StreamingPdf::from_bytes(bytes).unwrap();
    assert!(raster.rgba == direct.render_fit(0, 64).unwrap().rgba);
}

#[test]
fn page_filter_names_and_arrays_use_the_iterative_reader() {
    for filter in [
        "/Filter /BrotliDecode",
        "/Fil#74er % split\n [/Brotli#44ecode] /DecodeParms [null]",
        "/Filter 5 0 R",
        "/Filter [5 0 R]",
    ] {
        red(classic(filter, &stored(DRAW)));
    }
}

#[test]
fn unrelated_names_strings_comments_and_payloads_keep_the_fast_reader() {
    for entries in [
        "/Description (/Filter /BrotliDecode)",
        "/Marker /BrotliDecode",
        "/Filter /brotliDecode",
        "/Filter /BrotliDecoder",
        "/Nested << /Filter /BrotliDecode >>",
        "% /Filter /BrotliDecode\n",
    ] {
        let bytes = classic(entries, b"% /Filter /BrotliDecode\n");
        assert!(
            matches!(
                EngineDoc::from_bytes(bytes).unwrap(),
                EngineDoc::InMemory(_)
            ),
            "{entries}"
        );
    }
}

#[test]
fn xref_with_png_predictor_and_packed_page_use_the_same_filter() {
    let mut pdf = b"%PDF-2.0\n".to_vec();
    let mut offsets = [0u32; 7];
    let [root, pages] = base();
    let packed = stored(&[b"3 0 ".as_slice(), PAGE].concat());
    for (id, body) in [
        (1, root),
        (2, pages),
        (4, stream("/Filter/BrotliDecode", &stored(DRAW))),
        (
            5,
            stream(
                "/Type/ObjStm /First 4 /N 1 /Filter [/BrotliDecode]",
                &packed,
            ),
        ),
    ] {
        offsets[id] = pdf.len() as u32;
        writeln!(pdf, "{id} 0 obj").unwrap();
        pdf.extend_from_slice(&body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    offsets[6] = pdf.len() as u32;
    let mut rows = Vec::new();
    let mut last = [0u8; 7];
    for (id, &offset) in offsets.iter().enumerate() {
        let [a, b, c, d] = offset.to_be_bytes();
        let values = match id {
            0 => [0, 0, 0, 0, 0, 255, 255],
            3 => [2, 0, 0, 0, 5, 0, 0],
            _ => [1, a, b, c, d, 0, 0],
        };
        rows.push(2);
        rows.extend(values.iter().zip(last).map(|(x, y)| x.wrapping_sub(y)));
        last = values;
    }
    let table = stream(
        "/Type /XRef /Size 7 /Root 1 0 R /W [1 4 2] /Filter [/BrotliDecode] \
       /DecodeParms [<< /Predictor 12 /Columns 7 >>]",
        &stored(&rows),
    );
    pdf.extend_from_slice(b"6 0 obj\n");
    pdf.extend_from_slice(&table);
    writeln!(pdf, "\nendobj\nstartxref\n{}\n%%EOF", offsets[6]).unwrap();
    red(pdf);
}

#[test]
fn truncated_and_trailing_payloads_do_not_paint_partial_results() {
    let mut missing = stored(DRAW);
    missing.pop();
    for invalid in [
        missing,
        [stored(DRAW), b"junk".to_vec()].concat(),
        vec![0x81],
    ] {
        let mut doc = EngineDoc::from_bytes(classic("/Filter /BrotliDecode", &invalid)).unwrap();
        assert!(doc.render_fit(0, 64).is_err());
    }
}

#[test]
fn decoder_enforces_limits_and_a_complete_single_stream() {
    let payload = vec![0x57; 65536];
    let encoded = stored(&payload);
    assert_eq!(brotli::decode(&encoded, payload.len()).unwrap(), payload);
    assert!(brotli::decode(&encoded, payload.len() - 1).is_err());
    assert!(brotli::decode(&encoded[..encoded.len() - 1], payload.len()).is_err());
    assert!(brotli::decode(b";", 0).unwrap().is_empty());
    assert!(brotli::decode(b";;", 0).is_err());
    // Independent RFC 9841 reference encoder, quality 6, large window 25.
    let large = b"\x11YL\x14\x00\x10\x8f\xb1u\xadmYW)%\xa5\x88o\xd5\xf0AY\x0b\x06\\\x1f\x03";
    assert_eq!(
        brotli::decode(large, 1300).unwrap(),
        b"Hello Brotli ".repeat(100)
    );
}

#[test]
fn wrappers_and_trailing_filters_keep_their_corresponding_parameters() {
    let encoded = stored(DRAW);
    let hex = encoded
        .iter()
        .map(|v| format!("{v:02X}"))
        .collect::<String>()
        + ">";
    red(classic(
        "/Filter [/ASCIIHexDecode /BrotliDecode] /DecodeParms [null null]",
        hex.as_bytes(),
    ));
    let ascii85 = b"$O_J>+>=ol+ED*;0H\x60%l2DcO41*CUK+D(]~>";
    red(classic("/Filter [/ASCII85Decode /BrotliDecode]", ascii85));
    let mut flate = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    flate.write_all(&[0]).unwrap();
    flate.write_all(DRAW).unwrap();
    red(classic(
        "/Filter [/BrotliDecode /FlateDecode] /DecodeParms [null << /Predictor 12 /Columns 23 >>]",
        &stored(&flate.finish().unwrap()),
    ));
    red(classic(
        "/Filter [/BrotliDecode /BrotliDecode]",
        &stored(&encoded),
    ));
}

#[test]
fn predictor_is_reversed_before_the_page_program_is_interpreted() {
    let mut diff = DRAW.to_vec();
    for i in (1..diff.len()).rev() {
        diff[i] = diff[i].wrapping_sub(diff[i - 1]);
    }
    red(classic(
        "/Filter /BrotliDecode /DecodeParms << /Predictor 2 /Columns 23 >>",
        &stored(&diff),
    ));
}

#[test]
fn an_unrelated_indirect_name_does_not_switch_readers() {
    let [root, pages] = base();
    let mut flate = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    flate.write_all(DRAW).unwrap();
    let pdf = test_pdf(&[
        root,
        pages,
        PAGE.to_vec(),
        stream("/Filter 6 0 R", &flate.finish().unwrap()),
        b"/BrotliDecode".to_vec(),
        b"/FlateDecode".to_vec(),
    ]);
    let mut doc = EngineDoc::from_bytes(pdf).unwrap();
    assert!(matches!(doc, EngineDoc::InMemory(_)));
    assert_eq!(&doc.render_fit(0, 64).unwrap().rgba[..4], &[255, 0, 0, 255]);
}

#[test]
fn parameter_dictionary_and_its_integers_may_be_indirect() {
    let mut encoded = DRAW.to_vec();
    for i in (1..encoded.len()).rev() {
        encoded[i] = encoded[i].wrapping_sub(encoded[i - 1]);
    }
    let [root, pages] = base();
    red(test_pdf(&[
        root,
        pages,
        PAGE.to_vec(),
        stream(
            "/Filter /BrotliDecode /DecodeParms 5 0 R",
            &stored(&encoded),
        ),
        b"<< /Predictor 6 0 R /Columns 7 0 R >>".to_vec(),
        b"2".to_vec(),
        b"23".to_vec(),
    ]));
}
