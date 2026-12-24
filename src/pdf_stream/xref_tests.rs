//! Small independent revision chains. Offsets are computed from the actual
//! serialised objects, including the xref stream's own record.
use super::*;
use flate2::{write::ZlibEncoder, Compression};
use std::fmt::Write as _;
use std::io::Write;

const PAGE: &str = "<< /Type /Page /Parent 2 0 R /Rotate 4 0 R /Resources << >> >>";
const PORTRAIT: (f32, f32) = (30., 60.);
const LANDSCAPE: (f32, f32) = (60., 30.);

fn original() -> Vec<u8> {
    test_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] /MediaBox [0 0 30 60] /Rotate 90 >>".to_vec(),
        PAGE.as_bytes().to_vec(),
        b"0".to_vec(),
    ])
}

fn previous(pdf: &[u8]) -> u64 {
    find_startxref(&mut Cursor::new(pdf), pdf.len() as u64).unwrap()
}

fn table(pdf: &mut Vec<u8>, entries: &str, size: usize, extra: &str) {
    let prev = previous(pdf);
    let current = pdf.len();
    write!(
        pdf,
        "xref\n{entries}trailer\n<< /Size {size} /Root 1 0 R /Prev {prev} {extra} >>\n\
         startxref\n{current}\n%%EOF\n"
    )
    .unwrap();
}

fn row(kind: u8, field: usize, extra: u16) -> [u8; 7] {
    let [a, b, c, d] = (field as u32).to_be_bytes();
    let [e, f] = extra.to_be_bytes();
    [kind, a, b, c, d, e, f]
}

fn stream(pdf: &mut Vec<u8>, number: usize, dict: &str, data: &[u8]) -> usize {
    let pos = pdf.len();
    write!(
        pdf,
        "{number} 0 obj\n<< {dict} /Length {} >>\nstream\n",
        data.len()
    )
    .unwrap();
    pdf.extend_from_slice(data);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");
    pos
}

fn start(pdf: &mut Vec<u8>, offset: usize) {
    write!(pdf, "startxref\n{offset}\n%%EOF\n").unwrap();
}

fn size(pdf: Vec<u8>) -> (f32, f32) {
    StreamingPdf::from_bytes(pdf).unwrap().page_size(0).unwrap()
}

#[test]
fn updates_replace_in_place_and_use_offsets_relative_to_the_pdf_header() {
    let mut pdf = original();
    assert_eq!(size(pdf.clone()), PORTRAIT);
    let angle = pdf.len();
    pdf.extend_from_slice(b"4 0 obj\n270\nendobj\n");
    table(&mut pdf, &format!("4 1\n{angle:010} 00000 n \n"), 5, "");
    assert_eq!(size(pdf.clone()), LANDSCAPE);
    let mut wrapped = b"\x1b%-12345X@PJL ENTER LANGUAGE = PDF\r\n".to_vec();
    wrapped.extend_from_slice(&pdf);
    assert_eq!(size(wrapped), LANDSCAPE);
}

#[test]
fn freed_and_reused_numbers_do_not_rebind_old_references() {
    let mut pdf = original();
    table(
        &mut pdf,
        "0 1\n0000000004 65535 f \n4 1\n0000000000 00001 f \n",
        5,
        "",
    );
    let mut deleted = StreamingPdf::from_bytes(pdf.clone()).unwrap();
    assert!(deleted.read_object(4).is_err());
    assert_eq!(deleted.page_size(0).unwrap(), LANDSCAPE);
    deleted.render_fit(0, 100).unwrap();
    let angle = pdf.len();
    pdf.extend_from_slice(b"4 1 obj\n180\nendobj\n");
    table(
        &mut pdf,
        &format!("0 1\n0000000000 65535 f \n4 1\n{angle:010} 00001 n \n"),
        5,
        "",
    );
    // The page still names the old generation, so it inherits Rotate.
    assert_eq!(size(pdf.clone()), LANDSCAPE);
    let page = pdf.len();
    writeln!(
        &mut pdf,
        "3 0 obj\n{}\nendobj",
        PAGE.replace("4 0 R", "4 1 R")
    )
    .unwrap();
    table(&mut pdf, &format!("3 1\n{page:010} 00000 n \n"), 5, "");
    assert_eq!(size(pdf), PORTRAIT);
}

#[test]
fn a_stream_revision_can_free_a_classic_object() {
    let mut pdf = original();
    let prev = previous(&pdf);
    let at = pdf.len();
    let rows = [row(0, 4, 65535), row(0, 0, 1), row(1, at, 0)].concat();
    stream(
        &mut pdf,
        5,
        &format!("/Type /XRef /Size 6 /Root 1 0 R /Prev {prev} /W [1 4 2] /Index [0 1 4 2]"),
        &rows,
    );
    start(&mut pdf, at);
    assert_eq!(size(pdf), LANDSCAPE);
}

#[test]
fn compressed_page_references_observe_the_generation_in_the_latest_stream() {
    let mut pdf = original();
    table(
        &mut pdf,
        "0 1\n0000000004 65535 f \n4 1\n0000000000 00001 f \n",
        5,
        "",
    );
    let prev = previous(&pdf);
    let angle = pdf.len();
    pdf.extend_from_slice(b"4 1 obj\n180\nendobj\n");
    let objs = stream(
        &mut pdf,
        5,
        "/Type /ObjStm /N 1 /First 4",
        format!("3 0 {PAGE}").as_bytes(),
    );
    let at = pdf.len();
    let rows = [
        row(0, 0, 65535),
        row(2, 5, 0),
        row(1, angle, 1),
        row(1, objs, 0),
        row(1, at, 0),
    ]
    .concat();
    stream(
        &mut pdf,
        6,
        &format!("/Type /XRef /Size 7 /Root 1 0 R /Prev {prev} /W [1 4 2] /Index [0 1 3 4]"),
        &rows,
    );
    start(&mut pdf, at);
    assert_eq!(size(pdf), LANDSCAPE);
}

#[test]
fn hybrid_updates_consult_xrefstm_before_the_previous_table() {
    let mut pdf = original();
    // Hide an optional entry from readers of PDF versions before 1.5.
    let xref = previous(&pdf) as usize;
    let last = xref + b"xref\n0 5\n".len() + 4 * 20;
    pdf[last..last + 20].copy_from_slice(b"0000000000 65535 f \n");
    let objs = stream(&mut pdf, 5, "/Type /ObjStm /N 1 /First 4", b"4 0 180");
    let supplement = stream(
        &mut pdf,
        6,
        "/Type /XRef /Size 7 /W [1 4 2] /Index [4 1]",
        &row(2, 5, 0),
    );
    table(
        &mut pdf,
        &format!("5 2\n{objs:010} 00000 n \n{supplement:010} 00000 n \n"),
        7,
        &format!("/XRefStm {supplement}"),
    );
    assert_eq!(size(pdf.clone()), PORTRAIT);
    let mut wrapped = b"Job header lines\n".to_vec();
    wrapped.extend_from_slice(&pdf);
    assert_eq!(size(wrapped), PORTRAIT);
}

#[test]
fn predictor_parameters_may_parallel_the_filter_array() {
    let mut pdf = original();
    let prev = previous(&pdf);
    let angle = pdf.len();
    pdf.extend_from_slice(b"4 0 obj\n270\nendobj\n");
    let at = pdf.len();
    let mut flate = ZlibEncoder::new(Vec::new(), Compression::fast());
    let mut last = [0; 7];
    for next in [row(1, angle, 0), row(1, at, 0)] {
        flate.write_all(&[2]).unwrap();
        for (&a, b) in next.iter().zip(last) {
            flate.write_all(&[a.wrapping_sub(b)]).unwrap();
        }
        last = next;
    }
    let dict = format!(
        "/Type /XRef /Size 6 /Root 1 0 R /Prev {prev} /W [1 4 2] /Index [4 2] \
         /Filter [/FlateDecode] /DecodeParms [<< /Predictor 12 /Columns 7 >>]"
    );
    stream(&mut pdf, 5, &dict, &flate.finish().unwrap());
    start(&mut pdf, at);
    assert_eq!(size(pdf.clone()), LANDSCAPE);
    let mut job = b"Job header\n".to_vec();
    job.extend_from_slice(&pdf);
    assert_eq!(size(job), LANDSCAPE);
}

#[test]
fn a_large_index_may_cross_the_initial_read_window() {
    let mut pdf = original();
    let prev = previous(&pdf);
    let mut index = String::new();
    let mut rows = Vec::new();
    for id in 5..805 {
        write!(index, "{id} 1 ").unwrap();
        rows.extend_from_slice(&row(1, pdf.len(), 0));
        writeln!(pdf, "{id} 0 obj\n({id})\nendobj").unwrap();
    }
    let at = pdf.len();
    rows.extend_from_slice(&row(1, at, 0));
    stream(
        &mut pdf,
        805,
        &format!("/Type /XRef /Size 806 /Root 1 0 R /Prev {prev} /W [1 4 2] /Index [{index}805 1]"),
        &rows,
    );
    start(&mut pdf, at);
    assert_eq!(size(pdf), PORTRAIT);
}

#[test]
fn a_comment_cannot_end_a_classic_trailer_dictionary() {
    let source = String::from_utf8(original()).unwrap();
    let pdf = source.replace("/Root", "% old trailer ended here >>\n/Root");
    assert_eq!(size(pdf.into_bytes()), PORTRAIT);
}

#[test]
fn only_the_pdf_offset_in_a_print_job_has_to_be_numeric() {
    let mut job = b"Printer setup\n".to_vec();
    job.extend_from_slice(&original());
    job.extend_from_slice(b"\x1b\xfe\x80");
    assert_eq!(size(job), PORTRAIT);
}

#[test]
fn xref_generation_checks_leave_strings_and_names_alone() {
    let mut body = br"<< /Label (4 0 R [nested (3 0 R)]) /R 4 0 R /Valid 4 1 R /4 19 >>".to_vec();
    let mut slots = vec![XRefSlot::Missing; 5];
    slots[4] = XRefSlot::Raw {
        offset: 150,
        generation: 1,
    };
    null_undefined_references(&mut body, &slots);
    assert_eq!(find_all_refs(&body), [4]);
    let result = remap_refs(&body, &HashMap::from([(4, 11)]));
    assert_eq!(
        result,
        br"<< /Label (4 0 R [nested (3 0 R)]) /R null  /Valid 11 0 R /4 19 >>"
    );
}

fn filtered_table(
    obj_spec: &str,
    obj_data: &[u8],
    table_spec: &str,
    encode: impl FnOnce(Vec<u8>) -> Vec<u8>,
) -> Vec<u8> {
    let mut pdf = original();
    let prev = previous(&pdf);
    let objects = stream(
        &mut pdf,
        5,
        &format!("/Type /ObjStm /N 1 /First 4 {obj_spec}"),
        obj_data,
    );
    let at = pdf.len();
    let rows = [row(2, 5, 0), row(1, objects, 0), row(1, at, 0)].concat();
    stream(
        &mut pdf,
        6,
        &format!(
            "/Type /XRef /Size 7 /Root 1 0 R /Prev {prev} /W [1 4 2] /Index [4 3] {table_spec}"
        ),
        &encode(rows),
    );
    start(&mut pdf, at);
    pdf
}

#[test]
fn cross_reference_filters_apply_in_order_with_their_own_parameters() {
    // Each seven-byte record is independently differenced horizontally
    // before Flate compression and then wrapped as ASCII hex.
    let pdf = filtered_table(
        "",
        b"4 0 270",
        "/Filter [/ASCIIHexDecode /Flate#44ecode] /DecodeParms [null << /Predictor 2 /Columns 7 >>]",
        |mut rows| {
            for r in rows.chunks_exact_mut(7) {
                for i in (1..7).rev() {
                    r[i] = r[i].wrapping_sub(r[i - 1]);
                }
            }
            let mut z = ZlibEncoder::new(Vec::new(), Compression::fast());
            z.write_all(&rows).unwrap();
            let mut out = Vec::new();
            for n in z.finish().unwrap() {
                write!(out, "{n:02x}").unwrap();
            }
            out.push(b'>');
            out
        });
    let mut doc = StreamingPdf::from_bytes(pdf).unwrap();
    assert_eq!(doc.read_object(4).unwrap().body.trim_ascii(), b"270");
    assert_eq!(doc.page_size(0).unwrap(), LANDSCAPE);
}

#[test]
fn compressed_objects_support_an_outer_ascii_filter_and_run_length() {
    // The first packet copies seven bytes, then EOD. Its end marker is
    // part of the encoded stream, not part of the indirect object.
    for (spec, data) in [
        ("/Filter /ASCIIHexDecode", b"34203020323730>".as_slice()),
        ("/Filter /RunLengthDecode", b"\x064 0 270\x80"),
        (
            "/Filter [/ASCIIHexDecode /RunLengthDecode]",
            b"063420302032373080>",
        ),
    ] {
        let pdf = filtered_table(spec, data, "", |r| r);
        assert_eq!(size(pdf), LANDSCAPE, "{spec}");
    }
}

#[test]
fn never_parse_an_undecoded_metadata_stream_as_a_table_or_as_objects() {
    for spec in [
        "/Filter /Unknown",
        "/Filter [/Bogus /FlateDecode]",
        "/Filter 5 0 R",
    ] {
        let pdf = filtered_table("", b"4 0 270", spec, |r| r);
        assert!(StreamingPdf::from_bytes(pdf).is_err(), "{spec}");
    }
    let pdf = filtered_table("/Filter /Unknown", b"4 0 270", "", |r| r);
    if let Ok(mut doc) = StreamingPdf::from_bytes(pdf) {
        assert!(doc.read_object(4).is_err());
    }
}

#[test]
fn bad_updates_cannot_fall_through_to_an_older_object() {
    // A current row is required for every entry described by /Index,
    // including the part of the update which supersedes old objects.
    for n in [0, 5, 7, 20] {
        let pdf = filtered_table("", b"4 0 270", "", |rows| rows[..n].to_vec());
        assert!(StreamingPdf::from_bytes(pdf).is_err(), "{n} bytes");
    }
    for ranges in [
        "4 3 6",
        "4 -1",
        "-4 3",
        "4 2 5 1",
        "5 1 4 2",
        "6 2",
        "4 4294967299",
        "4 3 2 0 R",
    ] {
        let mut pdf = filtered_table("", b"4 0 270", "", |r| r);
        let old = b"/Index [4 3]";
        let at = find_bytes(&pdf, old).unwrap();
        pdf.splice(at..at + old.len(), format!("/Index [{ranges}]").bytes());
        assert!(StreamingPdf::from_bytes(pdf).is_err(), "{ranges}");
    }
}

#[test]
fn a_row_cannot_alias_a_different_object_or_generation() {
    let check = |pdf| {
        if let Ok(mut doc) = StreamingPdf::from_bytes(pdf) {
            assert!(doc.read_object(4).is_err());
        }
    };
    check(filtered_table("", b"8 0 270", "", |r| r));
    for header in ["5 0", "4 1"] {
        let mut pdf = original();
        let at = pdf.len();
        writeln!(pdf, "{header} obj\n270\nendobj").unwrap();
        table(&mut pdf, &format!("4 1\n{at:010} 00000 n \n"), 6, "");
        check(pdf);
    }
}

#[test]
fn pdf_white_space_and_comments_can_separate_header_tokens() {
    let mut pdf = original();
    let at = pdf.len();
    writeln!(pdf, "4 % obj in a comment\n0\x00obj\n270\nendobj").unwrap();
    table(&mut pdf, &format!("4 1\n{at:010} 00000 n \n"), 5, "");
    assert_eq!(size(pdf), LANDSCAPE);
    assert_eq!(
        size(filtered_table("", b"4\x000 270", "", |r| r)),
        LANDSCAPE
    );
}

#[test]
fn incomplete_or_out_of_range_classic_entries_do_not_revive_an_old_object() {
    for entries in [
        "4 1\n",
        "4 1\n0000000000 00000\n",
        "4 1\n0000000000 00000 ? \n",
        "4294967300 1\n0000000000 00001 f \n",
    ] {
        let mut pdf = original();
        table(&mut pdf, entries, 5, "");
        assert!(StreamingPdf::from_bytes(pdf).is_err(), "{entries}");
    }
}

#[test]
fn a_sparse_revision_cannot_inflate_the_public_page_count() {
    let mut data = original();
    let pos = data.len();
    // Most slots up to /Size have never existed. A deleted object must
    // not count as a potential leaf either.
    data.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Count 2 /Kids [3 0 R] >>\nendobj\n");
    table(&mut data,&format!("0 1\n0000000004 65535 f \n2 1\n{pos:010} 00000 n \n4 1\n0000000049 00001 f \n49 1\n0000000000 00001 f \n"),50,"");
    assert!(StreamingPdf::from_bytes(data).is_err());
}
