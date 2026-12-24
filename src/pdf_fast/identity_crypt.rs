//! ISO 32000-2 §7.6.5 and §7.6.6: a security handler of version 4 or 5
//! encrypts strings with the crypt filter named by `/StrF` and streams with
//! the one named by `/StmF`. Both default to `/Identity`. When neither names
//! a real cipher, only streams that select a crypt filter themselves are
//! encrypted. In practice these are embedded files (`/EFF`, often with
//! `/AuthEvent /EFOpen`). Everything needed to display the pages is stored
//! in clear, so other readers show such a document without the password.
//!
//! Hayro authenticates the password before it looks at the crypt filters.
//! When that fails, hide the trailer's `/Encrypt` key under an unused name of
//! the same length, so no offset moves, and open the document as plain. The
//! attachments keep their `/Crypt` filter and stay unreadable.

use hayro::hayro_syntax::object::{Dict, Name, ObjRef};
use hayro::hayro_syntax::Pdf;
use memchr::memmem;

const KEY: &[u8] = b"/Encrypt";
const HIDDEN: &[u8] = b"/NoCrypt";

/// A document that only failed to open because of its password, reopened
/// without decryption when its strings and streams are in clear anyway.
pub(crate) fn open_without_password(data: &[u8]) -> Option<Pdf> {
    let (positions, id) = encrypt_references(data)?;
    let mut plain = data.to_vec();
    for at in positions {
        plain[at..at + KEY.len()].copy_from_slice(HIDDEN);
    }
    let pdf = Pdf::new(std::sync::Arc::new(plain)).ok()?;
    let dict = pdf.xref().get::<Dict<'_>>(id.into())?;
    clear_text(&dict).then_some(pdf)
}

/// Whether the encryption dictionary leaves strings and streams unencrypted.
fn clear_text(dict: &Dict<'_>) -> bool {
    // Crypt filters exist from version 4. Earlier handlers encrypt everything.
    if !matches!(dict.get::<i64>(b"V"), Some(4..=6)) {
        return false;
    }
    let filters = dict.get::<Dict<'_>>(b"CF");
    let identity = |key: &[u8]| match dict.get::<Name<'_>>(key) {
        None => true,
        Some(name) if name.as_ref() == b"Identity" => true,
        Some(name) => filters
            .as_ref()
            .and_then(|cf| cf.get::<Dict<'_>>(name.as_ref()))
            .and_then(|filter| filter.get::<Name<'_>>(b"CFM"))
            .is_some_and(|method| method.as_ref() == b"None"),
    };
    identity(b"StmF") && identity(b"StrF")
}

/// Every `/Encrypt n g R` in the file, all naming the same object. Each
/// incremental update repeats the entry in its trailer or xref stream.
fn encrypt_references(data: &[u8]) -> Option<(Vec<usize>, ObjRef)> {
    let mut positions = Vec::new();
    let mut found: Option<(u32, i32)> = None;
    for at in memmem::find_iter(data, KEY) {
        let Some(reference) = reference_after(data, at + KEY.len()) else {
            continue;
        };
        if found.is_some_and(|known| known != reference) {
            return None;
        }
        found = Some(reference);
        positions.push(at);
    }
    let (num, generation) = found?;
    Some((positions, ObjRef::new(num, generation)))
}

/// `n g R` after the key, ending at a delimiter. `/EncryptMetadata` and
/// direct dictionaries do not match.
fn reference_after(data: &[u8], mut at: usize) -> Option<(u32, i32)> {
    let white = |b: u8| matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b'\x0c' | b'\0');
    let delimiter = |b: u8| white(b) || b"()<>[]{}/%".contains(&b);
    if !white(*data.get(at)?) {
        return None;
    }
    let number = |at: &mut usize| -> Option<u64> {
        while data.get(*at).is_some_and(|&b| white(b)) {
            *at += 1;
        }
        let start = *at;
        while data.get(*at).is_some_and(u8::is_ascii_digit) && *at - start < 10 {
            *at += 1;
        }
        (*at > start).then(|| std::str::from_utf8(&data[start..*at]).ok()?.parse().ok())?
    };
    let num = u32::try_from(number(&mut at)?).ok()?;
    let generation = i32::try_from(number(&mut at)?).ok()?;
    if !data.get(at).is_some_and(|&b| white(b)) {
        return None;
    }
    while data.get(at).is_some_and(|&b| white(b)) {
        at += 1;
    }
    (data.get(at) == Some(&b'R') && data.get(at + 1).is_none_or(|&b| delimiter(b)))
        .then_some((num, generation))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-page document with a red square, encrypted by `encrypt`
    /// (object 6) with a user password that is not empty.
    fn document(encrypt: &str, trailer_extra: &str) -> Vec<u8> {
        let content = b"1 0 0 rg 20 20 60 60 re f";
        let objects: Vec<Vec<u8>> = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>".to_vec(),
            [
                format!("<< /Length {} >>\nstream\n", content.len()).as_bytes(),
                content,
                b"\nendstream",
            ]
            .concat(),
            b"<< /Type /EmbeddedFile /Filter [/Crypt] /DecodeParms [<< /Name /StdCF >>] /Length 4 >>\nstream\n\x01\x02\x03\x04\nendstream".to_vec(),
            encrypt.as_bytes().to_vec(),
        ];
        let mut out = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, body) in objects.iter().enumerate() {
            offsets.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
            out.extend_from_slice(body);
            out.extend_from_slice(b"\nendobj\n");
        }
        let xref = out.len();
        out.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
        );
        for offset in offsets {
            out.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R /Encrypt 6 0 R{trailer_extra} \
                 /ID [<0123456789abcdef0123456789abcdef> <0123456789abcdef0123456789abcdef>] >>\n\
                 startxref\n{xref}\n%%EOF\n",
                objects.len() + 1
            )
            .as_bytes(),
        );
        out
    }

    fn handler(stmf: &str, strf: &str, extra: &str) -> String {
        format!(
            "<< /Filter /Standard /V 5 /R 6 /Length 256 /P -4 \
             /O <{o}> /U <{u}> /OE <{e}> /UE <{e}> /Perms <00112233445566778899aabbccddeeff> \
             /CF << /StdCF << /CFM /AESV3 /Length 32{extra} >> >> {stmf} {strf} /EFF /StdCF >>",
            o = "f6".repeat(48),
            u = "f8".repeat(48),
            e = "a1".repeat(32),
        )
    }

    fn red_pixels(data: Vec<u8>) -> usize {
        let mut doc = crate::EngineDoc::from_bytes(data).expect("the page is stored in clear");
        let image = doc.session().render_fit(0, 100).expect("renders");
        image
            .rgba
            .chunks_exact(4)
            .filter(|px| px[0] > 200 && px[1] < 60 && px[2] < 60)
            .count()
    }

    #[test]
    fn attachments_encrypted_at_open_or_on_demand_leave_pages_readable() {
        for extra in ["", " /AuthEvent /EFOpen", " /AuthEvent /DocOpen"] {
            for (stmf, strf) in [
                ("/StmF /Identity", "/StrF /Identity"),
                ("", ""),
                ("/StmF /Identity", ""),
            ] {
                let pdf = document(&handler(stmf, strf, extra), "");
                assert!(red_pixels(pdf) > 3_000, "{extra} {stmf} {strf}");
            }
        }
    }

    #[test]
    fn identity_through_a_filter_without_a_method_is_clear_text() {
        let encrypt =
            handler("/StmF /StdCF", "/StrF /StdCF", "").replace("/CFM /AESV3", "/CFM /None");
        assert!(red_pixels(document(&encrypt, "")) > 3_000);
    }

    #[test]
    fn encrypted_streams_or_strings_still_need_the_password() {
        for (stmf, strf) in [
            ("/StmF /StdCF", "/StrF /Identity"),
            ("/StmF /Identity", "/StrF /StdCF"),
            ("/StmF /StdCF", "/StrF /StdCF"),
        ] {
            let pdf = document(&handler(stmf, strf, ""), "");
            assert!(crate::EngineDoc::from_bytes(pdf).is_err(), "{stmf} {strf}");
        }
        // Before crypt filters, version 2 encrypts every string and stream.
        let rc4 = "<< /Filter /Standard /V 2 /R 3 /Length 128 /P -4 \
                   /O <0102030405060708090a0b0c0d0e0f100102030405060708090a0b0c0d0e0f10> \
                   /U <0102030405060708090a0b0c0d0e0f100102030405060708090a0b0c0d0e0f10> \
                   /StmF /Identity /StrF /Identity >>";
        assert!(crate::EngineDoc::from_bytes(document(rc4, "")).is_err());
    }

    #[test]
    fn references_are_matched_as_tokens() {
        let data =
            b"<< /EncryptMetadata false /Encrypt 12 0 R >> /Encrypt\n7 0 R/X /Encrypt 1 0 Rx";
        let (positions, _) = encrypt_references(&data[..44]).unwrap();
        assert_eq!(positions, vec![26]);
        // Two trailers naming different handlers are left alone.
        assert!(encrypt_references(&data[..60]).is_none());
        assert_eq!(reference_after(b" 7 0 R/X", 0), Some((7, 0)));
        assert_eq!(reference_after(b" 1 0 Rx", 0), None);
        assert_eq!(reference_after(b"Metadata 1 0 R", 0), None);
    }
}
