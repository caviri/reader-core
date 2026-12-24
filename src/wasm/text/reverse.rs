//! Keep show-string boundaries for /ReversedChars. The interpreter combines
//! one TJ array into a single glyph run. For selection, split only between
//! strings, retaining all original numbers, comments and string bytes.
use hayro::hayro_syntax::content::{ops::TypedInstruction, TypedIter};
use hayro::hayro_syntax::object::{Number, String as PdfString};
use hayro::hayro_syntax::reader::{Reader, ReaderExt};

pub(crate) fn split_arrays(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() > 32 << 20
        || !data.contains(&b'[')
        || (!data.contains(&b'#') && memchr::memmem::find(data, b"/ReversedChars").is_none())
    {
        return None;
    }
    let mut ops = TypedIter::new(data);
    let mut reversed = 0usize;
    let mut copied = 0;
    let mut out = Vec::new();
    let mut remaining = super::MAX_GLYPHS;
    while let Some(op) = ops.next() {
        let array = match op {
            TypedInstruction::BeginMarkedContent(mark) => {
                if reversed != 0 || mark.0.as_ref() == b"ReversedChars" {
                    reversed += 1;
                }
                continue;
            }
            TypedInstruction::BeginMarkedContentWithProperties(mark) => {
                if reversed != 0 || mark.0.as_ref() == b"ReversedChars" {
                    reversed += 1;
                }
                continue;
            }
            TypedInstruction::EndMarkedContent(_) => {
                reversed = reversed.saturating_sub(1);
                continue;
            }
            TypedInstruction::ShowTexts(show) if reversed != 0 => show.0.data(),
            _ => continue,
        };
        let start = (array.as_ptr() as usize).checked_sub(data.as_ptr() as usize)?;
        let mut reader = Reader::new(array);
        let mut first = true;
        loop {
            reader.skip_white_spaces_and_comments();
            let Some(byte) = reader.peek_byte() else {
                break;
            };
            if matches!(byte, b'(' | b'<') {
                let index = start.checked_add(reader.offset())?;
                reader.skip::<PdfString<'_>>(true)?;
                if !first {
                    remaining = remaining.checked_sub(1)?;
                    out.extend_from_slice(data.get(copied..index)?);
                    out.extend_from_slice(b"] TJ [");
                    copied = index;
                }
                first = false;
            } else {
                reader.skip::<Number>(true)?;
            }
        }
    }
    if copied == 0 {
        return None;
    }
    out.extend_from_slice(data.get(copied..)?);
    Some(out)
}
