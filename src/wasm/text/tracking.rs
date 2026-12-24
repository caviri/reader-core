//! Account for explicit character spacing in selection (§§9.3.2, 9.4.4).
//! GlyphRun carries positioned glyphs and widths, but not Tc. In the private
//! selection view annotate a show with Tc expressed in glyph units. Do
//! not change any original positions or the width of a glyph's ink box.

use hayro::hayro_syntax::content::UntypedIter;
use hayro::hayro_syntax::object::{dict::keys, Array, Dict, Object};
use hayro::hayro_syntax::page::Resources;
use std::hash::{BuildHasher, RandomState};
use std::io::Write;
use std::sync::LazyLock;

static TAG: LazyLock<String> =
    LazyLock::new(|| format!("ReaderTc{:016X}", RandomState::new().hash_one("selection")));

pub(super) fn value(tag: &[u8], props: Option<&Dict<'_>>) -> Option<f64> {
    if !tag.starts_with(b"ReaderTc") || tag != TAG.as_bytes() {
        return None;
    }
    props?.get(b"Advance")
}

pub(super) fn annotate(data: &[u8], resources: &Resources<'_>) -> Option<Vec<u8>> {
    if data.len() > 16 << 20
        || !(data.contains(&b'"') || memchr::memmem::find(data, b"Tc").is_some())
    {
        return None;
    }
    let mut ops = UntypedIter::new(data);
    let mut stack = Vec::new();
    let (mut size, mut spacing) = (0., 0.);
    let mut copied = 0;
    let mut previous = 0;
    let mut out = Vec::new();
    let mut left = 8192_u32;
    while let Some(op) = ops.next() {
        let name: &[u8] = op.operator;
        let start = (name.as_ptr() as usize).checked_sub(data.as_ptr() as usize)?;
        let end = start.checked_add(name.len())?;
        let args = previous..end;
        previous = end;
        let number = |index| match op.operands().nth(index)? {
            Object::Number(n) => Some(n.as_f64()),
            _ => None,
        };
        match name {
            b"q" if stack.len() < 1024 => stack.push((size, spacing)),
            b"q" => return None,
            b"BI" => {
                // The image data and EI follow the operator token.
                let Object::Stream(image) = op.operands().next()? else {
                    return None;
                };
                let raw = image.raw_data();
                let pos = (raw.as_ptr() as usize).checked_sub(data.as_ptr() as usize)?;
                previous = pos.checked_add(raw.len())?.checked_add(2)?;
            }
            b"Q" => (size, spacing) = stack.pop()?,
            b"Tf" => size = number(1)?,
            b"gs" => {
                let Object::Name(key) = op.operands().next()? else {
                    return None;
                };
                if let Some(font) = resources
                    .get_ext_g_state(key)
                    .and_then(|s| s.get::<Array<'_>>(keys::FONT))
                {
                    size = font.filter_iter::<f64>().next()?;
                }
            }
            b"Tc" => spacing = number(0)?,
            b"Tj" | b"TJ" | b"'" | b"\"" => {
                if name == b"\"" {
                    spacing = number(1)?;
                }
                if size == 0. || spacing == 0. {
                    continue;
                }
                let advance = super::UNITS_PER_EM * spacing / size;
                // A gap of an em or more can separate independent labels,
                // e.g. variables with operators painted in another run.
                if !(0.0..super::UNITS_PER_EM).contains(&advance) {
                    continue;
                }
                if name == b"TJ" {
                    let Object::Array(items) = op.operands().next()? else {
                        return None;
                    };
                    // A writer can encode spaces with Tc and cancel it
                    // inside words using positive TJ adjustments. Retain
                    // the actual gaps if there is such a tightening.
                    let tolerance = super::WORD_GAP * super::UNITS_PER_EM;
                    if items
                        .filter_iter::<f64>()
                        .any(|n| n > tolerance && advance - n <= tolerance)
                    {
                        continue;
                    }
                }
                left = left.checked_sub(1)?;
                out.extend_from_slice(data.get(copied..args.start)?);
                write!(out, " /{} << /Advance {advance} >> BDC ", TAG.as_str()).ok()?;
                out.extend_from_slice(data.get(args)?);
                out.extend_from_slice(b" EMC ");
                copied = end;
            }
            _ => {}
        }
    }
    if copied == 0 {
        return None;
    }
    out.extend_from_slice(data.get(copied..)?);
    Some(out)
}
