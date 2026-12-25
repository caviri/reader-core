//! ISO 32000-1 Table 58 and §10.4. An RGB output device uses the first
//! three transfer functions. The interpreter accepts a single /Identity,
//! but needs function objects in a four-component array. Expand only
//! those names in the temporary page, leaving other functions (including
//! indirect streams), graphics state scoping and the original PDF intact.
//!
//! Table 58 also lets `/BM` list several modes, the first of which that the
//! reader knows is the one to use. The interpreter does not know Compatible
//! and goes on to the next, so such a list becomes the mode it stands for.
use super::{dictionary_entries, parse_single_ref, skip_pdf_value, skip_ws};
use hayro::hayro_syntax::object::{Array, Dict, FromBytes, Name, Object};

#[derive(Default)]
pub(crate) struct Probe {
    visited: usize,
    pub needed: bool,
}

impl Probe {
    pub fn inspect(&mut self, states: &Dict<'_>) {
        if self.needed {
            return;
        }
        for key in states.keys().take(8192 - self.visited) {
            self.visited += 1;
            let Some(state) = states.get::<Dict<'_>>(key) else {
                continue;
            };
            let value = state.get::<Object<'_>>(b"TR2").or_else(|| state.get(b"TR"));
            self.needed = matches!(value, Some(Object::Array(a)) if has_identity(&a))
                || matches!(state.get::<Object<'_>>(b"BM"), Some(Object::Array(a)) if has_compatible(&a));
            if self.needed {
                return;
            }
        }
    }
}

fn has_identity(a: &Array<'_>) -> bool {
    a.iter::<Object<'_>>()
        .take(4)
        .any(|v| matches!(v, Object::Name(n) if n.as_ref() == b"Identity"))
}

fn has_compatible(a: &Array<'_>) -> bool {
    a.iter::<Name<'_>>()
        .take(64)
        .any(|name| name.as_ref() == b"Compatible")
}

fn blend<'a>(value: &[u8], lookup: impl Fn(u32) -> Option<&'a [u8]>) -> Option<Vec<u8>> {
    let list = parse_single_ref(value).and_then(lookup).unwrap_or(value);
    if list.len() > 4096 || !list.starts_with(b"[") {
        return None;
    }
    let state = [b"<< /BM ".as_slice(), list, b" >>"].concat();
    let mode = crate::pdf_fast::blend_mode(&Dict::from_bytes(&state)?)?;
    Some([b"/", mode].concat())
}

const IDENTITY: &[u8] = b"<< /FunctionType 2 /Domain [0 1] /N 1 /C0 [0] /C1 [1] >>";

fn array<'a>(value: &[u8], lookup: impl Fn(u32) -> Option<&'a [u8]>) -> Option<Vec<u8>> {
    let resolved = |bytes: &[u8]| lookup(parse_single_ref(bytes)?);
    let bytes = resolved(value).unwrap_or(value);
    if bytes.len() > 65536 || !bytes.starts_with(b"[") {
        return None;
    }
    let mut pos = 1;
    let mut entries = [b"".as_slice(); 4];
    let mut changed = false;
    for entry in &mut entries {
        let start = skip_ws(bytes, pos);
        pos = skip_pdf_value(bytes, start);
        let item = bytes.get(start..pos)?;
        let raw = resolved(item).unwrap_or(item);
        if let Some(name) = raw.strip_prefix(b"/") {
            if name.len() > 64 || Name::new(name)?.as_ref() != b"Identity" {
                return None;
            }
            *entry = IDENTITY;
            changed = true;
        } else if raw.starts_with(b"<<") {
            *entry = item;
        } else {
            return None;
        }
    }
    if !changed || bytes.get(skip_ws(bytes, pos)) != Some(&b']') {
        return None;
    }
    let mut out = vec![b'['];
    for entry in entries {
        out.extend_from_slice(entry);
        out.push(b' ');
    }
    out.push(b']');
    Some(out)
}

/// A state, its resources, the array and its elements may each be
/// direct or indirect. Walk dictionary values only, never stream bytes,
/// strings or adjacent metadata. Charge expansion to the page budget.
pub(super) fn normalize<'a>(
    body: &[u8],
    lookup: impl Fn(u32) -> Option<&'a [u8]> + Copy,
    remaining: &mut usize,
) -> Option<Vec<u8>> {
    if body.len() > 4 << 20
        || !body.starts_with(b"<<")
        || (memchr::memmem::find(body, b"/TR").is_none()
            && memchr::memmem::find(body, b"/BM").is_none()
            && !body.contains(&b'#'))
    {
        return None;
    }
    let mut pending = vec![(0, body, 0)];
    let mut edits = Vec::new();
    let mut extra = 0;
    let mut left = 65536usize;
    while let Some((offset, dict, depth)) = pending.pop() {
        for (key, _, start, end) in dictionary_entries(dict) {
            left = left.checked_sub(1)?;
            let value = &dict[start..end];
            let new = match key.as_ref() {
                b"TR" | b"TR2" => array(value, lookup),
                b"BM" => blend(value, lookup),
                _ => None,
            };
            if let Some(new) = new {
                extra += new.len().saturating_sub(value.len());
                if extra > (*remaining).min(1 << 20) {
                    return None;
                }
                edits.push((offset + start, offset + end, new));
            }
            if depth < 16 && value.starts_with(b"<<") {
                pending.push((offset + start, value, depth + 1));
            }
        }
    }
    if edits.is_empty() {
        return None;
    }
    edits.sort_unstable_by_key(|edit| edit.0);
    let mut out = Vec::with_capacity(body.len() + extra);
    let mut pos = 0;
    for (start, end, data) in edits {
        out.extend_from_slice(body.get(pos..start)?);
        out.extend_from_slice(&data);
        pos = end;
    }
    out.extend_from_slice(&body[pos..]);
    *remaining -= extra;
    Some(out)
}

#[cfg(test)]
mod tests {
    use crate::pdf_fast::test_pdf::{document, stream};
    use crate::{FastPdf, StreamingPdf};

    fn swatches(nested: bool, states: &str) -> Vec<u8> {
        let content = "0.2 0.4 0.6 rg /All gs 0 0 10 20 re f \
            q /Channels gs 10 0 10 20 re f Q 20 0 10 20 re f \
            /Reset gs 30 0 10 20 re f";
        let state_res = format!(
            "/ExtGState << /All << /TR 5 0 R >> /Channels {states} \
                                /Reset << /TR 5 0 R /TR2 /Default >> >>"
        );
        let (resources, page_content) = if nested {
            ("/XObject << /Panel 9 0 R >>", "/Panel Do")
        } else {
            (state_res.as_str(), content)
        };
        document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
            format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 40 20] /Contents 4 0 R /Resources << {resources} >> >>"),
            stream("", page_content),
            "<< /FunctionType 2 /Domain [0 1] /N 1 /C0 [1] /C1 [0] >>".into(),
            "<< /TR /Identity /TR#32 7 0 R >>".into(),
            "[8 0 R 5 0 R /Ident#69ty /Identity]".into(),
            "/Identity".into(),
            stream(&format!("/Type /XObject /Subtype /Form /BBox [0 0 40 20] /Resources << {state_res} >>"), content),
        ])
    }

    #[test]
    fn identity_is_a_valid_element_of_rgb_transfer_arrays() {
        for (nested, states) in [
            (false, "<< /TR [/Identity 5 0 R /Identity /Identity] >>"),
            (false, "6 0 R"),
            (true, "6 0 R"),
        ] {
            let pdf = swatches(nested, states);
            let fast = FastPdf::open(pdf.clone())
                .unwrap()
                .render_fit(0, 400)
                .unwrap();
            let sparse = StreamingPdf::from_bytes(pdf)
                .unwrap()
                .render_fit(0, 400)
                .unwrap();
            for raster in [fast, sparse] {
                let samples = [
                    [204, 153, 102],
                    [51, 153, 153],
                    [204, 153, 102],
                    [51, 102, 153],
                ];
                for (i, expected) in samples.iter().enumerate() {
                    let at = (400 * 90 + i * 100 + 50) * 4;
                    let got = &raster.rgba[at..at + 3];
                    assert_eq!(
                        got, expected,
                        "nested={nested}, states={states}, sample={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn only_the_topmost_opaque_object_selects_the_transfer_curve() {
        let data = crate::pdf_fast::test_pdf::page(
            "/ExtGState << /Invert << /TR 5 0 R >> /Fade << /ca .5 >> \
              /Strong << /ca 1 >> /Blue << /CA .5 >> /Mul << /BM /Multiply >> \
              /Base << /BM /Normal >> /Reset << /TR2 /Default >> >>",
            "/Invert gs .2 .4 .6 rg 0 0 100 100 re f \
             q /Fade gs 1 0 0 rg 10 0 20 100 re f /Strong gs 10 0 20 30 re f Q \
             q /Mul gs 1 0 0 rg 40 0 20 100 re f /Base gs 40 0 20 30 re f Q \
             q /Reset gs /Fade gs 1 0 0 rg 70 0 20 100 re f Q \
             q /Blue gs 20 w 1 0 0 RG 0 50 m 100 50 l S \
             0 0 1 rg 0 60 100 10 re f Q",
            &["<< /FunctionType 2 /Domain [0 1] /N 1 /C0 [1] /C1 [0] >>".into()],
        );
        for raster in [
            FastPdf::open(data.clone())
                .unwrap()
                .render_fit(0, 100)
                .unwrap(),
            StreamingPdf::from_bytes(data)
                .unwrap()
                .render_fit(0, 100)
                .unwrap(),
        ] {
            let check = |x: usize, y: usize, expected: [u8; 3]| {
                let start = ((99 - y) * 100 + x) * 4;
                let got = &raster.rgba[start..start + 3];
                assert!(
                    got.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 1),
                    "at ({x}, {y}), {got:?} vs {expected:?}"
                );
            };
            check(5, 5, [204, 153, 102]); // opaque background
            check(20, 80, [153, 51, 77]); // blend the unmodified colours
            check(20, 10, [0, 255, 255]); // opaque fill again
            check(50, 80, [51, 0, 0]); // Multiply uses default transfer
            check(50, 10, [0, 255, 255]); // Normal again
            check(80, 80, [153, 51, 77]); // no transfer on the front object either
            check(5, 50, [153, 51, 77]); // separate stroking alpha
            check(5, 65, [255, 255, 0]); // filling alpha is still one
        }
    }
}
