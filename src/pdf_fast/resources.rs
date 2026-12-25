//! Other PDF content streams with their own resources (ISO 32000-1
//! §§7.8.3, 8.7.3, 9.6.4 and 11.6.5). They are not necessarily reachable
//! through any /XObject entry in the page's resources.

use super::{
    check_fax_decode_size, check_stream_budget, keys, Array, Dict, HashSet, Name, ReaderError,
    Resources, Result, Stream, XObjectWalk, MAX_SAFE_CONTENT_STREAM_BYTES,
};

#[derive(Default)]
pub(super) struct Nested<'a> {
    seen: HashSet<(&'static [u8], usize)>,
    entries: usize,
    pub pending: Vec<Dict<'a>>,
    pub unicode: bool,
    #[cfg(feature = "unicode-fallback")]
    substitute_sources: HashSet<usize>,
}

impl<'a> Nested<'a> {
    fn first(&mut self, kind: &'static [u8], dict: &Dict<'_>) -> Result<bool> {
        if dict.is_empty() || !self.seen.insert((kind, dict.data().as_ptr() as usize)) {
            return Ok(false);
        }
        self.entries = self.entries.saturating_add(dict.len());
        if self.entries > 1 << 18 {
            return Err(ReaderError::Pdf("excessive nested resource count".into()));
        }
        Ok(true)
    }

    fn enqueue(&mut self, owner: &Dict<'a>) {
        if let Some(scope) = owner.get::<Dict<'a>>(keys::RESOURCES) {
            if self
                .seen
                .insert((keys::RESOURCES, scope.data().as_ptr() as usize))
            {
                self.pending.push(scope);
            }
        }
    }

    // An alias can occur under several resource names or across scopes.
    // Validate a stream once, while still resolving each caller's resources.
    pub(super) fn check_content(&mut self, stream: &Stream<'a>) -> Result<()> {
        let dict = stream.dict();
        if self
            .seen
            .insert((keys::CONTENTS, dict.data().as_ptr() as usize))
        {
            check_stream_budget(stream, MAX_SAFE_CONTENT_STREAM_BYTES, false)?;
            check_fax_decode_size(dict, 0)?;
        }
        Ok(())
    }

    fn font(&mut self, font: &Dict<'a>, _scope: &Dict<'a>) -> Result<()> {
        let kind = font.get::<Name<'_>>(keys::SUBTYPE);
        if kind.as_deref() == Some(b"Type3") {
            self.enqueue(font);
            if let Some(chars) = font.get::<Dict<'_>>(keys::CHAR_PROCS) {
                if self.first(keys::CHAR_PROCS, &chars)? {
                    for name in chars.keys() {
                        if let Some(program) = chars.get::<Stream<'_>>(&name) {
                            self.check_content(&program)?;
                        }
                    }
                }
            }
        }
        // Fonts can be selected by either Tf or an ExtGState /Font
        // array. Inspect both in the same bounded resource walk.
        if !self.unicode && kind.as_deref() == Some(b"Type0") {
            self.unicode = crate::fonts::kr::needs_map(font);
        }
        #[cfg(feature = "unicode-fallback")]
        if kind.as_deref() == Some(b"Type0") {
            let descriptor = font
                .get::<Array<'_>>(keys::DESCENDANT_FONTS)
                .and_then(|a| a.flex_iter().next::<Dict<'_>>())
                .and_then(|d| d.get::<Dict<'_>>(keys::FONT_DESC));
            if descriptor.is_none_or(|d| {
                ![keys::FONT_FILE, keys::FONT_FILE2, keys::FONT_FILE3]
                    .iter()
                    .any(|k| d.get::<Stream<'_>>(k).is_some())
            }) {
                self.substitute_sources
                    .insert(_scope.data().as_ptr() as usize);
            }
        }
        Ok(())
    }

    pub(super) fn may_substitute(&self, _res: &Resources<'_>) -> bool {
        #[cfg(feature = "unicode-fallback")]
        if !self.substitute_sources.is_empty() {
            return [&_res.fonts, &_res.ext_g_states].iter().any(|dict| {
                self.substitute_sources
                    .contains(&(dict.data().as_ptr() as usize))
            });
        }
        false
    }
}

impl<'a> XObjectWalk<'a> {
    // Do not recurse here. A font, pattern or soft mask can refer back
    // to its containing resource dictionary, possibly via an ordinary Form.
    pub(super) fn inspect_resources(&mut self, res: &Resources<'a>) -> Result<()> {
        self.functions.check(res)?;
        let nested = &mut self.nested;
        if nested.first(keys::FONT, &res.fonts)? {
            for name in res.fonts.keys() {
                if let Some(font) = res.get_font(&name) {
                    nested.font(&font, &res.fonts)?;
                }
            }
        }
        if nested.first(keys::PATTERN, &res.patterns)? {
            for name in res.patterns.keys() {
                if let Some(pattern) = res.patterns.get::<Stream<'a>>(&name) {
                    if pattern.dict().get::<i32>(b"PatternType") == Some(1) {
                        nested.check_content(&pattern)?;
                        nested.enqueue(pattern.dict());
                    }
                }
            }
        }
        if nested.first(keys::EXT_G_STATE, &res.ext_g_states)? {
            self.transfer.inspect(&res.ext_g_states);
            for name in res.ext_g_states.keys() {
                let Some(state) = res.get_ext_g_state(&name) else {
                    continue;
                };
                if let Some(group) = state
                    .get::<Dict<'_>>(keys::SMASK)
                    .and_then(|mask| mask.get::<Stream<'a>>(b"G"))
                {
                    nested.check_content(&group)?;
                    nested.enqueue(group.dict());
                }
                if let Some(font) = state
                    .get::<Array<'_>>(keys::FONT)
                    .and_then(|a| a.flex_iter().next::<Dict<'a>>())
                {
                    nested.font(&font, &res.ext_g_states)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::pdf_fast::{
        preflight_page_safety,
        test_pdf::{page, stream},
        FastPdf,
    };

    #[test]
    fn nested_content_checks_decode_parameters_even_when_aliased() {
        for (resources, owner, entries) in [
            (
                "/Pattern << /A 5 0 R /B 5 0 R >>",
                "",
                "/Type /Pattern /PatternType 1",
            ),
            (
                "/ExtGState << /GS << /SMask << /S /Alpha /G 5 0 R >> >> >>",
                "",
                "/Type /XObject /Subtype /Form /BBox [0 0 2 2]",
            ),
            (
                "/Font << /F 6 0 R >>",
                "<< /Subtype /Type3 /CharProcs << /a 5 0 R /b 5 0 R >> >>",
                "",
            ),
        ] {
            let mut extra = vec![stream(
                &format!(
                "{entries} /Filter /CCITTFaxDecode /DecodeParms << /Columns 32000 /Rows 9600 >>"
            ),
                "",
            )];
            if !owner.is_empty() {
                extra.push(owner.to_owned());
            }
            let doc = FastPdf::open(page(resources, "", &extra)).unwrap();
            let pdf = doc.pdf();
            let check = preflight_page_safety(&pdf.pages()[0], pdf.xref());
            assert!(
                check.is_err_and(|error| error.to_string().contains("CCITT")),
                "{resources}"
            );
        }
    }

    #[test]
    fn a_cycle_in_patterns_and_font_resources_does_not_hide_an_oversized_image() {
        for (dimensions, safe) in [("2", true), ("90000", false)] {
            let bytes = page(
                "/Pattern << /Tile 5 0 R >>",
                "0.5 g 0 0 10 10 re f",
                &[
                    stream(
                        "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 \
                        /BBox [0 0 10 10] /XStep 10 /YStep 10 /Resources 6 0 R",
                        "0 0 10 10 re f",
                    ),
                    "<< /Pattern << /Tile 5 0 R >> /Font << /F 7 0 R >> >>".into(),
                    "<< /Type /Font /Subtype /Type3 /Resources 8 0 R >>".into(),
                    "<< /Font << /Other 7 0 R >> /XObject << /Pic 9 0 R >> >>".into(),
                    stream(
                        &format!(
                            "/Subtype /Image /Width {dimensions} /Height {dimensions} \
                        /ColorSpace /DeviceGray /BitsPerComponent 8"
                        ),
                        "1234",
                    ),
                ],
            );
            let doc = FastPdf::open(bytes).unwrap();
            let pdf = doc.pdf();
            assert_eq!(
                preflight_page_safety(&pdf.pages()[0], pdf.xref()).is_ok(),
                safe
            );
        }
    }
}
