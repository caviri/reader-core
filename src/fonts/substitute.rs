//! Additional outlines for missing horizontal CID fonts.

use super::UNICODE_FONT;
use harfrust::{Font, ShaperFont};
use hayro::hayro_interpret::font::{Glyph, GlyphRun, OutlineGlyph};
use hayro::kurbo::{Affine, BezPath, Shape};
use hayro_font::{hayro_cmap::BfString, FontData, StandardFont};
use skrifa::GlyphId;
use std::sync::{LazyLock, OnceLock};

pub(crate) struct Base {
    bytes: FontData,
    face: OnceLock<Option<Font>>,
    kind: StandardFont,
    italic: bool,
}

impl Base {
    // The run uses a single PDF font. Only recognise the static program
    // bytes handed out by the default resolver. A document may embed a
    // face with the same name, or even identical bytes, with its own CIDs.
    pub(crate) fn for_run(run: &GlyphRun<'_, '_>) -> Option<&'static Self> {
        use StandardFont::*;
        static BASES: LazyLock<[Base; 12]> = LazyLock::new(|| {
            [
                Helvetica,
                HelveticaBold,
                HelveticaOblique,
                HelveticaBoldOblique,
                TimesRoman,
                TimesBold,
                TimesItalic,
                TimesBoldItalic,
                Courier,
                CourierBold,
                CourierOblique,
                CourierBoldOblique,
            ]
            .map(|kind| Base {
                kind,
                bytes: kind.get_font_data().0,
                face: OnceLock::new(),
                italic: matches!(
                    kind,
                    HelveticaOblique
                        | HelveticaBoldOblique
                        | TimesItalic
                        | TimesBoldItalic
                        | CourierOblique
                        | CourierBoldOblique
                ),
            })
        });
        let Glyph::Outline(first) = &**run.glyphs().first()? else {
            return None;
        };
        // Simple standard fonts expose no raw data. For composite fonts
        // use neither Symbol nor Dingbats as a source of Unicode letters.
        let bytes = first.font_data()?.data;
        BASES
            .iter()
            .find(|b| std::ptr::eq(b.bytes.as_ref().as_ref(), bytes.as_ref().as_ref()))
    }

    fn substitute(&self, ch: char) -> Option<(&'static Font, GlyphId)> {
        use StandardFont::*;
        // Parse a weight only when it is needed. Serif and monospace
        // designs have smaller character sets, so try Sans for coverage.
        use super::bundled::{BOLD, MONO, MONO_BOLD, SERIF, SERIF_BOLD};
        let face = match self.kind {
            TimesRoman | TimesItalic => &SERIF,
            TimesBold | TimesBoldItalic => &SERIF_BOLD,
            Courier | CourierOblique => &MONO,
            CourierBold | CourierBoldOblique => &MONO_BOLD,
            HelveticaBold | HelveticaBoldOblique => &BOLD,
            _ => &UNICODE_FONT,
        };
        let load = |font: &'static LazyLock<Option<Font>>| {
            let font = font.as_ref()?;
            font.charmap().map_unicode(ch).map(|id| (font, id))
        };
        load(face)
            .or_else(|| {
                if matches!(
                    self.kind,
                    TimesBold | TimesBoldItalic | CourierBold | CourierBoldOblique
                ) {
                    load(&BOLD)
                } else {
                    None
                }
            })
            .or_else(|| load(&UNICODE_FONT))
    }

    pub(crate) fn lookup(&'static self, glyph: &OutlineGlyph) -> Option<Letter> {
        // A CID is never a Unicode scalar by itself. The interpreter must
        // have resolved a single character through a CMap (§9.10.2).
        let BfString::Char(ch) = glyph.as_unicode()? else {
            return None;
        };
        if ch.is_ascii() {
            return None;
        }
        // Keep mapping and display distinct. A discretionary line-ending
        // hyphen is drawn but still extracts as U+00AD (§14.8.2.2.3).
        // Spacing codes keep W/DW without inking the same-numbered CID
        // from an unrelated font (see also Annex D.2, notes 5 and 6).
        let ch = match ch {
            '\u{00ad}' | '\u{2010}' | '\u{2011}' => '-',
            '\u{00a0}' | '\u{2000}'..='\u{200b}' | '\u{202f}' | '\u{205f}' | '\u{3000}' => ' ',
            '\u{20a0}'..='\u{2bff}' => ch,
            _ if ch.is_alphanumeric() => ch,
            _ => return None,
        };
        let base = self
            .face
            .get_or_init(|| Font::new(self.bytes.clone(), 0))
            .as_ref()?;
        if !ch.is_ascii() && base.charmap().map_unicode(ch).is_some() {
            return None;
        }
        let width = glyph.advance_width()?;
        if !width.is_finite() || width < 0. {
            return None;
        }
        Some(Letter {
            ch,
            base,
            style: self,
            width,
        })
    }
}

pub(crate) struct Letter {
    ch: char,
    base: &'static Font,
    style: &'static Base,
    width: f32,
}

impl Letter {
    pub(crate) fn key(&self) -> u128 {
        (1_u128 << 126)
            | (u128::from(self.style.italic) << 64)
            | (u128::from(self.width.to_bits()) << 32)
            | u128::from(self.ch as u32)
    }

    pub(crate) fn outline(&self) -> Option<BezPath> {
        match self.ch {
            ' ' => return Some(BezPath::new()),
            '-' => return super::outline::path(self.base, self.base.charmap().map_unicode('-')?),
            _ => {}
        }
        let shear = if self.style.italic {
            12_f64.to_radians().tan()
        } else {
            0.
        };
        if let Some(path) = accent::compose(self.base, self.ch, shear) {
            // Standalone CFF faces have no horizontal metrics table. Keep
            // the same base as ordinary text unless the ink exceeds W.
            let right = path.bounding_box().x1;
            let width = f64::from(self.width);
            if width > 0. && width < right {
                return Some(Affine::scale_non_uniform(width / right, 1.) * path);
            }
            return Some(path);
        }
        // Do not open an extra face on a cache hit or for an accent we
        // can compose in the base face. If none has this character, use
        // the substitute's .notdef, never the same-numbered Latin glyph.
        let Some((font, id)) = self.style.substitute(self.ch) else {
            return Some(super::outline::path(self.base, GlyphId::NOTDEF).unwrap_or_default());
        };
        let path = super::outline::path(font, id)?;
        let advance = f64::from(ShaperFont::new(font).glyph_h_advance(id)) * 1000.
            / f64::from(font.units_per_em());
        // A zero advance allows overprinting and does not hide the glyph.
        // Fit a narrow cell without stretching a letter to a full default
        // em. Only the outline changes. Tj/TJ positioning uses W and DW.
        let scale = if self.width > 0. && advance > 0. {
            (f64::from(self.width) / advance).min(1.)
        } else {
            1.
        };
        Some(Affine::new([scale, 0., scale * shear, 1., 0., 0.]) * path)
    }
}

mod accent;

#[cfg(test)]
mod tests {
    use crate::pdf_fast::test_pdf::{page, stream};
    use crate::{EngineDoc, StreamingPdf};

    fn specimen(
        codes: &str,
        mappings: &[(u16, char)],
        widths: &str,
        embedded: bool,
        gid_map: bool,
    ) -> Vec<u8> {
        with_program(
            &format!("BT /F 20 Tf 5 40 Td <{codes}> Tj ET"),
            mappings,
            widths,
            embedded,
            gid_map,
        )
    }

    fn with_program(
        content: &str,
        mappings: &[(u16, char)],
        widths: &str,
        embedded: bool,
        gid_map: bool,
    ) -> Vec<u8> {
        let mut unicode = format!(
            "begincmap 1 begincodespacerange <0000> <FFFF> endcodespacerange \
             {} beginbfchar ",
            mappings.len()
        );
        for &(code, ch) in mappings {
            unicode += &format!("<{code:04X}> <{:04X}> ", ch as u32);
        }
        unicode += "endbfchar endcmap";
        let descriptor = if embedded { "/FontFile2 8 0 R" } else { "" };
        let map = if gid_map {
            "/CIDToGIDMap 8 0 R"
        } else {
            "/CIDToGIDMap /Identity"
        };
        let mut extra = vec![
            "<< /Type /Font /Subtype /Type0 /BaseFont /PublisherSans \
                /Encoding /Identity-H /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>".into(),
            format!("<< /Type /Font /Subtype /CIDFontType2 /BaseFont /PublisherSans /DW 1000 \
                /W [{widths}] {map} /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
                /FontDescriptor << /Type /FontDescriptor /FontName /PublisherSans /Flags 32 \
                /Ascent 850 /Descent -210 /FontBBox [-100 -220 1000 900] /ItalicAngle 0 \
                /StemV 80 /CapHeight 735 {descriptor} >> >>"),
            stream("", &unicode),
        ];
        if embedded {
            // Keep object offsets accurate while inserting binary font data.
            let bytes = dejavu::sans::regular();
            extra.push(stream(
                &format!("/Length1 {}", bytes.len()),
                &"x".repeat(bytes.len()),
            ));
        } else if gid_map {
            // Several CIDs with the same unresolved glyph ID and separate widths.
            extra.push(stream("", &"\0".repeat(32)));
        }
        let mut pdf = page("/Font << /F 5 0 R >>", content, &extra);
        if embedded {
            let bytes = dejavu::sans::regular();
            let at = pdf.windows(16).position(|w| w == [b'x'; 16]).unwrap();
            pdf[at..at + bytes.len()].copy_from_slice(bytes);
        }
        pdf
    }

    fn draw(bytes: Vec<u8>) -> Vec<u8> {
        let render = |mut doc: EngineDoc| {
            let mut session = doc.session();
            let first = session.render_fit(0, 400).unwrap().rgba;
            assert!(session.render_fit(0, 400).unwrap().rgba == first);
            first
        };
        let memory = render(EngineDoc::from_bytes(bytes.clone()).unwrap());
        assert!(
            render(EngineDoc::Streaming(
                StreamingPdf::from_bytes(bytes).unwrap()
            )) == memory
        );
        memory
    }

    fn ink(pixels: &[u8], x: usize, width: usize) -> usize {
        pixels
            .chunks_exact(4)
            .enumerate()
            .filter(|(i, p)| (x..x + width).contains(&(i % 400)) && p[0] < 120)
            .count()
    }

    #[test]
    fn zero_advance_does_not_hide_letters_or_mapped_symbols() {
        for ch in ['Ж', '✓', '⇒'] {
            // A generous width leaves the natural outline unscaled.
            let ordinary = draw(specimen("0400", &[(1024, ch)], "1024 [1500]", false, false));
            assert!(ink(&ordinary, 20, 80) > 300, "missing {ch}");
            for (cid, codes) in [(4, "0004"), (1024, "0400")] {
                let widths = format!("{cid} [0]");
                assert!(draw(specimen(codes, &[(cid, ch)], &widths, false, false)) == ordinary);
            }
        }
        let overlay = draw(specimen(
            "04000401",
            &[(1024, 'ě'), (1025, 'A')],
            "1024 [0]",
            false,
            false,
        ));
        assert_eq!(ink(&overlay, 100, 80), 0);
    }

    #[test]
    fn discretionary_and_nonbreaking_hyphens_use_the_base_hyphen_outline() {
        let label = |ch| {
            specimen(
                "000400100005",
                &[(4, 'R'), (16, ch), (5, 'B')],
                "4 [660 660] 16 [333]",
                false,
                false,
            )
        };
        let ink = draw(label('-'));
        for ch in ['\u{00ad}', '\u{2010}', '\u{2011}'] {
            assert!(draw(label(ch)) == ink, "{ch:?} should look like a hyphen");
        }
        #[cfg(feature = "wasm")]
        {
            let doc = crate::wasm::WasmDoc::open(&label('\u{00ad}')).unwrap();
            assert!(doc.page_text(0).contains("R\u{00ad}B"));
        }
    }

    #[test]
    fn mapped_spacing_characters_do_not_paint_unrelated_glyphs() {
        for ch in [
            '\u{a0}', '\u{2002}', '\u{2007}', '\u{2009}', '\u{202f}', '\u{3000}',
        ] {
            let label = |ch| {
                draw(specimen(
                    "000400050006",
                    &[(4, 'A'), (5, ch), (6, 'B')],
                    "4 [667 335 667]",
                    false,
                    false,
                ))
            };
            assert!(
                label(ch) == label(' '),
                "{ch:?} should be empty and keep its PDF advance"
            );
        }
    }

    #[test]
    fn composed_letters_fit_narrow_cells() {
        let letter = draw(specimen("0400", &[(1024, 'ě')], "1024 [250]", false, false));
        assert!(ink(&letter, 20, 20) > 200);
        assert_eq!(ink(&letter, 40, 50), 0);
    }

    #[test]
    fn accent_of_a_missing_letter_uses_the_current_base_face() {
        for (base, composite) in [('e', 'ě'), ('O', 'Ő'), ('z', 'ź'), ('u', 'ŭ')] {
            let bare = draw(specimen("0400", &[(1024, base)], "", false, false));
            let letter = draw(specimen("0400", &[(1024, composite)], "", false, false));
            let start = bare
                .chunks_exact(400 * 4)
                .position(|row| row.iter().any(|x| *x < 180))
                .unwrap();
            assert!(
                ink(&letter[..start * 1600], 20, 80) > 30,
                "missing accent {composite}"
            );
            let diff = letter[start * 1600..]
                .iter()
                .zip(&bare[start * 1600..])
                .filter(|(a, b)| a.abs_diff(**b) > 16)
                .count();
            assert!(diff < 15, "base of {composite} changed in {diff} channels");
        }
    }

    #[test]
    fn substituted_glyphs_clip_to_the_same_outlines_they_paint() {
        let text = [(1024, 'Ж'), (4, 'ě'), (5, ' '), (6, 'A')];
        let paint = |s: &str| draw(with_program(s, &text, "", false, false));
        for seq in [
            "<0400> Tj",
            "<0004> Tj",
            "<0400> Tj [<0004> -50 <00050006>] TJ",
        ] {
            let body = |mode, post| {
                format!(
                "q 0 0 96 100 re W n 0.9 0.15 -0.04 1 5 3 cm BT /F 20 Tf {mode} Tr 5 40 Td {seq} ET {post} Q 4 4 2 2 re f")
            };
            let basic = paint(&body(0, ""));
            let clip = paint(&body(7, "0 0 100 100 re f"));
            let diff = clip
                .iter()
                .zip(&basic)
                .filter(|(a, b)| a.abs_diff(**b) > 24)
                .count();
            assert!(diff < 36, "clip {seq} disagrees in {diff} channels");
        }
        let white = paint("BT /F 20 Tf 3 Tr 5 40 Td <0400> Tj ET");
        assert_eq!(ink(&white, 0, 400), 0);
        let full = paint("BT /F 20 Tf 7 Tr 5 40 Td <0005> Tj ET 0 0 100 100 re f");
        assert_eq!(ink(&full, 0, 400), 160000);
    }

    #[test]
    fn an_unavailable_script_does_not_reuse_an_unrelated_glyph_number() {
        let letter = |code| {
            draw(specimen(
                &format!("{code:04X}"),
                &[(code, '日')],
                "",
                false,
                false,
            ))
        };
        // Most small IDs are drawable in the unrelated built-in Latin
        // face. The result must not depend on the publisher's numbering.
        assert!(letter(4) == letter(4096));
    }

    #[test]
    fn missing_letters_use_unicode_without_changing_spaces_or_positions() {
        let text = [(1024, 'ě'), (1025, 'Ж'), (1026, ' '), (1027, 'A')];
        let pixels = draw(specimen("0400040104020403", &text, "", false, false));
        assert!(ink(&pixels, 20, 80) > 400, "missing caron");
        assert!(ink(&pixels, 100, 80) > 400, "missing Cyrillic");
        assert_eq!(ink(&pixels, 180, 80), 0);
        assert!(ink(&pixels, 260, 80) > 400);
        let low = [(3, 'ě'), (4, 'Ж'), (5, ' '), (6, 'A')];
        assert!(draw(specimen("0003000400050006", &low, "", false, false)) == pixels);
    }

    #[test]
    fn shared_notdef_cannot_reuse_the_wrong_letter_or_width() {
        let text = [(1, 'Ж'), (2, 'ě'), (3, 'Ж'), (4, 'Ж')];
        let pixels = draw(specimen(
            "0001000200030004",
            &text,
            "1 [1000 1000 500 1000]",
            false,
            true,
        ));
        let full = ink(&pixels, 20, 80);
        assert!(full > 500 && ink(&pixels, 100, 80) > 300);
        assert_eq!(full, ink(&pixels, 220, 80));
        let narrow = ink(&pixels, 180, 40);
        assert!((0.4..0.6).contains(&(narrow as f64 / full as f64)));
        assert!(
            draw(specimen(
                "0001000200030004",
                &text,
                "1 [1000 1000 500 1000]",
                false,
                false
            )) == pixels
        );
    }

    fn registered(content: &str, form: bool) -> Vec<u8> {
        placed(content, form.then_some("q /Badge Do Q"), "")
    }

    fn placed(content: &str, calls: Option<&str>, descriptor: &str) -> Vec<u8> {
        styled(content, calls, descriptor, "PublisherSans")
    }

    fn styled(content: &str, calls: Option<&str>, descriptor: &str, face: &str) -> Vec<u8> {
        // The predefined CMap refers to a registered collection (§9.7.5.2).
        let mut extra: Vec<String> = vec![
            "<< /Type /Font /Subtype /Type0 /BaseFont /PublisherSans \
                    /Encoding /UniJIS-UTF16-H /DescendantFonts [6 0 R] >>"
                .into(),
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /PublisherSans /DW 1000 \
                    /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 6 >> \
                    /FontDescriptor << /Type /FontDescriptor /FontName /PublisherSans /Flags 4 \
                    /Ascent 850 /Descent -210 /FontBBox [-100 -220 1000 900] /ItalicAngle 0 \
                    /StemV 80 /CapHeight 735 >> >>"
                .into(),
        ];
        for entry in &mut extra {
            *entry = entry.replace("PublisherSans", face);
        }
        extra[1] = extra[1].replace("/StemV", &format!("{descriptor} /StemV"));
        if let Some(calls) = calls {
            extra.push(stream(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                 /Resources << /Font << /F 5 0 R >> >>",
                content,
            ));
            extra.push(stream(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                 /Resources << /XObject << /Inner 7 0 R >> >>",
                "q /Inner Do Q",
            ));
            page("/XObject << /Badge 8 0 R >>", calls, &extra)
        } else {
            page("/Font << /F 5 0 R >>", content, &extra)
        }
    }

    #[test]
    fn missing_letters_match_the_requested_weight_and_family() {
        let render = |name| {
            draw(styled(
                "BT /F 20 Tf 5 40 Td <041603B2> Tj ET",
                None,
                "",
                name,
            ))
        };
        let mut faces = Vec::new();
        for (regular, bold) in [
            ("Helvetica", "Helvetica-Bold"),
            ("Times-Roman", "Times-Bold"),
            ("Courier", "Courier-Bold"),
        ] {
            let plain = render(regular);
            let strong = render(bold);
            let dark = ink(&plain, 20, 160);
            assert!(dark > 500);
            assert!(ink(&strong, 20, 160) > dark * 11 / 10, "{bold}");
            assert!(faces.iter().all(|x| x != &plain && x != &strong));
            faces.extend([plain, strong]);
        }
    }

    #[test]
    fn forms_resolve_local_fonts_even_below_the_general_render_threshold() {
        let show = "BT /F 20 Tf 5 40 Td <041603B2> Tj ET";
        let expected = draw(registered(show, false));
        assert!(draw(registered(show, true)) == expected);
    }

    #[test]
    fn a_form_uses_its_own_collection_for_substituted_text_clipping() {
        let painted = draw(registered("BT /F 20 Tf 5 40 Td <041603B2> Tj ET", false));
        let content = "BT /F 20 Tf 7 Tr 5 40 Td <041603B2> Tj ET 0 0 100 100 re f";
        let clipped = draw(registered(content, true));
        assert!(draw(registered(content, false)) == clipped);
        // Clipping a fill and directly painting it antialias the same
        // boundary differently. Bound both worst and total coverage error.
        let error = painted.iter().zip(&clipped).map(|(a, b)| a.abs_diff(*b));
        assert!(error.clone().all(|d| d < 64));
        assert!(error.map(u64::from).sum::<u64>() < 64 * 255 * 3);
    }

    #[cfg(feature = "wasm")]
    #[test]
    fn selection_uses_the_substituted_clip_on_the_page_and_in_forms() {
        let content = "q BT /F 20 Tf 7 Tr 5 40 Td <041603B2> Tj ET \
            /Span << /ActualText (Inside) >> BDC 6 41 17 12 re f EMC \
            /Span << /ActualText (Outside) >> BDC 65 74 16 7 re f EMC \
            BT /F 6 Tf 3 Tr 65 75 Td <004100420043> Tj ET Q \
            BT /F 8 Tf 5 10 Td <00580059005A> Tj ET";
        for form in [false, true] {
            let doc = crate::wasm::WasmDoc::open(&registered(content, form)).unwrap();
            for out in [doc.page_text(0), doc.page_text_at_size(0, 731)] {
                assert!(out.contains("Жβ") && out.contains("Inside"), "{form} {out}");
                assert!(
                    !out.contains("ABC") && !out.contains("Outside"),
                    "{form} {out}"
                );
                assert!(out.contains("XYZ"), "{form} {out}");
            }
        }
    }

    #[test]
    fn null_font_files_are_absent_in_form_resource_dictionaries() {
        let content = "BT /F 20 Tf 7 Tr 5 40 Td <041603B2> Tj ET 0 0 100 100 re f";
        let expected = draw(registered(content, false));
        for key in ["FontFile", "FontFile2", "FontFile3"] {
            let null = format!("/{key} null");
            assert!(
                draw(placed(content, Some("/Badge Do"), &null)) == expected,
                "{key}"
            );
        }
    }

    #[test]
    fn repeated_form_clips_use_each_callers_text_state() {
        let calls = "q BT 2 Tc 80 Tz 20 Ts ET /Badge Do Q q BT 4 Tc 60 Tz -20 Ts ET /Badge Do Q";
        let clip = "BT /F 20 Tf 7 Tr 5 50 Td <041603B2> Tj ET 0 0 100 100 re f";
        let form = draw(placed(clip, Some(calls), ""));
        let page = draw(registered(&calls.replace("/Badge Do", clip), false));
        assert!(form == page);
    }

    #[test]
    fn standard_collection_resolves_missing_letters_without_a_to_unicode_stream() {
        let pdf = registered("BT /F 20 Tf 5 40 Td <041603B2> Tj ET", false);
        let explicit = draw(specimen(
            "04000401",
            &[(1024, 'Ж'), (1025, 'β')],
            "",
            false,
            false,
        ));
        assert!(draw(pdf) == explicit);
    }

    #[test]
    fn embedded_glyph_mapping_takes_precedence_over_extraction_text() {
        let font = harfrust::Font::new(dejavu::sans::regular(), 0).unwrap();
        let gid = font.charmap().map_unicode('A').unwrap().to_u32() as u16;
        let render = |ch| {
            draw(specimen(
                &format!("{gid:04X}"),
                &[(gid, ch)],
                "",
                true,
                false,
            ))
        };
        let letter = render('A');
        assert!(ink(&letter, 20, 80) > 500);
        assert!(render('Ж') == letter);
    }
}
