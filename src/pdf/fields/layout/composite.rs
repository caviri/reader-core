//! Horizontal composite fonts for newly generated field text (§§9.7, 9.10).
//! The CMap selects a CID. The descendant font supplies its width and glyph.
use super::{Glyph, Metrics};
use crate::pdf_fast::limited_bytes;
use hayro::hayro_interpret::InterpreterSettings;
use hayro::hayro_syntax::object::{
    dict::keys, Array, Dict, Name, Object, Stream, String as PdfString,
};
use hayro::hayro_syntax::reader::{Reader, ReaderExt};
use hayro_font::hayro_cmap::{BfString, CMap, CMapName};
use hayro_font::{CharCode, FontCache, FontData, FontGlyph, FontResolverFn, GlyphId, UNITS_PER_EM};
use read_fonts::{FontRef, TableProvider};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

pub(super) struct Budget {
    bytes: usize,
    glyphs: usize,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            bytes: 32 << 20,
            glyphs: 16384,
        }
    }
}

impl Budget {
    fn decode(&mut self, stream: Stream<'_>, limit: usize) -> Option<Vec<u8>> {
        let data = limited_bytes(stream, self.bytes.min(limit))?;
        self.bytes -= data.len();
        Some(data)
    }
}

pub(super) struct Face<'a> {
    encoding: Encoding,
    substitute: Option<(FontData, u32)>,
    pub(super) metrics: Metrics<'a>,
}

enum Encoding {
    Identity(Vec<(char, u16)>),
    Ucs2,
    Utf8,
    Utf16,
    Utf32,
}

impl Encoding {
    fn code(&self, ch: char) -> Option<CharCode> {
        let (value, len) = match self {
            Self::Identity(mapping) => {
                let i = mapping.partition_point(|&(c, _)| c < ch);
                let &(c, code) = mapping.get(i)?;
                // Two subset codes for one scalar may have different
                // outlines or advances. Neither is a safe default.
                if c != ch || mapping.get(i + 1).is_some_and(|e| e.0 == ch) {
                    return None;
                }
                (u32::from(code), 2)
            }
            Self::Ucs2 => (u32::from(u16::try_from(ch as u32).ok()?), 2),
            Self::Utf8 => {
                let mut bytes = [0; 4];
                let len = ch.len_utf8();
                ch.encode_utf8(&mut bytes[4 - len..]);
                (u32::from_be_bytes(bytes), len as u8)
            }
            Self::Utf32 => (ch as u32, 4),
            Self::Utf16 => match ch.encode_utf16(&mut [0; 2]) {
                [one] => (u32::from(*one), 2),
                [hi, lo] => ((u32::from(*hi) << 16) | u32::from(*lo), 4),
                _ => return None,
            },
        };
        Some(CharCode { value, len })
    }
}

impl<'a> Face<'a> {
    pub(super) fn new(
        dict: &Dict<'a>,
        settings: &InterpreterSettings,
        budget: &mut Budget,
    ) -> Option<Self> {
        let name = dict.get::<Name<'_>>(keys::ENCODING)?;
        let kind = CMapName::from_bytes(&name);
        use CMapName::*;
        let descendant = dict
            .get::<Array<'_>>(keys::DESCENDANT_FONTS)?
            .flex_iter()
            .next::<Dict<'_>>()?;
        let descriptor = descendant.get::<Dict<'_>>(keys::FONT_DESC)?;
        if descriptor.contains_key(keys::FONT_FILE) {
            return None;
        }
        // Width arrays can contain many references to a shared array.
        // Bound their expanded input before the cache constructs its ranges.
        for key in [b"W".as_slice(), b"W2"] {
            if let Some(widths) = descendant.get::<Array<'_>>(key) {
                let mut left = (1usize << 20).checked_sub(widths.data().len())?;
                for item in widths.iter::<Object<'_>>() {
                    if let Object::Array(a) = item {
                        left = left.checked_sub(a.data().len())?;
                    }
                }
            }
        }
        let program = descriptor
            .get::<Stream<'_>>(keys::FONT_FILE2)
            .or_else(|| descriptor.get::<Stream<'_>>(keys::FONT_FILE3));
        let unicode = match dict.get::<Object<'_>>(keys::TO_UNICODE) {
            Some(Object::Stream(s)) if !s.dict().contains_key(keys::USE_CMAP) => {
                let bytes = budget.decode(s, 2 << 20)?;
                check_strings(&bytes)?;
                Some(bytes)
            }
            None | Some(Object::Null(_)) => None,
            _ => return None,
        };
        let encoding = match kind {
            // Identity-H codes are CIDs, never implicitly Unicode. The
            // identity encoding requires an embedded font (§9.7.5.2).
            IdentityH if program.is_some() => Encoding::Identity(reverse(unicode.as_deref()?)?),
            UniCnsUcs2H | UniGbUcs2H | UniJisUcs2H | UniJisUcs2HwH | UniKsUcs2H => Encoding::Ucs2,
            UniCnsUtf16H | UniGbUtf16H | UniJisUtf16H | UniKsUtf16H => Encoding::Utf16,
            Custom(name) => match crate::fonts::kr::Encoding::parse(name)? {
                crate::fonts::kr::Encoding::Utf8 => Encoding::Utf8,
                crate::fonts::kr::Encoding::Utf16 => Encoding::Utf16,
                crate::fonts::kr::Encoding::Utf32 => Encoding::Utf32,
            },
            _ => return None,
        };
        // Bound streams before the interpreter loads them for measurement.
        let embedded = program.is_some();
        if let Some(s) = program {
            budget.decode(s, 16 << 20)?;
        }
        if let Some(s) = descendant.get::<Stream<'_>>(keys::CID_TO_GID_MAP) {
            budget.decode(s, 2 << 16)?;
        }
        // Record the actual face index chosen for a substitute, including
        // collections. A private cache prevents an earlier load hiding the
        // resolver call. Face itself is cached across all matching fields.
        let chosen = Arc::new(OnceLock::new());
        let capture = chosen.clone();
        let resolve = settings.font_resolver.clone();
        let resolver: FontResolverFn = Arc::new(move |query| {
            let face = resolve(query)?;
            let _ = capture.set(face.clone());
            Some(face)
        });
        let font = FontCache::new().font(dict, &resolver, &settings.cmap_resolver)?;
        let substitute = chosen.get().cloned();
        if embedded && substitute.is_some() {
            return None;
        }
        font.is_horizontal().then(|| Self {
            encoding,
            substitute,
            metrics: Metrics {
                chars: HashMap::new(),
                font,
            },
        })
    }

    // Commit a value or styled run to this font only when all its characters can be shown.
    // A failed value must not disable a shared subset for the next widget.
    pub(super) fn prepare(
        &mut self,
        chars: impl Iterator<Item = char>,
        budget: &mut Budget,
    ) -> bool {
        for ch in chars {
            if matches!(ch, '\r' | '\n') || self.metrics.chars.contains_key(&ch) {
                continue;
            }
            if budget.glyphs == 0 {
                return false;
            }
            budget.glyphs -= 1;
            let Some(glyph) = self.glyph(ch) else {
                return false;
            };
            self.metrics.chars.insert(ch, glyph);
        }
        true
    }

    fn glyph(&self, ch: char) -> Option<Glyph> {
        // Leave text requiring bidi reordering or mark positioning to the
        // existing whole-line shaper.
        #[cfg(feature = "unicode-fallback")]
        if matches!(
            unicode_bidi::bidi_class(ch),
            unicode_bidi::BidiClass::R | unicode_bidi::BidiClass::AL | unicode_bidi::BidiClass::NSM
        ) {
            return None;
        }
        let font = &self.metrics.font;
        let code = self.encoding.code(ch)?;
        let bytes = code.value.to_be_bytes();
        if font.read_code(&bytes, 4 - usize::from(code.len)) != code {
            return None;
        }
        let id = font.map_code(code);
        let FontGlyph::Outline(g) = font.glyph(id, code) else {
            return None;
        };
        if id == GlyphId::NOTDEF || !matches!(g.as_unicode(), Some(BfString::Char(c)) if c == ch) {
            return None;
        }
        if let Some((data, index)) = &self.substitute {
            // An unresolved substitute can leave the CID as a plausible
            // but unrelated glyph index. Check the face's Unicode cmap.
            let face = FontRef::from_index(data.as_ref().as_ref(), *index).ok()?;
            let (_, record, map) = face.cmap().ok()?.best_subtable()?;
            if record.is_symbol()
                || record.is_mac_roman()
                || map.map_codepoint(ch)?.to_u32() != id.to_u32()
            {
                return None;
            }
        }
        if !ch.is_whitespace() && g.outline().is_empty() {
            return None;
        }
        let em = font.code_advance(code).x / f64::from(UNITS_PER_EM);
        (0.0..=64.).contains(&em).then_some(Glyph {
            code,
            em,
            ch,
            missing: false,
            continuation: false,
            top: None,
        })
    }
}

// Bound destination strings before expanding bfranges, since one string
// can be reused for every code in a range. Binary CMaps are reserved for
// the trusted resolver's registered resources.
fn check_strings(data: &[u8]) -> Option<()> {
    if data.starts_with(b"bcmap") {
        return None;
    }
    let mut reader = Reader::new(data);
    while !reader.at_end() {
        reader.skip_white_spaces_and_comments();
        if reader.forward_tag(b"<<").is_some() {
            continue;
        }
        match reader.peek_byte() {
            Some(b'(' | b'<') => {
                if reader.skip::<PdfString<'_>>(false)?.len() > 512 {
                    return None;
                }
            }
            None => break,
            _ => reader.forward(),
        }
    }
    Some(())
}

// Invert only one-scalar destinations. A two-byte codespace bounds the
// search to 65,536 lookups.
fn reverse(data: &[u8]) -> Option<Vec<(char, u16)>> {
    let cmap = CMap::parse(data, |_| None)?;
    let mut pairs = Vec::new();
    let mut remaining = 65536usize;
    for range in cmap.codespace_ranges() {
        if range.byte_len() != 2 || range.high() > u16::MAX.into() {
            return None;
        }
        remaining = remaining.checked_sub(range.high().checked_sub(range.low())? as usize + 1)?;
        for code in range.low()..=range.high() {
            if let Some(BfString::Char(ch)) = cmap.lookup_bf_string(code) {
                pairs.push((ch, code as u16));
            }
        }
    }
    pairs.sort_unstable();
    (!pairs.is_empty()).then_some(pairs)
}
