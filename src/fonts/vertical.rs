//! Vertical presentation forms for application-supplied CJK substitutes.
//! The PDF CMap, displacement and origin remain authoritative (§9.7.4).
//! Do not shape embedded programs or change logical Unicode mappings.
use super::Face;
use harfrust::{Buffer, Direction, Font, ShapeOptions, ShaperFont};
use hayro::hayro_interpret::font::OutlineGlyph;
use hayro::kurbo::{Affine, BezPath, Point};
use hayro_font::{hayro_cmap::BfString, FontData};
use skrifa::GlyphId;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, Weak};

// The interpreter exposes the resolved bytes of an outline, but has no
// "substitute" flag. Only recognise the exact shared application face.
// No document data or substitute font outlives its owning handles.
static SUBSTITUTES: LazyLock<Mutex<HashMap<usize, Weak<Face>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn key(data: &FontData) -> usize {
    Arc::as_ptr(data) as *const () as usize
}

pub(super) fn track(face: &Arc<Face>) {
    if let Ok(mut slots) = SUBSTITUTES.lock() {
        slots.insert(key(&face.data), Arc::downgrade(face));
    }
}

impl Drop for Face {
    fn drop(&mut self) {
        if let Ok(mut slots) = SUBSTITUTES.lock() {
            slots.remove(&key(&self.data));
        }
    }
}

pub(crate) struct Variant {
    face: Arc<Face>,
    pub(crate) ch: char,
}

impl Variant {
    pub(crate) fn lookup(glyph: &OutlineGlyph) -> Option<Self> {
        let BfString::Char(ch) = glyph.as_unicode()? else {
            return None;
        };
        // Punctuation, kana and full-width forms can have distinct glyphs.
        if !matches!(ch as u32,
            0x2000..=0x206f | 0x2329..=0x232a | 0x3000..=0x30ff |
            0x31f0..=0x31ff | 0xfe50..=0xfe6f | 0xff01..=0xffef
        ) {
            return None;
        }
        let data = glyph.font_data()?.data;
        let face = SUBSTITUTES.lock().ok()?.get(&key(&data))?.upgrade()?;
        Some(Self { face, ch })
    }
    pub(crate) fn outline(&self, glyph: &OutlineGlyph) -> Option<BezPath> {
        let font = self
            .face
            .font
            .get_or_init(|| Font::new(self.face.data.clone(), self.face.index))
            .as_ref()?;
        let shaper = ShaperFont::new(font);
        let code = self.ch as u32;
        let original = glyph.glyph_id().to_u32();
        // Preserve alternate or variation glyphs already selected by the producer.
        let nominal = shaper.nominal_glyph(code)?;
        if original == 0 || nominal.to_u32() != original {
            return None;
        }
        let mut buf = Buffer::new();
        buf.push(code, 0);
        buf.set_direction(Direction::TopToBottom);
        buf.guess_segment_properties();
        harfrust::shape(&shaper, &mut buf, ShapeOptions::default()).ok()?;
        let [g] = buf.glyph_infos() else { return None };
        if g.glyph_id == original || g.glyph_id == 0 {
            // Unicode UAX #50, class Tr. If the font has no alternate,
            // use a clockwise turn about the centre of the font cell.
            if matches!(code,
                0x2018..=0x2019 | 0x201c..=0x201d | 0x2329..=0x232a |
                0x3008..=0x3011 | 0x3014..=0x301f | 0x3030 | 0x30a0 | 0x30fc |
                0xfe59..=0xfe5e | 0xff08..=0xff09 | 0xff1a..=0xff1b |
                0xff3b | 0xff3d | 0xff3f | 0xff5b..=0xff60 | 0xffe3
            ) {
                let (x, y) = shaper.glyph_v_origin(nominal);
                let mid = f64::from(y) + 0.5 * f64::from(shaper.glyph_v_advance(nominal));
                let scale = 1000. / f64::from(font.units_per_em());
                let center = Point::new(f64::from(x) * scale, mid * scale);
                return Some(
                    Affine::rotate_about(-std::f64::consts::FRAC_PI_2, center) * glyph.outline(),
                );
            }
            return None;
        }
        super::outline::path(font, GlyphId::new(g.glyph_id))
    }
}
