//! Common check box and radio button captions (Table 189 and Annex D.6).
//! Only used in the absence of an appearance. The symbol is artwork,
//! so neither search nor copying text should expose its font code.

use crate::pdf::markup::write_path;
use hayro::kurbo::{Affine, Rect, Shape};
use hayro_font::{FontCache, FontGlyph, StandardFont};
use std::fmt::Write;
use std::sync::LazyLock;

const SYMBOLS: &[(u8, char)] = &[
    (b'3', '✓'),
    (b'4', '✔'),
    (b'5', '✕'),
    (b'6', '✖'),
    (b'7', '✗'),
    (b'8', '✘'),
    (b'H', '★'),
    (b'N', '✮'),
    (b'l', '●'),
    (b'n', '■'),
    (b'u', '◆'),
];

// Cache only fixed outlines from the built-in font. Centre each one using
// actual ink bounds rather than a baseline, advance, or nominal font size.
static PATHS: LazyLock<Option<Vec<(u8, String)>>> = LazyLock::new(|| {
    let font = FontCache::new().standard_font(
        StandardFont::ZapfDingBats,
        &crate::fonts::settings().font_resolver,
    )?;
    let mut paths = Vec::new();
    for &(byte, _) in SYMBOLS {
        let code = font.read_code(&[byte], 0);
        if let FontGlyph::Outline(glyph) = font.glyph(font.map_code(code), code) {
            let ink = glyph.outline();
            let bounds = ink.bounding_box();
            let size = bounds.width().max(bounds.height());
            if size > 0. {
                let normalize =
                    Affine::scale(1. / size) * Affine::translate(-bounds.center().to_vec2());
                let mut path = String::new();
                write_path(&mut path, &(normalize * ink))?;
                paths.push((byte, path));
            }
        }
    }
    Some(paths)
});

pub(super) fn mark(
    out: &mut String,
    caption: Option<&str>,
    radio: bool,
    rect: Rect,
    [r, g, b]: [f64; 3],
) -> Option<()> {
    let size = rect.width().min(rect.height()) * 0.76;
    if size <= 0. {
        return Some(());
    }
    let symbol = caption.and_then(|s| {
        let c = s.chars().next()?;
        (s.len() == c.len_utf8()).then_some(c)
    });
    let byte = SYMBOLS
        .iter()
        .find(|&&(code, glyph)| symbol == Some(char::from(code)) || symbol == Some(glyph))
        .map_or(if radio { b'l' } else { b'4' }, |pair| pair.0);
    let (_, path) = PATHS.as_ref()?.iter().find(|(key, _)| *key == byte)?;
    let center = rect.center();
    write!(
        out,
        "q {size} 0 0 {size} {} {} cm {r} {g} {b} rg {path}f Q ",
        center.x, center.y
    )
    .ok()
}
