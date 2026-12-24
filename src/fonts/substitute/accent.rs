//! A built-in Latin face may have both parts of a letter but lack the
//! combined glyph. Keep its weight and design if canonical decomposition
//! gives an ordinary base and one independently placeable upper accent.
use super::super::outline;
use harfrust::unicode::{decompose, Decomposed};
use harfrust::Font;
use hayro::kurbo::{Affine, BezPath, Shape};

pub(super) fn compose(font: &Font, ch: char, shear: f64) -> Option<BezPath> {
    let Decomposed::Pair(base, above) = decompose(ch as u32)? else {
        return None;
    };
    let letter = char::from_u32(base)?;
    // Dotted letters and apostrophe-like carons need a designed glyph.
    if !letter.is_ascii_alphabetic()
        || matches!(letter, 'i' | 'j')
        || (above == 0x030c && matches!(letter, 'd' | 'l' | 'L' | 't'))
    {
        return None;
    }
    let accent = match above {
        0x0300 => '\u{0060}', // grave
        0x0301 => '\u{00b4}', // acute
        0x0302 => '\u{02c6}', // circumflex
        0x0303 => '\u{02dc}', // tilde
        0x0304 => '\u{00af}', // macron
        0x0306 => '\u{02d8}', // breve
        0x0307 => '\u{02d9}', // dot
        0x0308 => '\u{00a8}', // diaeresis
        0x030a => '\u{02da}', // ring
        0x030b => '\u{02dd}', // double acute
        0x030c => '\u{02c7}', // caron
        _ => return None,
    };
    let get = |c| outline::path(font, font.charmap().map_unicode(c)?);
    let mut path = get(letter)?;
    let mark = get(accent)?;
    // The spacing accents of these fonts sit just above the x-height.
    // Raise them for ascenders and capitals, following the font's slant.
    let bounds = path.bounding_box();
    let mark_bounds = mark.bounding_box();
    let dy = (bounds.y1 - get('x')?.bounding_box().y1).max(0.);
    let dx = bounds.center().x - mark_bounds.center().x
        + shear * (mark_bounds.center().y + dy - bounds.center().y);
    if mark_bounds.y0 + dy <= bounds.y1 {
        return None;
    }
    path.extend(Affine::translate((dx, dy)) * mark);
    Some(path)
}
