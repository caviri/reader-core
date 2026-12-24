//! Select cached outlines, including substitutions for missing fonts,
//! vertical presentation and recovery for malformed TrueType subsets.

use hayro::hayro_interpret::font::OutlineGlyph;
use hayro::kurbo::{BezPath, Point};
use read_fonts::tables::glyf::{CurvePoint, Glyph};
use read_fonts::tables::loca::Loca;
use read_fonts::{FontRead, FontRef, TableProvider, TopLevelTable};

#[cfg(feature = "unicode-fallback")]
use crate::fonts::{
    substitute::{Base, Letter},
    vertical::Variant,
};

#[cfg(feature = "unicode-fallback")]
pub(crate) mod clip;

/// Include any repaired text clipping in the same page program that is
/// used for screen painting, transfer-function passes and selection.
pub(crate) fn with_clips(
    _page: &hayro::hayro_syntax::page::Page<'_>,
    _settings: &hayro::hayro_interpret::InterpreterSettings,
    content: Option<Vec<u8>>,
) -> Option<Vec<u8>> {
    #[cfg(feature = "unicode-fallback")]
    if !_page.resources().fonts.is_empty() || !_page.resources().ext_g_states.is_empty() {
        if let Some(data) = content.as_deref().or_else(|| _page.page_stream()) {
            if let Some(updated) = clip::resolve(_page.resources(), _page.xref(), _settings, data) {
                return Some(updated);
            }
        }
    }
    content
}

pub(crate) enum Selector {
    Original,
    #[cfg(feature = "unicode-fallback")]
    Vertical,
    #[cfg(feature = "unicode-fallback")]
    Substitute(&'static Base),
}

impl Selector {
    pub(crate) fn new(_run: &hayro::hayro_interpret::font::GlyphRun<'_, '_>) -> Self {
        #[cfg(feature = "unicode-fallback")]
        {
            if _run.writing_mode() == hayro_font::hayro_cmap::WritingMode::Vertical {
                return Self::Vertical;
            }
            if let Some(base) = Base::for_run(_run) {
                return Self::Substitute(base);
            }
        }
        Self::Original
    }

    pub(crate) fn select<'a>(&self, glyph: &'a OutlineGlyph) -> Selection<'a> {
        let source = match self {
            Self::Original => Source::Original,
            #[cfg(feature = "unicode-fallback")]
            Self::Vertical => Variant::lookup(glyph).map_or(Source::Original, Source::Vertical),
            #[cfg(feature = "unicode-fallback")]
            Self::Substitute(base) => base
                .lookup(glyph)
                .map_or(Source::Original, Source::Substitute),
        };
        Selection { glyph, source }
    }
}

enum Source {
    Original,
    #[cfg(feature = "unicode-fallback")]
    Vertical(Variant),
    #[cfg(feature = "unicode-fallback")]
    Substitute(Letter),
}

pub(crate) struct Selection<'a> {
    glyph: &'a OutlineGlyph,
    source: Source,
}

impl Selection<'_> {
    pub(crate) fn key(&self) -> u128 {
        // One font program can be referenced through different CMaps and
        // widths. Do not alias two characters that both resolved to .notdef.
        let key = self.glyph.identifier().glyph_key();
        match self.source {
            #[cfg(feature = "unicode-fallback")]
            Source::Vertical(ref v) => key ^ (1u128 << 127) ^ u128::from(v.ch as u32),
            #[cfg(feature = "unicode-fallback")]
            Source::Substitute(ref l) => key ^ l.key(),
            Source::Original => key,
        }
    }

    pub(crate) fn outline(&self) -> BezPath {
        let alternate = match self.source {
            #[cfg(feature = "unicode-fallback")]
            Source::Vertical(ref v) => v.outline(self.glyph),
            #[cfg(feature = "unicode-fallback")]
            Source::Substitute(ref l) => l.outline(),
            Source::Original => None,
        };
        alternate.unwrap_or_else(|| outline(self.glyph))
    }
}

/// Use the PDF font program and advances as usual. Only replace an outline
/// when the embedded TrueType location table demonstrably cannot be read
/// in the normal way. Call on outline cache misses, never per text show.
pub(crate) fn outline(glyph: &OutlineGlyph) -> BezPath {
    let gid = glyph.glyph_id().to_u32();
    if gid != 0 {
        if let Some(data) = glyph.font_data() {
            if let Some(path) = recover(data.data.as_ref().as_ref(), gid as usize) {
                return path;
            }
        }
    }
    glyph.outline()
}

fn recover(bytes: &[u8], gid: usize) -> Option<BezPath> {
    let font = FontRef::new(bytes).ok()?;
    let head = font.head().ok()?;
    let count = usize::from(font.maxp().ok()?.num_glyphs());
    if gid >= count || !(16..=16384).contains(&head.units_per_em()) {
        return None;
    }
    // With an invalid indexToLocFormat, accept only a table whose exact
    // length identifies the offset width, including the terminal offset.
    let format = head.index_to_loc_format();
    let long = match format {
        0 => false,
        1 => true,
        _ => match font.table_data(Loca::TAG)?.len() {
            n if n == (count + 1) * 4 => true,
            n if n == (count + 1) * 2 => false,
            _ => return None,
        },
    };
    let loca = font.loca(long).ok()?;
    let start = loca.get_raw(gid)?;
    let mut end = loca.get_raw(gid + 1)?;
    if start == end || (start < end && matches!(format, 0 | 1)) {
        return None;
    }
    // Some subsetters reorder the glyph IDs without reordering the actual
    // outlines. In this case the next higher physical offset bounds the
    // glyph. Keep this exceptional linear scan restricted to small subsets.
    if end < start {
        if count > 4096 || loca.len() != count {
            return None;
        }
        end = (0..=count)
            .filter_map(|i| loca.get_raw(i))
            .filter(|&at| at > start)
            .min()?;
    }
    let glyf = font.glyf().ok()?;
    let data = glyf.offset_data().slice(start as usize..end as usize)?;
    let Glyph::Simple(shape) = Glyph::read(data).ok()? else {
        return None;
    };
    let scale = 1000. / f64::from(head.units_per_em());
    let points: Vec<_> = shape.points().collect();
    let mut first = 0;
    let mut path = BezPath::new();
    for end in shape.end_pts_of_contours() {
        let next = usize::from(end.get()) + 1;
        contour(&mut path, points.get(first..next)?, scale)?;
        first = next;
    }
    (!path.is_empty() && first == points.len()).then_some(path)
}

fn contour(path: &mut BezPath, points: &[CurvePoint], scale: f64) -> Option<()> {
    let point = |p: &CurvePoint| Point::new(f64::from(p.x) * scale, f64::from(p.y) * scale);
    let (first, last) = (points.first()?, points.last()?);
    let (start, rest) = if first.on_curve {
        (point(first), &points[1..])
    } else if last.on_curve {
        (point(last), &points[..points.len() - 1])
    } else {
        (point(last).midpoint(point(first)), points)
    };
    path.move_to(start);
    let mut control: Option<Point> = None;
    for p in rest {
        if p.cubic {
            return None;
        }
        let at = point(p);
        match (control.take(), p.on_curve) {
            (None, true) => path.line_to(at),
            (Some(c), true) => path.quad_to(c, at),
            (Some(c), false) => path.quad_to(c, c.midpoint(at)),
            (None, false) => {}
        }
        if !p.on_curve {
            control = Some(at);
        }
    }
    if let Some(c) = control {
        path.quad_to(c, start);
    }
    path.close_path();
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use hayro::kurbo::{Rect, Shape};

    /// A tiny TrueType subset with two right triangles. Only the glyph
    /// location table and its format vary between the fixtures.
    fn subset(format: i16, offsets: &[u32]) -> Vec<u8> {
        let mut font = vec![0; 12 + 4 * 16];
        font[..6].copy_from_slice(&[0, 1, 0, 0, 0, 4]);
        let mut head = vec![0; 54];
        head[18..20].copy_from_slice(&1000_u16.to_be_bytes());
        head[50..52].copy_from_slice(&format.to_be_bytes());
        let mut maxp = vec![0; 32];
        maxp[..6].copy_from_slice(&[0, 1, 0, 0, 0, 3]);
        let loca = offsets.iter().flat_map(|o| o.to_be_bytes()).collect();
        let glyph = |size| {
            vec![
                0, 1, 0, 0, 0, 0, 0, size, 0, size, 0, 2, 0, 0, 0x31, 0x33, 0x27, size, size, size,
            ]
        };
        let glyf = [glyph(40), glyph(90)].concat();
        for (i, (tag, data)) in [
            (b"glyf", glyf),
            (b"head", head),
            (b"loca", loca),
            (b"maxp", maxp),
        ]
        .into_iter()
        .enumerate()
        {
            let at = 12 + i * 16;
            let offset = font.len() as u32;
            font[at..at + 4].copy_from_slice(tag);
            font[at + 8..at + 12].copy_from_slice(&offset.to_be_bytes());
            font[at + 12..at + 16].copy_from_slice(&(data.len() as u32).to_be_bytes());
            font.extend(data);
            font.resize(font.len().next_multiple_of(4), 0);
        }
        font
    }

    #[test]
    fn misplaced_glyphs_use_their_own_outline() {
        let reordered = subset(1, &[0, 20, 0, 40]);
        let shape = recover(&reordered, 1).unwrap();
        assert_eq!(shape.bounding_box(), Rect::new(0., 0., 90., 90.));
        assert_eq!(shape.area().abs(), 4050.);
        let unknown = subset(256, &[0, 0, 20, 40]);
        assert_eq!(recover(&unknown, 1).unwrap().area().abs(), 800.);
        assert_eq!(recover(&unknown, 2).unwrap().area().abs(), 4050.);
    }

    #[test]
    fn valid_blank_and_out_of_bounds_ranges_are_left_alone() {
        assert!(recover(&subset(1, &[0, 0, 20, 40]), 1).is_none());
        assert!(recover(&subset(256, &[0, 20, 20, 40]), 1).is_none());
        assert!(recover(&subset(1, &[0, u32::MAX, 0, 40]), 1).is_none());
        assert!(recover(&subset(1, &[0, 36, 0, 40]), 1).is_none());
        assert!(recover(&subset(-1, &[0, 0, 20]), 1).is_none());
    }
}
