//! ISO 32000-2:2020, corrected Table 87. Split a single opacity channel
//! before color conversion, so the ordinary image and soft-mask paths can
//! apply the page's color spaces, transfer functions and sampling policy.

use super::{
    allocation_grid, container, read_box, DecodeSettings, DecoderContext, Image, MAX_SAMPLES,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum JpxSpace {
    Embedded,
    Components(usize),
    Indexed,
}

/// Map color associations 1..N and a whole-image opacity channel to their
/// positions in the codestream. A CDEF entry need not be in channel order.
fn associations(data: &[u8], count: usize) -> Option<[usize; 5]> {
    let number = |pair: &[u8]| usize::from(u16::from_be_bytes([pair[0], pair[1]]));
    let (n, rest) = data.split_at_checked(2)?;
    if !matches!(count, 2..=5) || rest.len() != number(n) * 6 {
        return None;
    }
    let colors = count - 1;
    let mut order = [usize::MAX; 5];
    let mut opacity = None;
    let mut covered = [false; 4];
    for entry in rest.chunks_exact(6) {
        let channel = number(entry);
        let kind = number(&entry[2..]);
        let k = number(&entry[4..]);
        if channel >= count || k > colors {
            return None;
        }
        match kind {
            0 if k > 0 => {
                if order[k - 1] != usize::MAX || order.contains(&channel) {
                    return None;
                }
                order[k - 1] = channel;
            }
            1 | 2 => {
                // ISO/IEC 15444-1 §I.5.3.6, Tables I.17–18. One opacity
                // channel may cover the whole image (0) or name each
                // color separately. Gray has just one color (1).
                if *opacity.get_or_insert((channel, kind)) != (channel, kind) {
                    return None;
                }
                let scope = if k == 0 {
                    &mut covered[..colors]
                } else {
                    &mut covered[k - 1..k]
                };
                if scope.contains(&true) {
                    return None;
                }
                scope.fill(true);
            }
            _ => return None,
        }
    }
    let (channel, _) = opacity?;
    if order[..colors].contains(&usize::MAX)
        || order[..colors].contains(&channel)
        || covered[..colors].contains(&false)
    {
        return None;
    }
    order[colors] = channel;
    Some(order)
}

/// JP2 enumerations 16 and 17 use the sRGB tone response (ISO/IEC
/// 15444-1 §I.5.3.3). Giving them an ICC profile in the page view keeps
/// the PDF's DefaultRGB and DefaultGray substitutions from changing it.
fn srgb(gray: bool) -> Option<&'static [u8]> {
    use moxcms::ColorProfile;
    use std::sync::OnceLock;
    static GRAY: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    static RGB: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    let slot = if gray { &GRAY } else { &RGB };
    slot.get_or_init(|| {
        let rgb = ColorProfile::new_srgb();
        if gray {
            let mut gray = ColorProfile::new_gray_with_gamma(1.);
            gray.gray_trc = rgb.red_trc;
            gray.encode().ok()
        } else {
            rgb.encode().ok()
        }
    })
    .as_deref()
}

#[derive(Clone, Copy)]
enum Color<'a> {
    Pdf,
    Device,
    Profile(&'a [u8]),
    Sycc,
}

struct Layout<'a> {
    stream: &'a [u8],
    order: [usize; 5],
    color: Color<'a>,
}

/// Consider only color specifications that actually describe the decoded
/// channels. Prefer higher signed precedence, then closer approximation
/// (ISO/IEC 15444-2 §M.11.7). Keep file order for equal choices.
fn specification<'a>(boxes: &[&'a [u8]], channels: usize) -> Option<Color<'a>> {
    use moxcms::{ColorProfile, DataColorSpace};
    let mut best = None;
    for &data in boxes {
        let [method, precedence, approximation, payload @ ..] = data else {
            continue;
        };
        let rank = (*precedence as i8, std::cmp::Reverse(*approximation));
        if best.is_some_and(|(previous, _)| previous >= rank) {
            continue;
        }
        let space = match (*method, payload, channels) {
            (1, [0, 0, 0, 12], 4) => Color::Device,
            (1, [0, 0, 0, 16], 3) => Color::Profile(srgb(false)?),
            (1, [0, 0, 0, 17], 1) => Color::Profile(srgb(true)?),
            (1, [0, 0, 0, 18], 3) => Color::Sycc,
            (2 | 3, icc, n) if icc.len() <= 4 << 20 => {
                let Ok(profile) = ColorProfile::new_from_slice(icc) else {
                    continue;
                };
                if !matches!(
                    (n, profile.color_space),
                    (1, DataColorSpace::Gray)
                        | (3, DataColorSpace::Rgb)
                        | (4, DataColorSpace::Cmyk)
                ) {
                    continue;
                }
                Color::Profile(icc)
            }
            _ => continue,
        };
        best = Some((rank, space));
    }
    // ISO 32000-1 §7.4.9. Color recovery does not disable opacity.
    match best {
        Some((_, space)) => Some(space),
        None if matches!(channels, 1 | 3 | 4) => Some(Color::Device),
        _ => None,
    }
}

fn codestream(
    data: &[u8],
    size: (u32, u32),
    count: usize,
    explicit_color: bool,
) -> Option<Layout<'_>> {
    let ordinary = [0, 1, 2, 3, 4];
    if data.starts_with(b"\xff\x4f\xff\x51") {
        return explicit_color.then_some(Layout {
            stream: data,
            order: ordinary,
            color: Color::Pdf,
        });
    }
    let jp2 = container(data)?;
    if jp2.info[..4] != size.1.to_be_bytes()
        || jp2.info[4..8] != size.0.to_be_bytes()
        || jp2.info[8..10] != (count as u16).to_be_bytes()
        || jp2.info[11] != 7
    {
        return None;
    }
    let mut boxes = jp2.children;
    let (mut colors, mut order) = (Vec::new(), None);
    let mut left = 256_u16;
    while !boxes.is_empty() {
        left = left.checked_sub(1)?;
        let (kind, payload) = read_box(&mut boxes, true)?;
        match &kind {
            b"colr" if explicit_color => {}
            b"colr" => colors.push(payload),
            b"cdef" if order.is_none() => order = Some(associations(payload, count)?),
            b"res " | b"bpcc" => {}
            // Palette and other remapping boxes need the general decoder.
            _ => return None,
        }
    }
    let color = if explicit_color {
        Color::Pdf
    } else {
        specification(&colors, count - 1)?
    };
    Some(Layout {
        stream: jp2.stream,
        order: order.unwrap_or(ordinary),
        color,
    })
}

pub(crate) struct Planes {
    pub color: Vec<u8>,
    pub alpha: Vec<u8>,
    pub profile: Option<Vec<u8>>,
}

/// Use full-resolution samples up to a cumulative page budget. Charge the
/// work before invoking the codec, even when it later rejects the stream.
pub(crate) fn split_opacity(
    data: &[u8],
    size: (u32, u32),
    space: JpxSpace,
    premultiplied: bool,
    budget: &mut usize,
) -> Option<Planes> {
    let grid = allocation_grid(data)?;
    let count = usize::from(grid.components);
    if !matches!(count, 2..=5)
        || matches!(space, JpxSpace::Components(n) if n != count - 1)
        || (space == JpxSpace::Indexed && count != 2)
        || (grid.width, grid.height) != size
        || grid.tiles > 4096
    {
        return None;
    }
    let pixels = super::super::coverage::pair_size(size, size)?;
    let samples = pixels.checked_mul(count)?;
    if samples > MAX_SAMPLES {
        return None;
    }
    let Layout {
        stream: code,
        order,
        color,
    } = codestream(data, size, count, space != JpxSpace::Embedded)?;
    let planes = code.get(42..42 + count * 3)?;
    if planes
        .chunks_exact(3)
        .any(|c| c[0] > 15 || c[1] == 0 || c[2] == 0)
    {
        return None;
    }
    *budget = budget.checked_sub(samples)?;
    let settings = DecodeSettings {
        strict: true,
        ..Default::default()
    };
    let image = Image::from_codestream(code, (count - 1) as u8, &settings).ok()?;
    if (image.width(), image.height()) != size || !image.has_alpha() {
        return None;
    }
    let mut context = DecoderContext::default();
    let decoded = image.decode(&mut context).ok()?;
    let parts = decoded.components();
    if parts.len() != count
        || parts
            .iter()
            .any(|p| p.samples().len() != pixels || !(1..=16).contains(&p.bit_depth()))
    {
        return None;
    }
    let mut maximum = [0.; 5];
    for (i, part) in parts.iter().enumerate() {
        maximum[i] = f64::from((1_u32 << part.bit_depth()) - 1);
    }
    let mut colors = Vec::with_capacity(samples - pixels);
    let mut alpha = Vec::with_capacity(pixels);
    let opacity = order[count - 1];
    for i in 0..pixels {
        let sample = |k: usize| f64::from(parts[k].samples()[i]).clamp(0., maximum[k]);
        let a = sample(opacity);
        alpha.push((a * 255. / maximum[opacity]).round() as u8);
        let alpha_ratio = if premultiplied {
            (a, maximum[opacity])
        } else {
            (1., 1.)
        };
        if matches!(color, Color::Sycc) {
            // Unpremultiply each encoded channel at its original precision.
            // The zero-chroma offset depends on that channel's bit depth.
            let component = |k: usize, chroma: bool| {
                let (alpha, limit) = alpha_ratio;
                if alpha == 0. {
                    return 0.;
                }
                let offset = if chroma { (maximum[k] + 1.) * 0.5 } else { 0. };
                (sample(k) * limit / alpha - offset) * 255. / maximum[k]
            };
            let y = component(order[0], false);
            let cb = component(order[1], true);
            let cr = component(order[2], true);
            colors.extend(
                [
                    y + 1.402 * cr,
                    y - 0.344136 * cb - 0.714136 * cr,
                    y + 1.772 * cb,
                ]
                .map(|v| v.round() as u8),
            );
            continue;
        }
        for &k in &order[..count - 1] {
            // An index is an integer lookup key, not a normalized color.
            // Preserve e.g. index 3 from a four-bit source as byte 3.
            let limit = if space == JpxSpace::Indexed {
                255.
            } else {
                maximum[k]
            };
            colors.push(display_sample(sample(k), limit, alpha_ratio));
        }
    }
    let profile = match color {
        Color::Pdf | Color::Device => None,
        Color::Sycc => Some(srgb(false)?.to_vec()),
        Color::Profile(icc) => Some(icc.to_vec()),
    };
    Some(Planes {
        color: colors,
        alpha,
        profile,
    })
}

// Keep both ratios at source precision and divide only once. In
// particular 56 / 240 * 255 is exactly 59.5. Normalizing color and alpha
// separately to f32 can turn it into a value just below that midpoint.
fn display_sample(value: f64, limit: f64, (alpha, alpha_limit): (f64, f64)) -> u8 {
    if alpha == 0. {
        return 0;
    }
    (value * alpha_limit * 255. / (limit * alpha)).round() as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undo_premultiplication_before_rounding_either_channel() {
        assert_eq!(display_sample(56., 255., (240., 255.)), 60);
        assert_eq!(display_sample(72., 255., (240., 255.)), 77);
        assert_eq!(display_sample(1., 65535., (2., 65535.)), 128);
        assert_eq!(display_sample(2., 255., (2048., 4095.)), 4);
        assert_eq!(display_sample(1., 255., (0., 255.)), 0);
    }

    fn cdef(entries: &[[u16; 3]]) -> Vec<u8> {
        std::iter::once(entries.len() as u16)
            .chain(entries.iter().flatten().copied())
            .flat_map(u16::to_be_bytes)
            .collect()
    }

    #[test]
    fn opacity_can_name_the_whole_image_or_each_color_once() {
        for kind in [1, 2] {
            for association in [0, 1] {
                let gray = cdef(&[[1, 0, 1], [0, kind, association]]);
                assert_eq!(&associations(&gray, 2).unwrap()[..2], &[1, 0]);
            }
            let rgb = [[3, 0, 1], [0, 0, 2], [2, 0, 3]];
            let whole = cdef(&[rgb[0], [1, kind, 0], rgb[1], rgb[2]]);
            let each = cdef(&[
                [1, kind, 3],
                rgb[0],
                [1, kind, 1],
                rgb[2],
                [1, kind, 2],
                rgb[1],
            ]);
            assert_eq!(&associations(&whole, 4).unwrap()[..4], &[3, 0, 2, 1]);
            assert_eq!(associations(&each, 4), associations(&whole, 4));
            let four = cdef(&[
                [0, kind, 4],
                [4, 0, 1],
                [0, kind, 2],
                [3, 0, 2],
                [2, 0, 3],
                [0, kind, 1],
                [1, 0, 4],
                [0, kind, 3],
            ]);
            assert_eq!(associations(&four, 5), Some([4, 3, 2, 1, 0]));
        }
    }

    #[test]
    fn ambiguous_or_incomplete_channel_definitions_are_rejected() {
        let colors = [[0, 0, 1], [1, 0, 2], [2, 0, 3]];
        let rejects = |alpha: &[[u16; 3]]| {
            let data = cdef(&[&colors[..], alpha].concat());
            assert!(associations(&data, 4).is_none(), "{alpha:?}");
        };
        rejects(&[[3, 1, 1]]);
        rejects(&[[3, 1, 1], [3, 1, 2]]);
        rejects(&[[3, 1, 1], [3, 1, 2], [3, 1, 2]]);
        rejects(&[[3, 1, 0], [3, 1, 2], [3, 1, 3]]);
        rejects(&[[3, 1, 1], [3, 2, 2], [3, 1, 3]]);
        rejects(&[[3, 1, 1], [0, 1, 2], [3, 1, 3]]);
        rejects(&[[3, 1, 1], [3, 1, 2], [3, 1, 4]]);
        rejects(&[[4, 1, 0]]);
        rejects(&[[0, 1, 0]]);
        rejects(&[[3, 3, 0]]);
        for invalid in [
            [[0, 0, 1], [0, 0, 2], [2, 0, 3], [3, 2, 0]],
            [[0, 0, 1], [1, 0, 1], [2, 0, 3], [3, 2, 0]],
            [[0, 0, 1], [1, 0, 0], [2, 0, 3], [3, 2, 0]],
        ] {
            assert!(associations(&cdef(&invalid), 4).is_none());
        }
        let mut bad_length = cdef(&[[0, 0, 1], [1, 1, 0]]);
        bad_length[1] = 3;
        assert!(associations(&bad_length, 2).is_none());
    }
}
