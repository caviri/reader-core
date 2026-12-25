//! Predicates that let a fast path look *through* a construct instead of
//! declining the page, and the average ink of a dash too fine to resolve.
//!
//! The predicates are allow-lists. A fast path that accepts something it does
//! not understand draws a wrong page, while one that declines only costs the
//! time of the next renderer, so anything unknown, malformed or merely
//! unusual is refused.

use hayro::hayro_syntax::object::dict::keys;
use hayro::hayro_syntax::object::{Array, Dict, Name, Object};
use hayro::vello_cpu::kurbo::{Affine, Cap, Rect};

use super::SUBPIXEL_DASH_PX;

/// A Form XObject that is nothing but a coordinate system and a clip.
///
/// Painting one is `q`, concatenate `matrix`, clip to `bbox`, run the content
/// stream, `Q` (ISO 32000-1 §8.10.1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PlainForm {
    /// Form space to the user space in force at the `Do`.
    pub matrix: Affine,
    /// The clip, in form space, with ordered corners and a positive area.
    pub bbox: Rect,
}

/// Reads `dict` as a [`PlainForm`], or declines.
///
/// `dict` is the dictionary of a stream reached through `Do`. A missing
/// `/Subtype` is taken for a form; any other subtype is declined.
///
/// `/Group` and `/OC` decline on the presence of the key, whatever its value:
/// a group composites as a unit, optional content may be hidden, and an entry
/// that fails to resolve is no evidence that the form is plain.
///
/// The dictionary says nothing about the content stream or `/Resources`.
/// Those, and the recursion depth, are the caller's to check.
pub(crate) fn plain_form(dict: &Dict<'_>) -> Option<PlainForm> {
    if dict.contains_key(keys::SUBTYPE) && !is_name(dict, keys::SUBTYPE, &[b"Form"]) {
        return None;
    }
    if dict.contains_key(b"Group") || dict.contains_key(b"OC") {
        return None;
    }

    let matrix = if dict.contains_key(keys::MATRIX) {
        Affine::new(dict.get::<[f64; 6]>(keys::MATRIX)?)
    } else {
        Affine::IDENTITY
    };
    // A normal determinant is neither zero, subnormal, infinite nor NaN.
    if !matrix.is_finite() || !matrix.determinant().is_normal() {
        return None;
    }

    // Any two opposite corners describe a rectangle (§7.9.5).
    let [x0, y0, x1, y1] = dict.get::<[f64; 4]>(keys::BBOX)?;
    let bbox = Rect::new(x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1));
    let has_area = bbox.width() > 0. && bbox.height() > 0.;
    (bbox.is_finite() && has_area).then_some(PlainForm { matrix, bbox })
}

/// Whether `gs` with this dictionary leaves an opaque RGB raster unchanged.
///
/// True only if every entry of the graphics state parameter dictionary
/// (ISO 32000-1 §8.4.5, Table 58) is recognised and is either
///
/// - a setting for a device this renderer is not: overprint, black
///   generation, undercolour removal, halftones, rendering intent and the
///   flatness, smoothness and stroke-adjustment hints; or
/// - an explicit statement of the initial value: `/ca 1`, `/BM /Normal`,
///   `/SMask /None` and so on.
///
/// The second kind *resets* a parameter, so skipping it is sound only while
/// that parameter still has its initial value. A caller that declines on every
/// dictionary refused here maintains exactly that; one that models some
/// parameters itself must apply the reset instead.
///
/// Overprint is inert because each paint here becomes opaque RGB, which
/// replaces all three components. Simulating separations would change that.
pub(crate) fn ext_gstate_is_inert(dict: &Dict<'_>) -> bool {
    dict.keys().all(|key| is_inert_entry(dict, key.as_ref()))
}

/// The same for one entry of the dictionary.
pub(crate) fn is_inert_entry(dict: &Dict<'_>, key: &[u8]) -> bool {
    {
        match key {
            b"Type" => is_name(dict, key, &[b"ExtGState"]),

            // Settings for other devices, and hints.
            b"OP" | b"op" | b"SA" => dict.get::<bool>(key).is_some(),
            b"OPM" => matches!(dict.get::<i32>(key), Some(0 | 1)),
            b"RI" => dict.get::<Name<'_>>(key).is_some(),
            b"FL" => is_within(dict, key, 0., 100.),
            b"SM" => is_within(dict, key, 0., 1.),
            b"BG" | b"BG2" | b"UCR" | b"UCR2" => true,
            b"HT" => is_name(dict, key, &[b"Default"]),

            // Initial values. The default transfer function of an RGB raster
            // is the identity; only TR2 may ask for it by name.
            b"TR" => is_name(dict, key, &[b"Identity"]),
            b"TR2" => is_name(dict, key, &[b"Identity", b"Default"]),
            b"CA" | b"ca" => is_within(dict, key, 1., 1.),
            b"BM" => is_normal_blend(dict, key),
            b"SMask" => is_name(dict, key, &[b"None"]),
            b"AIS" => dict.get::<bool>(key) == Some(false),
            b"TK" => dict.get::<bool>(key) == Some(true),

            // Line style, font, and whatever is not in the table.
            _ => false,
        }
    }
}

fn is_name(dict: &Dict<'_>, key: &[u8], accepted: &[&[u8]]) -> bool {
    dict.get::<Name<'_>>(key)
        .is_some_and(|name| accepted.contains(&name.as_ref()))
}

fn is_within(dict: &Dict<'_>, key: &[u8], low: f64, high: f64) -> bool {
    dict.get::<f64>(key)
        .is_some_and(|value| (low..=high).contains(&value))
}

/// The blend mode a graphics state asks for, if it asks for one. Of a list,
/// that is the first name defined by the standard (§11.6.3), where Compatible
/// is another word for Normal.
pub(crate) fn blend_mode(dict: &Dict<'_>) -> Option<&'static [u8]> {
    const MODES: [&[u8]; 17] = [
        b"Normal",
        b"Compatible",
        b"Multiply",
        b"Screen",
        b"Overlay",
        b"Darken",
        b"Lighten",
        b"ColorDodge",
        b"ColorBurn",
        b"HardLight",
        b"SoftLight",
        b"Difference",
        b"Exclusion",
        b"Hue",
        b"Saturation",
        b"Color",
        b"Luminosity",
    ];
    let known = |name: Name<'_>| MODES.into_iter().find(|&mode| mode == name.as_ref());
    let mode = match dict.get::<Object<'_>>(b"BM")? {
        Object::Name(name) => known(name),
        Object::Array(list) => list.iter::<Name<'_>>().take(64).find_map(known),
        _ => None,
    };
    Some(match mode {
        None | Some(b"Compatible") => b"Normal",
        Some(mode) => mode,
    })
}

/// `/Normal`, or an array holding only that name.
fn is_normal_blend(dict: &Dict<'_>, key: &[u8]) -> bool {
    if let Some(modes) = dict.get::<Array<'_>>(key) {
        let mut modes = modes.iter::<Object<'_>>();
        return matches!(modes.next(), Some(Object::Name(n)) if n.as_ref() == b"Normal")
            && modes.next().is_none();
    }
    is_name(dict, key, &[b"Normal"])
}

/// The share of a line inked by a dash pattern too fine to resolve, in
/// `0.0..=1.0`, or `None` if the pattern has to be drawn as it is.
///
/// `dashes` is in user space and `device_scale` is the largest scale factor
/// to device pixels. A pattern is too fine when a whole on/off cycle is
/// shorter than [`SUBPIXEL_DASH_PX`]. Expanding it would cost memory in
/// proportion to the number of dashes for a result that can only be a tint.
///
/// Dashes and gaps alternate through the array *cyclically* (ISO 32000-1
/// §8.4.3.6), so an odd-length array repeats only after two passes, with the
/// roles exchanged in the second: `[3]` is three on, three off. The cycle of
/// such an array is therefore twice its sum and its duty exactly one half.
///
/// This is the ink of the dashes alone, as with butt caps. Projecting caps
/// also cover part of each gap: add [`gap_cap_alpha`] for those.
///
/// An empty array is a solid line. So is one whose lengths are all zero, which
/// the specification forbids and `kurbo` draws undashed. Both return `None`.
/// Negative lengths, equally forbidden, count as zero as they do in `kurbo`.
pub(crate) fn subpixel_dash_alpha(dashes: &[f64], device_scale: f64) -> Option<f64> {
    let period: f64 = dash_cycle(dashes).sum();
    // Written so that a NaN in either factor declines.
    if !(period > 0. && period * device_scale < SUBPIXEL_DASH_PX) {
        return None;
    }
    let ink: f64 = dash_cycle(dashes).step_by(2).sum();
    Some((ink / period).clamp(0., 1.))
}

/// The share of a line covered by the caps that reach into the gaps of a dash
/// pattern: what [`subpixel_dash_alpha`] leaves out, in `0.0..=1.0`.
///
/// `line_width` is in user space, like `dashes`. The two shares are disjoint,
/// so their sum is the full coverage.
pub(crate) fn gap_cap_alpha(dashes: &[f64], cap: Cap, line_width: f64) -> f64 {
    let period: f64 = dash_cycle(dashes).sum();
    if !(period > 0. && line_width > 0.) {
        return 0.;
    }
    let covered: f64 = dash_cycle(dashes)
        .skip(1)
        .step_by(2)
        .map(|gap| match cap {
            Cap::Butt => 0.,
            // Half a width from either side.
            Cap::Square => gap.min(line_width),
            // The chords of two opposing half-discs, integrated over the
            // width of the line and averaged.
            Cap::Round => {
                let u = (gap / line_width).clamp(0., 1.);
                line_width * 0.5 * (u * (1. - u * u).sqrt() + u.asin())
            }
        })
        .sum();
    (covered / period).clamp(0., 1.)
}

/// One full on/off cycle, starting with a dash and always of even length.
fn dash_cycle(dashes: &[f64]) -> impl Iterator<Item = f64> + '_ {
    let passes = 1 + dashes.len() % 2;
    dashes
        .iter()
        .cycle()
        .take(dashes.len() * passes)
        .map(|length| length.max(0.))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hayro::hayro_syntax::object::FromBytes;

    fn dict(source: &str) -> Dict<'_> {
        Dict::from_bytes(source.as_bytes()).expect("a well-formed dictionary")
    }

    fn form(source: &str) -> Option<PlainForm> {
        plain_form(&dict(source))
    }

    fn inert(source: &str) -> bool {
        ext_gstate_is_inert(&dict(source))
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn plain_form_defaults_to_the_identity() {
        let expected = PlainForm {
            matrix: Affine::IDENTITY,
            bbox: Rect::new(0., 0., 10., 20.),
        };
        for source in [
            "<< /Type /XObject /Subtype /Form /BBox [0 0 10 20] >>",
            "<< /BBox [0 0 10 20] >>",
            "<< /Subtype /Form /BBox [10 20 0 0] /Resources << >> /Length 3 >>",
        ] {
            assert_eq!(form(source), Some(expected), "{source}");
        }
    }

    #[test]
    fn plain_form_keeps_a_custom_matrix() {
        let form = form("<< /Subtype /Form /BBox [-1 -2 3.5 4] /Matrix [2 0 .5 -3 10 20] >>");
        let form = form.unwrap();
        assert_eq!(form.matrix, Affine::new([2., 0., 0.5, -3., 10., 20.]));
        assert_eq!(form.bbox, Rect::new(-1., -2., 3.5, 4.));
    }

    #[test]
    fn plain_form_declines_groups_and_optional_content() {
        for entry in [
            "/Group << /S /Transparency >>",
            "/Group 9 0 R",
            "/OC << /Type /OCG /Name (Layer) >>",
            "/OC 9 0 R",
        ] {
            let source = format!("<< /Subtype /Form /BBox [0 0 1 1] {entry} >>");
            assert_eq!(form(&source), None, "{source}");
        }
    }

    #[test]
    fn plain_form_declines_other_subtypes() {
        for subtype in ["/Image", "/PS", "(Form)", "null"] {
            let source = format!("<< /Subtype {subtype} /BBox [0 0 1 1] >>");
            assert_eq!(form(&source), None, "{source}");
        }
    }

    #[test]
    fn plain_form_declines_unusable_geometry() {
        for entries in [
            "",
            "/BBox null",
            "/BBox [0 0 1]",
            "/BBox [0 0 1 1 1]",
            "/BBox [0 0 /a 1]",
            "/BBox [0 0 0 1]",
            "/BBox [0 0 1 1] /Matrix null",
            "/BBox [0 0 1 1] /Matrix [1 0 0 1 0]",
            "/BBox [0 0 1 1] /Matrix [1 0 0 1 0 0 0]",
            "/BBox [0 0 1 1] /Matrix [0 0 0 0 5 5]",
            "/BBox [0 0 1 1] /Matrix [1 2 2 4 0 0]",
        ] {
            let source = format!("<< /Subtype /Form {entries} >>");
            assert_eq!(form(&source), None, "{source}");
        }
    }

    #[test]
    fn inert_states_are_recognised() {
        for source in [
            "<< >>",
            "<< /Type /ExtGState >>",
            "<< /OP true /op false /OPM 1 /SA true /RI /Perceptual /FL 1 /SM .02 >>",
            "<< /BG2 /Default /UCR2 /Default /TR2 /Default /HT /Default >>",
            "<< /TR /Identity /TR2 /Identity >>",
            "<< /CA 1 /ca 1.0 /BM /Normal /SMask /None /AIS false /TK true >>",
            "<< /BM [/Normal] >>",
        ] {
            assert!(inert(source), "{source}");
        }
    }

    #[test]
    fn a_state_with_any_active_entry_is_not_inert() {
        for entry in [
            "/ca 0.5",
            "/ca .999999",
            "/CA 0",
            "/BM /Multiply",
            "/BM [/Multiply /Normal]",
            "/BM []",
            "/SMask << /S /Luminosity /G 9 0 R >>",
            "/SMask 9 0 R",
            "/AIS true",
            "/TK false",
            "/TR << /FunctionType 2 /Domain [0 1] /N 2 >>",
            "/TR /Default",
            "/HT << /HalftoneType 1 >>",
            "/LW 1",
            "/LC 0",
            "/LJ 0",
            "/ML 10",
            "/D [[] 0]",
            "/Font [9 0 R 12]",
            "/Unknown true",
        ] {
            // Among inert entries, since one active entry must decide.
            let source = format!("<< /Type /ExtGState /SA true {entry} /OPM 0 >>");
            assert!(!inert(&source), "{source}");
        }
    }

    #[test]
    fn a_malformed_inert_entry_is_not_inert() {
        for entry in [
            "/Type /Font",
            "/OP 1",
            "/OPM 2",
            "/SA /true",
            "/RI 3",
            "/FL -1",
            "/ca /One",
            "/ca null",
            "/SMask null",
        ] {
            let source = format!("<< {entry} >>");
            assert!(!inert(&source), "{source}");
        }
    }

    #[test]
    fn only_a_subpixel_cycle_is_averaged() {
        assert_close(subpixel_dash_alpha(&[0.1, 0.3], 1.).unwrap(), 0.25);
        assert_eq!(subpixel_dash_alpha(&[1., 3.], 1.), None);
        // The same pattern, resolved or not according to the scale.
        assert_close(subpixel_dash_alpha(&[1., 3.], 0.1).unwrap(), 0.25);
        assert_eq!(subpixel_dash_alpha(&[0.1, 0.3], 10.), None);
        // The threshold itself is drawn.
        assert_eq!(subpixel_dash_alpha(&[0.25, 0.5], 1.), None);
    }

    #[test]
    fn an_odd_array_is_doubled() {
        for dashes in [&[0.1][..], &[0.1, 0.02, 0.05], &[0., 0., 0.1]] {
            assert_close(subpixel_dash_alpha(dashes, 1.).unwrap(), 0.5);
        }
        // Half a pixel on and half a pixel off is a cycle of a whole pixel.
        assert_eq!(subpixel_dash_alpha(&[0.5], 1.), None);
        assert_eq!(
            subpixel_dash_alpha(&[0.1, 0.02, 0.05], 1.),
            subpixel_dash_alpha(&[0.1, 0.02, 0.05, 0.1, 0.02, 0.05], 1.),
        );
    }

    #[test]
    fn solid_and_malformed_patterns_are_not_averaged() {
        for dashes in [&[][..], &[0.], &[0., 0.], &[-1., -2.], &[f64::INFINITY, 1.]] {
            assert_eq!(subpixel_dash_alpha(dashes, 0.1), None, "{dashes:?}");
        }
        assert_eq!(subpixel_dash_alpha(&[0.1, 0.1], f64::NAN), None);
        // A negative length is a zero one and cannot hide a fine pattern.
        assert_eq!(subpixel_dash_alpha(&[0.1, -5.], 1.), Some(1.));
    }

    #[test]
    fn the_duty_spans_the_whole_range() {
        assert_eq!(subpixel_dash_alpha(&[0., 0.1], 1.), Some(0.));
        assert_eq!(subpixel_dash_alpha(&[0.1, 0.], 1.), Some(1.));
    }

    #[test]
    fn caps_cover_their_part_of_the_gap() {
        let dashes = [1., 3.];
        assert_eq!(gap_cap_alpha(&dashes, Cap::Butt, 2.), 0.);
        assert_close(gap_cap_alpha(&dashes, Cap::Square, 2.), 0.5);
        // Two half-discs of diameter 2 have area pi over a width of 2.
        let round = std::f64::consts::PI / 2. / 4.;
        assert_close(gap_cap_alpha(&dashes, Cap::Round, 2.), round);
        // Caps wider than the gap close it when square and never overfill it.
        assert_close(gap_cap_alpha(&dashes, Cap::Square, 50.), 0.75);
        assert!(gap_cap_alpha(&dashes, Cap::Round, 50.) < 0.75);
    }

    #[test]
    fn caps_need_a_pattern_and_a_width() {
        for (dashes, width) in [(&[][..], 1.), (&[0., 0.], 1.), (&[1., 1.], 0.)] {
            for cap in [Cap::Square, Cap::Round] {
                assert_eq!(gap_cap_alpha(dashes, cap, width), 0.);
            }
        }
    }
}
