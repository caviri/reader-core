//! Map calibrated page paint to sRGB, resolve device defaults and preserve the precision
//! of vector tints through a calculator function.
//! Hayro converts colour samples to bytes first, which can move a tint
//! across a branch boundary. Only the alternate colour is ready to round.

pub(super) mod calibrated;

use std::collections::HashMap;
use std::io::Write;
use std::rc::Rc;

use hayro::hayro_syntax::content::UntypedIter;
use hayro::hayro_syntax::object::{dict::keys, Array, Dict, Name, Object, Stream};
use hayro::hayro_syntax::page::{Page, Resources};

use super::{check_stream_budget, compile_type4_stream, CompiledPsFn};
use calibrated::Calibration;

const MAX_CHANNELS: usize = 32;
pub(super) const MAX_CONTENT: usize = 4 << 20;
const MAX_CALCULATOR: usize = 16 << 10;

enum Transform {
    Named(&'static [u8], usize),
    Calibrated(Calibration),
    Tint(Ink),
}

impl Transform {
    fn from_space(space: Object<'_>, calibrate: bool) -> Option<Self> {
        if let (true, Object::Array(a)) = (calibrate, &space) {
            if let Some(cal) = Calibration::new(a) {
                return Some(Self::Calibrated(cal));
            }
        }
        Ink::new(space).map(Self::Tint)
    }
}

// ISO 32000-1 §8.6.5.6. A default selects a colour space in the
// current resources, including a spot colour's device alternate.
type Defaults = [Option<Rc<Transform>>; 5];

fn defaults(spaces: &Dict<'_>, calibrate: bool) -> Defaults {
    let mut names = Defaults::default();
    for (channels, name, device) in [
        (1, b"DefaultGray".as_slice(), b"DeviceGray".as_slice()),
        (3, b"DefaultRGB", b"DeviceRGB"),
        (4, b"DefaultCMYK", b"DeviceCMYK"),
    ] {
        let Some(array) = spaces.get::<Array<'_>>(name) else {
            continue;
        };
        if calibrate {
            if let Some(cal) = Calibration::new(&array) {
                if cal.components() == channels {
                    names[channels] = Some(Rc::new(Transform::Calibrated(cal)));
                }
                continue;
            }
        }
        let mut items = array.flex_iter();
        let valid = match items.next::<Name<'_>>().as_deref() {
            Some(b"CalGray") if channels == 1 => items.next::<Dict<'_>>().is_some(),
            Some(b"CalRGB") if channels == 3 => items.next::<Dict<'_>>().is_some(),
            Some(b"ICCBased") => items.next::<Stream<'_>>().is_some_and(|s| {
                let d = s.dict();
                d.get::<usize>(keys::N) == Some(channels)
                    && (!d.contains_key(keys::ALTERNATE)
                        || d.get::<Name<'_>>(keys::ALTERNATE).as_deref() == Some(device))
                    && (!d.contains_key(keys::RANGE)
                        || d.get::<Array<'_>>(keys::RANGE).is_some_and(|r| {
                            r.iter::<f64>().eq((0..channels).flat_map(|_| [0., 1.]))
                        }))
                    && !d.contains_key(keys::F)
                    && !d.contains_key(keys::DP)
                    && !d.contains_key(keys::DECODE_PARMS)
                    && (!d.contains_key(keys::FILTER)
                        || matches!(
                            d.get::<Name<'_>>(keys::FILTER).as_deref(),
                            Some(b"FlateDecode" | b"Fl")
                        ))
                    && check_stream_budget(&s, 8 << 20, false).is_ok()
            }),
            _ => false,
        };
        if valid {
            names[channels] = Some(Rc::new(Transform::Named(name, channels)));
        }
    }
    names
}

fn select(out: &mut Vec<u8>, name: &[u8], stroke: bool) {
    out.extend_from_slice(b" /");
    out.extend_from_slice(name);
    out.extend_from_slice(if stroke { b" CS " } else { b" cs " });
}

struct Ink {
    function: CompiledPsFn,
    cost: usize,
}

impl Ink {
    fn new(space: Object<'_>) -> Option<Self> {
        let Object::Array(space) = space else {
            return None;
        };
        let mut items = space.flex_iter();
        let ordinary = |n: &Name<'_>| !matches!(n.as_ref(), b"None" | b"All");
        let inputs = match items.next::<Name<'_>>()?.as_ref() {
            b"Separation" if ordinary(&items.next::<Name<'_>>()?) => 1,
            b"DeviceN" => {
                let names = items.next::<Array<'_>>()?;
                let mut count = 0;
                for obj in names.iter::<Object<'_>>() {
                    let Object::Name(n) = obj else {
                        return None;
                    };
                    if count >= MAX_CHANNELS || !ordinary(&n) {
                        return None;
                    }
                    count += 1;
                }
                count
            }
            _ => return None,
        };
        let outputs = match items.next::<Name<'_>>()?.as_ref() {
            b"DeviceGray" => 1,
            b"DeviceRGB" => 3,
            b"DeviceCMYK" => 4,
            _ => return None,
        };
        let stream = items.next::<Stream<'_>>()?;
        let dict = stream.dict();
        if inputs == 0
            || dict.get::<i32>(b"FunctionType") != Some(4)
            || stream.raw_data().len() > MAX_CALCULATOR
            || dict.get::<Array<'_>>(keys::DOMAIN)?.data().len() > 4096
            || dict.get::<Array<'_>>(keys::RANGE)?.data().len() > 4096
            || (dict.contains_key(keys::FILTER)
                && !matches!(
                    dict.get::<Name<'_>>(keys::FILTER).as_deref(),
                    Some(b"FlateDecode" | b"Fl")
                ))
            || dict.contains_key(b"DecodeParms")
        {
            return None;
        }
        // Charge source bytes, including repeated instructions compressed
        // by the calculator compiler into loops.
        let cost = check_stream_budget(&stream, MAX_CALCULATOR as u64, true).ok()? as usize + 1;
        let function = compile_type4_stream(&stream, inputs, outputs).ok()??;
        Some(Self { function, cost })
    }

    fn write(
        &self,
        tint: &[f64],
        stroke: bool,
        defaults: &Defaults,
        out: &mut Vec<u8>,
    ) -> Option<()> {
        let mut color = [0.; 4];
        let values = &mut color[..self.function.range.len() / 2];
        self.function.eval_one(tint, values);
        let default = defaults[values.len()].as_deref();
        match default {
            Some(Transform::Calibrated(cal)) => return cal.write(values, stroke, out),
            Some(Transform::Named(name, _)) => select(out, name, stroke),
            _ => {}
        }
        for v in &*values {
            write!(out, " {:.8}", v.clamp(0., 1.)).ok()?;
        }
        let (fill, line): (&[u8], &[u8]) = match values.len() {
            _ if default.is_some() => (b" sc ", b" SC "),
            1 => (b" g ", b" G "),
            3 => (b" rg ", b" RG "),
            _ => (b" k ", b" K "),
        };
        out.extend_from_slice(if stroke { line } else { fill });
        Some(())
    }
}

pub(super) fn has_defaults(spaces: &Dict<'_>) -> bool {
    [b"DefaultGray".as_slice(), b"DefaultRGB", b"DefaultCMYK"]
        .iter()
        .any(|name| spaces.contains_key(name))
}

/// Return a complete replacement stream, or let the existing interpreter
/// handle the original page, with all graphics states and annotations intact.
pub(super) fn convert(page: &Page<'_>) -> Option<Vec<u8>> {
    if page.resources().color_spaces.is_empty() {
        return None;
    }
    rewrite(page.resources(), page.page_stream()?, true)
}

/// Resolve a typed nonstroking colour from a default appearance (§12.7.3.3).
/// Never execute a field's graphics program or an external tint function.
pub(crate) fn appearance_colors(
    resources: &Resources<'_>,
    space: &[u8],
    components: &[f64],
) -> Option<[f64; 3]> {
    let device = |name: &[u8]| match name {
        b"DeviceGray" => Some((b"DefaultGray".as_slice(), 1)),
        b"DeviceRGB" => Some((b"DefaultRGB".as_slice(), 3)),
        b"DeviceCMYK" => Some((b"DefaultCMYK".as_slice(), 4)),
        _ => None,
    };
    // A parameterless family can be a name or a one-element array (§8.6.3).
    // The selected device space still uses this resource scope's defaults.
    let spaces = &resources.color_spaces;
    let (key, channels) = if let Some(pair) = device(space) {
        pair
    } else {
        let family = match spaces.get::<Object<'_>>(space)? {
            Object::Name(n) => n,
            Object::Array(a) if a.raw_iter().nth(1).is_none() => {
                a.flex_iter().next::<Name<'_>>()?
            }
            Object::Array(a) => {
                let cal = Calibration::new(&a)?;
                if cal.components() != components.len() {
                    return None;
                }
                return Some(cal.srgb(components)?.map(f64::from));
            }
            _ => return None,
        };
        device(&family)?
    };
    if channels != components.len() {
        return None;
    }
    if let Some(cal) = spaces
        .get::<Array<'_>>(key)
        .and_then(|a| Calibration::new(&a))
        .filter(|cal| cal.components() == components.len())
    {
        return Some(cal.srgb(components)?.map(f64::from));
    }
    super::device_components_to_rgb(components)
}

pub(super) fn rewrite(resources: &Resources<'_>, data: &[u8], calibrate: bool) -> Option<Vec<u8>> {
    let spaces = &resources.color_spaces;
    if data.len() > MAX_CONTENT {
        return None;
    }
    let defaults = defaults(spaces, calibrate);
    if defaults.iter().all(Option::is_none) && !data.windows(2).any(|w| matches!(w, b"cs" | b"CS"))
    {
        return None;
    }
    let mut inks = HashMap::new();
    let mut current: [Option<Rc<Transform>>; 2] = [None, None];
    let mut stack = Vec::new();
    let mut out = Vec::new();
    let mut budget = 4usize << 20;
    let (mut copied, mut end) = (0, 0);
    let mut ops = UntypedIter::new(data);
    while let Some(op) = ops.next() {
        if out.len() + data.len() - copied > MAX_CONTENT {
            return None;
        }
        // Only splice at a verified operator boundary in the original bytes.
        let token = &**op.operator;
        let at = (token.as_ptr() as usize).checked_sub(data.as_ptr() as usize)?;
        if at < end || !data.get(at..)?.starts_with(token) {
            return None;
        }
        let start = end;
        end = at + token.len();
        let stroke = token.first()?.is_ascii_uppercase();
        let slot = usize::from(stroke);
        let reset = match token {
            b"q" if stack.len() < super::MAX_SAFE_Q_DEPTH => {
                stack.push(current.clone());
                continue;
            }
            b"Q" => {
                current = stack.pop()?;
                continue;
            }
            b"q" => return None,
            b"BI" => {
                let mut args = op.operands();
                let Object::Stream(s) = args.next()? else {
                    return None;
                };
                if args.next().is_some() {
                    return None;
                }
                end = super::image::calibrated::inline_end(s, spaces, data, &mut budget)?;
                continue;
            }
            // A form can set more components in an inherited space.
            // Keep the named defaults in that case. At most one retry,
            // with calibrated spaces left in the interpreter's hands.
            b"Do" if current.iter().any(Option::is_some) => {
                // Images cannot change the inherited colour components.
                // A stencil simply paints with the converted current fill.
                if let Some(Object::Name(n)) = op.operands().next() {
                    if resources.get_x_object(n).is_some_and(|s| {
                        s.dict().get::<Name<'_>>(keys::SUBTYPE).as_deref() == Some(b"Image")
                    }) {
                        continue;
                    }
                }
                if !calibrate
                    || current
                        .iter()
                        .flatten()
                        .any(|m| matches!(m.as_ref(), Transform::Tint(_)))
                {
                    return None;
                }
                drop(out);
                return rewrite(resources, data, false);
            }
            b"g" | b"G" | b"rg" | b"RG" | b"k" | b"K" => {
                let channels = match token {
                    b"g" | b"G" => 1,
                    b"rg" | b"RG" => 3,
                    _ => 4,
                };
                current[slot] = defaults[channels].clone();
                false
            }
            b"cs" | b"CS" => {
                let mut args = op.operands();
                let Object::Name(n) = args.next()? else {
                    return None;
                };
                if args.next().is_some() {
                    return None;
                }
                // Built-in names take precedence over the resource dictionary.
                let channels = match n.as_ref() {
                    b"DeviceGray" => Some(1),
                    b"DeviceRGB" => Some(3),
                    b"DeviceCMYK" => Some(4),
                    b"Pattern" => Some(0),
                    _ => None,
                };
                if let Some(channels) = channels {
                    current[slot] = defaults[channels].clone();
                } else {
                    // Compile only the colour spaces this page actually selects.
                    current[slot] = inks
                        .entry(n.clone())
                        .or_insert_with(|| {
                            Transform::from_space(resources.get_color_space(n)?, calibrate)
                                .map(Rc::new)
                        })
                        .clone();
                    if inks.len() > 32 {
                        return None;
                    }
                }
                true
            }
            b"SC" | b"sc" | b"SCN" | b"scn" => false,
            _ => continue,
        };
        let Some(transform) = current[slot].as_deref() else {
            continue;
        };
        // Calibrated colours start at black. Separation and DeviceN
        // start with all tints at one.
        let (channels, initial, cost) = match transform {
            Transform::Tint(ink) => (ink.function.domain.len() / 2, 1., ink.cost),
            Transform::Calibrated(cal) => (cal.components(), 0., 32),
            Transform::Named(_, channels) => (*channels, 0., 1),
        };
        budget = budget.checked_sub(cost)?;
        let mut tint = [initial; MAX_CHANNELS];
        let values = &mut tint[..channels];
        if !reset {
            let mut args = op.operands();
            for v in &mut *values {
                let Object::Number(n) = args.next()? else {
                    return None;
                };
                *v = n.as_f64().clamp(0., 1.);
            }
            if args.next().is_some() {
                return None;
            }
        }
        out.extend_from_slice(&data[copied..start]);
        match transform {
            Transform::Tint(ink) => ink.write(values, stroke, &defaults, &mut out)?,
            Transform::Calibrated(cal) => cal.write(values, stroke, &mut out)?,
            Transform::Named(name, _) => {
                select(&mut out, name, stroke);
                if !reset {
                    out.extend_from_slice(&data[start..at]);
                    out.extend_from_slice(if stroke { b" SC " } else { b" sc " });
                }
                // The interpreter now owns the selected profile and
                // subsequent color commands can pass through unmodified.
                current[slot] = None;
            }
        }
        copied = end;
    }
    // An unsuccessful parse also ends iteration. Only whitespace and
    // comments may follow the last instruction of a complete stream.
    let complete = data[end..]
        .split(|b| matches!(b, b'\n' | b'\r'))
        .all(|line| {
            line.iter()
                .copied()
                .find(|b| !b.is_ascii_whitespace() && *b != 0)
                .is_none_or(|b| b == b'%')
        });
    if copied == 0
        || !stack.is_empty()
        || !complete
        || out.len() + data.len() - copied > MAX_CONTENT
    {
        return None;
    }
    out.extend_from_slice(&data[copied..]);
    Some(out)
}

#[cfg(test)]
mod tests {
    use crate::pdf_fast::{
        test_pdf::{page, stream},
        FastPdf,
    };

    fn rgb(domain: &str, program: &str) -> String {
        stream(
            &format!("/FunctionType 4 /Domain [{domain}] /Range [0 1 0 1 0 1]"),
            program,
        )
    }

    fn samples(pdf: Vec<u8>, side: u32) -> Vec<[u8; 3]> {
        let image = FastPdf::open(pdf).unwrap().render_fit(0, side).unwrap();
        (0..5)
            .map(|i| {
                let p = (((side / 2) * side + (i * 2 + 1) * side / 10) * 4) as usize;
                image.rgba[p..p + 3].try_into().unwrap()
            })
            .collect()
    }

    #[test]
    fn calibrated_defaults_apply_to_explicit_device_paint_and_spot_alternates() {
        let linear = "[/CalRGB << /WhitePoint [.95047 1 1.08883] \
            /Matrix [.4124564 .2126729 .0193339 .3575761 .7151522 .1191920 .1804375 .0721750 .9503041] >>]";
        let resources = format!(
            "/ColorSpace << /DefaultRGB {linear} /Named {linear} \
            /Ink [/Separation /One /DeviceRGB 5 0 R] >>"
        );
        let ops = ".25 .5 .75 rg 0 0 20 100 re f \
            q .25 .5 .75 RG 12 w 30 0 m 30 100 l S Q \
            /DeviceRGB cs .25 .5 .75 scn 40 0 20 100 re f \
            /Ink cs .5 scn 60 0 20 100 re f \
            /Named cs .25 .5 .75 sc 80 0 20 100 re f";
        let doc = page(&resources, ops, &[rgb("0 1", "{ pop .25 .5 .75 }")]);
        for side in [100, 500] {
            let got = samples(doc.clone(), side);
            assert_eq!(got, [got[4]; 5]);
            for (v, expected) in got[4].iter().zip([137, 188, 225]) {
                assert!(v.abs_diff(expected) <= 1);
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_default_icc_profile_keeps_ordinary_and_explicit_colors_identical() {
        let profile = moxcms::ColorProfile::new_display_p3().encode().unwrap();
        let placeholder = "x".repeat(profile.len());
        let mut doc = page(
            "/ColorSpace << /DefaultRGB [/ICCBased 5 0 R] /Named [/ICCBased 5 0 R] >>",
            ".25 .5 .75 rg 0 0 50 100 re f /Named cs .25 .5 .75 scn 50 0 50 100 re f",
            &[stream("/N 3", &placeholder)],
        );
        let at = doc
            .windows(profile.len())
            .position(|p| p == placeholder.as_bytes())
            .unwrap();
        doc[at..at + profile.len()].copy_from_slice(&profile);
        let got = samples(doc, 100);
        assert_eq!(got[0], got[4]);
        assert_ne!(got[4], [64, 128, 191]);
    }

    #[test]
    fn default_paint_still_applies_under_generated_and_supplied_annotations() {
        use crate::pdf_fast::test_pdf::document;
        let reference = page(
            "/ColorSpace << /Ink [/CalGray << /WhitePoint [.95047 1 1.08883] /Gamma 1 >>] >>",
            "/Ink cs .5 sc 0 0 100 100 re f",
            &[],
        );
        let expected = samples(reference, 100)[0];
        for flags in [0, 16] {
            let pdf = document(&[
                "<< /Type /Catalog /Pages 2 0 R >>".into(),
                "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
                    /Resources << /ColorSpace << /DefaultGray [/CalGray << /WhitePoint [.95047 1 1.08883] \
                    /Gamma 1 >>] >> >> /Annots [5 0 R 6 0 R] >>".into(),
                stream("",".5 g 0 0 100 100 re f"),
                format!("<< /Subtype /Stamp /F {flags} /Rect [0 0 20 100] /AP << /N 7 0 R >> >>"),
                "<< /Subtype /Square /Rect [40 0 60 100] /IC [1 0 0] /C [] >>".into(),
                stream("/Type /XObject /Subtype /Form /BBox [0 0 20 100]", "0 0 1 rg 0 0 20 100 re f")
            ]);
            let got = samples(pdf, 100);
            assert_eq!(got[0], [0, 0, 255]);
            assert_eq!(got[2], [255, 0, 0]);
            assert_eq!(got[4], expected);
        }
    }

    #[test]
    fn linear_gray_uses_the_srgb_transfer_curve_even_near_black() {
        let ops = "/Gray cs .001 sc 0 0 20 100 re f .003 sc 20 0 20 100 re f \
                   .18 scn 40 0 20 100 re f .5 g 60 0 20 100 re f .75 sc 80 0 20 100 re f";
        let doc = page(
            "/ColorSpace << /Gray 5 0 R /DefaultGray 5 0 R >>",
            ops,
            &["[/CalGray << /WhitePoint [.96422 1 .82521] >>]".into()],
        );
        assert_eq!(samples(doc, 100), [3, 10, 118, 188, 225].map(|v| [v; 3]));
    }

    #[test]
    fn calibrated_neutrals_are_achromatic_across_illuminants() {
        for (x, z) in [(1.0985, 0.35585), (0.96422, 0.82521), (0.95047, 1.08883)] {
            let resources =
                format!("/ColorSpace << /XYZ [/CalRGB << /WhitePoint [{x} 1 {z}] >>] >>");
            let ops = format!(
                "/XYZ cs 0 0 20 100 re f \
                {} .5 {} sc 20 0 20 100 re f \
                q /XYZ CS {} .25 {} SC 12 w 50 0 m 50 100 l S Q \
                60 0 20 100 re f {} .18 {} sc 80 0 20 100 re f",
                x * 0.5,
                z * 0.5,
                x * 0.25,
                z * 0.25,
                x * 0.18,
                z * 0.18
            );
            let got = samples(page(&resources, &ops, &[]), 500);
            assert_eq!(got, [0, 188, 137, 188, 118].map(|v| [v; 3]));
        }
    }

    #[test]
    fn shared_forms_use_each_pages_defaults_even_after_a_cache_hit() {
        use crate::pdf_fast::test_pdf::document;
        let paper = |extra: &str| {
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] \
            /Resources << /XObject 6 0 R {extra} >> /Contents 7 0 R >>"
            )
        };
        use std::io::Write;
        let mut encoded = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
        encoded.write_all(b".5 g 0 0 100 100 re f").unwrap();
        let bytes = encoded.finish().unwrap();
        let mut data = document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Count 3 /Kids [3 0 R 4 0 R 5 0 R] >>".into(),
            paper(""),
            paper("/ColorSpace << /DefaultGray [/CalGray << /WhitePoint [1 1 1] >>] >>"),
            paper("/ColorSpace << /DefaultGray [/CalGray << /WhitePoint [1 1 1] /Gamma 2 >>] >>"),
            "<< /Shared 8 0 R >>".into(),
            stream("", "/Shared Do"),
            stream(
                "/Subtype /Form /BBox [0 0 100 100] /Filter /FlateDecode",
                &"~".repeat(bytes.len()),
            ),
        ]);
        let at = data.iter().position(|b| *b == b'~').unwrap();
        data[at..at + bytes.len()].copy_from_slice(&bytes);
        let mut doc = crate::EngineDoc::from_bytes(data).unwrap();
        let mut session = doc.session();
        for p in [0, 1, 2, 0, 2, 1] {
            let r = session.render_fit(p, 120).unwrap();
            let v = r.rgba[(60 * 120 + 60) * 4];
            assert!(v.abs_diff([128, 188, 137][p]) <= 1, "page {p} painted {v}");
        }
    }

    #[test]
    fn form_color_selection_obeys_local_and_legacy_resource_scopes() {
        // A half intensity gray is 188 in linear CalGray, and 137 for a
        // gamma of 2. No resource dictionary and an empty one are distinct.
        let local = "[/CalGray << /WhitePoint [.95047 1 1.08883] /Gamma 2 >>]";
        let gray = "[/CalGray << /WhitePoint [.95047 1 1.08883] /Gamma 1 >>]";
        let page_res = "/ColorSpace << /DefaultGray 9 0 R >> \
            /XObject << /Legacy 5 0 R /Local 6 0 R /Empty 7 0 R /Outer 8 0 R >>";
        let form = "/Subtype /Form /Type /XObject /BBox [0 0 100 100]";
        let doc = page(
            page_res,
            "/Legacy Do /Local Do /Empty Do /Outer Do .5 g 80 0 20 100 re f",
            &[
                stream(form, ".5 g 0 0 20 100 re f"),
                stream(
                    &format!("{form} /Resources 10 0 R"),
                    "/DeviceGray CS .5 SC 15 w 30 0 m 30 100 l S",
                ),
                stream(&format!("{form} /Resources << >>"), ".5 g 40 0 20 100 re f"),
                stream(
                    &format!("{form} /Resources << /XObject << /Child 13 0 R >> >>"),
                    "/Child Do",
                ),
                gray.into(),
                "<< /ColorSpace 11 0 R >>".into(),
                "<< /DefaultGray 12 0 R >>".into(),
                local.into(),
                stream(
                    &format!("{form} /Resources << /ColorSpace << /DefaultGray {local} >> >>"),
                    "q .5 g 60 0 20 100 re f Q",
                ),
            ],
        );
        let normal = crate::EngineDoc::from_bytes(doc.clone()).unwrap();
        let streamed = crate::EngineDoc::Streaming(crate::StreamingPdf::from_bytes(doc).unwrap());
        for mut reader in [normal, streamed] {
            let mut session = reader.session();
            for _ in 0..2 {
                let raster = session.render_fit(0, 200).unwrap();
                let values: Vec<_> = (0..5)
                    .map(|i| raster.rgba[(20000 + 20 + i * 40) * 4])
                    .collect();
                for (v, expected) in values.iter().zip([188, 137, 128, 137, 188]) {
                    assert!(v.abs_diff(expected) <= 1, "{values:?}");
                }
            }
        }
    }

    #[test]
    fn a_form_with_its_own_default_rgb_controls_fill_stroke_and_caller_state() {
        // Use a D65 colour matrix with green and blue interchanged.
        let rgb = "[/CalRGB << /WhitePoint [.95047 1 1.08883] \
            /Matrix [.4124564 .2126729 .0193339 .1804375 .0721750 .9503041 .3575761 .7151522 .1191920] >>]";
        let form = stream(
            &format!("/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << /ColorSpace << /DefaultRGB {rgb} >> >>"),
            "0 1 0 rg 0 0 20 100 re f q /DeviceRGB CS 0 0 1 SCN 15 w 30 0 m 30 100 l S Q \
            0 0 1 sc 40 0 20 100 re f 0 1 0 RG 10 w 70 0 m 70 100 l S",
        );
        let pdf = page(
            "/XObject << /Swatch 5 0 R >>",
            "0 1 0 rg /Swatch Do 80 0 20 100 re f",
            &[form],
        );
        let green = [0, 255, 0];
        let blue = [0, 0, 255];
        assert_eq!(samples(pdf, 500), [blue, green, green, blue, green]);
    }

    #[test]
    fn a_form_inheriting_calibrated_paint_keeps_the_selected_space() {
        let form = stream(
            "/Subtype /Form /BBox [0 0 100 100]",
            "0 0 50 100 re f .75 sc 50 0 50 100 re f",
        );
        let cal = "[/CalGray << /WhitePoint [.95047 1 1.08883] >>]";
        let draw = |space, ops| {
            samples(
                page(
                    &format!("/ColorSpace << /{space} {cal} >> /XObject << /Mark 5 0 R >>"),
                    ops,
                    std::slice::from_ref(&form),
                ),
                500,
            )
        };
        let reference = draw("Named", "/Named cs .5 sc /Mark Do");
        assert!(reference[0][0] > 180 && reference[4][0] > 220);
        assert_eq!(draw("DefaultGray", ".5 g /Mark Do"), reference);
    }

    #[test]
    fn independent_gamma_and_matrix_precede_adaptation() {
        let paint = "/Print cs .18 .5 .7 sc 0 0 100 100 re f";
        for black in ["", "/BlackPoint [2 3 4]"] {
            let resources = format!(
                "/ColorSpace << /Print [/CalRGB << /WhitePoint [.9643 1 .8251] \
                 /Gamma [1.7 2.3 .7] {black} \
                 /Matrix [.7161 .2582 0 .1009 .7249 .0518 .1472 .0168 .7734] >>] >>"
            );
            // This D50 matrix's red primary extends outside sRGB.
            let got = samples(page(&resources, paint, &[]), 100)[0];
            for (v, expected) in got.iter().zip([0, 119, 235]) {
                assert!(v.abs_diff(expected) <= 1);
            }
        }
    }

    #[test]
    fn default_gray_applies_without_named_paint_operators() {
        let space = "[/CalGray << /WhitePoint [.95047 1 1.08883] /Gamma 1 >>]";
        let doc = page(
            &format!("/ColorSpace << /DefaultGray {space} >>"),
            ".5 g 0 0 100 100 re f",
            &[],
        );
        let reference = page(
            &format!("/ColorSpace << /Gray {space} >>"),
            "/Gray cs .5 sc 0 0 100 100 re f",
            &[],
        );
        let expected = samples(reference, 100);
        assert_ne!(expected[0], [128; 3]);
        assert_eq!(samples(doc, 100), expected);
    }

    #[test]
    fn incompatible_default_spaces_and_incomplete_colors_are_not_spliced() {
        for (space, content) in [
            ("[/ICCBased 5 0 R]", ".25 .5 .75 rg"),
            ("[/CalGray << /WhitePoint [1 1 1] >>]", ".25 .5 .75 rg"),
            ("[/CalRGB << /WhitePoint [1 1 1] >>]", ".25 .5 rg"),
            (
                "[/CalRGB << /WhitePoint [1 1 1] >>]",
                ".25 .5 .75 rg 0 sc q",
            ),
        ] {
            let doc = FastPdf::open(page(
                &format!("/ColorSpace << /DefaultRGB {space} >>"),
                content,
                &[stream("/N 1 /Alternate /DeviceGray", "")],
            ))
            .unwrap();
            assert!(super::convert(&doc.pdf.pages()[0]).is_none());
        }
    }

    #[test]
    fn neighboring_tints_can_select_different_branches() {
        for threshold in [0.125, 0.375, 0.625, 0.875] {
            let doc = page(
                "/ColorSpace << /Ink [/Separation /PrintBlue /DeviceRGB 5 0 R] >>",
                &format!(
                    "/Ink cs 0 0 20 100 re f {} scn 20 0 20 100 re f \
                  {threshold} sc 40 0 20 100 re f {} scn 60 0 20 100 re f 0 sc 80 0 20 100 re f",
                    threshold - 0.0001,
                    threshold + 0.0001
                ),
                &[rgb(
                    "0 1",
                    &format!("{{ {threshold} gt {{ 1 0 0 }} {{ 0 1 0 }} ifelse }}"),
                )],
            );
            let (red, green) = ([255, 0, 0], [0, 255, 0]);
            for side in [500, 100] {
                assert_eq!(
                    samples(doc.clone(), side),
                    [red, green, green, red, green],
                    "threshold {threshold} at {side}"
                );
            }
        }
    }

    #[test]
    fn gray_and_cmyk_alternates_follow_device_color_defaults_and_resets() {
        let doc = page(
            "/ColorSpace << /Tint [/Separation /Ink /DeviceGray 5 0 R] \
             /Press [/Separation /Blue /DeviceCMYK 6 0 R] >>",
            "/Tint cs 0 0 20 100 re f .375 sc 20 0 20 100 re f \
             /Press cs 40 0 20 100 re f .375 scn 60 0 20 100 re f \
             0 g .7 sc 80 0 20 100 re f",
            &[
                stream(
                    "/FunctionType 4 /Domain [0 1] /Range [0 1]",
                    "{ .375 gt { 0 } { 1 } ifelse }",
                ),
                stream(
                    "/FunctionType 4 /Domain [0 1] /Range [0 1 0 1 0 1 0 1]",
                    "{ .375 gt { 1 0 0 0 } { 0 1 0 0 } ifelse }",
                ),
            ],
        );
        let reference = page(
            "",
            "0 g 0 0 20 100 re f 1 g 20 0 20 100 re f \
            1 0 0 0 k 40 0 20 100 re f 0 1 0 0 k 60 0 20 100 re f .7 g 80 0 20 100 re f",
            &[],
        );
        assert_eq!(samples(doc, 500), samples(reference, 500));
    }

    fn convert(operators: &str, program: &str) -> Option<Vec<u8>> {
        let doc = FastPdf::open(page(
            "/ColorSpace << /Ink [/Separation /Spot /DeviceRGB 5 0 R] \
             /Hidden [/Separation /None /DeviceRGB 5 0 R] >>",
            operators,
            &[rgb("0 1", program)],
        ))
        .unwrap();
        super::convert(&doc.pdf.pages()[0])
    }

    #[test]
    fn inline_operator_lookalikes_are_preserved_verbatim() {
        let data = " /Ink cs .2 scn g \x00\r";
        let image = format!("BI /W {} /H 1 /CS /G /BPC 8 ID {data} EI", data.len());
        let result = convert(&format!("/Ink cs .3 scn {image} .8 scn"), "{ dup dup }").unwrap();
        assert!(result.windows(image.len()).any(|w| w == image.as_bytes()));
        assert_eq!(result.windows(4).filter(|w| *w == b" rg ").count(), 3);
    }

    #[test]
    fn unsupported_and_excessive_work_never_returns_a_partial_page() {
        let prefix = "/Ink cs .3 scn 0 0 10 10 re f ";
        let tint = "{ dup dup }";
        for suffix in [
            "q",
            "Q",
            "1 2 sc",
            "/Child Do",
            "BI /W 4 /H 1 /CS /G /BPC 8 ID X EI",
            "BI /W 1 /H 1 /CS /G /BPC 8 ID XYZ EI",
            "BI /W 1 /H 1 /CS /G /BPC 8 /F /Fl ID X EI",
        ] {
            assert!(
                convert(&format!("{prefix}{suffix}"), tint).is_none(),
                "{suffix}"
            );
        }
        assert!(convert("/Hidden cs .2 scn", tint).is_none());
        assert!(convert(prefix, "{ missing_operator }").is_none());
        let long = format!("{{ {} dup dup }}", " ".repeat(4096));
        assert!(convert(&format!("{prefix}{}", ".3 sc ".repeat(1024)), &long).is_none());
        let rest = "/Hidden cs .3 scn 10 10 10 10 re f % end";
        let result = convert(&format!("{prefix}{rest}"), tint).unwrap();
        assert!(result.ends_with(rest.as_bytes()));
    }

    #[test]
    fn spot_conversion_preserves_the_annotation_pass() {
        let pdf = FastPdf::open(crate::pdf_fast::test_pdf::document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << /ColorSpace << /Ink [/Separation /Spot /DeviceRGB 5 0 R] >> >> \
             /Annots [<< /Subtype /Text /Rect [10 10 20 20] /Contents (note) >>] >>"
                .into(),
            stream("", "/Ink cs .25 scn 0 0 10 10 re f"),
            rgb("0 1", "{ dup dup }"),
        ]))
        .unwrap();
        assert!(super::convert(&pdf.pdf.pages()[0]).is_some());
        let raster = pdf.render(0, 1.).unwrap();
        let at = (95 * 100 + 5) * 4;
        assert!(raster.rgba[at..at + 3].iter().all(|v| v.abs_diff(64) <= 1));
        let note = raster.rgba.chunks_exact(400).skip(80).take(10);
        assert!(note
            .into_iter()
            .any(|row| row[40..80].iter().any(|v| *v < 225)));
    }

    #[test]
    fn device_n_and_separation_have_independent_fill_and_stroke_state() {
        let doc = page(
            "/ColorSpace << /Mix [/DeviceN [/A /B] /DeviceRGB 5 0 R] \
             /Edge [/Separation /C /DeviceRGB 6 0 R] >>",
            "/Mix cs /Edge CS 12 w 0 0 20 100 re f .625 .375 scn 20 0 20 100 re f \
             q 0 0 1 rg .25 SCN 50 0 m 50 100 l S Q \
             70 0 m 70 100 l S .625 .375 sc 80 0 20 100 re f",
            &[
                rgb(
                    "0 1 0 1",
                    "{ .375 gt { pop 1 0 0 } { .625 lt { 0 0 1 } { 0 1 0 } ifelse } ifelse }",
                ),
                rgb("0 1", "{ .25 eq { 1 1 0 } { 0 1 1 } ifelse }"),
            ],
        );
        assert_eq!(
            samples(doc, 500),
            [
                [255, 0, 0],
                [0, 255, 0],
                [255, 255, 0],
                [0, 255, 255],
                [0, 255, 0]
            ]
        );
    }
}
