//! ISO 32000-1 §§8.6.5, 8.9.5.2, 11.6.5.3. Undo any preblending
//! in the decoded source space before converting the colour for display.

use hayro::hayro_interpret::{ImageData, LumaData, RgbData};
use hayro::hayro_syntax::object::{dict::keys, Array, Dict, Name, Object, Stream};
use hayro::hayro_syntax::page::{Page, Resources};
use moxcms::{ColorProfile, DataColorSpace, Layout, Transform8BitExecutor};
use std::cell::OnceCell;
use std::sync::Arc;

use super::Samples;
use crate::pdf_fast::spot::calibrated::Calibration;
use crate::pdf_stream::filters::{decode, Params};

/// A page and each of its appearances have independent resources. Never
/// retain this mapping in an image or session cache.
pub(crate) struct PageColors<'a> {
    spaces: Dict<'a>,
    gray: OnceCell<Option<Arc<Transform8BitExecutor>>>,
    rgb: OnceCell<Option<Arc<Transform8BitExecutor>>>,
}

impl<'a> PageColors<'a> {
    pub(crate) fn new(spaces: &Dict<'a>) -> Self {
        Self {
            spaces: spaces.clone(),
            gray: OnceCell::new(),
            rgb: OnceCell::new(),
        }
    }

    /// Inspect the source declaration without decoding an image or profile.
    pub(crate) fn needed(d: &Dict<'_>, spaces: &Dict<'_>) -> bool {
        let Some((space, device)) = source_space(d, spaces) else {
            return device_matte(d, spaces).is_some();
        };
        let mut entries = space.flex_iter();
        match entries.next::<Name<'_>>().as_deref() {
            Some(b"CalGray" | b"CalRGB") => true,
            Some(b"ICCBased") => {
                device.is_some()
                    || d.get::<Stream<'_>>(keys::SMASK)
                        .is_some_and(|s| s.dict().contains_key(keys::MATTE))
            }
            _ => false,
        }
    }
}

/// ISO 32000-1 §8.9.7. Only inline dictionaries end in ID, and
/// abbreviations are legal only there (Tables 93 and 94).
fn field<'a>(d: &Dict<'_>, key: &'a [u8], alias: &'a [u8]) -> &'a [u8] {
    if d.data().ends_with(b"ID") && d.contains_key(alias) {
        alias
    } else {
        key
    }
}

/// ISO 32000-1 §8.6.5.6. A device image uses the matching page
/// default. An explicit array already names the image's source space.
/// The number of components must agree before reading the plane.
fn source_space<'a>(image: &Dict<'a>, spaces: &Dict<'a>) -> Option<(Array<'a>, Option<usize>)> {
    let inline = image.data().ends_with(b"ID");
    match image.get::<Object<'_>>(field(image, keys::COLORSPACE, keys::CS))? {
        Object::Array(a) if !inline => Some((a, None)),
        Object::Name(n) => match (n.as_ref(), inline) {
            (b"DeviceGray", _) | (b"G", true) => Some((spaces.get(b"DefaultGray")?, Some(1))),
            (b"DeviceRGB", _) | (b"RGB", true) => Some((spaces.get(b"DefaultRGB")?, Some(3))),
            (b"DeviceCMYK" | b"CMYK", _) => None,
            (name, true) => Some((spaces.get(name)?, None)),
            _ => None,
        },
        _ => None,
    }
}

/// Plain device images ordinarily stay with the interpreter. Preblended
/// samples need the same edge treatment as calibrated colors when the two
/// planes use different filters. Never bypass a declared device default.
fn device_matte(image: &Dict<'_>, spaces: &Dict<'_>) -> Option<usize> {
    let mask = image.get::<Stream<'_>>(keys::SMASK)?;
    let mask = mask.dict();
    let smooth = |d: &Dict<'_>| d.get::<bool>(keys::INTERPOLATE).unwrap_or(false);
    if !mask.contains_key(keys::MATTE)
        || smooth(image) == smooth(mask)
        || image.get::<u8>(keys::BITS_PER_COMPONENT)? != 8
        || mask.get::<u8>(keys::BITS_PER_COMPONENT)? != 8
        || image.get::<u32>(keys::WIDTH)? != mask.get::<u32>(keys::WIDTH)?
        || image.get::<u32>(keys::HEIGHT)? != mask.get::<u32>(keys::HEIGHT)?
    {
        return None;
    }
    match image.get::<Name<'_>>(keys::COLORSPACE)?.as_ref() {
        b"DeviceGray" if !spaces.contains_key(b"DefaultGray") => Some(1),
        b"DeviceRGB" if !spaces.contains_key(b"DefaultRGB") => Some(3),
        _ => None,
    }
}

/// Both calibration and reusing the color of a prior image draw require
/// the same resource and transfer-function context.
pub(crate) fn changes_color_state(r: &Resources<'_>) -> bool {
    r.ext_g_states.keys().enumerate().any(|(i, k)| {
        i >= 64
            || r.ext_g_states.get::<Dict<'_>>(k.as_ref()).is_none_or(|d| {
                d.contains_key(b"TR") || d.contains_key(b"TR2") || d.contains_key(keys::FONT)
            })
    }) || r.fonts.keys().enumerate().any(|(i, k)| {
        i >= 64
            || r.fonts
                .get::<Dict<'_>>(k.as_ref())
                .is_none_or(|d| d.get::<Name<'_>>(keys::SUBTYPE).as_deref() == Some(b"Type3"))
    })
}

/// Raw samples bypass the interpreter's active transfer function. Opt in
/// only for simple pages where no such function can be installed. Forms,
/// Type 3 glyphs and patterns can each introduce a new resource scope.
pub(in crate::pdf_fast) fn for_page<'a>(page: &Page<'a>) -> Option<PageColors<'a>> {
    for_scope(page.resources(), || page.page_stream())
}

pub(super) fn for_scope<'a, 'b>(
    r: &Resources<'a>,
    content: impl FnOnce() -> Option<&'b [u8]>,
) -> Option<PageColors<'a>> {
    if !r.patterns.is_empty() {
        return None;
    }
    let mut found = !r.color_spaces.is_empty()
        && content().is_some_and(|data| memchr::memmem::find(data, b"BI").is_some());
    for (i, key) in r.x_objects.keys().enumerate() {
        if i >= 64 {
            return None;
        }
        let stream = r.x_objects.get::<Stream<'_>>(key.as_ref())?;
        let d = stream.dict();
        if d.get::<Name<'_>>(keys::SUBTYPE).as_deref() != Some(b"Image") {
            return None;
        }
        found |= PageColors::needed(d, &r.color_spaces);
    }
    if !found || changes_color_state(r) {
        return None;
    }
    Some(PageColors::new(&r.color_spaces))
}

fn numbers<const N: usize>(
    d: &Dict<'_>,
    key: &[u8],
    len: usize,
    mut values: [f64; N],
) -> Option<[f64; N]> {
    if d.contains_key(key) {
        let a = d.get::<Array<'_>>(key)?;
        let mut items = a.flex_iter();
        for v in &mut values[..len] {
            *v = items.next::<f64>()?;
            if !v.is_finite() {
                return None;
            }
        }
        if a.raw_iter().nth(len).is_some() {
            return None;
        }
    }
    Some(values)
}

/// ISO 32000-1 §7.3.8.2. A filter array has a parallel DecodeParms
/// array, including null entries for stages without parameters.
fn parameters(d: &Dict<'_>, filter: &[u8], count: usize) -> Option<Params> {
    let key = field(d, keys::DECODE_PARMS, keys::DP);
    let params = match d.get::<Object<'_>>(key) {
        None if !d.contains_key(key) => return Some(Params::default()),
        Some(Object::Null(_)) => return Some(Params::default()),
        Some(Object::Dict(p)) if count == 1 => p,
        Some(Object::Array(a)) if a.raw_iter().take(count + 1).count() == count => {
            let mut entries = a.flex_iter();
            if count == 2 && !matches!(entries.next::<Object<'_>>()?, Object::Null(_)) {
                return None;
            }
            match entries.next::<Object<'_>>()? {
                Object::Dict(p) => p,
                Object::Null(_) => return Some(Params::default()),
                _ => return None,
            }
        }
        _ => return None,
    };
    Params::read(filter, |key, default| {
        if !params.contains_key(key)
            || matches!(params.get::<Object<'_>>(key), Some(Object::Null(_)))
        {
            Some(default)
        } else {
            Some(params.get::<i32>(key)?.into())
        }
    })
}

/// Decode one lossless filter, optionally wrapped in ASCII. Bound each
/// intermediate stage separately. An encoded plane can be larger than the
/// samples (e.g. a short zlib stream or a single ASCIIHex pixel).
fn filtered(d: &Dict<'_>, raw: &[u8], limit: usize) -> Option<(Vec<u8>, usize)> {
    let inline = d.data().ends_with(b"ID");
    let filter = field(d, keys::FILTER, keys::F);
    let (first, second) = match d.get::<Object<'_>>(filter)? {
        Object::Name(n) => (n, None),
        Object::Array(a) => {
            let mut items = a.flex_iter();
            let first = items.next::<Name<'_>>()?;
            match a.raw_iter().take(3).count() {
                1 => (first, None),
                2 => (first, Some(items.next::<Name<'_>>()?)),
                _ => return None,
            }
        }
        _ => return None,
    };
    let name = |n: &Name<'_>| -> Option<&'static [u8]> {
        match (n.as_ref(), inline) {
            (b"ASCIIHexDecode", _) | (b"AHx", true) => Some(b"ASCIIHexDecode"),
            (b"ASCII85Decode", _) | (b"A85", true) => Some(b"ASCII85Decode"),
            (b"FlateDecode", _) | (b"Fl", true) => Some(b"FlateDecode"),
            (b"LZWDecode", _) | (b"LZW", true) => Some(b"LZWDecode"),
            (b"RunLengthDecode", _) | (b"RL", true) => Some(b"RunLengthDecode"),
            _ => None,
        }
    };
    if raw.len() > limit.saturating_mul(3).saturating_add(1024) {
        return None;
    }
    let first = name(&first)?;
    let Some(next) = second else {
        let params = parameters(d, first, 1)?;
        let limit = crate::pdf_fast::effective_flate_stream_limit(raw.len(), limit as u64);
        return decode(first, raw, limit as usize, params).ok();
    };
    if !matches!(first, b"ASCIIHexDecode" | b"ASCII85Decode") {
        return None;
    }
    let filter = name(&next)?;
    let params = parameters(d, filter, 2)?;
    // Allow for LZW's 12-bit codes as well as packet tags and padding.
    let max = limit.saturating_mul(2).saturating_add(1024);
    let (packed, used) = decode(first, raw, max, Params::default()).ok()?;
    let limit = crate::pdf_fast::effective_flate_stream_limit(packed.len(), limit as u64);
    Some((
        decode(filter, &packed, limit as usize, params).ok()?.0,
        used,
    ))
}

fn decoded(s: &Stream<'_>, limit: usize) -> Option<Vec<u8>> {
    let d = s.dict();
    if d.contains_key(keys::F) || d.contains_key(keys::DP) {
        return None;
    }
    let raw = s.raw_data();
    if d.contains_key(keys::FILTER) {
        Some(filtered(d, &raw, limit)?.0)
    } else {
        (raw.len() <= limit).then(|| raw.into_owned())
    }
}

/// Never trim bytes from the payload. Sample values may themselves be
/// PDF whitespace. Only the separator following the complete image is ignored.
fn inline_samples<'a>(s: &Stream<'a>, len: usize) -> Option<std::borrow::Cow<'a, [u8]>> {
    use std::borrow::Cow;
    let d = s.dict();
    let Cow::Borrowed(raw) = s.raw_data() else {
        return None;
    };
    let key = field(d, keys::FILTER, keys::F);
    let (samples, used) = if d.contains_key(key) {
        let (bytes, used) = filtered(d, raw, len.checked_mul(2)?)?;
        if bytes.len() != len {
            return None;
        }
        (Cow::Owned(bytes), used)
    } else {
        (Cow::Borrowed(raw.get(..len)?), len)
    };
    let tail = raw.get(used..)?;
    (!tail.is_empty() && tail.iter().all(|b| matches!(b, 0 | 9 | 10 | 12 | 13 | 32)))
        .then_some(samples)
}

/// The content parser treats BI through EI as one operation but returns
/// the location of BI. Verify its inferred end before splicing later paint.
/// Decline unknown lengths and ambiguous binary data.
pub(in crate::pdf_fast) fn inline_end(
    s: &Stream<'_>,
    spaces: &Dict<'_>,
    data: &[u8],
    budget: &mut usize,
) -> Option<usize> {
    let d = s.dict();
    let w = d.get::<usize>(field(d, keys::WIDTH, keys::W))?;
    let h = d.get::<usize>(field(d, keys::HEIGHT, keys::H))?;
    let bpc = d.get::<usize>(field(d, keys::BITS_PER_COMPONENT, keys::BPC));
    let bits = if d
        .get::<bool>(field(d, keys::IMAGE_MASK, keys::IM))
        .unwrap_or(false)
    {
        (bpc.unwrap_or(1) == 1).then_some(1)?
    } else {
        let name = d.get::<Name<'_>>(field(d, keys::COLORSPACE, keys::CS))?;
        let n = match name.as_ref() {
            b"G" | b"DeviceGray" => 1,
            b"RGB" | b"DeviceRGB" => 3,
            b"CMYK" | b"DeviceCMYK" => 4,
            name => {
                let a = spaces.get::<Array<'_>>(name)?;
                let mut it = a.flex_iter();
                match it.next::<Name<'_>>()?.as_ref() {
                    b"CalGray" => 1,
                    b"CalRGB" | b"Lab" => 3,
                    b"ICCBased" => it.next::<Stream<'_>>()?.dict().get::<usize>(keys::N)?,
                    _ => return None,
                }
            }
        };
        if !matches!(n, 1 | 3 | 4) || !matches!(bpc?, 1 | 2 | 4 | 8 | 16) {
            return None;
        }
        n * bpc?
    };
    let len = w.checked_mul(bits)?.div_ceil(8).checked_mul(h)?;
    if len == 0 {
        return None;
    }
    *budget = budget.checked_sub(len)?;
    inline_samples(s, len)?;
    let raw = s.raw_data();
    let start = (raw.as_ptr() as usize).checked_sub(data.as_ptr() as usize)?;
    let end = start.checked_add(raw.len())?;
    data.get(end..)?.starts_with(b"EI").then_some(end + 2)
}

fn plane(s: &Stream<'_>, w: u32, h: u32, n: usize) -> Option<Vec<u8>> {
    let d = s.dict();
    if [
        keys::CS,
        keys::W,
        keys::H,
        keys::BPC,
        keys::D,
        keys::I,
        keys::IM,
        keys::MASK,
        keys::SMASK_IN_DATA,
    ]
    .iter()
    .any(|k| d.contains_key(k))
        || d.get::<bool>(keys::IMAGE_MASK).unwrap_or(false)
        || d.get::<u8>(keys::BITS_PER_COMPONENT)? != 8
        || d.get::<u32>(keys::WIDTH)? != w
        || d.get::<u32>(keys::HEIGHT)? != h
    {
        return None;
    }
    let len = w as usize * h as usize * n;
    // At most one PNG predictor byte per byte of samples.
    let data = decoded(s, len * 2)?;
    (data.len() == len).then_some(data)
}

/// Table 145 permits independent sample grids unless a matte requires
/// one opacity value per original pixel. DeviceGray in the mask encodes
/// opacity and is never replaced by the page's default color space.
fn mask(s: &Stream<'_>, color: (u32, u32), budget: &mut usize) -> Option<(LumaData, [f64; 2])> {
    let d = s.dict();
    if d.get::<Name<'_>>(keys::COLORSPACE)?.as_ref() != b"DeviceGray" || d.contains_key(keys::SMASK)
    {
        return None;
    }
    let width = d.get::<u32>(keys::WIDTH)?;
    let height = d.get::<u32>(keys::HEIGHT)?;
    let interpolate = d.get::<bool>(keys::INTERPOLATE).unwrap_or(false);
    let matte = d.contains_key(keys::MATTE);
    if (width, height) != color {
        if matte {
            return None;
        }
        let work = super::coverage::pair_size(color, (width, height))?;
        // A same-sized alpha plane was already included in the RGBA budget.
        let charged = color.0 as usize * color.1 as usize;
        *budget = budget.checked_sub(work - charged)?;
    }
    let decode = numbers(d, keys::DECODE, 2, [0., 1.])?;
    let mut data = plane(s, width, height, 1)?;
    if !matte && decode != [0., 1.] {
        for v in &mut data {
            *v = (sample(*v, decode[0], decode[1]) * 255.).round() as u8;
        }
    }
    Some((
        LumaData {
            data,
            width,
            height,
            interpolate,
            scale_factors: (1., 1.),
        },
        decode,
    ))
}

/// Explicit ICC conversions stay with the interpreter unless a matte
/// needs to be removed. A device default needs its profile here too.
fn profile(space: &Array<'_>, budget: &mut usize) -> Option<(usize, Arc<Transform8BitExecutor>)> {
    let mut items = space.flex_iter();
    if items.next::<Name<'_>>()?.as_ref() != b"ICCBased" {
        return None;
    }
    let s = items.next::<Stream<'_>>()?;
    let d = s.dict();
    let n = d.get::<usize>(keys::N)?;
    if !matches!(n, 1 | 3) || d.contains_key(keys::DP) || d.contains_key(keys::DECODE_PARMS) {
        return None;
    }
    let unit = [0., 1., 0., 1., 0., 1.];
    if numbers(d, keys::RANGE, 2 * n, unit)? != unit {
        return None;
    }
    *budget = budget.checked_sub(4 << 20)?;
    let profile = ColorProfile::new_from_slice(&decoded(&s, 4 << 20)?).ok()?;
    let layout = match (n, profile.color_space) {
        (1, DataColorSpace::Gray) => Layout::Gray,
        (3, DataColorSpace::Rgb) => Layout::Rgb,
        _ => return None,
    };
    let transform = profile
        .create_transform_8bit(
            layout,
            &ColorProfile::new_srgb(),
            Layout::Rgb,
            Default::default(),
        )
        .ok()?;
    Some((n, transform))
}

fn sample(v: u8, lo: f64, hi: f64) -> f64 {
    (lo + f64::from(v) * (hi - lo) / 255.).clamp(0., 1.)
}

/// With zero opacity, §11.6.5.3's preblending equation leaves the original
/// color undefined. When only one plane is interpolated a transparent
/// sample can affect a visible edge. Extend the neighboring straight colors
/// over the bilinear footprint, weighted by opacity. Newly filled samples
/// have zero weight, so this works in place without propagating colors.
fn fill_matte_edges(data: &mut [u8], channels: usize, mask: &LumaData) {
    let (w, h) = (mask.width as usize, mask.height as usize);
    for (i, &a) in mask.data.iter().enumerate() {
        if a != 0 {
            continue;
        }
        let (x, y) = (i % w, i / w);
        let mut sum = [0u32; 3];
        let mut total = 0;
        for row in y.saturating_sub(1)..(y + 2).min(h) {
            for col in x.saturating_sub(1)..(x + 2).min(w) {
                let j = row * w + col;
                let weight = u32::from(mask.data[j]);
                if weight != 0 {
                    total += weight;
                    for c in 0..channels {
                        sum[c] += weight * u32::from(data[channels * j + c]);
                    }
                }
            }
        }
        if let Some(weight) = std::num::NonZeroU32::new(total) {
            for c in 0..channels {
                data[channels * i + c] = ((sum[c] + total / 2) / weight) as u8;
            }
        }
    }
}

pub(super) fn convert(
    s: &Stream<'_>,
    colors: &PageColors<'_>,
    budget: &mut usize,
) -> Option<Samples> {
    let d = s.dict();
    let source = source_space(d, &colors.spaces);
    let cal = source
        .as_ref()
        .and_then(|(space, _)| Calibration::new(space));
    let soft = d.get::<Stream<'_>>(keys::SMASK);
    if soft.is_none() && d.contains_key(keys::SMASK) {
        return None;
    }
    let matte = soft
        .as_ref()
        .map(Stream::dict)
        .filter(|m| m.contains_key(keys::MATTE));
    let w = d.get::<u32>(field(d, keys::WIDTH, keys::W))?;
    let h = d.get::<u32>(field(d, keys::HEIGHT, keys::H))?;
    let pixels = (w as usize).checked_mul(h as usize)?;
    if pixels == 0 || pixels > (16 << 20) {
        return None;
    }
    let (n, icc) = match (&cal, source) {
        (Some(c), Some((_, device))) => {
            let n = c.components();
            if device.is_some_and(|count| count != n) {
                return None;
            }
            (n, None)
        }
        (None, Some((space, Some(n)))) => {
            // A tiled scan can use the same profile for hundreds of
            // images. Validate, charge and build this transform once.
            let cached = if n == 1 { &colors.gray } else { &colors.rgb };
            let transform = cached
                .get_or_init(|| {
                    let (channels, t) = profile(&space, budget)?;
                    (channels == n).then_some(t)
                })
                .clone()?;
            (n, Some(transform))
        }
        (None, Some((space, None))) if matte.is_some() => {
            let (n, p) = profile(&space, budget)?;
            (n, Some(p))
        }
        (None, None) => (device_matte(d, &colors.spaces)?, None),
        _ => return None,
    };
    *budget = budget.checked_sub(pixels * 4)?;
    let decode = numbers(
        d,
        field(d, keys::DECODE, keys::D),
        n * 2,
        [0., 1., 0., 1., 0., 1.],
    )?;
    let bg = if let Some(m) = matte {
        numbers(m, keys::MATTE, n, [0.; 3])?
    } else {
        [0.; 3]
    };
    let interpolate = d
        .get::<bool>(field(d, keys::INTERPOLATE, keys::I))
        .unwrap_or(false);
    let mut data = if d.data().ends_with(b"ID") {
        if d.get::<u8>(field(d, keys::BITS_PER_COMPONENT, keys::BPC))? != 8
            || soft.is_some()
            || d.contains_key(keys::MASK)
        {
            return None;
        }
        inline_samples(s, pixels * n)?.into_owned()
    } else {
        plane(s, w, h, n)?
    };
    let mut alpha = match soft {
        Some(ref s) => Some(mask(s, (w, h), budget)?),
        None => None,
    };
    let mut gray = [None; 256];
    for (i, pixel) in data.chunks_exact_mut(n).enumerate() {
        let opacity = if let (Some(_), Some((plane, [lo, hi]))) = (matte, &mut alpha) {
            let a = sample(plane.data[i], *lo, *hi);
            plane.data[i] = (a * 255.).round() as u8;
            a
        } else {
            1.
        };
        if opacity == 0. {
            continue;
        }
        // CalGray has at most 256 distinct inputs unless preblended.
        if n == 1 && matte.is_none() && cal.is_some() {
            let entry = &mut gray[usize::from(pixel[0])];
            if let Some(v) = *entry {
                pixel[0] = v;
            } else {
                let value = sample(pixel[0], decode[0], decode[1]);
                pixel[0] = (cal.as_ref()?.srgb(&[value])?[0] * 255.).round() as u8;
                *entry = Some(pixel[0]);
            }
            continue;
        }
        let mut values = [0.; 3];
        for (c, &v) in pixel.iter().enumerate() {
            let decoded = sample(v, decode[2 * c], decode[2 * c + 1]);
            values[c] = (bg[c] + (decoded - bg[c]) / opacity).clamp(0., 1.);
        }
        let rgb = match &cal {
            Some(c) => c.srgb(&values)?,
            None => values.map(|v| v as f32),
        };
        for (v, value) in pixel.iter_mut().zip(rgb) {
            *v = (value * 255.).round() as u8;
        }
    }
    let luma = |data| LumaData {
        data,
        width: w,
        height: h,
        interpolate,
        scale_factors: (1., 1.),
    };
    let channels = if let Some(transform) = icc {
        let mut rgb = vec![0; pixels * 3];
        transform.transform(&data, &mut rgb).ok()?;
        data = rgb;
        3
    } else {
        n
    };
    if let (Some(_), Some((mask, _))) = (matte, &alpha) {
        if mask.interpolate != interpolate {
            super::coverage::pair_size((w, h), (mask.width, mask.height))?;
            fill_matte_edges(&mut data, channels, mask);
        }
    }
    let image = if channels == 1 {
        ImageData::Luma(luma(data))
    } else {
        ImageData::Rgb(RgbData {
            data,
            width: w,
            height: h,
            interpolate,
            scale_factors: (1., 1.),
        })
    };
    Some(Samples::Raster(image, alpha.map(|(plane, _)| plane)))
}

#[cfg(test)]
mod tests {
    use crate::pdf_fast::{
        test_pdf::{page, stream},
        FastPdf,
    };
    use std::io::Write;

    // D50-adapted sRGB primaries, with deliberately unequal channel gammas.
    const D50: &str = "[/CalRGB << /WhitePoint [.96422 1 .82521] /Gamma [1 1.4 2.2] \
        /Matrix [.4360747 .2225045 .0139322 .3850649 .7168786 .0971045 .1430804 .0606169 .7141733] >>]";
    const GRAY: &str = "[/CalGray << /WhitePoint [.95047 1 1.08883] /Gamma 1 >>]";

    fn image_pdf(entries: &str, bytes: &[u8], extra: &[String], resources: &str) -> Vec<u8> {
        let mut objects = vec![stream(
            &format!(
                "/Subtype /Image /Width 2 /Height 1 /BitsPerComponent 8 /ColorSpace {entries}"
            ),
            &"~".repeat(bytes.len()),
        )];
        objects.extend_from_slice(extra);
        let mut pdf = page(
            &format!("/XObject << /Pic 5 0 R >> {resources}"),
            "q 100 0 0 100 0 0 cm /Pic Do Q",
            &objects,
        );
        let pos = pdf.iter().position(|&v| v == b'~').unwrap();
        pdf[pos..pos + bytes.len()].copy_from_slice(bytes);
        pdf
    }

    fn check(pdf: Vec<u8>, pixels: [[u8; 3]; 2]) {
        let doc = FastPdf::open(pdf).unwrap();
        for size in [100, 500] {
            let raster = doc.render_fit(0, size).unwrap();
            let n = size as usize;
            for (i, target) in pixels.iter().enumerate() {
                let start = (n / 2 * n + (2 * i + 1) * n / 4) * 4;
                let rgb = &raster.rgba[start..start + 3];
                assert!(
                    rgb.iter().zip(target).all(|(x, y)| x.abs_diff(*y) <= 1),
                    "swatch {i}: {rgb:?} vs {target:?} at {size}"
                );
            }
        }
    }

    #[test]
    fn calibrated_predictors_precede_decode_and_white_adaptation() {
        for predictor in [2, 15] {
            let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), Default::default());
            if predictor == 15 {
                encoder.write_all(&[1]).unwrap(); // PNG Sub
            }
            // After prediction and Decode the samples are [0,240,0] and [128;3].
            encoder.write_all(&[255, 240, 255, 128, 144, 128]).unwrap();
            let bytes = encoder.finish().unwrap();
            let entries = format!(
                "{D50} /Filter /FlateDecode /DecodeParms \
                << /Predictor {predictor} /Colors 3 /Columns 2 >> /Decode [1 0 0 1 1 0]"
            );
            check(
                image_pdf(&entries, &bytes, &[], ""),
                [[0, 246, 0], [188, 166, 129]],
            );
        }
    }

    #[test]
    fn calibrated_samples_are_independent_of_ascii_wrapping() {
        // Both pixels have linear-light values 64/255 and 128/255.
        // The last sample uses PNG Sub before compression.
        for (filters, payload) in [
            ("/ASCIIHexDecode", " 4 080>"),
            ("[/ASCIIHexDecode /RunLengthDecode]", "01408080>"),
            ("[/ASCIIHexDecode /LZWDecode]", "8010101010>"),
            (
                "[/ASCIIHexDecode /LZWDecode] /DecodeParms [null << /EarlyChange 0 /Predictor 15 /Columns 2 >>]",
                "800048040808>",
            ),
            ("[/ASCII85Decode]", "5_&~>"),
            ("[/ASCIIHexDecode /FlateDecode]", "789c73680000010200c1>"),
            (
                "[/ASCII85Decode /FlateDecode] /DecodeParms [null << /Predictor 15 /Columns 2 >>]",
                "Gar8cDu]k<`W1S~>",
            ),
        ] {
            check(
                image_pdf(
                    &format!("{GRAY} /Filter {filters}"),
                    payload.as_bytes(),
                    &[],
                    "",
                ),
                [[137; 3], [188; 3]],
            );
        }
    }

    #[test]
    fn device_images_follow_the_page_default_after_applying_decode() {
        let resources = format!("/ColorSpace << /DefaultGray {GRAY} /DefaultRGB {D50} >>");
        check(
            image_pdf("/DeviceGray /Decode [0 .25]", &[1, 255], &[], &resources),
            [[3; 3], [137; 3]],
        );
        check(
            image_pdf(
                "/DeviceRGB /Decode [1 0 0 1 1 0]",
                &[255, 240, 255, 127, 128, 127],
                &[],
                &resources,
            ),
            [[0, 246, 0], [188, 166, 129]],
        );
        // Only the image colour samples are remapped. A soft mask still
        // stores opacity. The matte is in the original component space.
        let mask = stream(
            "/Subtype /Image /Width 2 /Height 1 /BitsPerComponent 8 \
            /ColorSpace /DeviceGray /Decode [1 0] /Matte [1]",
            "\x7f\x7f",
        );
        check(
            image_pdf("/DeviceGray /SMask 6 0 R", &[127, 159], &[mask], &resources),
            [[127; 3], [196; 3]],
        );
    }

    #[test]
    fn a_page_image_and_its_stamp_may_have_different_device_defaults() {
        let calibrated = format!("/ColorSpace << /DefaultGray {GRAY} >>");
        for (paper, stamp, expected) in [
            (calibrated.as_str(), "", [[137; 3], [64; 3]]),
            ("", calibrated.as_str(), [[64; 3], [137; 3]]),
            (calibrated.as_str(), calibrated.as_str(), [[137; 3]; 2]),
        ] {
            let pdf = crate::pdf_fast::test_pdf::document(&[
                "<< /Type /Catalog /Pages 2 0 R >>".into(),
                "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
                format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] \
                    /Contents 4 0 R /Annots [6 0 R] /Resources << /XObject << /Pic 5 0 R >> \
                    {paper} >> >>"),
                stream("", "q 50 0 0 100 0 0 cm /Pic Do Q"),
                stream("/Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceGray", "\x40"),
                "<< /Type /Annot /Subtype /Stamp /Rect [50 0 100 100] /AP << /N 7 0 R >> >>".into(),
                stream(&format!("/Type /XObject /Subtype /Form /BBox [0 0 1 1] \
                    /Resources << /XObject << /Pic 5 0 R >> {stamp} >>"), "/Pic Do"),
            ]);
            check(pdf, expected);
        }
    }

    #[test]
    fn a_soft_mask_samples_its_own_grid_after_color_calibration() {
        // Four independent opacity samples over two linear gray pixels.
        let resources = format!("/ColorSpace << /DefaultGray {GRAY} >>");
        let mask = stream(
            "/Subtype /Image /Width 4 /Height 1 /BitsPerComponent 8 \
            /ColorSpace /DeviceGray /Decode [1 0]",
            "\0\0\x7f\x7f",
        );
        let pdf = image_pdf("/DeviceGray /SMask 6 0 R", &[64, 64], &[mask], &resources);
        let doc = FastPdf::open(pdf.clone()).unwrap();
        let thumbnail = doc.render_fit(0, 1).unwrap();
        assert!(thumbnail.rgba[0].abs_diff(167) <= 1, "{:?}", thumbnail.rgba);
        check(pdf, [[137; 3], [196; 3]]);
    }

    #[test]
    fn a_mask_does_not_change_calibration_of_nearby_vector_art() {
        let image = stream(
            "/Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
            /BitsPerComponent 8 /SMask 6 0 R",
            "\x7f",
        );
        let mask = stream(
            "/Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
            /BitsPerComponent 8 /Filter /ASCIIHexDecode",
            "ff>",
        );
        for (paint, states, stroke) in [
            ("B", "", ""),
            (
                "f",
                "/ExtGState << /Fade << /CA .5 >> >>",
                "/Fade gs 0 1 m 100 1 l S",
            ),
        ] {
            let data = page(
                &format!(
                    "/ColorSpace << /DefaultGray {GRAY} >> /XObject << /Pic 5 0 R >> {states}"
                ),
                &format!(".498 g 0 0 50 100 re {paint} q 50 0 0 100 50 0 cm /Pic Do Q {stroke}"),
                &[image.clone(), mask.clone()],
            );
            check(data, [[187; 3]; 2]);
        }
    }

    #[test]
    fn inline_samples_use_page_resources_and_preserve_data_whitespace() {
        let resources =
            format!("/ColorSpace << /DefaultGray {GRAY} /Gray {GRAY} /DefaultRGB {D50} >>");
        for cs in ["/CS /G", "/ColorSpace /DeviceGray", "/CS /Gray"] {
            check(
                page(
                    &resources,
                    &format!(
                        "100 0 0 100 0 0 cm BI /W 2 /H 1 {cs} /BPC 8 /D [0 .5] ID \x20\x40 EI"
                    ),
                    &[],
                ),
                [[71; 3], [99; 3]],
            );
        }
        check(
            page(
                &resources,
                "100 0 0 100 0 0 cm BI /Width 2 /Height 1 /CS /RGB /BitsPerComponent 8 \
                 /Decode [1 0 0 1 1 0] ID \x7f\x7f\x7f\x40\x40\x40 EI",
                &[],
            ),
            [[188, 165, 129], [224, 106, 192]],
        );
    }

    #[test]
    fn flate_inline_image_and_following_vector_paint_use_the_same_default() {
        let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), Default::default());
        encoder.write_all(&[64]).unwrap();
        let payload = encoder.finish().unwrap();
        let mut pdf = page(
            &format!("/ColorSpace << /DefaultGray {GRAY} >>"),
            &format!(
                "100 0 0 100 0 0 cm BI /W 1 /H 1 /BPC 8 /CS /G /F /Fl ID {} EI \
                     .25 g 0 0 .5 1 re f",
                "~".repeat(payload.len())
            ),
            &[],
        );
        let start = pdf.iter().position(|&b| b == b'~').unwrap();
        pdf[start..start + payload.len()].copy_from_slice(&payload);
        check(pdf, [[137; 3], [137; 3]]);
    }

    #[test]
    fn abbreviated_ascii_filters_end_before_the_next_paint_operation() {
        let resources = format!("/ColorSpace << /DefaultGray {GRAY} >>");
        for (filter, payload) in [
            ("/AHx", "40 8>"),
            ("[/AHx /RL]", "01408080>"),
            ("[/AHx /LZW]", "8010101010>"),
            (
                "[/AHx /LZW] /DP [null << /Predictor 15 /Columns 2 >>]",
                "800048040808>",
            ),
            ("/A85", "5_&~>"),
            ("[/AHx /Fl]", "789c73680000010200c1>"),
            (
                "[/A85 /Fl] /DP [null << /Predictor 15 /Columns 2 >>]",
                "Gar8cDu]k<`W1S~>",
            ),
        ] {
            let data = page(
                &resources,
                &format!(
                    "100 0 0 100 0 0 cm BI /W 2 /H 1 /CS /G /BPC 8 /F {filter} ID {payload} EI \
                    .5 g .5 0 .5 1 re f"
                ),
                &[],
            );
            check(data, [[137; 3], [188; 3]]);
        }
    }

    #[test]
    fn inline_stencil_and_subsequent_vector_paint_both_use_the_default() {
        check(
            page(
                &format!("/ColorSpace << /DefaultGray {GRAY} >>"),
                ".5 g 100 0 0 100 0 0 cm BI /W 2 /H 1 /IM true /D [1 0] ID \x40 EI \
                 .25 g 0 0 .5 1 re f",
                &[],
            ),
            [[137; 3], [188; 3]],
        );
    }

    #[test]
    fn a_shared_image_uses_each_pages_own_colour_space() {
        use crate::pdf_fast::{test_pdf::document, FastSessionCache};
        let mut pdf = document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 /MediaBox [0 0 100 100] >>".into(),
            "<< /Type /Page /Parent 2 0 R /Resources << /XObject << /Pic 6 0 R >> \
               /ColorSpace << /DefaultGray 7 0 R >> >> /Contents 5 0 R >>"
                .into(),
            "<< /Type /Page /Parent 2 0 R /Resources << /XObject << /Pic 6 0 R >> >> \
               /Contents 5 0 R >>"
                .into(),
            stream("", ".5 g 0 0 50 100 re f q 50 0 0 100 50 0 cm /Pic Do Q"),
            stream(
                "/Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceGray",
                "~",
            ),
            GRAY.into(),
        ]);
        let at = pdf.iter().position(|&b| b == b'~').unwrap();
        pdf[at] = 128;
        let doc = FastPdf::open(pdf).unwrap();
        let mut cache = FastSessionCache::new();
        for (index, v) in [(0, 188u8), (1, 128), (0, 188)] {
            let r = doc.render_fit_with_session(index, 100, &mut cache).unwrap();
            for x in [25, 75] {
                let got = r.rgba[(50 * 100 + x) * 4];
                assert!(got.abs_diff(v) <= 1, "page {index}, {x}: {got} vs {v}");
            }
        }
    }

    #[test]
    fn a_stencil_uses_calibrated_fill_and_preserves_its_own_decode() {
        let resources =
            format!("/ColorSpace << /DefaultGray {GRAY} >> /XObject << /Stencil 5 0 R >>");
        let mask = stream(
            "/Subtype /Image /ImageMask true /Width 2 /Height 1 \
            /BitsPerComponent 1 /Decode [1 0]",
            "\x40",
        );
        check(
            page(&resources, ".5 g 100 0 0 100 0 0 cm /Stencil Do", &[mask]),
            [[255; 3], [188; 3]],
        );
    }

    #[test]
    fn defaults_leave_explicit_calibration_and_mismatched_channels_alone() {
        let resources = format!("/ColorSpace << /DefaultGray {D50} /DefaultRGB {GRAY} >>");
        check(
            image_pdf("/DeviceRGB", &[1, 2, 3, 4, 5, 6], &[], &resources),
            [[1, 2, 3], [4, 5, 6]],
        );
        let gray = "/ColorSpace << /DefaultGray [/CalGray << /WhitePoint [.95047 1 1.08883] \
                    /Gamma 2.2 >>] >>";
        check(
            image_pdf(GRAY, &[128, 255], &[], gray),
            [[188; 3], [255; 3]],
        );
    }

    #[test]
    fn one_image_can_be_painted_by_two_forms_with_different_defaults() {
        let image = stream(
            "/Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceGray",
            "\x40",
        );
        let form = |space: &str| {
            stream(
                &format!(
                    "/Type /XObject /Subtype /Form /BBox [0 0 50 100] /Resources << \
                /XObject << /Pic 5 0 R >> /ColorSpace << /DefaultGray {space} >> >>"
                ),
                "q 50 0 0 100 0 0 cm /Pic Do Q",
            )
        };
        let gamma2 = GRAY.replace("/Gamma 1", "/Gamma 2");
        let pdf = page(
            "/XObject << /L 6 0 R /R 7 0 R >>",
            "/L Do 1 0 0 1 50 0 cm /R Do",
            &[image, form(GRAY), form(&gamma2)],
        );
        check(pdf, [[137; 3], [71; 3]]);
    }

    #[test]
    fn calibrate_images_and_paths_under_a_blend_or_shading() {
        let resources = format!(
            "/XObject << /Pic 5 0 R >> /ColorSpace << /DefaultGray {GRAY} >> \
            /ExtGState << /Multiply << /BM /Multiply >> >> \
            /Shading << /Gradient << /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 100 0] \
              /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >> >> >>"
        );
        let image = stream(
            "/Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceGray",
            "\x40",
        );
        for prefix in ["q 0 0 100 12 re W n /Gradient sh Q", "/Multiply gs"] {
            let content = format!("{prefix} q 50 0 0 100 0 0 cm /Pic Do Q .25 g 50 0 50 100 re f");
            check(
                page(&resources, &content, std::slice::from_ref(&image)),
                [[137; 3]; 2],
            );
        }
    }

    #[test]
    fn gray_icc_default_is_charged_only_once_for_a_tiled_image() {
        let icc = moxcms::ColorProfile::new_gray_with_gamma(1.)
            .encode()
            .unwrap();
        let profile = stream("/N 1 /Alternate /DeviceGray", &"!".repeat(icc.len()));
        let image = stream(
            "/Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
                           /ColorSpace /DeviceGray",
            "\x40",
        );
        let content = (0..50)
            .map(|i| format!("q 2 0 0 100 {} 0 cm /Pic Do Q ", 2 * i))
            .collect::<String>();
        let mut pdf = page(
            "/XObject << /Pic 5 0 R >> /ColorSpace << /DefaultGray [/ICCBased 6 0 R] >>",
            &content,
            &[image, profile],
        );
        let at = pdf.iter().position(|&b| b == b'!').unwrap();
        pdf[at..at + icc.len()].copy_from_slice(&icc);
        check(pdf, [[137; 3], [137; 3]]);
    }

    #[test]
    fn linear_gray_decode_retains_precision_before_display_conversion() {
        let entries = format!("{GRAY} /Decode [0 .25]");
        check(image_pdf(&entries, &[1, 255], &[], ""), [[3; 3], [137; 3]]);
    }

    #[test]
    fn transfer_functions_and_complex_scopes_stay_with_the_interpreter() {
        for resources in [
            "/ExtGState << /State << /TR /Identity >> >>",
            "/ExtGState << /State << /TR2 /Default >> >>",
            "/Font << /F << /Subtype /Type3 >> >>",
            "/Pattern << /Pat << /PatternType 2 >> >>",
        ] {
            let pdf = image_pdf(GRAY, &[10, 20], &[], resources);
            let doc = FastPdf::open(pdf).unwrap();
            assert!(
                super::for_page(&doc.pdf().pages()[0]).is_none()
                    && super::super::tiles::Tiles::for_page(&doc.pdf().pages()[0]).is_none(),
                "{resources}"
            );
        }
        let doc = FastPdf::open(image_pdf(
            GRAY,
            &[10, 20],
            &[],
            "/ExtGState << /State << /ca .5 >> >>",
        ))
        .unwrap();
        assert!(super::for_page(&doc.pdf().pages()[0]).is_some());
    }

    #[test]
    fn soft_masks_keep_their_own_sampling_rule_and_grid() {
        let mask = stream(
            "/Subtype /Image /Width 3 /Height 1 /BitsPerComponent 8 \
            /ColorSpace /DeviceGray /Interpolate true /Decode [1 0]",
            "ABC",
        );
        let doc = FastPdf::open(image_pdf(
            &format!("{GRAY} /SMask 6 0 R"),
            &[0, 255],
            &[mask],
            "",
        ))
        .unwrap();
        let page = &doc.pdf().pages()[0];
        let colors = super::for_page(page).unwrap();
        let pic = page
            .resources()
            .x_objects
            .get::<super::Stream<'_>>(b"Pic")
            .unwrap();
        let mut budget = 9;
        let Some(super::Samples::Raster(image, Some(mask))) =
            super::convert(&pic, &colors, &mut budget)
        else {
            panic!("expected calibrated image and independent soft mask");
        };
        assert!(!image.interpolate());
        assert!(mask.interpolate);
        assert_eq!((image.width(), mask.width), (2, 3));
        assert_eq!(&mask.data, &[190, 189, 188]);
        assert_eq!(budget, 0);
    }

    #[test]
    fn unsupported_masks_profiles_and_decode_arrays_do_not_drop_the_original_image() {
        let eligible = |entry: &str, extra: &[String], mut budget: usize| {
            let doc = FastPdf::open(image_pdf(entry, &[0, 255], extra, "")).unwrap();
            let objects = &doc.pdf().pages()[0].resources().x_objects;
            let s = objects.get::<super::Stream<'_>>(b"Pic").unwrap();
            let colors = super::PageColors::new(&doc.pdf().pages()[0].resources().color_spaces);
            super::convert(&s, &colors, &mut budget).is_some()
        };
        assert!(eligible(GRAY, &[], 8));
        assert!(!eligible(GRAY, &[], 7));
        for bad in [
            "/Mask [0 0]",
            "/Decode [0]",
            "/Decode [0 1 0 1]",
            "/SMask 12 0 R",
            "/Filter /DCTDecode",
        ] {
            assert!(!eligible(&format!("{GRAY} {bad}"), &[], 1 << 20), "{bad}");
        }
        let mask = stream("/Subtype /Image /Width 2 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceGray /Matte [0]", "XY");
        let profile = stream("/N 1 /Alternate /DeviceGray", "bad profile");
        assert!(!eligible(
            "[/ICCBased 7 0 R] /SMask 6 0 R",
            &[mask, profile],
            8 << 20
        ));
    }

    #[test]
    fn matte_edge_color_uses_only_visible_neighbors_and_their_opacity() {
        let mask = super::LumaData {
            width: 3,
            height: 2,
            data: vec![255, 0, 85, 0, 0, 0],
            interpolate: true,
            scale_factors: (1., 1.),
        };
        let mut colors = [
            [255, 0, 0],
            [255; 3],
            [0, 0, 255],
            [255; 3],
            [255; 3],
            [255; 3],
        ];
        super::fill_matte_edges(colors.as_flattened_mut(), 3, &mask);
        let row = [[255, 0, 0], [191, 0, 64], [0, 0, 255]];
        assert_eq!(colors[..3], row);
        assert_eq!(colors[3..], row);
    }

    #[test]
    fn independent_sampling_never_paints_the_matte_at_a_transparent_edge() {
        // Solid black fading to zero opacity, preblended with white.
        for (space, n) in [(GRAY, 1), (D50, 3), ("/DeviceGray", 1), ("/DeviceRGB", 3)] {
            for smooth_mask in [false, true] {
                let matte = if n == 1 { "1" } else { "1 1 1" };
                let mask = stream(
                    &format!(
                        "/Subtype /Image /Width 2 /Height 1 /BitsPerComponent 8 \
                         /ColorSpace /DeviceGray /Decode [1 0] /Filter /ASCIIHexDecode \
                         /Matte [{matte}] /Interpolate {smooth_mask}"
                    ),
                    "00FF>",
                );
                let mut samples = vec![0; n * 2];
                samples[n..].fill(255);
                let pdf = image_pdf(
                    &format!("{space} /SMask 6 0 R /Interpolate {}", !smooth_mask),
                    &samples,
                    &[mask],
                    "",
                );
                let raster = FastPdf::open(pdf).unwrap().render_fit(0, 8).unwrap();
                let expected = if smooth_mask {
                    [0, 0, 32, 96, 159, 223, 255, 255]
                } else {
                    [0, 0, 0, 0, 255, 255, 255, 255]
                };
                for (pixel, want) in raster.rgba.chunks_exact(4).zip(expected) {
                    assert!(
                        pixel[..3].iter().all(|v| v.abs_diff(want) <= 1),
                        "{space}, smooth mask {smooth_mask}: {pixel:?} vs {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn unblend_the_matte_before_colour_conversion() {
        // Opacity 128/255 over white. Recover zero and 1/4 in linear
        // source space, then convert to sRGB and composite over white.
        let mask = stream(
            "/Subtype /Image /Width 2 /Height 1 /BitsPerComponent 8 \
            /ColorSpace /DeviceGray /Decode [1 0] /Matte [1]",
            "\x7f\x7f",
        );
        let expected = [[127; 3], [196; 3]];
        let entries = format!("{GRAY} /SMask 6 0 R");
        check(
            image_pdf(&entries, &[127, 159], std::slice::from_ref(&mask), ""),
            expected,
        );
        let icc = moxcms::ColorProfile::new_gray_with_gamma(1.)
            .encode()
            .unwrap();
        let profile = stream("/N 1 /Alternate /DeviceGray", &"!".repeat(icc.len()));
        let mut pdf = image_pdf(
            "[/ICCBased 7 0 R] /SMask 6 0 R",
            &[127, 159],
            &[mask, profile],
            "",
        );
        let pos = pdf.iter().position(|&v| v == b'!').unwrap();
        pdf[pos..pos + icc.len()].copy_from_slice(&icc);
        check(pdf, expected);
    }
}
