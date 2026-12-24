//! Integrate colour and soft-mask coverage over the same source pixels.
//! This preserves the PDF's original colour space and compositing context.

use super::super::{next_reference, ImageScan, PdfSource};
use super::*;
use std::cell::RefCell;

impl StreamingPdf {
    /// Only pair co-sited, single-use images already selected for streaming.
    /// In particular, changing a shared mask's Decode or Matte here could
    /// change another image outside the scanned content (e.g. a pattern).
    pub(in crate::pdf_stream) fn sample_soft_masks<'a>(
        &mut self,
        scan: &ImageScan,
        page: &[u8],
        resources: impl Iterator<Item = (u32, Option<HugeFlateImageSpec>, &'a [u8])> + Clone,
        reserve: &mut impl FnMut(HugeFlateImageSpec, u32, u32) -> Result<()>,
    ) -> Result<HashMap<u32, Vec<u8>>> {
        let mut result = HashMap::new();
        let mut masks = HashMap::new();
        let mut images = HashMap::new();
        for (id, spec, body) in resources.clone() {
            let (Some(spec), Some(&(w, h, Some(_)))) = (spec, scan.targets.get(&id)) else {
                continue;
            };
            if let Some(mask) = extract_dict_ref(body, b"SMask") {
                masks.insert(mask, (id, 0usize));
            }
            images.insert(id, (spec, body, w.min(spec.img_w), h.min(spec.img_h)));
        }
        masks.retain(|id, _| images.contains_key(id));
        if masks.is_empty() {
            return Ok(result);
        }
        for body in resources.map(|(_, _, b)| b).chain([page]) {
            let mut offset = 0;
            while let Some((range, reference)) = next_reference(body, offset) {
                if let Some((_, count)) = masks.get_mut(&reference.id) {
                    *count += 1;
                }
                offset = range.end;
            }
        }
        for (mid, (id, count)) in masks {
            let (image, body, w, h) = images[&id];
            let (mask, mask_body, mw, mh) = images[&mid];
            if count != 1
                || (mw, mh) != (w, h)
                || mask.comps != 1
                || (image.img_w, image.img_h) != (mask.img_w, mask.img_h)
                || (image.img_w, image.img_h) == (w, h)
                || w.max(h) > u32::from(u16::MAX)
                || !row_aligned(image)
                || !row_aligned(mask)
            {
                continue;
            }
            let Some(samples) = self.soft_mask_samples(body, mask_body, image.comps) else {
                continue;
            };
            reserve(image, w, h)?;
            reserve(mask, w, h)?;
            let source = RefCell::new(self.file.as_mut());
            let (color, alpha) = match image.comps {
                1 => integrate::<1>(&source, image, mask, w, h, &samples),
                3 => integrate::<3>(&source, image, mask, w, h, &samples),
                4 => integrate::<4>(&source, image, mask, w, h, &samples),
                _ => unreachable!(),
            }?;
            result.insert(id, color);
            result.insert(mid, alpha);
        }
        Ok(result)
    }

    fn soft_mask_samples(&mut self, image: &[u8], mask: &[u8], comps: usize) -> Option<Samples> {
        let contains = |body: &[u8], name: &[u8]| find_top_level_dict_entry(body, name).is_some();
        if contains(image, b"Matte") || contains(mask, b"SMask") || contains(mask, b"Mask") {
            return None;
        }
        for body in [image, mask] {
            let stencil = key(body, b"IM", b"ImageMask");
            if contains(body, b"SMaskInData")
                || (contains(body, stencil)
                    && self.resolved_entry(body, stencil)?.trim_ascii() != b"false")
            {
                return None;
            }
        }
        let space = self.single_value(mask, key(mask, b"CS", b"ColorSpace"))?;
        if !matches!(
            Name::new(space.trim_ascii().strip_prefix(b"/")?)?.as_ref(),
            b"DeviceGray" | b"G"
        ) {
            return None;
        }
        let matte = if contains(mask, b"Matte") {
            let value = self.resolved_entry(mask, b"Matte")?;
            let m = match comps {
                1 => self.number_array::<1>(&value)?.to_vec(),
                3 => self.number_array::<3>(&value)?.to_vec(),
                4 => self.number_array::<4>(&value)?.to_vec(),
                _ => return None,
            };
            if m.iter().any(|v| !(0.0..=1.0).contains(v)) {
                return None;
            }
            Some(m)
        } else {
            None
        };
        let mut decode = Vec::with_capacity(comps + 1);
        for (body, n) in [(image, comps), (mask, 1)] {
            let name = key(body, b"D", b"Decode");
            let values = if contains(body, name) {
                let value = self.resolved_entry(body, name)?;
                self.component_pairs(&value, n)?
            } else {
                [0., 1.].repeat(n)
            };
            for &[lo, hi] in values.as_chunks::<2>().0 {
                // Keep every lookup finite, including the upper bound on
                // an unblended sample. Reject malformed Decode numbers.
                if !(lo * 255.).is_finite() || !(hi * 255.).is_finite() {
                    return None;
                }
                decode.push(std::array::from_fn(|i| {
                    (lo * (255 - i) as f64 + hi * i as f64).clamp(0., 255.)
                }));
            }
        }
        Some(Samples { matte, decode })
    }
}

struct Samples {
    matte: Option<Vec<f64>>,
    decode: Vec<[f64; 256]>,
}

// Use the existing independent sampler for predictors that span image
// rows or for any layout its limits would reject.
fn row_aligned(spec: HugeFlateImageSpec) -> bool {
    let Some(bytes) = spec.predictor.row_bytes() else {
        return false;
    };
    let stride = bytes + usize::from(spec.predictor.kind == Predictor::Png);
    bytes as u64 == u64::from(spec.img_w) * spec.comps as u64
        && stride <= MAX_ROW_BYTES
        && stride as u64 * u64::from(spec.img_h) <= MAX_DECODED_BYTES
}

type Source<'a> = RefCell<&'a mut (dyn PdfSource + 'static)>;

/// Two independently buffered views seek only on compressed buffer refills.
struct Window<'a, 'b> {
    source: &'a Source<'b>,
    offset: u64,
}

impl Read for Window<'_, '_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let mut file = self.source.borrow_mut();
        file.seek(SeekFrom::Start(self.offset))?;
        let n = file.read(buf)?;
        self.offset = self
            .offset
            .checked_add(n as u64)
            .ok_or_else(|| std::io::Error::other("image stream position overflow"))?;
        Ok(n)
    }
}

struct Rows<'a, 'b> {
    decoder: ZlibDecoder<BufReader<std::io::Take<Window<'a, 'b>>>>,
    layout: FilterRows,
    row: Vec<u8>,
    up: Vec<u8>,
}

impl<'a, 'b> Rows<'a, 'b> {
    fn new(source: &'a Source<'b>, spec: HugeFlateImageSpec) -> Self {
        let window = Window {
            source,
            offset: spec.stream_offset,
        }
        .take(spec.stream_len);
        let stride =
            spec.img_w as usize * spec.comps + usize::from(spec.predictor.kind == Predictor::Png);
        Self {
            decoder: ZlibDecoder::new(BufReader::with_capacity(1 << 20, window)),
            layout: spec.predictor,
            row: vec![0; stride],
            up: if spec.predictor.kind == Predictor::None {
                Vec::new()
            } else {
                vec![0; stride]
            },
        }
    }

    fn next<const C: usize>(&mut self) -> Result<&[u8]> {
        if !self.up.is_empty() {
            std::mem::swap(&mut self.row, &mut self.up);
        }
        self.decoder
            .read_exact(&mut self.row)
            .map_err(|e| ReaderError::Pdf(format!("inflate masked image: {e}")))?;
        let tag = usize::from(self.layout.kind == Predictor::Png);
        self.layout.reconstruct::<C>(&mut self.row, &self.up[tag..])
    }
}

fn integrate<const C: usize>(
    source: &Source<'_>,
    image: HugeFlateImageSpec,
    mask: HugeFlateImageSpec,
    w: u32,
    h: u32,
    samples: &Samples,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut colors = Rows::new(source, image);
    let mut masks = Rows::new(source, mask);
    let (iw, ih) = (u64::from(image.img_w), u64::from(image.img_h));
    let (dx, spans) = Span::columns(iw, SampleAxis::uniform(w));
    let dy = u64::from(h);
    let size = w as usize * h as usize;
    let mut color = Vec::with_capacity(size * C);
    let mut alpha = Vec::with_capacity(size);
    let mut band = vec![[0.; 5]; w as usize];
    for y in 0..ih {
        let pixels = colors.next::<C>()?.as_chunks::<C>().0;
        let opacity = masks.next::<1>()?;
        let remaining = ih - y * dy % ih;
        let weight = dy.min(remaining) as f64;
        for (span, acc) in spans.iter().zip(&mut band) {
            let mut row = [0.; 5];
            for i in span.start..span.end {
                let a = samples.decode[C][usize::from(opacity[i])];
                if a == 0. {
                    continue;
                }
                let left = if i == span.start { span.trim_left } else { 0 };
                let right = if i + 1 == span.end {
                    span.trim_right
                } else {
                    0
                };
                let area = (dx - left - right) as f64;
                row[C] += a * area;
                for c in 0..C {
                    let value = samples.decode[c][usize::from(pixels[i][c])];
                    // ISO 32000-1 §11.6.5.3. Recover alpha * C directly,
                    // clipping the unblended sample before filtering it.
                    let premul = if let Some(matte) = &samples.matte {
                        (value - (255. - a) * matte[c]).clamp(0., a) * 255.
                    } else {
                        value * a
                    };
                    row[c] += premul * area;
                }
            }
            for c in 0..=C {
                acc[c] += row[c] * weight;
            }
            if dy >= remaining {
                alpha.push((acc[C] / (iw * ih) as f64).round() as u8);
                for c in 0..C {
                    color.push(if acc[C] == 0. {
                        0
                    } else {
                        (acc[c] / acc[C]).round() as u8
                    });
                }
                for c in 0..=C {
                    acc[c] = row[c] * (dy - remaining) as f64;
                }
            }
        }
    }
    Ok((color, alpha))
}
