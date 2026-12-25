//! Cache recurring page furniture (letterheads, borders, stamps) drawn by
//! Form XObjects. A cold form is interpreted directly. On the second use at
//! the same position and state we can amortize a transparent device-space
//! raster across the rest of the document.
//!
//! Each call to Hayro's interpreter restores the graphics state on return.
//! Keep the original state-setting operators, including open save levels,
//! and replay them both inside a cached form and before the rest of the
//! page. If we cannot reproduce the state, interpret the remainder intact.

use std::collections::HashMap;
use std::sync::Arc;

use hayro::hayro_interpret::{
    interpret, interpret_page, Context, InterpreterCache, InterpreterSettings,
};
use hayro::hayro_syntax::content::{Instruction, TypedIter, UntypedIter};
use hayro::hayro_syntax::object::{dict::keys, Dict, Name, Object, Rect as PdfRect};
use hayro::hayro_syntax::page::{Page, Resources};
use hayro::kurbo::{Affine, Rect};
use hayro::vello_cpu::Pixmap;

use super::DeepPatternDevice;

const MAX_ENTRIES: usize = 128;
const MAX_FORM_PIXELS: usize = 1_500_000;
const MAX_PIXELS: usize = if cfg!(target_arch = "wasm32") {
    4 << 20
} else {
    16 << 20
};
const MAX_STATE_BYTES: usize = 16 * 1024;

#[derive(Clone, Copy, Default, Hash, PartialEq, Eq)]
struct PaintState {
    // Keep the colour space as well as the channel values. A page can
    // remap DeviceGray or DeviceRGB independently.
    fill: [u32; 4],
    stroke: [u32; 4],
    width: u32,
}

#[derive(Clone, Copy)]
struct State {
    matrix: Affine,
    paint: PaintState,
}

#[derive(Hash, PartialEq, Eq)]
struct Key {
    form: usize,
    scope: usize,
    transform: [u64; 6],
    bounds: [u16; 4],
    paint: PaintState,
}

enum Entry {
    Cold,
    Ready(Vec<Patch>),
    Unsupported,
}

struct Patch {
    x: u16,
    y: u16,
    pixels: Arc<Pixmap>,
}

/// A border or letterhead often declares the entire sheet as its BBox.
/// Keep the same device pixels, but don't sample a full sheet of transparent
/// black on every page turn. Bound the number of extra drawing commands.
fn patches(image: Pixmap) -> Vec<Patch> {
    const TILE: usize = 32;
    const MAX_PATCHES: usize = 32;
    let w = usize::from(image.width());
    let h = usize::from(image.height());
    let whole = |pixels| {
        vec![Patch {
            x: 0,
            y: 0,
            pixels: Arc::new(pixels),
        }]
    };
    if w * h < TILE * TILE * 16 {
        return whole(image);
    }
    let stride = 4 * w;
    let bytes = image.data_as_u8_slice();
    let mut rects: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut kept = 0;
    for y in (0..h).step_by(TILE) {
        let bottom = (y + TILE).min(h);
        let rows = &bytes[y * stride..bottom * stride];
        let mut start = None;
        // The sentinel at w closes the final run, including a partial tile.
        for x in (0..w).step_by(TILE).chain([w]) {
            let right = (x + TILE).min(w);
            if x < w
                && rows
                    .chunks_exact(stride)
                    .any(|row| row[x * 4..right * 4] != [0; TILE * 4][..(right - x) * 4])
            {
                start.get_or_insert(x);
            } else if let Some(left) = start.take() {
                kept += (x - left) * (bottom - y);
                if kept > w * h / 2 {
                    return whole(image);
                }
                if let Some(prev) = rects
                    .iter_mut()
                    .rev()
                    .find(|r| r.0 == left && r.2 == x && r.3 == y)
                {
                    prev.3 = bottom;
                } else if rects.len() < MAX_PATCHES {
                    rects.push((left, y, x, bottom));
                } else {
                    return whole(image);
                }
            }
        }
    }
    rects
        .into_iter()
        .map(|(x, y, right, bottom)| {
            let mut part = Pixmap::new((right - x) as u16, (bottom - y) as u16);
            for (dst, src) in part
                .data_as_u8_slice_mut()
                .chunks_exact_mut((right - x) * 4)
                .zip(bytes[y * stride..bottom * stride].chunks_exact(stride))
            {
                dst.copy_from_slice(&src[4 * x..4 * right]);
            }
            Patch {
                x: x as u16,
                y: y as u16,
                pixels: Arc::new(part),
            }
        })
        .collect()
}

#[derive(Default)]
pub(super) struct FormCache {
    entries: HashMap<Key, Entry>,
    pixels: usize,
}

fn numbers<const N: usize>(op: &Instruction<'_, '_>) -> Option<[f64; N]> {
    let mut args = op.operands();
    let mut numbers = [0.; N];
    for value in &mut numbers {
        let Object::Number(n) = args.next()? else {
            return None;
        };
        *value = n.as_f64();
    }
    args.next().is_none().then_some(numbers)
}

impl State {
    fn set(&mut self, op: &Instruction<'_, '_>) -> Option<()> {
        match &**op.operator {
            b"cm" => self.matrix *= Affine::new(numbers(op)?),
            b"w" => self.paint.width = (numbers::<1>(op)?[0] as f32).to_bits(),
            b"g" | b"G" | b"rg" | b"RG" => {
                let color = if op.operator.len() == 1 {
                    [1, (numbers::<1>(op)?[0] as f32).to_bits(), 0, 0]
                } else {
                    let [r, g, b] = numbers::<3>(op)?.map(|v| (v as f32).to_bits());
                    [3, r, g, b]
                };
                if op.operator[0].is_ascii_uppercase() {
                    self.paint.stroke = color;
                } else {
                    self.paint.fill = color;
                }
            }
            _ => return None,
        }
        Some(())
    }

    fn key(&self, form: &Dict<'_>, scope: usize, device: &DeepPatternDevice<'_>) -> Option<Key> {
        if form.get::<Name<'_>>(keys::SUBTYPE).as_deref() != Some(b"Form")
            || form.contains_key(keys::GROUP)
            || form.contains_key(keys::OC)
            || form
                .get::<Dict<'_>>(keys::RESOURCES)
                .is_some_and(|r| r.contains_key(keys::PATTERN))
        {
            return None;
        }
        let bbox = form.get::<PdfRect>(keys::BBOX)?;
        let matrix = form
            .get::<[f64; 6]>(keys::MATRIX)
            .map(Affine::new)
            .unwrap_or(Affine::IDENTITY);
        let transform = device.base_transform * self.matrix * matrix;
        let visible = transform
            .transform_rect_bbox(Rect::new(bbox.x0, bbox.y0, bbox.x1, bbox.y1))
            .intersect(Rect::new(0., 0., device.width as f64, device.height as f64))
            .expand();
        if !visible.is_finite()
            || visible.is_zero_area()
            || visible.width() * visible.height() > MAX_FORM_PIXELS as f64
        {
            return None;
        }
        Some(Key {
            form: form.data().as_ptr() as usize,
            scope,
            transform: transform.as_coeffs().map(f64::to_bits),
            bounds: [
                visible.x0 as u16,
                visible.y0 as u16,
                visible.width() as u16,
                visible.height() as u16,
            ],
            paint: self.paint,
        })
    }
}

impl FormCache {
    fn lookup(
        &mut self,
        key: Key,
        page: &Page<'_>,
        base: Affine,
        prefix: &[u8],
        call: &[u8],
        settings: &InterpreterSettings,
    ) -> Option<&[Patch]> {
        use std::collections::hash_map::Entry as Slot;
        let can_insert = self.entries.len() < MAX_ENTRIES;
        let [x, y, w, h] = key.bounds;
        let entry = match self.entries.entry(key) {
            Slot::Occupied(slot) => slot.into_mut(),
            Slot::Vacant(slot) => {
                if can_insert {
                    slot.insert(Entry::Cold);
                }
                return None;
            }
        };
        match entry {
            Entry::Ready(parts) => return Some(parts),
            Entry::Unsupported => return None,
            Entry::Cold => {}
        }

        let pixels = usize::from(w) * usize::from(h);
        if self.pixels + pixels > MAX_PIXELS {
            return None;
        }
        let base = Affine::translate((-f64::from(x), -f64::from(y))) * base;
        let patterns = HashMap::new();
        let mut device = DeepPatternDevice::transparent(w, h, base, &patterns);
        let mut context = Context::new(
            base,
            Rect::new(0., 0., f64::from(w), f64::from(h)),
            &InterpreterCache::new(),
            page.xref(),
            settings.clone(),
        );
        let ops = [prefix, call].concat();
        interpret(
            TypedIter::new(&ops),
            page.resources(),
            &mut context,
            &mut device,
        );
        if device.hit_unsupported {
            *entry = Entry::Unsupported;
            return None;
        }
        let mut pixels_out = Pixmap::new(w, h);
        device.ctx.flush();
        device
            .ctx
            .render(&mut pixels_out, &mut hayro::vello_cpu::Resources::new());
        let parts = patches(pixels_out);
        for part in &parts {
            self.pixels += usize::from(part.pixels.width()) * usize::from(part.pixels.height());
        }
        *entry = Entry::Ready(parts);
        let Entry::Ready(parts) = entry else {
            unreachable!()
        };
        Some(parts)
    }

    pub(super) fn draw<'a>(
        &mut self,
        page: &Page<'a>,
        ctx: &mut Context<'a>,
        settings: &InterpreterSettings,
        device: &mut DeepPatternDevice<'_>,
    ) {
        if self.entries.len() >= MAX_ENTRIES || self.pixels > MAX_PIXELS - MAX_FORM_PIXELS {
            self.entries.clear();
            self.pixels = 0;
        }
        let candidate =
            !page.resources().x_objects.is_empty() && !page.raw().contains_key(keys::ANNOTS);
        let Some(data) = candidate
            .then(|| page.page_stream())
            .flatten()
            .filter(|s| s.len() <= 4 * 1024 * 1024 && s.windows(2).any(|w| w == b"Do"))
        else {
            interpret_page(page, ctx, device);
            return;
        };
        let Some(scope) = crate::pdf::inherited::<Dict<'_>>(page, keys::RESOURCES) else {
            interpret_page(page, ctx, device);
            return;
        };
        let scope = scope.data().as_ptr() as usize;
        let resources = page.resources();
        let mut ops = UntypedIter::new(data);
        let mut pen = State {
            matrix: Affine::IDENTITY,
            paint: PaintState {
                width: 1_f32.to_bits(),
                ..Default::default()
            },
        };
        let mut stack = Vec::new();
        let mut state = Vec::new();
        let mut prefix = Vec::new();
        let mut open_path = false;
        let (mut cursor, mut end) = (0, 0);
        let mut replayed = 0;
        while let Some(op) = ops.next() {
            // Plain operator names borrow their exact bytes. If a name had
            // to be unescaped there is no verified boundary to split at.
            let token = &**op.operator;
            let Some(at) = (token.as_ptr() as usize).checked_sub(data.as_ptr() as usize) else {
                break;
            };
            if at < end || !data.get(at..).is_some_and(|s| s.starts_with(token)) {
                break;
            }
            let start = end;
            end = at + token.len();
            let raw = &data[start..end];
            match token {
                b"m" | b"l" | b"c" | b"v" | b"y" | b"h" | b"re" => {
                    open_path = true;
                    continue;
                }
                b"f" | b"F" | b"f*" | b"S" | b"s" | b"B" | b"b" | b"B*" | b"b*" | b"n" => {
                    open_path = false;
                    continue;
                }
                b"q" => stack.push((pen, state.len())),
                b"Q" => {
                    let Some((saved, len)) = stack.pop() else {
                        break;
                    };
                    pen = saved;
                    state.truncate(len);
                    continue;
                }
                b"Do" if !open_path => {
                    let Some(Object::Name(name)) = op.operands().next() else {
                        break;
                    };
                    let Some(stream) = resources.get_x_object(name) else {
                        continue;
                    };
                    let Some(key) = pen.key(stream.dict(), scope, device) else {
                        continue;
                    };
                    let [x, y, ..] = key.bounds;
                    replayed += state.len() + raw.len();
                    if replayed > 1024 * 1024 {
                        break;
                    }
                    if let Some(parts) =
                        self.lookup(key, page, device.base_transform, &state, raw, settings)
                    {
                        segment(&mut prefix, &data[cursor..start], resources, ctx, device);
                        for part in parts {
                            crate::pdf::paint_patch(
                                &mut device.ctx,
                                f64::from(x + part.x),
                                f64::from(y + part.y),
                                Arc::clone(&part.pixels),
                            );
                        }
                        prefix.extend_from_slice(&state);
                        cursor = end;
                    }
                    continue;
                }
                _ if pen.set(&op).is_some() => {}
                _ => break,
            }
            if state.len() + raw.len() + 1 > MAX_STATE_BYTES {
                break;
            }
            state.extend_from_slice(raw);
            state.push(b' ');
        }
        segment(&mut prefix, &data[cursor..], resources, ctx, device);
    }
}

fn segment<'a>(
    prefix: &mut Vec<u8>,
    content: &[u8],
    resources: &Resources<'a>,
    ctx: &mut Context<'a>,
    device: &mut DeepPatternDevice<'_>,
) {
    if content.is_empty() {
        prefix.clear();
        return;
    }
    let ops = if prefix.is_empty() {
        content
    } else {
        prefix.extend_from_slice(content);
        &*prefix
    };
    interpret(TypedIter::new(ops), resources, ctx, device);
    prefix.clear();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf_fast::{
        collect_stream_names, count_form_nodes,
        test_pdf::{document, page, stream},
        FastPdf, FastSessionCache,
    };

    #[test]
    fn empty_forms_cost_no_pixels_and_fragmented_forms_stay_one_image() {
        let mut image = Pixmap::new(512, 512);
        assert!(patches(Pixmap::new(512, 512)).is_empty());
        // A checkerboard of isolated marks would need 128 patches.
        for y in 0..16 {
            for x in 0..16 {
                if (x + y) % 2 == 0 {
                    image.data_as_u8_slice_mut()[4 * (y * 32 * 512 + x * 32) + 3] = 1;
                }
            }
        }
        let parts = patches(image);
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].pixels.width(), 512);
        assert_eq!(parts[0].pixels.height(), 512);
    }

    #[test]
    fn sparse_page_furniture_keeps_its_edges_and_inherited_colors() {
        let doc = FastPdf::open(document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 /MediaBox [0 0 513 499] \
             /Resources << /XObject << /Trim 7 0 R >> >> >>"
                .into(),
            "<< /Type /Page /Parent 2 0 R /Contents 5 0 R >>".into(),
            "<< /Type /Page /Parent 2 0 R /Contents 6 0 R >>".into(),
            stream("", "0 1 0 rg .25 G q /Trim Do Q 210 210 10 10 re f"),
            stream("", "0 0 1 rg .75 G q /Trim Do Q 210 210 10 10 re f"),
            stream(
                "/Subtype /Form /BBox [0 0 513 499]",
                "0 0 513 4 re f 0 490 513 9 re f 3 0 5 499 re f 510 0 3 499 re f \
                 2 w 0 32 m 513 32 l S 95.75 243.25 4 6 re f",
            ),
        ]))
        .unwrap();
        let mut session = FastSessionCache::new();
        let cold = [0, 1].map(|i| doc.render_fit_with_session(i, 513, &mut session).unwrap());
        assert_ne!(cold[0].rgba, cold[1].rgba);
        for i in [1, 0, 0, 1] {
            let hot = doc.render_fit_with_session(i, 513, &mut session).unwrap();
            assert!(hot.rgba == cold[i].rgba);
        }
        let retained = session.persistent.form_raster_cache.pixels;
        assert!(retained > 0 && retained < 513 * 499, "{retained}");
    }

    #[test]
    fn a_shared_letterhead_is_cached_after_two_uses() {
        let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 5 0 R >>";
        let pdf = FastPdf::open(document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 \
             /Resources << /XObject << /Banner 6 0 R >> >> >>"
                .into(),
            page.into(),
            page.into(),
            stream("", "q 1 0 0 1 0 80 cm /Banner Do Q"),
            stream(
                "/Subtype /Form /BBox [0 0 100 20]",
                "0 0 1 rg 0 0 100 20 re f",
            ),
        ]))
        .unwrap();
        let mut session = FastSessionCache::new();
        let first = pdf.render_fit_with_session(0, 500, &mut session).unwrap();
        assert_eq!(session.persistent.form_raster_cache.pixels, 0);
        for index in [1, 0, 1] {
            let next = pdf
                .render_fit_with_session(index, 500, &mut session)
                .unwrap();
            assert!(next.rgba == first.rgba);
            assert_eq!(session.persistent.form_raster_cache.pixels, 500 * 100);
        }
        // A reusable cache must not retain identity-based entries when
        // an application switches to another document.
        let next = FastPdf::open(super::super::test_pdf::page("", "0 0 25 25 re f", &[])).unwrap();
        let mut persistent = std::mem::take(&mut session.persistent);
        drop(session);
        drop(pdf);
        next.render_fit_with_persistent(0, 500, &mut persistent)
            .unwrap();
        assert_eq!(persistent.form_raster_cache.pixels, 0);
    }

    #[test]
    fn a_shared_form_keeps_local_names_but_inherits_the_callers_color() {
        let pdf = FastPdf::open(document(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 /MediaBox [0 0 100 100] \
             /Resources << /XObject << /Logo 7 0 R /Mark 9 0 R >> >> >>"
                .into(),
            "<< /Type /Page /Parent 2 0 R /Contents 5 0 R >>".into(),
            "<< /Type /Page /Parent 2 0 R /Contents 6 0 R >>".into(),
            stream("", "q 1 0 0 rg /Logo Do Q"),
            stream("", "q 0 1 0 rg /Logo Do Q"),
            stream(
                "/Subtype /Form /BBox [10 10 40 40] /Matrix [1 0 0 1 5 5] \
                 /Resources << /XObject << /Mark 8 0 R >> >>",
                "/Mark Do",
            ),
            stream("/Subtype /Form /BBox [0 0 100 100]", "0 0 100 100 re f"),
            stream(
                "/Subtype /Form /BBox [0 0 100 100]",
                "0 0 1 rg 0 0 100 100 re f",
            ),
        ]))
        .unwrap();
        let mut session = FastSessionCache::new();
        for index in [0, 1, 0, 1, 0, 1] {
            let page = pdf
                .render_fit_with_session(index, 500, &mut session)
                .unwrap();
            let pixel = |x: usize| &page.rgba[(375 * 500 + x) * 4..][..3];
            assert_eq!(pixel(60), [255; 3]);
            assert_eq!(
                pixel(210),
                if index == 0 { [255, 0, 0] } else { [0, 255, 0] }
            );
            assert_eq!(pixel(230), [255; 3]);
        }
        assert_eq!(session.persistent.form_raster_cache.pixels, 2 * 150 * 150);
    }

    #[test]
    fn child_counts_follow_the_scope_where_a_name_was_used() {
        let form = |r: &str, ops: &str| {
            stream(
                &format!("/Subtype /Form /BBox [0 0 1 1] /Resources << /XObject << {r} >> >>"),
                ops,
            )
        };
        let doc = FastPdf::open(page(
            "/XObject << /Left 5 0 R /Right 6 0 R /Alias#2341 6 0 R >>",
            "/Left Do /Right Do",
            &[
                form("/Icon 7 0 R", "/Icon Do"),
                form("/Icon 8 0 R", "/Icon Do"),
                form("", "0 0 1 1 re f"),
                form("/Mark 7 0 R", "/Mark Do /Mark Do /Mark Do"),
            ],
        ))
        .unwrap();
        let resources = doc.pdf.pages()[0].resources();
        let mut memo = HashMap::new();
        assert_eq!(count_form_nodes(resources, b"Left", 0, &mut memo), 2);
        assert_eq!(count_form_nodes(resources, b"Right", 0, &mut memo), 5);
        assert_eq!(count_form_nodes(resources, b"Alias#41", 0, &mut memo), 5);
        let p = &doc.pdf.pages()[0];
        let mut cache = HashMap::new();
        super::super::inspect_page_xobjects_cached(
            p,
            &p.raw().get::<Dict<'_>>(keys::RESOURCES).unwrap(),
            resources,
            &mut cache,
            None,
        );
        let names = ["Left", "Right", "Left", "Alias#41"].map(|name| name.as_bytes().to_vec());
        assert_eq!(
            super::super::estimate_form_fanout(resources, &names, &cache),
            14
        );
    }

    #[test]
    fn resource_filter_handles_dictionaries_and_declines_inline_binary() {
        let names = collect_stream_names(b"/P << /MCID 1 /Alt /Icon >> BDC /Tag Do EMC").unwrap();
        assert!(names.contains(b"Icon".as_slice()));
        assert!(names.contains(b"Tag".as_slice()));
        // A binary sample can look like a string delimiter or a comment.
        assert!(collect_stream_names(b"q BI /W 1 /H 1 /BPC 8 /CS /G ID ( EI Q /Tag Do").is_none());
    }
}
