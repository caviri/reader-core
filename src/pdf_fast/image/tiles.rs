//! A repeated masked image should not change color when the JPEG 2000
//! work allowance runs out. Share the final sampled pixels within one
//! page at the same scale, fractional placement and screen clipping.
//! Compositing (including clip paths and opacity) still runs per draw.

use std::collections::HashMap;
use std::sync::Arc;

use hayro::hayro_syntax::{
    object::{dict::keys, Name, ObjectIdentifier, Stream},
    page::Page,
};
use hayro::kurbo::{Affine, Rect};
use hayro::vello_cpu::Pixmap;

const MAX_BYTES: usize = 8 << 20;
const MAX_ENTRIES: usize = 64;

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
struct Key {
    id: ObjectIdentifier,
    transform: [u64; 6],
    size: (u16, u16),
}

#[derive(Clone, Copy)]
pub(super) struct Placement {
    key: Key,
    pub(super) x: f64,
    pub(super) y: f64,
}

impl Placement {
    pub(super) fn new(image: &Stream<'_>, transform: Affine, visible: Rect) -> Option<Self> {
        let id = image.dict().obj_id()?;
        if id.obj_number == 0 {
            return None;
        }
        let x = visible.x0.floor();
        let y = visible.y0.floor();
        let size = (
            (visible.x1.ceil() - x) as u16,
            (visible.y1.ceil() - y) as u16,
        );
        let [a, b, c, d, e, f] = transform.as_coeffs();
        let transform = [a, b, c, d, e - x, f - y].map(f64::to_bits);
        Some(Self {
            key: Key {
                id,
                transform,
                size,
            },
            x,
            y,
        })
    }
}

pub(in crate::pdf_fast) struct Tiles {
    pixels: HashMap<Key, Arc<Pixmap>>,
    remaining: usize,
}

impl Tiles {
    pub(in crate::pdf_fast) fn for_page(page: &Page<'_>) -> Option<Self> {
        // An object identifier alone does not specify the active color
        // conversion. Decline nested resource scopes and transfer functions.
        let res = page.resources();
        if !res.patterns.is_empty()
            || page.raw().contains_key(keys::ANNOTS)
            || super::calibrated::changes_color_state(res)
        {
            return None;
        }
        for (i, key) in res.x_objects.keys().enumerate() {
            if i >= 64 {
                return None;
            }
            let obj = res.x_objects.get::<Stream<'_>>(key.as_ref())?;
            if obj.dict().get::<Name<'_>>(keys::SUBTYPE).as_deref() != Some(b"Image") {
                return None;
            }
        }
        Some(Self {
            pixels: HashMap::new(),
            remaining: MAX_BYTES,
        })
    }

    pub(super) fn get(&self, place: Placement) -> Option<Arc<Pixmap>> {
        self.pixels.get(&place.key).cloned()
    }

    pub(super) fn insert(&mut self, place: Placement, x: f64, y: f64, pixmap: &Arc<Pixmap>) {
        if self.pixels.len() >= MAX_ENTRIES
            || (x, y) != (place.x, place.y)
            || (pixmap.width(), pixmap.height()) != place.key.size
        {
            return;
        }
        let Some(left) = self.remaining.checked_sub(pixmap.data_as_u8_slice().len()) else {
            return;
        };
        self.remaining = left;
        self.pixels.insert(place.key, pixmap.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf_fast::test_pdf::{page, stream};

    #[test]
    fn placement_key_retains_fractional_phase_and_clipping() {
        let bytes = page(
            "/XObject << /Pic 5 0 R >>",
            "/Pic Do",
            &[stream(
                "/Subtype /Image /ColorSpace /DeviceGray /BitsPerComponent 8 /Width 1 /Height 1",
                "\x7f",
            )],
        );
        let doc = crate::FastPdf::open(bytes).unwrap();
        let page = doc.page(0).unwrap();
        let image = page
            .resources()
            .x_objects
            .get::<Stream<'_>>(b"Pic")
            .unwrap();
        let placement = |x: f64, w: f64| {
            Placement::new(
                &image,
                Affine::translate((x, 0.)),
                Rect::new(x, 0., x + w, 4.),
            )
            .unwrap()
        };
        let mut tiles = Tiles::for_page(page).unwrap();
        let a = placement(0.25, 3.5);
        let patch = Arc::new(Pixmap::new(4, 4));
        tiles.insert(a, 0., 0., &patch);
        assert!(Arc::ptr_eq(
            &tiles.get(placement(16.25, 3.5)).unwrap(),
            &patch
        ));
        assert!(tiles.get(placement(16.5, 3.5)).is_none());
        assert!(tiles.get(placement(16.25, 2.5)).is_none());
        tiles.remaining = 63;
        tiles.insert(placement(16.5, 3.5), 16., 0., &patch);
        assert!(tiles.get(placement(16.5, 3.5)).is_none());
    }
}
