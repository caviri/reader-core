//! Disk-backed lazy/streaming PDF reader for extreme-scale documents:
//!
//! 1. **Deep / Huge Page Trees** (e.g. 1,000,000 pages at tree depth 1,000,000):
//!    parses classic `xref` tables and compressed `/Type /XRef` streams directly
//!    from disk, caches decompressed `/Type /ObjStm` buckets within a byte budget,
//!    and walks `/Pages` iteratively (zero recursion) while tracking inherited
//!    `/MediaBox`, `/CropBox`, `/Rotate`, and `/Resources`.
//!    Materialises just the requested page and its transitive resources into a
//!    compact standalone 1-page PDF handed straight to [`crate::pdf_fast::FastPdf`].
//! 2. **Large image streams**: inflate, reverse optional PNG/TIFF prediction
//!    and area-average 8-bit Flate images with a bounded scan line buffer.
//!    The original display list still controls placement, clips and blending.

mod brotli;
mod fields;
pub(crate) mod filters;
mod image;
pub(crate) mod navigation;
pub(crate) mod optional;
mod pipeline;
#[cfg(feature = "wasm")]
mod tagged;
pub(crate) mod transfer;
mod tree;
mod unicode;

use hayro::hayro_interpret::InterpreterSettings;
use image::{HugeFlateImageSpec, SampleAxis, MAX_SAMPLED_BYTES};
use std::collections::{HashMap, HashSet, VecDeque};
#[cfg(not(target_arch = "wasm32"))]
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use tree::PageIndex;

use hayro::hayro_syntax::content::ops::TypedInstruction;
use hayro::hayro_syntax::content::TypedIter;
use hayro::hayro_syntax::object::Name;
use hayro::hayro_syntax::PdfData;
use hayro::vello_cpu::kurbo::Affine;

use crate::error::{ReaderError, Result};
use crate::pdf::PageTarget;
use crate::pdf_fast::{FastPdf, FastSessionCache, ProgramEdits, RenderPath};
use crate::raster::Raster;

/// Threshold (uncompressed image bytes) above which an `/Image` XObject is
/// decoded via disk-streaming scanline box-filtering instead of full RAM load.
const HUGE_IMAGE_RAW_BYTES: u64 = 256 * 1024 * 1024;

/// First read of an object's header and dictionary, and how far that read
/// may grow for an object that does not end inside it.
const OBJECT_WINDOW_BYTES: u64 = 4 * 1024;
const MAX_OBJECT_WINDOW_BYTES: u64 = 64 * 1024 * 1024;
// On wasm32 the original file, indexes, extracted page, sampled scans,
// and output arrays share the same 32-bit address space.
const MAX_OBJECT_CACHE_BYTES: usize = if cfg!(target_arch = "wasm32") {
    64
} else {
    512
} << 20;
const MAX_STANDALONE_BYTES: usize = if cfg!(target_arch = "wasm32") {
    256
} else {
    1024
} << 20;
const MAX_PAGE_IMAGE_BYTES: u64 = if cfg!(target_arch = "wasm32") { 8 } else { 64 } << 30;

/// How many indirect `/Length` objects may be followed in a row.
const MAX_LENGTH_INDIRECTION: u32 = 4;

/// Ceiling on a decoded cross-reference stream, whatever the file claims.
const MAX_XREF_STREAM_BYTES: u64 = if cfg!(target_arch = "wasm32") {
    128
} else {
    1024
} << 20;

#[derive(Clone, Copy, Debug)]
enum XRefSlot {
    /// No entry has been seen yet. Only these slots may inherit from /Prev.
    Missing,
    Free,
    /// Uncompressed top-level object at byte offset `offset`.
    Raw {
        offset: u64,
        generation: u16,
    },
    /// Compressed object inside `/Type /ObjStm` `stm_id` at index `idx`.
    Compressed {
        stm_id: u32,
        idx: u32,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ObjectRef {
    id: u32,
    generation: u16,
}

impl ObjectRef {
    fn resolve(self, xref: &[XRefSlot]) -> Option<u32> {
        let generation = match xref.get(self.id as usize)? {
            XRefSlot::Raw { generation, .. } => *generation,
            XRefSlot::Compressed { .. } => 0,
            XRefSlot::Missing | XRefSlot::Free => return None,
        };
        (self.generation == generation).then_some(self.id)
    }
}

struct DecodedObjStm {
    /// Contiguous decompressed ObjStm bytes (zero per-object Vec allocation!).
    data: Vec<u8>,
    /// (Object number, absolute offset). The next entry gives the end
    /// of this object, and the last ends with the stream.
    entries: Vec<(u32, u32)>,
}

impl DecodedObjStm {
    fn bytes(&self) -> usize {
        self.data.capacity() + self.entries.capacity() * size_of::<(u32, u32)>()
    }
}

#[derive(Clone, Debug)]
struct RawObj {
    /// Dictionary or value bytes (without `<id> <gen> obj` / `endobj`).
    body: Vec<u8>,
    /// If this object is a stream, byte offset in file where stream bytes begin.
    stream_offset: Option<u64>,
    /// Length of the stream in bytes (resolved if indirect).
    stream_len: Option<u64>,
}

#[derive(Clone, Default)]
struct InheritedProps {
    media_box: Option<Vec<u8>>,
    crop_box: Option<Vec<u8>>,
    rotate: Option<Vec<u8>>,
    resources: Option<Vec<u8>>,
}

/// Resource discovery is only an optimization. If it cannot see every
/// operator, sample at page resolution instead of losing an image.
struct ImageScan {
    targets: HashMap<u32, (u32, u32, Option<Affine>)>,
    bytes_left: usize,
    calls_left: usize,
    max_side: u32,
}

impl ImageScan {
    fn record(&mut self, id: u32, ctm: Affine) {
        let c = ctm.as_coeffs();
        let side = |extent: f64| (extent.ceil() as u32).clamp(1, self.max_side);
        let (w, h) = (side(c[0].hypot(c[1])), side(c[2].hypot(c[3])));
        self.targets
            .entry(id)
            .and_modify(|(width, height, placement)| {
                *width = (*width).max(w);
                *height = (*height).max(h);
                *placement = None;
            })
            .or_insert((w, h, Some(ctm)));
    }
}

trait PdfSource: Read + Seek + Send + Sync {}
impl<T: Read + Seek + Send + Sync> PdfSource for T {}

/// Seekable PDF reader for large files and deep page trees. The source can
/// be an owned byte buffer or, on native targets, an open file.
pub struct StreamingPdf {
    file: Box<dyn PdfSource>,
    file_len: u64,
    xref: Vec<XRefSlot>,
    catalog_id: u32,
    labels: Option<navigation::Labels>,
    pages_root_id: u32,
    page_count: usize,
    /// Initial visibility by original optional-content group number.
    layer_visibility: HashMap<u32, bool>,
    /// Resolve ViewState only if this page actually references the group.
    view_groups: HashMap<u32, optional::ViewRule>,
    layer_intent: crate::pdf::annotations::Intent,
    pub(crate) layer_zoom: f64,
    objstm_cache: HashMap<u32, DecodedObjStm>,
    objstm_bytes: usize,
    objstm_lru: VecDeque<u32>,
    last_located: Option<(usize, u32, RawObj, InheritedProps)>,
    page_index: PageIndex,
    length_depth: u32,
    last_path: Option<RenderPath>,
    pub(crate) settings: InterpreterSettings,
}

impl StreamingPdf {
    pub(crate) fn from_bytes(data: impl AsRef<[u8]> + Send + Sync + 'static) -> Result<Self> {
        Self::from_source(Box::new(Cursor::new(data)))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|e| ReaderError::Pdf(format!("open failed: {e}")))?;
        Self::from_source(Box::new(file))
    }

    fn from_source(mut file: Box<dyn PdfSource>) -> Result<Self> {
        let file_len = file
            .seek(SeekFrom::End(0))
            .map_err(|e| ReaderError::Pdf(format!("seek failed: {e}")))?;

        let mut xref: Vec<XRefSlot> = Vec::new();
        let startxref = find_startxref(&mut file, file_len)?;
        let root_id = load_xref_chain(&mut file, file_len, startxref, &mut xref)?;

        let mut pdf = Self {
            file,
            file_len,
            xref,
            catalog_id: root_id,
            labels: None,
            pages_root_id: 0,
            page_count: 0,
            layer_visibility: HashMap::new(),
            view_groups: HashMap::new(),
            layer_intent: crate::pdf::annotations::Intent::VIEW,
            layer_zoom: 1.,
            objstm_cache: HashMap::new(),
            objstm_bytes: 0,
            objstm_lru: VecDeque::new(),
            last_located: None,
            page_index: PageIndex::default(),
            length_depth: 0,
            last_path: None,
            settings: crate::fonts::settings(),
        };

        let catalog = pdf.read_object(root_id)?;
        pdf.read_layer_visibility(&catalog.body);
        let pages_ref = extract_dict_ref(&catalog.body, b"Pages")
            .ok_or_else(|| ReaderError::Pdf("catalog missing /Pages".into()))?;
        pdf.pages_root_id = pages_ref;

        let pages_root = pdf.read_object(pages_ref)?;
        let count = pdf
            .resolved_entry(&pages_root.body, b"Count")
            .as_deref()
            .and_then(parse_plain_int)
            .ok_or_else(|| ReaderError::Pdf("/Pages root missing /Count".into()))?;
        // §7.7.3. The catalog, root node and every leaf need distinct
        // live objects. Reject impossible counts before a caller reserves
        // space for every page. Stop scanning as soon as we have enough.
        let count =
            usize::try_from(count).map_err(|_| ReaderError::Pdf("invalid /Count".into()))?;
        let live = pdf
            .xref
            .iter()
            .filter(|slot| matches!(slot, XRefSlot::Raw { .. } | XRefSlot::Compressed { .. }));
        if count > pdf.xref.len() || live.take(count + 2).count() < count + 2 {
            return Err(ReaderError::Pdf(
                "/Count exceeds available page objects".into(),
            ));
        }
        pdf.page_count = count;

        Ok(pdf)
    }

    fn resolved_entry(&mut self, dict: &[u8], key: &[u8]) -> Option<Vec<u8>> {
        let value = extract_dict_value_bytes(dict, key)?;
        match parse_single_ref(&value) {
            Some(id) => Some(self.read_object(id).ok()?.body),
            None => Some(value),
        }
    }

    /// Resolve only the default configuration. Following every resource in
    /// the catalogue would pull other pages' groups into each extracted page.
    fn read_layer_visibility(&mut self, catalog: &[u8]) {
        let Some(props) = self.resolved_entry(catalog, b"OCProperties") else {
            return;
        };
        let Some(defaults) = self.resolved_entry(&props, b"D") else {
            return;
        };
        let base = self.resolved_entry(&defaults, b"BaseState");
        let visible = base
            .as_deref()
            .and_then(|bytes| Name::new(bytes.trim_ascii().strip_prefix(b"/")?))
            .as_deref()
            != Some(b"OFF");
        for (dict, key, on) in [
            (&props, b"OCGs".as_slice(), visible),
            (&defaults, b"ON", true),
            (&defaults, b"OFF", false),
        ] {
            if let Some(array) = self.resolved_entry(dict, key) {
                for id in find_all_refs(&array) {
                    self.layer_visibility.insert(id, on);
                }
            }
        }
        self.layer_intent = self.intent(&defaults);
        self.read_view_rules(&defaults);
    }

    pub fn page_count(&self) -> usize {
        self.page_count
    }

    /// Rotated, cropped paper size in points (1/72 inch).
    pub fn page_size(&mut self, index: usize) -> Result<(f32, f32)> {
        let (_, page, inherited) = self.locate_page(index)?;
        let (w, h, _) = self.page_geometry(&inherited);
        let unit = self
            .resolved_entry(&page.body, b"UserUnit")
            .and_then(|bytes| std::str::from_utf8(bytes.trim_ascii()).ok()?.parse().ok());
        let unit = crate::pdf::points_per_unit(unit);
        Ok(crate::pdf::physical_size(w, h, unit))
    }

    /// Match the fit transform before rounding or applying /UserUnit.
    #[cfg(feature = "wasm")]
    pub(crate) fn page_dimensions(&mut self, index: usize) -> Result<(f64, f64)> {
        let (_, _, inherited) = self.locate_page(index)?;
        let (w, h, _) = self.page_geometry(&inherited);
        Ok((w, h))
    }

    /// Render 0-based `index` fitted so its longest side is `side` pixels.
    pub fn render_fit(&mut self, index: usize, side: u32) -> Result<Raster> {
        if side == 0 {
            return Err(ReaderError::EmptyRegion);
        }
        self.render_page(index, PageTarget::Fit(side))
    }

    /// A page can require a sampled image or static layer
    /// configuration. Borrow the original compressed bytes via Arc.
    pub(crate) fn render_standalone(
        data: &PdfData,
        index: usize,
        target: PageTarget,
        settings: &InterpreterSettings,
        layer_zoom: f64,
        programs: ProgramEdits,
    ) -> Result<(Raster, Option<RenderPath>)> {
        let mut doc = Self::from_source(Box::new(Cursor::new(data.clone())))?;
        doc.settings = settings.clone();
        doc.layer_zoom = layer_zoom;
        let raster = doc.render_with_forms(index, target, programs)?;
        Ok((raster, doc.last_path()))
    }

    #[cfg(feature = "wasm")]
    pub(crate) fn text_view_from_bytes(
        data: &PdfData,
        index: usize,
        layer_zoom: f64,
        programs: ProgramEdits,
    ) -> Result<FastPdf> {
        let mut doc = Self::from_source(Box::new(Cursor::new(data.clone())))?;
        doc.layer_zoom = layer_zoom;
        doc.text_with_forms(index, programs)
    }

    /// Build the same resource scopes and layer states used for painting,
    /// without allocating or decompressing image planes to copy page text.
    #[cfg(feature = "wasm")]
    pub(crate) fn text_view(&mut self, index: usize) -> Result<FastPdf> {
        self.text_with_forms(index, ProgramEdits::default())
    }

    #[cfg(feature = "wasm")]
    fn text_with_forms(&mut self, index: usize, programs: ProgramEdits) -> Result<FastPdf> {
        let (id, page, inherited) = self.locate_page(index)?;
        let mut view = FastPdf::open_materialized(
            self.materialize_page(id, &page, &inherited, None, programs)?,
        )?;
        view.settings = self.settings.clone();
        Ok(view)
    }

    fn render_page(&mut self, index: usize, target: PageTarget) -> Result<Raster> {
        self.render_with_forms(index, target, ProgramEdits::default())
    }

    fn render_with_forms(
        &mut self,
        index: usize,
        target: PageTarget,
        programs: ProgramEdits,
    ) -> Result<Raster> {
        let (page_id, page_obj, inherited) = self.locate_page(index)?;
        let converted = !programs.is_empty();
        let standalone_bytes = self.materialize_page(
            page_id,
            &page_obj,
            &inherited,
            Some((target, HUGE_IMAGE_RAW_BYTES)),
            programs,
        )?;
        let mut fast = FastPdf::open_materialized(standalone_bytes)?;
        // Converted RGB paint must not enter the device default a second time.
        fast.form_programs_resolved = converted;
        fast.settings = self.settings.clone();
        let mut session = FastSessionCache::new();
        let raster = fast.render_target(0, target, &mut session);
        self.last_path = session.last_path();
        raster
    }

    /// Which renderer drew the last page.
    pub fn last_path(&self) -> Option<RenderPath> {
        self.last_path
    }

    /// Resolve a `/Resources` dictionary bytes slice (dereferencing indirect refs)
    /// and return its `/XObject` name -> `obj_id` map.
    fn resolve_xobject_map(&mut self, res_bytes: &[u8]) -> HashMap<Vec<u8>, u32> {
        let res_dict = if let Some(ref_id) = parse_single_ref(res_bytes) {
            match self.read_object(ref_id) {
                Ok(o) => o.body,
                Err(_) => return HashMap::new(),
            }
        } else {
            res_bytes.to_vec()
        };
        let Some(xobj_bytes) = extract_dict_value_bytes(&res_dict, b"XObject") else {
            return HashMap::new();
        };
        let xobj_dict = if let Some(ref_id) = parse_single_ref(&xobj_bytes) {
            match self.read_object(ref_id) {
                Ok(o) => o.body,
                Err(_) => return HashMap::new(),
            }
        } else {
            xobj_bytes
        };
        parse_dict_ref_entries(&xobj_dict).into_iter().collect()
    }

    /// The page and its Forms share a budget. Profiles have a separate
    /// budget. Never treat an unsupported filter chain as decoded data.
    fn read_decoded_stream_bounded(
        &mut self,
        obj: &RawObj,
        bytes_left: &mut usize,
    ) -> Option<Vec<u8>> {
        let decoded = self.read_lossless(obj, *bytes_left).ok()?;
        *bytes_left = bytes_left.checked_sub(decoded.len())?;
        Some(decoded)
    }

    fn image_page_contents(&mut self, page: &[u8], scan: &mut ImageScan) -> Option<Vec<u8>> {
        let contents = extract_dict_value_bytes(page, b"Contents")?;
        let array = if let Some(id) = parse_single_ref(&contents) {
            let obj = self.read_object(id).ok()?;
            if obj.stream_offset.is_some() {
                return self.read_decoded_stream_bounded(&obj, &mut scan.bytes_left);
            }
            obj.body
        } else {
            contents
        };
        if !array.trim_ascii().starts_with(b"[") {
            return None;
        }
        let mut combined = Vec::new();
        for id in find_all_refs(&array) {
            scan.calls_left = scan.calls_left.checked_sub(1)?;
            let obj = self.read_object(id).ok()?;
            combined.extend(self.read_decoded_stream_bounded(&obj, &mut scan.bytes_left)?);
            combined.push(b'\n');
        }
        Some(combined)
    }

    /// Parse a page's actual `/Contents` stream(s) (and any Form XObjects they
    /// invoke via `Do`) tracking the live `q`/`Q`/`cm` CTM stack to compute the
    /// exact rendered device-space pixel size `(dst_w, dst_h)` of every `/Image`
    /// XObject actually drawn on the page.
    fn scan_stream_for_image_targets(
        &mut self,
        stream_bytes: &[u8],
        xobj_map: &HashMap<Vec<u8>, u32>,
        initial_ctm: Affine,
        depth: usize,
        scan: &mut ImageScan,
    ) -> Option<()> {
        if depth > 16 {
            return None;
        }
        let mut ctm = initial_ctm;
        let mut stack: Vec<Affine> = Vec::with_capacity(16);
        let mut iter = TypedIter::new(stream_bytes);
        while let Some(op) = iter.next() {
            match op {
                TypedInstruction::SaveState(_) => {
                    if stack.len() >= 4096 {
                        return None;
                    }
                    stack.push(ctm);
                }
                TypedInstruction::RestoreState(_) => {
                    if let Some(prev) = stack.pop() {
                        ctm = prev;
                    }
                }
                TypedInstruction::Transform(t) => {
                    ctm *= Affine::new([
                        t.0.as_f64(),
                        t.1.as_f64(),
                        t.2.as_f64(),
                        t.3.as_f64(),
                        t.4.as_f64(),
                        t.5.as_f64(),
                    ]);
                }
                TypedInstruction::XObject(name) => {
                    scan.calls_left = scan.calls_left.checked_sub(1)?;
                    let &obj_id = xobj_map.get(name.0.as_ref())?;
                    let obj = self.read_object(obj_id).ok()?;
                    match extract_dict_name(&obj.body, b"Subtype").as_deref() {
                        Some(b"Image") => {
                            scan.record(obj_id, ctm);
                            // An image's explicit masks cover the same unit
                            // square without a separate Do instruction.
                            for key in [b"SMask".as_slice(), b"Mask"] {
                                if let Some(mask_id) = extract_dict_ref(&obj.body, key) {
                                    scan.record(mask_id, ctm);
                                }
                            }
                        }
                        Some(b"Form") => {
                            let form_mat = match extract_dict_value_bytes(&obj.body, b"Matrix") {
                                Some(matrix) => Affine::new(self.number_array(&matrix)?),
                                None => Affine::IDENTITY,
                            };
                            let child_map = extract_dict_value_bytes(&obj.body, b"Resources")
                                .map(|rb| self.resolve_xobject_map(&rb));
                            let child_stream =
                                self.read_decoded_stream_bounded(&obj, &mut scan.bytes_left)?;
                            self.scan_stream_for_image_targets(
                                &child_stream,
                                child_map.as_ref().unwrap_or(xobj_map),
                                ctm * form_mat,
                                depth + 1,
                                scan,
                            )?;
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        Some(())
    }

    /// Extract a single page and sample oversized scans at their displayed
    /// sizes. The PDF operators, placement and clipping are retained.
    #[cfg(test)]
    fn materialize_single_page_pdf_with_threshold(
        &mut self,
        page_id: u32,
        page_obj: &RawObj,
        inherited: &InheritedProps,
        target: PageTarget,
        huge_image_threshold: u64,
    ) -> Result<Vec<u8>> {
        self.materialize_page(
            page_id,
            page_obj,
            inherited,
            Some((target, huge_image_threshold)),
            ProgramEdits::default(),
        )
    }

    fn materialize_page(
        &mut self,
        page_id: u32,
        page_obj: &RawObj,
        inherited: &InheritedProps,
        paint: Option<(PageTarget, u64)>,
        mut programs: ProgramEdits,
    ) -> Result<Vec<u8>> {
        let (target, huge_image_threshold) = paint.unwrap_or((PageTarget::Fit(1), 0));
        let (wpt, hpt, page_transform) = self.page_geometry(inherited);
        let (out_w, out_h, scale) = target.resolve(wpt, hpt)?;
        // Write each effective attribute once. A null entry in the leaf
        // is absent (§7.3.9), including when an older generation was freed.
        // Appending another key after a null would create a duplicate key.
        let mut page_dict = b"<< /Type /Page".to_vec();
        for (name, start, _, end) in dictionary_entries(&page_obj.body) {
            if name.as_ref() == b"Contents" && programs.page.is_some() {
                continue;
            }
            if !matches!(
                name.as_ref(),
                b"Type" | b"Parent" | b"MediaBox" | b"CropBox" | b"Rotate" | b"Resources"
                // Navigation and nonvisual associations can reference arbitrary pages.
                | b"AA" | b"AF" | b"B" | b"PresSteps" | b"Metadata" | b"PieceInfo"
            ) {
                page_dict.push(b' ');
                page_dict.extend_from_slice(&page_obj.body[start..end]);
            }
        }
        // Only these four attributes are inheritable (§7.7.3.3 Table 30).
        for (key, value) in [
            (b" /MediaBox ".as_slice(), &inherited.media_box),
            (b" /CropBox ", &inherited.crop_box),
            (b" /Rotate ", &inherited.rotate),
            (b" /Resources ", &inherited.resources),
        ] {
            if let Some(value) = value {
                page_dict.extend_from_slice(key);
                page_dict.extend_from_slice(value);
            }
        }
        page_dict.extend_from_slice(b" >>");

        // Collect all transitively referenced indirect objects starting from `page_dict`.
        enum StreamData {
            None,
            FromDisk(u64, u64),
            Inline(Vec<u8>),
        }
        struct Dependency {
            source: u32,
            target: u32,
            body: Vec<u8>,
            stream: StreamData,
            image: Option<HugeFlateImageSpec>,
        }

        let mut remap: HashMap<u32, u32> = HashMap::new();
        remap.insert(page_id, 3);
        let mut next_id = 4u32;
        let mut queue: VecDeque<u32> = VecDeque::new();
        let mut collected = Vec::new();
        let mut has_huge_image = false;
        let mut profiles = image::Profiles::default();
        let mut resource_budget = MAX_STANDALONE_BYTES;
        let mut attachments = Vec::new();
        let mut embedded_budget = image::embedded::MAX_BYTES;
        let first_attachment = self.xref.len() + unicode::Maps::RESERVED;

        // An object receives its new id when first enqueued, even if another
        // resource references it before its turn in the queue.
        let mut enqueue =
            |dict: &[u8], queue: &mut VecDeque<u32>, remap: &mut HashMap<u32, u32>| {
                for id in find_all_refs(dict) {
                    if let std::collections::hash_map::Entry::Vacant(entry) = remap.entry(id) {
                        entry.insert(next_id);
                        next_id += 1;
                        queue.push_back(id);
                    }
                }
            };
        #[cfg(feature = "wasm")]
        let mut text_budget = 32 << 20;
        let mut ignored = HashSet::new();
        let mut fields = fields::Fields::new(self, &mut page_dict);
        let mut defaults = None;
        enqueue(&page_dict, &mut queue, &mut remap);
        loop {
            if queue.is_empty() && fields.needs_defaults && defaults.is_none() {
                defaults = fields.defaults(self);
                if let Some(dict) = &defaults {
                    enqueue(dict, &mut queue, &mut remap);
                }
            }
            let Some(orig_id) = queue.pop_front() else {
                break;
            };
            let obj = self.read_object(orig_id)?;
            self.apply_view(orig_id, &obj.body, &mut ignored);
            let new_id = remap[&orig_id];
            if paint.is_none()
                && obj.stream_len.is_some()
                && extract_dict_name(&obj.body, b"Subtype").as_deref() == Some(b"Image")
            {
                // Image geometry is the transformed unit square. Keep it
                // for marked-content replacement text and preserve /OC.
                let mut body = b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8 /Length 1".to_vec();
                if let Some(oc) = extract_dict_value_bytes(&obj.body, b"OC") {
                    body.extend_from_slice(b" /OC ");
                    body.extend_from_slice(&oc);
                }
                body.extend_from_slice(b" >>");
                resource_budget = resource_budget.checked_sub(body.len() + 1).ok_or_else(|| {
                    ReaderError::Pdf("page resources exceed streaming budget".into())
                })?;
                enqueue(&body, &mut queue, &mut remap);
                collected.push(Dependency {
                    source: orig_id,
                    target: new_id,
                    body,
                    stream: StreamData::Inline(vec![0]),
                    image: None,
                });
                continue;
            }
            let mut clean_body = fields.dependency(self, orig_id, &obj.body);
            let replacement = match self.xref.get(orig_id as usize) {
                Some(XRefSlot::Raw { generation, .. })
                    if obj.stream_len.is_some() && !programs.forms.is_empty() =>
                {
                    programs
                        .forms
                        .remove(&hayro::hayro_syntax::object::ObjectIdentifier::new(
                            orig_id,
                            i32::from(*generation),
                        ))
                }
                _ => None,
            };
            let decoded = if let Some(bytes) = replacement {
                set_decoded_length(&mut clean_body, bytes.len());
                Some(bytes)
            } else {
                self.brotli_stream(&obj, &mut clean_body, resource_budget)?
            };
            #[cfg(feature = "wasm")]
            let decoded = if paint.is_none()
                && obj.stream_len.is_some()
                && (extract_dict_name(&clean_body, b"Subtype").as_deref() == Some(b"Form")
                    || find_top_level_dict_entry(&clean_body, b"StructParents").is_some())
            {
                self.selection_form(&obj, &mut clean_body, decoded, &mut text_budget)
            } else {
                decoded
            };
            let mut decoded = decoded;
            let mask = if obj.stream_len.is_some() && paint.is_some() {
                self.split_embedded_mask(
                    &obj,
                    &mut clean_body,
                    &mut decoded,
                    &mut profiles,
                    &mut embedded_budget,
                )
            } else {
                None
            };
            let huge_spec =
                self.inspect_huge_flate_image(&obj, huge_image_threshold, &mut profiles);
            // Charge every stream that the standalone renderer will need in
            // memory, excluding scans consumed incrementally from the source.
            resource_budget = resource_budget
                .checked_sub(clean_body.len())
                .and_then(|left| {
                    if huge_spec.is_some() {
                        Some(left)
                    } else {
                        let len = match &decoded {
                            Some(data) => data.len(),
                            None => usize::try_from(obj.stream_len.unwrap_or(0)).ok()?,
                        };
                        left.checked_sub(len)
                    }
                })
                .ok_or_else(|| ReaderError::Pdf("page resources exceed streaming budget".into()))?;
            if huge_spec.is_some() {
                has_huge_image = true;
            }
            enqueue(&clean_body, &mut queue, &mut remap);
            if let Some(planes) = mask {
                // These references belong to this view. Assign them only
                // after walking the original object's dependencies.
                let mut attach = |stream: image::embedded::Attachment| -> Result<u32> {
                    let source = (first_attachment + attachments.len()) as u32;
                    resource_budget = resource_budget
                        .checked_sub(stream.body.len() + stream.data.len() + 32)
                        .ok_or_else(|| {
                            ReaderError::Pdf("page resources exceed streaming budget".into())
                        })?;
                    attachments.push((source, stream));
                    Ok(source)
                };
                let alpha = attach(planes.mask)?;
                inject_before_dict_end(&mut clean_body, format!(" /SMask {alpha} 0 R ").as_bytes());
                if let Some(profile) = planes.profile {
                    let id = attach(profile)?;
                    inject_before_dict_end(
                        &mut clean_body,
                        format!(" /ColorSpace [/ICCBased {id} 0 R] ").as_bytes(),
                    );
                }
            }
            let stream_loc = match (decoded, obj.stream_offset, obj.stream_len) {
                (Some(data), _, _) => StreamData::Inline(data),
                (None, Some(off), Some(len)) => StreamData::FromDisk(off, len),
                _ => StreamData::None,
            };
            collected.push(Dependency {
                source: orig_id,
                target: new_id,
                body: clean_body,
                stream: stream_loc,
                image: huge_spec,
            });
        }

        let mut first_membership = first_attachment + attachments.len();
        for (source, attachment) in attachments {
            remap.insert(source, next_id);
            collected.push(Dependency {
                source,
                target: next_id,
                body: attachment.body,
                stream: StreamData::Inline(attachment.data),
                image: None,
            });
            next_id += 1;
        }

        if let Some(data) = programs.page.take() {
            // The original Contents may be an array or shared with another
            // object. Replace just this page's reference, leaving all uses
            // of the original streams intact.
            let source = first_membership as u32;
            first_membership += 1;
            let body = format!("<< /Length {} >>", data.len()).into_bytes();
            resource_budget = resource_budget
                .checked_sub(body.len() + data.len())
                .ok_or_else(|| ReaderError::Pdf("page resources exceed streaming budget".into()))?;
            inject_before_dict_end(
                &mut page_dict,
                format!(" /Contents {source} 0 R").as_bytes(),
            );
            remap.insert(source, next_id);
            collected.push(Dependency {
                source,
                target: next_id,
                body,
                stream: StreamData::Inline(data),
                image: None,
            });
            next_id += 1;
        }

        if has_huge_image {
            let mut scan = ImageScan {
                targets: HashMap::new(),
                bytes_left: 64 * 1024 * 1024,
                calls_left: 8192,
                max_side: out_w.max(out_h).saturating_mul(2).max(1),
            };
            let xobj_map = extract_dict_value_bytes(&page_dict, b"Resources")
                .map(|rb| self.resolve_xobject_map(&rb))
                .unwrap_or_default();
            let complete = self
                .image_page_contents(&page_obj.body, &mut scan)
                .and_then(|bytes| {
                    self.scan_stream_for_image_targets(
                        &bytes,
                        &xobj_map,
                        scale * page_transform,
                        0,
                        &mut scan,
                    )
                })
                .is_some();
            // A shared image dictionary can list an entire book's scans.
            // Only omit unused resources when all possible users were seen.
            // An annotation, pattern, soft mask or Type 3 glyph can paint
            // an image outside the page/Form streams we just inspected.
            let indirect = find_top_level_dict_entry(&page_dict, b"Annots").is_some()
                || find_top_level_dict_entry(&page_dict, b"Thumb").is_some()
                || collected.iter().any(|Dependency { body, .. }| {
                    [b"PatternType".as_slice(), b"CharProcs", b"SMask", b"Mask"]
                        .iter()
                        .any(|key| find_top_level_dict_entry(body, key).is_some())
                });
            let fallback = out_w.max(out_h).max(1);
            let mut remaining = MAX_SAMPLED_BYTES.min(resource_budget);
            let mut decoded_budget = MAX_PAGE_IMAGE_BYTES;
            let mut reserve = |spec: HugeFlateImageSpec, dw: u32, dh: u32| -> Result<()> {
                decoded_budget = decoded_budget
                    .checked_sub(u64::from(spec.img_w) * u64::from(spec.img_h) * spec.comps as u64)
                    .ok_or_else(|| ReaderError::Pdf("page image decode budget exceeded".into()))?;
                remaining = (dw as usize)
                    .checked_mul(dh as usize)
                    .and_then(|n| n.checked_mul(spec.comps))
                    .and_then(|n| remaining.checked_sub(n))
                    .ok_or_else(|| ReaderError::Pdf("page image budget exceeded".into()))?;
                Ok(())
            };
            let mut paired = if complete && indirect {
                self.sample_soft_masks(
                    &scan,
                    &page_dict,
                    collected
                        .iter()
                        .map(|r| (r.source, r.image, r.body.as_slice())),
                    &mut reserve,
                )?
            } else {
                HashMap::new()
            };
            for resource in &mut collected {
                let Some(spec) = resource.image else {
                    continue;
                };
                let target = match scan.targets.get(&resource.source).copied() {
                    Some((w, h, _)) if !complete => Some((w.max(fallback), h.max(fallback), None)),
                    None if !complete || indirect => Some((fallback, fallback, None)),
                    size => size,
                };
                let (dst_w, dst_h, raw_pixels) = if let Some((tw, th, placement)) = target {
                    let [x, y] = if let Some(grid) = placement
                        .filter(|_| !indirect)
                        .and_then(|ctm| spec.device_grid(ctm, scan.max_side))
                    {
                        // These samples already integrate the final device pixels.
                        // A second interpolation would mix neighbouring footprints.
                        for key in [b"Interpolate".as_slice(), b"I"] {
                            resource.body = strip_dict_key(&resource.body, key);
                        }
                        grid
                    } else {
                        [
                            SampleAxis::uniform(tw.min(spec.img_w)),
                            SampleAxis::uniform(th.min(spec.img_h)),
                        ]
                    };
                    let (dw, dh) = (x.count, y.count);
                    let pix = if let Some(pixels) = paired.remove(&resource.source) {
                        // Both streams are already charged, decoded and unblended.
                        for key in [b"Decode".as_slice(), b"D", b"Matte"] {
                            resource.body = strip_dict_key(&resource.body, key);
                        }
                        pixels
                    } else {
                        reserve(spec, dw, dh)?;
                        self.stream_downscale_flate_image(spec, x, y, &mut resource.body)?
                    };
                    (dw, dh, pix)
                } else {
                    // Never invoked by `/Contents`: keep `/Resources` valid with
                    // a 1×1 placeholder without loading gigabytes into RAM.
                    (1u32, 1u32, vec![0u8; spec.comps])
                };

                let mut new_dict = std::mem::take(&mut resource.body);
                for key in [
                    b"Width".as_slice(),
                    b"W",
                    b"Height",
                    b"H",
                    b"Length",
                    b"Filter",
                    b"F",
                    b"DecodeParms",
                    b"DP",
                ] {
                    new_dict = strip_dict_key(&new_dict, key);
                }
                let patch = format!(
                    " /Width {dst_w} /Height {dst_h} /Length {}",
                    raw_pixels.len()
                );
                inject_before_dict_end(&mut new_dict, patch.as_bytes());
                resource.body = new_dict;
                resource.stream = StreamData::Inline(raw_pixels);
            }
        }

        // The compact IDs follow breadth-first dependency order. Resolve
        // membership expressions and transfer arrays against the collected
        // objects before remapping, without further reads or decoding.
        {
            let mut maps = unicode::Maps::new(self.xref.len());
            let mut memberships = optional::Memberships::new(first_membership, ignored);
            let mut edits = Vec::new();
            let lookup = |id| {
                let index = remap.get(&id)?.checked_sub(4)? as usize;
                let found = collected.get(index)?;
                (found.source == id).then_some(found.body.as_slice())
            };
            let mut normalize = |body: &[u8]| {
                let unicode = maps.normalize(body, lookup, &mut resource_budget);
                let policy = memberships
                    .normalize(
                        unicode.as_deref().unwrap_or(body),
                        &self.layer_visibility,
                        lookup,
                        &mut resource_budget,
                    )
                    .or(unicode);
                if paint.is_some() {
                    if let Some(updated) = transfer::normalize(
                        policy.as_deref().unwrap_or(body),
                        lookup,
                        &mut resource_budget,
                    ) {
                        return Some(updated);
                    }
                }
                policy
            };
            if let Some(body) = normalize(&page_dict) {
                page_dict = body;
            }
            for (i, object) in collected.iter().enumerate() {
                if let Some(body) = normalize(&object.body) {
                    edits.push((i, body));
                }
            }
            for (i, body) in edits {
                collected[i].body = body;
            }
            for (source, data) in maps.objects() {
                remap.insert(source, next_id);
                collected.push(Dependency {
                    source,
                    target: next_id,
                    body: format!("<< /Length {} >>", data.len()).into_bytes(),
                    stream: StreamData::Inline(data.to_vec()),
                    image: None,
                });
                next_id += 1;
            }
            for (source, body) in memberships.into_objects() {
                remap.insert(source, next_id);
                collected.push(Dependency {
                    source,
                    target: next_id,
                    body,
                    stream: StreamData::None,
                    image: None,
                });
                next_id += 1;
            }
        }

        // Introduce the synthetic parent only after remapping source IDs.
        // The original object 2 can itself be a page resource.
        let mut remapped_page = remap_refs(&page_dict, &remap);
        inject_before_dict_end(&mut remapped_page, b" /Parent 2 0 R");

        // Emit valid standalone PDF with objects 1..next_id.
        let mut out: Vec<u8> = Vec::with_capacity(32 * 1024);
        out.extend_from_slice(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n");

        let mut offsets: Vec<u64> = vec![0; next_id as usize];

        // 1 0 obj: Catalog
        offsets[1] = out.len() as u64;
        out.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R");
        #[cfg(feature = "wasm")]
        let mut owners = Vec::new();
        #[cfg(feature = "wasm")]
        if paint.is_none() {
            let scopes = collected
                .iter()
                .filter(|d| !matches!(d.stream, StreamData::None))
                .map(|d| (d.source, d.target, d.body.as_slice()));
            if let Some(tree) =
                tagged::catalog(self, page_id, &page_dict, scopes, resource_budget, next_id)
            {
                out.extend_from_slice(&tree.entry);
                owners = tree.owners;
            }
        }
        if let Some(defaults) = defaults {
            out.extend_from_slice(b" /AcroForm ");
            out.extend_from_slice(&remap_refs(&defaults, &remap));
        }
        if !self.layer_visibility.is_empty() {
            let mut groups = String::new();
            let mut hidden = String::new();
            for Dependency { source, target, .. } in &collected {
                if let Some(&visible) = self.layer_visibility.get(source) {
                    let reference = format!("{target} 0 R ");
                    groups.push_str(&reference);
                    if !visible {
                        hidden.push_str(&reference);
                    }
                }
            }
            // Keep the catalog even when every group is enabled. A /VE
            // expression or /AnyOff policy may still suppress content.
            if !groups.is_empty() {
                out.extend_from_slice(
                    format!(
                        " /OCProperties << /OCGs [{groups}] /D << /Intent {} /OFF [{hidden}] >> >>",
                        self.layer_intent.pdf()
                    )
                    .as_bytes(),
                );
            }
        }
        out.extend_from_slice(b" >>\nendobj\n");

        // 2 0 obj: Pages
        offsets[2] = out.len() as u64;
        out.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Count 1 /Kids [3 0 R] >>\nendobj\n");

        // 3 0 obj: Page
        offsets[3] = out.len() as u64;
        out.extend_from_slice(b"3 0 obj\n");
        out.extend_from_slice(&remapped_page);
        out.extend_from_slice(b"\nendobj\n");

        // 4..next_id: collected dependencies
        for resource in collected {
            let new_id = resource.target;
            let remapped_body = remap_refs(&resource.body, &remap);
            offsets[new_id as usize] = out.len() as u64;
            out.extend_from_slice(format!("{new_id} 0 obj\n").as_bytes());
            out.extend_from_slice(&remapped_body);
            match resource.stream {
                StreamData::None => {}
                StreamData::FromDisk(off, len) => {
                    out.extend_from_slice(b"\nstream\n");
                    self.file
                        .seek(SeekFrom::Start(off))
                        .map_err(|e| ReaderError::Pdf(format!("seek dep stream: {e}")))?;
                    let start_len = out.len();
                    out.resize(start_len + len as usize, 0);
                    self.file
                        .read_exact(&mut out[start_len..])
                        .map_err(|e| ReaderError::Pdf(format!("read dep stream: {e}")))?;
                    out.extend_from_slice(b"\nendstream");
                }
                StreamData::Inline(bytes) => {
                    out.extend_from_slice(b"\nstream\n");
                    out.extend_from_slice(&bytes);
                    out.extend_from_slice(b"\nendstream");
                }
            }
            out.extend_from_slice(b"\nendobj\n");
        }

        // Replacement owners already use standalone page and Form numbers.
        #[cfg(feature = "wasm")]
        for body in owners {
            offsets.push(out.len() as u64);
            out.extend_from_slice(format!("{next_id} 0 obj\n").as_bytes());
            out.extend_from_slice(&body);
            out.extend_from_slice(b"\nendobj\n");
            next_id += 1;
        }

        // Classic xref table
        let xref_offset = out.len();
        out.extend_from_slice(format!("xref\n0 {next_id}\n0000000000 65535 f \n").as_bytes());
        for off in offsets.iter().skip(1) {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {next_id} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n"
            )
            .as_bytes(),
        );

        Ok(out)
    }

    fn read_object(&mut self, obj_id: u32) -> Result<RawObj> {
        let slot = *self
            .xref
            .get(obj_id as usize)
            .ok_or_else(|| ReaderError::Pdf(format!("object {obj_id} out of xref range")))?;

        match slot {
            XRefSlot::Free | XRefSlot::Missing => {
                Err(ReaderError::Pdf(format!("object {obj_id} is undefined")))
            }
            XRefSlot::Raw { offset, generation } => self.read_raw_object_at(
                offset,
                ObjectRef {
                    id: obj_id,
                    generation,
                },
            ),
            XRefSlot::Compressed { stm_id, idx } => {
                let body = self.compressed_body(obj_id, stm_id, idx)?.into_owned();
                Ok(RawObj {
                    body,
                    stream_offset: None,
                    stream_len: None,
                })
            }
        }
    }

    fn load_objstm(&mut self, stm_id: u32) -> Result<()> {
        let stm_obj = match self.xref.get(stm_id as usize).copied() {
            Some(XRefSlot::Raw {
                offset,
                generation: 0,
            }) => self.read_raw_object_at(
                offset,
                ObjectRef {
                    id: stm_id,
                    generation: 0,
                },
            )?,
            _ => return Err(ReaderError::Pdf(format!("ObjStm {stm_id} not raw"))),
        };
        let n = extract_dict_int(&stm_obj.body, b"N")
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| ReaderError::Pdf("invalid ObjStm /N".into()))?;
        let first = extract_dict_int(&stm_obj.body, b"First")
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| ReaderError::Pdf("invalid ObjStm /First".into()))?;
        if first as u64 > MAX_OBJECT_WINDOW_BYTES || n > first.div_ceil(4) {
            return Err(ReaderError::Pdf("ObjStm header out of range".into()));
        }
        let mut decoded = self.read_lossless(&stm_obj, MAX_OBJECT_WINDOW_BYTES as usize)?;

        if first > decoded.len() || decoded.len() as u64 > MAX_OBJECT_WINDOW_BYTES {
            return Err(ReaderError::Pdf("ObjStm length out of range".into()));
        }
        decoded.shrink_to_fit();
        let header = &decoded[..first];
        let mut pos = 0;
        let mut entries = Vec::with_capacity(n);
        let mut previous = first;
        for _ in 0..n {
            let id = header_word(header, &mut pos)
                .and_then(parse_plain_int)
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| ReaderError::Pdf("invalid ObjStm object number".into()))?;
            let start = header_word(header, &mut pos)
                .and_then(parse_plain_int)
                .and_then(|v| usize::try_from(v).ok())
                .and_then(|rel| first.checked_add(rel))
                .filter(|&start| (previous..=decoded.len()).contains(&start))
                .ok_or_else(|| ReaderError::Pdf("invalid ObjStm offset".into()))?;
            previous = start;
            entries.push((id, start as u32));
        }
        let entry = DecodedObjStm {
            data: decoded,
            entries,
        };
        while self.objstm_cache.len() >= 4096
            || self.objstm_bytes + entry.bytes() > MAX_OBJECT_CACHE_BYTES
        {
            let Some(evict) = self.objstm_lru.pop_front() else {
                break;
            };
            if let Some(old) = self.objstm_cache.remove(&evict) {
                self.objstm_bytes -= old.bytes();
            }
        }
        self.objstm_bytes += entry.bytes();
        self.objstm_cache.insert(stm_id, entry);
        self.objstm_lru.push_back(stm_id);
        Ok(())
    }

    fn read_raw_object_at(&mut self, offset: u64, expected: ObjectRef) -> Result<RawObj> {
        let (mut body, stream_offset) =
            read_object_window(&mut self.file, self.file_len, offset, Some(expected))?;
        null_undefined_references(&mut body, &self.xref);

        if let Some(stream_offset) = stream_offset {
            let stream_len = if let Some(direct_len) = extract_dict_int(&body, b"Length") {
                Some(direct_len.max(0) as u64)
            } else if let Some(len_ref) = extract_dict_ref(&body, b"Length") {
                // An indirect `/Length` is a plain integer object. One that is
                // itself a stream with an indirect `/Length` is a loop.
                if self.length_depth >= MAX_LENGTH_INDIRECTION {
                    return Err(ReaderError::Pdf("indirect /Length refers to itself".into()));
                }
                self.length_depth += 1;
                let len_obj = self.read_object(len_ref);
                self.length_depth -= 1;
                parse_plain_int(&len_obj?.body).map(|v| v.max(0) as u64)
            } else {
                None
            };
            if stream_len.is_some_and(|len| len > self.file_len.saturating_sub(stream_offset)) {
                return Err(ReaderError::Pdf("stream /Length exceeds file size".into()));
            }
            Ok(RawObj {
                body,
                stream_offset: Some(stream_offset),
                stream_len,
            })
        } else {
            Ok(RawObj {
                body,
                stream_offset: None,
                stream_len: None,
            })
        }
    }
}

// ============================================================================
// XRef Parsing (Classic Table + Compressed XRef Stream)
// ============================================================================

/// Read the dictionary or value without loading the stream payload.
/// Xref streams can have long /Index arrays in an incremental update.
fn read_object_window(
    file: &mut impl PdfSource,
    file_len: u64,
    offset: u64,
    expected: Option<ObjectRef>,
) -> Result<(Vec<u8>, Option<u64>)> {
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| ReaderError::Pdf(format!("seek obj @{offset}: {e}")))?;

    // Read enough bytes to cover the object header + dictionary (streams are
    // left on disk; we only record the offset of their data).
    // Most objects end within the first window; a `/Kids` array of a few
    // thousand pages or a long `/W` array does not, so the window grows
    // until the object ends, the file ends, or it is plainly not an object.
    let available = file_len.saturating_sub(offset);
    let mut window = available.min(OBJECT_WINDOW_BYTES) as usize;
    let mut buf: Vec<u8> = Vec::new();
    let (body_start, body_end, stream_rel) = loop {
        let old = buf.len();
        buf.resize(window, 0);
        file.read_exact(&mut buf[old..])
            .map_err(|e| ReaderError::Pdf(format!("read obj @{offset}: {e}")))?;

        // A comment may contain the word "obj". Only a real header
        // matching the selected revision can introduce the requested body.
        let mut pos = 0;
        if let Some(actual) = object_header(&buf, &mut pos) {
            if expected.is_some_and(|r| r != actual) {
                return Err(ReaderError::Pdf(format!(
                    "object number or generation mismatch @{offset}"
                )));
            }
            let body_start = skip_ws(&buf, pos);
            if let Some((body_end, stream_rel)) = find_body_end(&buf, body_start) {
                break (body_start, body_end, stream_rel);
            }
        } else if pos < buf.len() {
            return Err(ReaderError::Pdf(format!("invalid object header @{offset}")));
        }
        if window as u64 >= available.min(MAX_OBJECT_WINDOW_BYTES) {
            return Err(ReaderError::Pdf(format!("unterminated object @{offset}")));
        }
        window = (window as u64 * 4)
            .min(available)
            .min(MAX_OBJECT_WINDOW_BYTES) as usize;
    };

    let mut body = buf[body_start..body_end].to_vec();
    blank_pdf_comments_in_slice(&mut body);
    Ok((body, stream_rel.map(|n| offset + n as u64)))
}

fn find_startxref(file: &mut impl PdfSource, file_len: u64) -> Result<u64> {
    let tail_len = file_len.min(4096) as usize;
    file.seek(SeekFrom::Start(file_len - tail_len as u64))
        .map_err(|e| ReaderError::Pdf(format!("seek tail: {e}")))?;
    let mut tail = vec![0u8; tail_len];
    file.read_exact(&mut tail)
        .map_err(|e| ReaderError::Pdf(format!("read tail: {e}")))?;

    let pos = tail
        .windows(9)
        .rposition(|w| w == b"startxref")
        .ok_or_else(|| ReaderError::Pdf("missing startxref".into()))?;
    // The surrounding print job can contain arbitrary binary data.
    let offset = tail[pos + 9..]
        .split(|&b| is_ws(b))
        .find(|part| !part.is_empty())
        .ok_or_else(|| ReaderError::Pdf("missing startxref offset".into()))?;
    std::str::from_utf8(offset)
        .ok()
        .and_then(|t| t.parse().ok())
        .ok_or_else(|| ReaderError::Pdf("invalid startxref offset".into()))
}

/// Offsets in a PDF job with a printer-control preamble are measured
/// from the PDF header. Validate the candidate against the last section
/// so files whose producer used physical offsets still work.
fn pdf_origin(file: &mut impl PdfSource, len: u64, startxref: u64) -> Result<u64> {
    let read = |file: &mut dyn PdfSource, at: u64, bytes: &mut [u8]| {
        file.seek(SeekFrom::Start(at))
            .and_then(|_| file.read_exact(bytes))
            .map_err(|e| ReaderError::Pdf(format!("read PDF prefix: {e}")))
    };
    let mut header = [0; 5];
    read(file, 0, &mut header)?;
    if &header == b"%PDF-" {
        return Ok(0);
    }
    let mut prefix = vec![0; len.min(64 * 1024) as usize];
    read(file, 0, &mut prefix)?;
    let Some(origin) = find_bytes(&prefix, b"%PDF-").map(|p| p as u64) else {
        return Ok(0);
    };
    let Some(at) = startxref.checked_add(origin).filter(|&p| p < len) else {
        return Ok(0);
    };
    let mut probe = [0; 64];
    let n = (len - at).min(probe.len() as u64) as usize;
    read(file, at, &mut probe[..n])?;
    let probe = &probe[..n];
    if probe.starts_with(b"xref") || object_header(probe, &mut 0).is_some() {
        Ok(origin)
    } else {
        Ok(0)
    }
}

struct Trailer {
    root: Option<ObjectRef>,
    prev: Option<u64>,
    supplement: Option<u64>,
}

impl Trailer {
    fn new(dict: &[u8]) -> Self {
        let offset = |key| extract_dict_int(dict, key).and_then(|n| u64::try_from(n).ok());
        Self {
            root: extract_dict_value_bytes(dict, b"Root")
                .as_deref()
                .and_then(parse_reference),
            prev: offset(b"Prev"),
            supplement: offset(b"XRefStm"),
        }
    }
}

fn load_xref_chain(
    file: &mut impl PdfSource,
    file_len: u64,
    start_offset: u64,
    xref: &mut Vec<XRefSlot>,
) -> Result<u32> {
    let origin = pdf_origin(file, file_len, start_offset)?;
    let physical = |n: u64| n.checked_add(origin).filter(|&p| p < file_len);
    let mut next = physical(start_offset);
    let mut root = None;
    let mut seen = HashSet::new();
    while let Some(off) = next {
        if !seen.insert(off) {
            break;
        }
        file.seek(SeekFrom::Start(off))
            .map_err(|e| ReaderError::Pdf(format!("seek xref @{off}: {e}")))?;
        let mut probe = [0u8; 32];
        let n = file
            .read(&mut probe)
            .map_err(|e| ReaderError::Pdf(format!("probe xref: {e}")))?;
        let trimmed = skip_ws(&probe[..n], 0);
        let trailer = if probe[trimmed..n].starts_with(b"xref") {
            let trailer = parse_classic_xref(file, file_len, off, xref)?;
            // ISO 32000-1 §7.5.8.4: first this table, then its supplement,
            // then the previous section named by this table's trailer.
            if let Some(stm) = trailer.supplement.and_then(physical) {
                if seen.insert(stm) {
                    parse_xref_stream(file, file_len, stm, xref)?;
                }
            }
            trailer
        } else {
            parse_xref_stream(file, file_len, off, xref)?
        };
        root = root.or(trailer.root);
        next = trailer.prev.and_then(physical);
    }
    if origin != 0 {
        for entry in xref.iter_mut() {
            if let XRefSlot::Raw { offset, .. } = entry {
                *offset = physical(*offset)
                    .ok_or_else(|| ReaderError::Pdf("object offset outside the PDF".into()))?;
            }
        }
    }
    root.and_then(|r| r.resolve(xref))
        .ok_or_else(|| ReaderError::Pdf("missing or undefined trailer /Root".into()))
}

/// The streaming reader copies stream bytes as they are on disk, so it cannot
/// serve a document whose streams are encrypted. Saying so at open lets the
/// caller hand the file to a reader that can decrypt it.
fn reject_encrypted(trailer_dict: &[u8]) -> Result<()> {
    if find_top_level_dict_entry(trailer_dict, b"Encrypt").is_some() {
        return Err(ReaderError::Pdf(
            "encrypted document: not supported by the streaming reader".into(),
        ));
    }
    Ok(())
}

/// Grow `xref` to hold `start + count` slots, refusing counts no file of this
/// size could contain (every object costs at least one byte).
fn reserve_xref_slots(
    xref: &mut Vec<XRefSlot>,
    start: usize,
    count: usize,
    file_len: u64,
) -> Result<()> {
    let end = start
        .checked_add(count)
        .filter(|&end| end as u64 <= file_len)
        .filter(|&end| end as u64 <= MAX_XREF_STREAM_BYTES / size_of::<XRefSlot>() as u64)
        .ok_or_else(|| ReaderError::Pdf("xref section larger than the file".into()))?;
    if xref.len() < end {
        xref.resize(end, XRefSlot::Missing);
    }
    Ok(())
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Returns the trailer from a classic `xref ... trailer << >>`
/// section. The section is read as bytes: whatever follows the trailer is
/// usually binary (the next revision's objects, or a linearised file's first
/// page), so nothing here may assume the read window is text.
fn parse_classic_xref(
    file: &mut impl PdfSource,
    file_len: u64,
    off: u64,
    xref: &mut Vec<XRefSlot>,
) -> Result<Trailer> {
    const STEP: usize = 1024 * 1024;
    const MAX_SECTION: usize = 64 * 1024 * 1024;

    file.seek(SeekFrom::Start(off))
        .map_err(|e| ReaderError::Pdf(format!("seek classic xref: {e}")))?;
    let available = (file_len - off).min(MAX_SECTION as u64) as usize;

    // Read forward until the `trailer` keyword and the whole of its
    // dictionary are in the window. The table itself holds only digits,
    // `n`, `f` and white space, so the first `trailer` is the real one.
    let mut buf: Vec<u8> = Vec::new();
    let mut trailer_pos: Option<usize> = None;
    let mut dict_span: Option<(usize, usize)> = None;
    while buf.len() < available {
        let old = buf.len();
        let want = (available - old).min(STEP);
        buf.resize(old + want, 0);
        file.read_exact(&mut buf[old..])
            .map_err(|e| ReaderError::Pdf(format!("read classic xref: {e}")))?;
        if trailer_pos.is_none() {
            let from = old.saturating_sub(b"trailer".len());
            trailer_pos = find_bytes(&buf[from..], b"trailer").map(|p| p + from);
        }
        if let Some(tp) = trailer_pos {
            if let Some(rel) = find_bytes(&buf[tp..], b"<<") {
                let start = tp + rel;
                let end = skip_pdf_value(&buf, start);
                if end < buf.len() || buf.len() == available {
                    dict_span = Some((start, end));
                    break;
                }
            }
        }
    }
    let trailer_pos =
        trailer_pos.ok_or_else(|| ReaderError::Pdf("classic xref missing trailer".into()))?;

    let mut lines = buf[..trailer_pos]
        .split(|&b| b == b'\n' || b == b'\r')
        .map(|l| l.trim_ascii())
        .filter(|l| !l.is_empty());
    let parse_num = |tok: &[u8]| -> Option<u64> { std::str::from_utf8(tok).ok()?.parse().ok() };

    let invalid = || ReaderError::Pdf("incomplete or invalid cross-reference table".into());
    if lines.next() != Some(b"xref".as_slice()) {
        return Err(invalid());
    }
    let as_index = |token| usize::try_from(parse_num(token)?).ok();
    while let Some(line) = lines.next() {
        let mut parts = line.split(|&b| is_ws(b)).filter(|t| !t.is_empty());
        let start = parts.next().and_then(as_index).ok_or_else(invalid)?;
        let count = parts.next().and_then(as_index).ok_or_else(invalid)?;
        reserve_xref_slots(xref, start, count, file_len)?;
        for slot in &mut xref[start..start + count] {
            let entry_line = lines.next().ok_or_else(invalid)?;
            if !matches!(slot, XRefSlot::Missing) {
                continue;
            }
            let mut ep = entry_line.split(|&b| is_ws(b)).filter(|t| !t.is_empty());
            let (Some(position), Some(generation), Some(flag)) = (ep.next(), ep.next(), ep.next())
            else {
                return Err(invalid());
            };
            *slot = match flag {
                b"f" => XRefSlot::Free,
                b"n" => XRefSlot::Raw {
                    offset: parse_num(position)
                        .ok_or_else(|| ReaderError::Pdf("invalid xref offset".into()))?,
                    generation: parse_num(generation)
                        .and_then(|v| u16::try_from(v).ok())
                        .ok_or_else(|| ReaderError::Pdf("invalid xref generation".into()))?,
                },
                _ => return Err(invalid()),
            };
        }
    }

    let (dict_start, dict_end) =
        dict_span.ok_or_else(|| ReaderError::Pdf("missing trailer dictionary".into()))?;
    let mut trailer_dict = buf[dict_start..dict_end].to_vec();
    blank_pdf_comments_in_slice(&mut trailer_dict);
    reject_encrypted(&trailer_dict)?;
    Ok(Trailer::new(&trailer_dict))
}

fn parse_xref_stream(
    file: &mut impl PdfSource,
    file_len: u64,
    off: u64,
    xref: &mut Vec<XRefSlot>,
) -> Result<Trailer> {
    let (dict, stream_offset) = read_object_window(file, file_len, off, None)?;
    let stream_off =
        stream_offset.ok_or_else(|| ReaderError::Pdf("xref object has no stream".into()))?;
    reject_encrypted(&dict)?;
    let size = extract_dict_int(&dict, b"Size")
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| ReaderError::Pdf("invalid xref /Size".into()))?;
    let length = extract_dict_int(&dict, b"Length")
        .ok_or_else(|| ReaderError::Pdf("xref stream missing /Length".into()))?;
    // Everything below is sized by numbers the file states about itself.
    if length < 0
        || length as u64
            > file_len
                .saturating_sub(stream_off)
                .min(MAX_XREF_STREAM_BYTES)
    {
        return Err(ReaderError::Pdf(
            "xref stream /Length runs past the file".into(),
        ));
    }
    let mut widths = xref_integers(&dict, b"W")?
        .ok_or_else(|| ReaderError::Pdf("xref stream missing /W".into()))?;
    let mut width = || {
        widths
            .next()
            .flatten()
            .filter(|&n| n <= 8)
            .ok_or_else(|| ReaderError::Pdf("invalid xref /W field width".into()))
    };
    let (w0, w1, w2) = (width()?, width()?, width()?);
    if widths.next().is_some() {
        return Err(ReaderError::Pdf("xref /W must have 3 entries".into()));
    }
    let stride = w0 + w1 + w2;
    if stride == 0 {
        return Err(ReaderError::Pdf("xref /W sum is 0".into()));
    }

    let index = xref_integers(&dict, b"Index")?;
    let trailer = Trailer::new(&dict);

    // An entry is at most 24 bytes and there cannot be more useful
    // entries than bytes in the file. Bound each filter stage as well.
    let limit = file_len.saturating_mul(24).min(MAX_XREF_STREAM_BYTES);
    let plan = pipeline::Plan::xref(&dict)?;
    let raw = pipeline::Plan::read(
        plan.as_ref(),
        file,
        stream_off,
        length as u64,
        limit as usize,
    )?;

    reserve_xref_slots(xref, 0, size, file_len)?;

    let read_be = |slice: &[u8]| -> u64 {
        let mut v = 0u64;
        for &b in slice {
            v = (v << 8) | b as u64;
        }
        v
    };

    // §7.5.8.2 Table 17. Read pairs in order without allocating an
    // integer vector proportional to a potentially very long /Index.
    // An incomplete update must not expose a previous version of a row.
    let invalid_index = || ReaderError::Pdf("invalid xref /Index".into());
    let mut previous_end = 0;
    let mut pos = 0usize;
    let mut subsection = |start: usize, count: usize| -> Result<()> {
        if start < previous_end || start > size || count > size - start {
            return Err(invalid_index());
        }
        if count > (raw.len() - pos) / stride {
            return Err(ReaderError::Pdf("truncated xref stream".into()));
        }
        previous_end = start + count;
        for slot in &mut xref[start..previous_end] {
            let typ = if w0 == 0 {
                1u64
            } else {
                read_be(&raw[pos..pos + w0])
            };
            let f1 = read_be(&raw[pos + w0..pos + w0 + w1]);
            let f2 = read_be(&raw[pos + w0 + w1..pos + stride]);
            pos += stride;

            if matches!(slot, XRefSlot::Missing) {
                let invalid = |_| ReaderError::Pdf("xref field out of range".into());
                *slot = match typ {
                    1 => XRefSlot::Raw {
                        offset: f1,
                        generation: u16::try_from(f2).map_err(invalid)?,
                    },
                    2 => XRefSlot::Compressed {
                        stm_id: u32::try_from(f1).map_err(invalid)?,
                        idx: u32::try_from(f2).map_err(invalid)?,
                    },
                    _ => XRefSlot::Free,
                };
            }
        }
        Ok(())
    };
    if let Some(mut index) = index {
        while let Some(start) = index.next() {
            subsection(
                start.ok_or_else(invalid_index)?,
                index.next().flatten().ok_or_else(invalid_index)?,
            )?;
        }
    } else {
        subsection(0, size)?;
    }

    Ok(trailer)
}

// ============================================================================
// Lightweight Comment-Safe PDF Token / Dict Helpers
// ============================================================================

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x00 | 0x0c)
}

fn is_delim(b: u8) -> bool {
    is_ws(b)
        || matches!(
            b,
            b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
        )
}

fn skip_ws(buf: &[u8], mut i: usize) -> usize {
    while i < buf.len() && is_ws(buf[i]) {
        i += 1;
    }
    i
}

fn blank_pdf_comments_in_slice(buf: &mut [u8]) {
    let mut i = 0usize;
    let len = buf.len();
    while i < len {
        match buf[i] {
            b'(' => {
                i += 1;
                let mut d = 1usize;
                while i < len && d > 0 {
                    match buf[i] {
                        b'\\' => i += 2,
                        b'(' => {
                            d += 1;
                            i += 1;
                        }
                        b')' => {
                            d -= 1;
                            i += 1;
                        }
                        _ => i += 1,
                    }
                }
            }
            b'%' => {
                while i < len && buf[i] != b'\n' && buf[i] != b'\r' {
                    buf[i] = b' ';
                    i += 1;
                }
            }
            _ => i += 1,
        }
    }
}

/// Read a regular token in an indirect-object or object-stream header.
/// Comments can contain arbitrary bytes, including non-UTF-8 text.
fn header_word<'a>(buf: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    loop {
        *pos = skip_ws(buf, *pos);
        if buf.get(*pos) != Some(&b'%') {
            break;
        }
        while *pos < buf.len() && !matches!(buf[*pos], b'\n' | b'\r') {
            *pos += 1;
        }
    }
    let start = *pos;
    while *pos < buf.len() && !is_delim(buf[*pos]) {
        *pos += 1;
    }
    (start < *pos).then(|| &buf[start..*pos])
}

fn object_header(buf: &[u8], pos: &mut usize) -> Option<ObjectRef> {
    let id = u32::try_from(parse_plain_int(header_word(buf, pos)?)?).ok()?;
    let generation = u16::try_from(parse_plain_int(header_word(buf, pos)?)?).ok()?;
    (header_word(buf, pos)? == b"obj").then_some(ObjectRef { id, generation })
}

/// Find end of an indirect object's dictionary/value before `stream` or `endobj`.
fn find_body_end(buf: &[u8], start: usize) -> Option<(usize, Option<usize>)> {
    let len = buf.len();
    let mut i = start;
    let mut d_depth = 0usize;
    let mut a_depth = 0usize;

    while i < len {
        match buf[i] {
            b'(' => {
                i += 1;
                let mut pd = 1usize;
                while i < len && pd > 0 {
                    match buf[i] {
                        b'\\' => i += 2,
                        b'(' => {
                            pd += 1;
                            i += 1;
                        }
                        b')' => {
                            pd -= 1;
                            i += 1;
                        }
                        _ => i += 1,
                    }
                }
            }
            b'%' => {
                while i < len && buf[i] != b'\n' && buf[i] != b'\r' {
                    i += 1;
                }
            }
            b'<' if i + 1 < len && buf[i + 1] == b'<' => {
                d_depth += 1;
                i += 2;
            }
            b'<' => i = skip_hex_string(buf, i),
            b'>' if i + 1 < len && buf[i + 1] == b'>' => {
                d_depth = d_depth.saturating_sub(1);
                i += 2;
                if d_depth == 0 && a_depth == 0 {
                    let body_end = i;
                    let after = skip_ws(buf, i);
                    if buf[after..].starts_with(b"stream") {
                        let k = after + 6;
                        if k < len && buf[k] == b'\r' && k + 1 < len && buf[k + 1] == b'\n' {
                            return Some((body_end, Some(k + 2)));
                        } else if k < len && (buf[k] == b'\n' || buf[k] == b'\r') {
                            return Some((body_end, Some(k + 1)));
                        }
                    }
                }
            }
            b'[' => {
                a_depth += 1;
                i += 1;
            }
            b']' => {
                a_depth = a_depth.saturating_sub(1);
                i += 1;
            }
            b'e' if d_depth == 0
                && a_depth == 0
                && buf[i..].starts_with(b"endobj")
                && (i == start || is_delim(buf[i - 1])) =>
            {
                let mut end = i;
                while end > start && is_ws(buf[end - 1]) {
                    end -= 1;
                }
                return Some((end, None));
            }
            _ => i += 1,
        }
    }
    None
}

/// A null dictionary value has the same effect as omitting the key,
/// including for inherited page attributes (§7.3.9).
pub(crate) fn dictionary_entries(
    dict: &[u8],
) -> impl Iterator<Item = (Name<'_>, usize, usize, usize)> {
    raw_dictionary_entries(dict).filter(|&(_, _, start, end)| &dict[start..end] != b"null")
}

/// Include nulls when replacing an entry so the result never contains
/// two keys with the same name. The offsets preserve the original spelling.
fn raw_dictionary_entries(dict: &[u8]) -> impl Iterator<Item = (Name<'_>, usize, usize, usize)> {
    let start = skip_ws(dict, 0);
    let mut i = if dict[start..].starts_with(b"<<") {
        start + 2
    } else {
        dict.len()
    };
    std::iter::from_fn(move || {
        while i < dict.len() {
            i = skip_ws(dict, i);
            if i >= dict.len() || dict[i..].starts_with(b">>") {
                return None;
            }
            if dict[i] != b'/' {
                i += 1;
                continue;
            }
            let key_start = i;
            i += 1;
            while i < dict.len() && !is_delim(dict[i]) {
                i += 1;
            }
            let name = Name::new(&dict[key_start + 1..i]);
            let begin = skip_ws(dict, i);
            i = skip_pdf_value(dict, begin);
            if let Some(name) = name {
                return Some((name, key_start, begin, i));
            }
        }
        None
    })
}

fn find_top_level_dict_entry(dict: &[u8], key: &[u8]) -> Option<(usize, usize, usize)> {
    dictionary_entries(dict)
        .find_map(|(name, start, begin, end)| (name.as_ref() == key).then_some((start, begin, end)))
}

/// In compact PDF syntax the end of a hex string may immediately
/// precede a dictionary terminator, as in `<ABCD>>>`.
fn skip_hex_string(buf: &[u8], start: usize) -> usize {
    memchr::memchr(b'>', &buf[start..]).map_or(buf.len(), |i| start + i + 1)
}

fn skip_pdf_value(buf: &[u8], start: usize) -> usize {
    let len = buf.len();
    if start >= len {
        return len;
    }
    match buf[start] {
        b'<' if start + 1 < len && buf[start + 1] == b'<' => {
            let mut i = start + 2;
            let mut d = 1usize;
            while i < len && d > 0 {
                match buf[i] {
                    b'(' => i = skip_literal_string(buf, i),
                    b'%' => {
                        while i < len && !matches!(buf[i], b'\n' | b'\r') {
                            i += 1;
                        }
                    }
                    b'<' if i + 1 < len && buf[i + 1] == b'<' => {
                        d += 1;
                        i += 2;
                    }
                    b'<' => i = skip_hex_string(buf, i),
                    b'>' if i + 1 < len && buf[i + 1] == b'>' => {
                        d -= 1;
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            i
        }
        b'<' => skip_hex_string(buf, start),
        b'[' => {
            let mut i = start + 1;
            let mut d = 1usize;
            while i < len && d > 0 {
                match buf[i] {
                    b'(' => i = skip_literal_string(buf, i),
                    b'%' => {
                        while i < len && !matches!(buf[i], b'\n' | b'\r') {
                            i += 1;
                        }
                    }
                    b'[' => {
                        d += 1;
                        i += 1;
                    }
                    b']' => {
                        d -= 1;
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            i
        }
        b'(' => skip_literal_string(buf, start),
        b'/' => {
            let mut i = start + 1;
            while i < len && !is_delim(buf[i]) {
                i += 1;
            }
            i
        }
        _ => {
            // Could be `N G R` indirect reference or a single primitive token.
            let mut i = start;
            while i < len && !is_delim(buf[i]) {
                i += 1;
            }
            let t1_end = i;
            if buf[start..t1_end].iter().all(|b| b.is_ascii_digit()) && t1_end > start {
                let j = skip_ws(buf, t1_end);
                let mut k = j;
                while k < len && buf[k].is_ascii_digit() {
                    k += 1;
                }
                if k > j && (k == len || is_delim(buf[k])) {
                    let m = skip_ws(buf, k);
                    if m < len && buf[m] == b'R' && (m + 1 == len || is_delim(buf[m + 1])) {
                        return m + 1;
                    }
                }
            }
            t1_end
        }
    }
}

fn skip_literal_string(buf: &[u8], start: usize) -> usize {
    let mut i = start + 1;
    let mut d = 1usize;
    while i < buf.len() && d > 0 {
        match buf[i] {
            b'\\' => i += 2,
            b'(' => {
                d += 1;
                i += 1;
            }
            b')' => {
                d -= 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    i.min(buf.len())
}

fn set_decoded_length(body: &mut Vec<u8>, len: usize) {
    for key in [b"Filter".as_slice(), b"Length", b"DecodeParms", b"DP"] {
        *body = strip_dict_key(body, key);
    }
    inject_before_dict_end(body, format!(" /Length {}", len).as_bytes());
}

fn extract_dict_value_bytes(dict: &[u8], key: &[u8]) -> Option<Vec<u8>> {
    let (_, vs, ve) = find_top_level_dict_entry(dict, key)?;
    Some(dict[vs..ve].to_vec())
}

fn extract_dict_name(dict: &[u8], key: &[u8]) -> Option<Vec<u8>> {
    let v = extract_dict_value_bytes(dict, key)?;
    let s = skip_ws(&v, 0);
    if v.get(s) == Some(&b'/') {
        Some(Name::new(&v[s + 1..])?.to_vec())
    } else {
        None
    }
}

/// Interpret a filter or parameter object as a single value or as a
/// bounded list. Each value may itself be an indirect reference.
fn filter_entries(value: &[u8]) -> Option<Vec<&[u8]>> {
    let value = value.trim_ascii();
    let Some(array) = value.strip_prefix(b"[") else {
        return Some(vec![value]);
    };
    let array = array.strip_suffix(b"]")?;
    let mut i = skip_ws(array, 0);
    let mut items = Vec::new();
    while i < array.len() {
        let end = skip_pdf_value(array, i);
        if end <= i || items.len() >= 32 {
            return None;
        }
        items.push(&array[i..end]);
        i = skip_ws(array, end);
    }
    Some(items)
}

fn extract_dict_int(dict: &[u8], key: &[u8]) -> Option<i64> {
    let v = extract_dict_value_bytes(dict, key)?;
    // Reject indirect refs (`N 0 R`) here — caller can use `extract_dict_ref`.
    if parse_single_ref(&v).is_some() {
        return None;
    }
    parse_plain_int(&v)
}

fn parse_plain_int(bytes: &[u8]) -> Option<i64> {
    std::str::from_utf8(bytes).ok()?.trim().parse::<i64>().ok()
}

fn parse_reference(bytes: &[u8]) -> Option<ObjectRef> {
    let mut parts = bytes.split(|&b| is_ws(b)).filter(|v| !v.is_empty());
    let id = std::str::from_utf8(parts.next()?).ok()?.parse().ok()?;
    let generation = std::str::from_utf8(parts.next()?).ok()?.parse().ok()?;
    (parts.next()? == b"R" && parts.next().is_none()).then_some(ObjectRef { id, generation })
}

fn parse_single_ref(bytes: &[u8]) -> Option<u32> {
    parse_reference(bytes).map(|r| r.id)
}

fn extract_dict_ref(dict: &[u8], key: &[u8]) -> Option<u32> {
    let v = extract_dict_value_bytes(dict, key)?;
    parse_single_ref(&v)
}

fn xref_integers<'a>(
    dict: &'a [u8],
    key: &[u8],
) -> Result<Option<impl Iterator<Item = Option<usize>> + 'a>> {
    let Some((_, start, end)) = find_top_level_dict_entry(dict, key) else {
        return Ok(None);
    };
    let value = &dict[start..end];
    if value == b"null" {
        return Ok(None);
    }
    let inner = value
        .strip_prefix(b"[")
        .and_then(|v| v.strip_suffix(b"]"))
        .ok_or_else(|| ReaderError::Pdf("invalid xref array".into()))?;
    Ok(Some(
        inner
            .split(|&b| is_ws(b))
            .filter(|v| !v.is_empty())
            .map(|v| usize::try_from(parse_plain_int(v)?).ok()),
    ))
}

fn parse_dict_ref_entries(dict: &[u8]) -> Vec<(Vec<u8>, u32)> {
    dictionary_entries(dict)
        .filter_map(|(name, _, start, end)| {
            Some((name.to_vec(), parse_single_ref(&dict[start..end])?))
        })
        .collect()
}

fn strip_dict_key(dict: &[u8], key: &[u8]) -> Vec<u8> {
    if let Some((ks, _, ve)) = find_top_level_dict_entry(dict, key) {
        let mut out = Vec::with_capacity(dict.len());
        out.extend_from_slice(&dict[..ks]);
        out.extend_from_slice(&dict[ve..]);
        out
    } else {
        dict.to_vec()
    }
}

fn inject_before_dict_end(dict: &mut Vec<u8>, extra: &[u8]) {
    if let Some(pos) = dict.windows(2).rposition(|w| w == b">>") {
        dict.splice(pos..pos, extra.iter().copied());
    }
}

fn find_all_refs(buf: &[u8]) -> Vec<u32> {
    let mut out = Vec::new();
    append_all_refs(buf, &mut out);
    out
}

/// Find a reference in a comment-blanked object body, skipping strings.
/// Stream payloads never pass through here. Look backwards from R so ordinary
/// dictionaries and large numeric arrays can skip directly to a candidate.
fn next_reference(buf: &[u8], mut i: usize) -> Option<(std::ops::Range<usize>, ObjectRef)> {
    while let Some(step) = memchr::memchr2(b'R', b'(', &buf[i..]) {
        let token = i + step;
        if buf[token] == b'(' {
            i = skip_literal_string(buf, token);
            continue;
        }
        i = token + 1;
        if i < buf.len() && !is_delim(buf[i]) {
            continue;
        }
        let mut start = token;
        for _ in 0..2 {
            while start > 0 && is_ws(buf[start - 1]) {
                start -= 1;
            }
            while start > 0 && buf[start - 1].is_ascii_digit() {
                start -= 1;
            }
        }
        if start > 0 && (!is_delim(buf[start - 1]) || buf[start - 1] == b'/') {
            continue;
        }
        if let Some(reference) = parse_reference(&buf[start..i]) {
            return Some((start..i, reference));
        }
    }
    None
}

/// The newest xref selects one generation per number. An older generation
/// is an undefined reference (§7.3.10), even when that number has been
/// reused. Preserve byte positions for the object-stream range cache.
fn null_undefined_references(body: &mut [u8], xref: &[XRefSlot]) {
    let mut i = 0;
    while let Some((range, reference)) = next_reference(body, i) {
        i = range.end;
        if reference.resolve(xref).is_none() {
            let target = &mut body[range];
            target[..4].copy_from_slice(b"null");
            target[4..].fill(b' ');
        }
    }
}

fn append_all_refs(buf: &[u8], out: &mut Vec<u32>) {
    let mut i = 0;
    while let Some((range, reference)) = next_reference(buf, i) {
        out.push(reference.id);
        i = range.end;
    }
}

fn remap_refs(buf: &[u8], remap: &HashMap<u32, u32>) -> Vec<u8> {
    let mut out = Vec::with_capacity(buf.len());
    let mut start = 0;
    while let Some((range, reference)) = next_reference(buf, start) {
        out.extend_from_slice(&buf[start..range.start]);
        let new_id = remap.get(&reference.id).copied().unwrap_or(reference.id);
        out.extend_from_slice(format!("{new_id} 0 R").as_bytes());
        start = range.end;
    }
    out.extend_from_slice(&buf[start..]);
    out
}

#[cfg(test)]
mod brotli_tests;
#[cfg(test)]
mod xref_tests;

#[cfg(test)]
mod optional_tests;

#[cfg(test)]
fn test_pdf(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let count = objects.len() + 1;
    let mut xref = format!("xref\n0 {count}\n0000000000 65535 f \n");
    for (i, obj) in objects.iter().enumerate() {
        xref.push_str(&format!("{:010} 00000 n \n", out.len()));
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(obj);
        out.extend_from_slice(b"\nendobj\n");
    }
    let start = out.len();
    out.extend_from_slice(xref.as_bytes());
    out.extend_from_slice(
        format!("trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n").as_bytes(),
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use std::io::Write;

    /// Build a minimal valid PDF with:
    /// - `/ImUsed`: Flate-compressed solid-blue (0, 80, 220) 64×64 RGB image
    ///   drawn strictly inside `[40..200] × [40..160]` via `cm /ImUsed Do`
    /// - `/ImUnused`: Flate-compressed solid-green (0, 255, 0) 64×64 RGB image
    ///   present in `/Resources /XObject` but NEVER referenced in `/Contents`
    /// - A solid black 100×100 square at `[240..340] × [40..140]`
    /// - A solid red 120×20 bar at `[60..180] × [90..110]` painted OVER `/ImUsed`
    fn build_content_aware_streaming_pdf() -> Vec<u8> {
        let mut blue_raw = Vec::with_capacity(64 * 64 * 3);
        for _ in 0..(64 * 64) {
            blue_raw.extend_from_slice(&[0u8, 80, 220]);
        }
        let mut enc_blue = ZlibEncoder::new(Vec::new(), Compression::fast());
        enc_blue.write_all(&blue_raw).unwrap();
        let blue_z = enc_blue.finish().unwrap();

        let mut green_raw = Vec::with_capacity(64 * 64 * 3);
        for _ in 0..(64 * 64) {
            green_raw.extend_from_slice(&[0u8, 255, 0]);
        }
        let mut enc_green = ZlibEncoder::new(Vec::new(), Compression::fast());
        enc_green.write_all(&green_raw).unwrap();
        let green_z = enc_green.finish().unwrap();

        // Page 400×200 pt (origin bottom-left):
        // 1. Draw /ImUsed into [40..200] x [40..160] (160x120)
        // 2. Draw solid black rect at [240..340] x [40..140]
        // 3. Draw solid red bar OVER /ImUsed at [60..180] x [90..110]
        let contents = b"q 160 0 0 120 40 40 cm /ImUsed Do Q\n0 0 0 rg 240 40 100 100 re f\n1 0 0 rg 60 90 120 20 re f\n";

        let mut out = Vec::new();
        out.extend_from_slice(b"%PDF-1.7\n");
        let mut offsets = [0usize; 7];

        offsets[1] = out.len();
        out.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
        offsets[2] = out.len();
        out.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Count 1 /Kids [3 0 R] >>\nendobj\n");
        offsets[3] = out.len();
        out.extend_from_slice(
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 200] /Resources << /XObject << /ImUnused 5 0 R /ImUsed 4 0 R >> >> /Contents 6 0 R >>\nendobj\n",
        );

        offsets[4] = out.len();
        out.extend_from_slice(
            format!(
                "4 0 obj\n<< /Type /XObject /Subtype /Image /Width 64 /Height 64 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length {} >>\nstream\n",
                blue_z.len()
            )
            .as_bytes(),
        );
        out.extend_from_slice(&blue_z);
        out.extend_from_slice(b"\nendstream\nendobj\n");

        offsets[5] = out.len();
        out.extend_from_slice(
            format!(
                "5 0 obj\n<< /Type /XObject /Subtype /Image /Width 64 /Height 64 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length {} >>\nstream\n",
                green_z.len()
            )
            .as_bytes(),
        );
        out.extend_from_slice(&green_z);
        out.extend_from_slice(b"\nendstream\nendobj\n");

        offsets[6] = out.len();
        out.extend_from_slice(
            format!("6 0 obj\n<< /Length {} >>\nstream\n", contents.len()).as_bytes(),
        );
        out.extend_from_slice(contents);
        out.extend_from_slice(b"\nendstream\nendobj\n");

        let xref_off = out.len();
        out.extend_from_slice(b"xref\n0 7\n0000000000 65535 f \n");
        for &off in &offsets[1..] {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!("trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n")
                .as_bytes(),
        );
        out
    }

    /// A one-page document whose cross-reference section is a classic table
    /// of `entries` slots, followed by whatever `after_eof` holds.
    fn classic_pdf(entries: usize, trailer_extra: &str, after_eof: &[u8]) -> Vec<u8> {
        let mut out: Vec<u8> = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for body in [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>",
        ] {
            offsets.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", offsets.len()).as_bytes());
        }
        let xref_off = out.len();
        out.extend_from_slice(format!("xref\n0 {entries}\n0000000000 65535 f \n").as_bytes());
        for i in 1..entries {
            match offsets.get(i - 1) {
                Some(off) => out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes()),
                None => out.extend_from_slice(b"0000000000 65535 f \n"),
            }
        }
        out.extend_from_slice(
            format!("trailer\n<< /Size {entries} /Root 1 0 R {trailer_extra}>>\n").as_bytes(),
        );
        out.extend_from_slice(after_eof);
        out.extend_from_slice(format!("startxref\n{xref_off}\n%%EOF\n").as_bytes());
        out
    }

    fn open_bytes(name: &str, bytes: &[u8]) -> Result<StreamingPdf> {
        let tmp = std::env::temp_dir().join(format!(
            "reader_core_stream_{name}_{}.pdf",
            std::process::id()
        ));
        std::fs::write(&tmp, bytes).unwrap();
        let opened = StreamingPdf::open(&tmp);
        let _ = std::fs::remove_file(&tmp);
        opened
    }

    /// What follows a classic table is the next revision's objects, or a
    /// linearised file's first page: binary, and no part of the table.
    #[test]
    fn a_long_classic_table_followed_by_binary_data_opens() {
        // 5,000 slots is a 100 KiB table: past any fixed first window.
        let binary: Vec<u8> = (0..4096u32).map(|i| (i * 197 + 131) as u8).collect();
        let pdf = classic_pdf(5_000, "", &binary);
        let doc = open_bytes("binary_tail", &pdf).expect("the table is read as bytes");
        assert_eq!(doc.page_count(), 1);
    }

    #[test]
    fn an_encrypted_document_is_refused_at_open() {
        let pdf = classic_pdf(4, "/Encrypt 9 0 R ", b"");
        assert!(open_bytes("encrypted", &pdf).is_err());
    }

    #[test]
    fn a_trailer_cut_off_before_its_end_is_an_error_and_not_a_panic() {
        let mut pdf = classic_pdf(4, "", b"");
        let cut = pdf.windows(2).rposition(|w| w == b">>").unwrap();
        pdf.drain(cut..cut + 2);
        let _ = open_bytes("cut_trailer", &pdf);
    }

    #[test]
    fn a_table_claiming_more_objects_than_the_file_has_bytes_is_refused() {
        let pdf = classic_pdf(4, "", b"");
        let text = String::from_utf8(pdf).unwrap();
        let huge = text.replacen("xref\n0 4\n", "xref\n0 99999999999\n", 1);
        assert!(open_bytes("huge_count", huge.as_bytes()).is_err());
    }

    #[test]
    fn streaming_huge_image_respects_contents_ctm_and_other_elements() {
        let pdf_bytes = build_content_aware_streaming_pdf();
        let tmp = std::env::temp_dir().join(format!(
            "reader_core_stream_ctm_test_{}.pdf",
            std::process::id()
        ));
        std::fs::write(&tmp, &pdf_bytes).unwrap();

        let mut spdf = StreamingPdf::open(&tmp).unwrap();
        let (page_id, page_obj, inherited) = spdf.locate_page(0).unwrap();
        // Trigger streaming downscale on our 64×64×3 = 12,288 B images via threshold 4096.
        let standalone = spdf
            .materialize_single_page_pdf_with_threshold(
                page_id,
                &page_obj,
                &inherited,
                PageTarget::Fit(400),
                4096,
            )
            .unwrap();
        let _ = std::fs::remove_file(&tmp);

        let fast = FastPdf::open(standalone).unwrap();
        let raster = fast.render_fit(0, 400).unwrap();
        assert_eq!((raster.width, raster.height), (400, 200));

        let px = |x: u32, y_top: u32| -> [u8; 3] {
            let off = ((y_top * raster.width + x) * 4) as usize;
            [raster.rgba[off], raster.rgba[off + 1], raster.rgba[off + 2]]
        };

        // Outside all shapes (top-left margin): pure white, NOT green /ImUnused or stretched /ImUsed!
        assert_eq!(px(10, 10), [255, 255, 255]);
        // Inside /ImUsed [40..200] x [40..160] (PDF y=140 => top-down y=60): blue (0, 80, 220)
        assert_eq!(px(100, 60), [0, 80, 220]);
        // Red bar painted OVER /ImUsed (PDF y=100 => top-down y=100): red (255, 0, 0)
        assert_eq!(px(120, 100), [255, 0, 0]);
        // Black square [240..340] x [40..140] (PDF y=90 => top-down y=110): black (0, 0, 0)
        assert_eq!(px(290, 110), [0, 0, 0]);
    }
}
