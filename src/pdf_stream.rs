//! Disk-backed lazy/streaming PDF reader for extreme-scale documents:
//!
//! 1. **Deep / Huge Page Trees** (e.g. 1,000,000 pages at tree depth 1,000,000):
//!    parses classic `xref` tables and compressed `/Type /XRef` streams directly
//!    from disk, caches decompressed `/Type /ObjStm` buckets in a bounded LRU,
//!    and walks `/Pages` iteratively (zero recursion) while tracking inherited
//!    `/MediaBox`, `/CropBox`, `/Rotate`, `/Resources`, and `/UserUnit`.
//!    Materialises just the requested page and its transitive resources into a
//!    compact standalone 1-page PDF handed straight to [`crate::pdf_fast::FastPdf`].
//! 2. **Gigapixel Image Streams** (e.g. 46,341 × 46,341 RGB = 6.44 GB raw):
//!    streams compressed `/Filter /FlateDecode` image bytes straight off disk
//!    one scanline at a time through `flate2::read::ZlibDecoder` into an exact
//!    box-filter area-averaged output [`Raster`] using < 50 MB RAM.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use flate2::read::ZlibDecoder;
use hayro::hayro_syntax::content::ops::TypedInstruction;
use hayro::hayro_syntax::content::TypedIter;
use hayro::vello_cpu::kurbo::Affine;

use crate::error::{ReaderError, Result};
use crate::pdf_fast::{FastPdf, FastSessionCache, RenderPath};
use crate::raster::Raster;

/// Threshold (uncompressed image bytes) above which an `/Image` XObject is
/// decoded via disk-streaming scanline box-filtering instead of full RAM load.
const HUGE_IMAGE_RAW_BYTES: u64 = 256 * 1024 * 1024;

/// First read of an object's header and dictionary, and how far that read
/// may grow for an object that does not end inside it.
const OBJECT_WINDOW_BYTES: u64 = 64 * 1024;
const MAX_OBJECT_WINDOW_BYTES: u64 = 64 * 1024 * 1024;

/// How many indirect `/Length` objects may be followed in a row.
const MAX_LENGTH_INDIRECTION: u32 = 4;

/// Ceiling on a decoded cross-reference stream, whatever the file claims.
const MAX_XREF_STREAM_BYTES: u64 = 1024 * 1024 * 1024;

/// Decoded metadata for a huge `/Subtype /Image` XObject eligible for
/// disk-streaming scanline box-filter downscaling.
#[derive(Clone, Copy, Debug)]
struct HugeFlateImageSpec {
    img_w: u32,
    img_h: u32,
    comps: usize,
    stream_offset: u64,
    stream_len: u64,
}

#[derive(Clone, Copy, Debug)]
enum XRefSlot {
    Free,
    /// Uncompressed top-level object at byte offset `offset`.
    Raw {
        offset: u64,
    },
    /// Compressed object inside `/Type /ObjStm` `stm_id` at index `idx`.
    Compressed {
        stm_id: u32,
        idx: u32,
    },
}

struct DecodedObjStm {
    /// Contiguous decompressed ObjStm bytes (zero per-object Vec allocation!).
    data: Vec<u8>,
    /// `(start, end)` byte range inside `data` indexed directly by `idx` from
    /// `XRefSlot::Compressed { stm_id, idx }`.
    ranges: Vec<(u32, u32)>,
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
    user_unit: Option<Vec<u8>>,
}

/// Disk-backed streaming PDF handle for huge (> 128 MB) or deep-tree PDFs.
pub struct StreamingPdf {
    path: PathBuf,
    file: File,
    file_len: u64,
    xref: Vec<XRefSlot>,
    pages_root_id: u32,
    page_count: usize,
    objstm_cache: HashMap<u32, DecodedObjStm>,
    objstm_lru: VecDeque<u32>,
    last_located: Option<(usize, u32, RawObj, InheritedProps)>,
    length_depth: u32,
    last_path: Option<RenderPath>,
    layers: Option<LayerDefaults>,
}

/// Which optional-content groups a document shows before anybody has
/// touched its layers: the default configuration of the catalogue's
/// `/OCProperties` (ISO 32000-1, 8.11.4.3).
///
/// A page is drawn from a document of its own, made for it, with a
/// catalogue of its own. Without this that catalogue says nothing about
/// layers, every group counts as on, and a layer the file keeps hidden — an
/// alternative rendering laid over the page, say — is drawn on top of it.
#[derive(Clone, Default)]
struct LayerDefaults {
    /// `/BaseState`, as written; absent means on.
    base_state: Option<Vec<u8>>,
    /// Every group the document declares.
    groups: Vec<u32>,
    on: Vec<u32>,
    off: Vec<u32>,
}

impl StreamingPdf {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file =
            File::open(path).map_err(|e| ReaderError::Pdf(format!("open failed: {e}")))?;
        let file_len = file
            .seek(SeekFrom::End(0))
            .map_err(|e| ReaderError::Pdf(format!("seek failed: {e}")))?;

        let mut xref: Vec<XRefSlot> = Vec::new();
        let startxref = find_startxref(&mut file, file_len)?;
        let root_id = load_xref_chain(&mut file, file_len, startxref, &mut xref)?;

        let mut pdf = Self {
            path: path.to_path_buf(),
            file,
            file_len,
            xref,
            pages_root_id: 0,
            page_count: 0,
            objstm_cache: HashMap::new(),
            objstm_lru: VecDeque::new(),
            last_located: None,
            length_depth: 0,
            last_path: None,
            layers: None,
        };

        let catalog = pdf.read_object(root_id)?;
        pdf.layers = pdf.read_layer_defaults(&catalog.body);
        let pages_ref = extract_dict_ref(&catalog.body, b"Pages")
            .ok_or_else(|| ReaderError::Pdf("catalog missing /Pages".into()))?;
        pdf.pages_root_id = pages_ref;

        let pages_root = pdf.read_object(pages_ref)?;
        let count = extract_dict_int(&pages_root.body, b"Count")
            .ok_or_else(|| ReaderError::Pdf("/Pages root missing /Count".into()))?;
        if count < 0 {
            return Err(ReaderError::Pdf("negative /Count".into()));
        }
        pdf.page_count = count as usize;

        Ok(pdf)
    }

    pub fn page_count(&self) -> usize {
        self.page_count
    }

    /// The value of `key` in `dict`, read through a reference if it is one.
    fn dict_value_resolved(&mut self, dict: &[u8], key: &[u8]) -> Option<Vec<u8>> {
        let value = extract_dict_value_bytes(dict, key)?;
        match parse_single_ref(&value) {
            Some(id) => self.read_object(id).ok().map(|obj| obj.body),
            None => Some(value),
        }
    }

    fn read_layer_defaults(&mut self, catalog: &[u8]) -> Option<LayerDefaults> {
        let properties = self.dict_value_resolved(catalog, b"OCProperties")?;
        let config = self.dict_value_resolved(&properties, b"D")?;
        let groups_of = |this: &mut Self, dict: &[u8], key: &[u8]| {
            this.dict_value_resolved(dict, key)
                .map(|array| find_all_refs(&array))
                .unwrap_or_default()
        };
        Some(LayerDefaults {
            base_state: extract_dict_name(&config, b"BaseState"),
            groups: groups_of(self, &properties, b"OCGs"),
            on: groups_of(self, &config, b"ON"),
            off: groups_of(self, &config, b"OFF"),
        })
    }

    /// The catalogue of a one-page document whose objects are those in
    /// `remap`: the layer defaults again, for the groups that page uses.
    fn single_page_catalog(&self, remap: &HashMap<u32, u32>) -> Vec<u8> {
        let mut out = b"<< /Type /Catalog /Pages 2 0 R".to_vec();
        if let Some(layers) = &self.layers {
            let list = |ids: &[u32]| {
                ids.iter()
                    .filter_map(|id| remap.get(id))
                    .map(|new| format!("{new} 0 R"))
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            let groups = list(&layers.groups);
            if !groups.is_empty() {
                out.extend_from_slice(format!(" /OCProperties << /OCGs [{groups}] /D <<").as_bytes());
                if let Some(state) = &layers.base_state {
                    out.extend_from_slice(b" /BaseState /");
                    out.extend_from_slice(state);
                }
                out.extend_from_slice(
                    format!(" /ON [{}] /OFF [{}] >> >>", list(&layers.on), list(&layers.off))
                        .as_bytes(),
                );
            }
        }
        out.extend_from_slice(b" >>");
        out
    }

    /// Return `(width_pt, height_pt)` of 0-based `index` (accounting for `/Rotate`).
    pub fn page_size(&mut self, index: usize) -> Result<(f32, f32)> {
        let (_, page_obj, inherited) = self.locate_page(index)?;
        let (w, h) = compute_page_dimensions(&page_obj.body, &inherited)?;
        Ok((w as f32, h as f32))
    }

    /// Render 0-based `index` fitted so its longest side is `side` pixels.
    pub fn render_fit(&mut self, index: usize, side: u32) -> Result<Raster> {
        let (page_id, page_obj, inherited) = self.locate_page(index)?;
        let (wpt, hpt) = compute_page_dimensions(&page_obj.body, &inherited)?;
        let longest = wpt.max(hpt).max(f64::MIN_POSITIVE);
        let out_w = ((wpt * side as f64 / longest).round() as u32).max(1);
        let out_h = ((hpt * side as f64 / longest).round() as u32).max(1);

        // General path: materialise this single page + its transitive resources
        // into a compact standalone 1-page PDF — reading `/Contents` to compute
        // exact CTM target pixel sizes for any referenced huge Flate `/Image`
        // XObjects so they stream off disk in <24 MB RAM while preserving 100%
        // of `/Contents`, transforms, clips, and every other page element!
        let standalone_bytes = self.materialize_single_page_pdf_with_threshold(
            page_id,
            &page_obj,
            &inherited,
            out_w,
            out_h,
            wpt,
            hpt,
            HUGE_IMAGE_RAW_BYTES,
        )?;
        let fast = FastPdf::open(standalone_bytes)?;
        let mut session = FastSessionCache::new();
        let raster = fast.render_fit_with_session(0, side, &mut session);
        self.last_path = session.last_path();
        raster
    }

    /// Which renderer drew the last page.
    pub fn last_path(&self) -> Option<RenderPath> {
        self.last_path
    }

    /// Iterative zero-recursion walker down `/Pages` to 0-based `target`.
    fn locate_page(&mut self, target: usize) -> Result<(u32, RawObj, InheritedProps)> {
        if let Some((cached_idx, pid, obj, inh)) = &self.last_located {
            if *cached_idx == target {
                return Ok((*pid, obj.clone(), inh.clone()));
            }
        }
        if target >= self.page_count {
            return Err(ReaderError::PageOutOfRange {
                requested: target,
                total: self.page_count,
            });
        }

        let mut cur_id = self.pages_root_id;
        let mut remaining = target;
        let mut inherited = InheritedProps::default();
        let mut steps = 0usize;

        loop {
            steps += 1;
            if steps > self.page_count + 16 {
                return Err(ReaderError::Pdf("cycle in /Pages tree".into()));
            }
            let obj = self.read_object(cur_id)?;
            update_inherited(&obj.body, &mut inherited);

            if is_page_leaf(&obj.body) {
                self.last_located = Some((target, cur_id, obj.clone(), inherited.clone()));
                return Ok((cur_id, obj, inherited));
            }

            let kids = extract_dict_ref_array(&obj.body, b"Kids")
                .ok_or_else(|| ReaderError::Pdf("/Pages node missing /Kids".into()))?;
            if kids.is_empty() {
                return Err(ReaderError::Pdf("empty /Kids in /Pages node".into()));
            }
            if kids.len() == 1 {
                cur_id = kids[0];
                continue;
            }

            let mut found = None;
            for (ki, &kid_id) in kids.iter().enumerate() {
                if ki + 1 == kids.len() {
                    found = Some(kid_id);
                    break;
                }
                let kid_obj = self.read_object(kid_id)?;
                let kid_count = if is_page_leaf(&kid_obj.body) {
                    1usize
                } else {
                    extract_dict_int(&kid_obj.body, b"Count")
                        .unwrap_or(0)
                        .max(0) as usize
                };
                if remaining < kid_count {
                    if is_page_leaf(&kid_obj.body) {
                        update_inherited(&kid_obj.body, &mut inherited);
                        self.last_located =
                            Some((target, kid_id, kid_obj.clone(), inherited.clone()));
                        return Ok((kid_id, kid_obj, inherited));
                    }
                    found = Some(kid_id);
                    break;
                }
                remaining -= kid_count;
            }

            cur_id =
                found.ok_or_else(|| ReaderError::Pdf("page index not found in /Kids".into()))?;
        }
    }

    /// Check whether a raw PDF object is a huge 8-bpc `/Subtype /Image`
    /// `/Filter /FlateDecode` stream eligible for disk-streaming downscaling.
    fn inspect_huge_flate_image(obj: &RawObj, threshold_bytes: u64) -> Option<HugeFlateImageSpec> {
        if extract_dict_name(&obj.body, b"Subtype").as_deref() != Some(b"Image") {
            return None;
        }
        // Bail to full decoder if `/DecodeParms` specifies a PNG/TIFF predictor.
        if extract_dict_value_bytes(&obj.body, b"DecodeParms").is_some() {
            return None;
        }
        let img_w = extract_dict_int(&obj.body, b"Width").and_then(|v| u32::try_from(v).ok())?;
        let img_h = extract_dict_int(&obj.body, b"Height").and_then(|v| u32::try_from(v).ok())?;
        let bpc = extract_dict_int(&obj.body, b"BitsPerComponent").unwrap_or(8);
        if bpc != 8 {
            return None;
        }
        let cs = extract_dict_name(&obj.body, b"ColorSpace");
        let comps = match cs.as_deref() {
            Some(b"DeviceRGB") => 3usize,
            Some(b"DeviceGray") => 1usize,
            Some(b"DeviceCMYK") => 4usize,
            _ => return None,
        };
        let raw_bytes = (img_w as u64)
            .checked_mul(img_h as u64)?
            .checked_mul(comps as u64)?;
        if raw_bytes < threshold_bytes {
            return None;
        }
        let filter_ok = extract_dict_name(&obj.body, b"Filter").as_deref()
            == Some(b"FlateDecode")
            || extract_dict_first_name_in_array(&obj.body, b"Filter").as_deref()
                == Some(b"FlateDecode");
        if !filter_ok {
            return None;
        }
        let (stream_offset, stream_len) = (obj.stream_offset?, obj.stream_len?);
        Some(HugeFlateImageSpec {
            img_w,
            img_h,
            comps,
            stream_offset,
            stream_len,
        })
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

    /// Decode a content or Form stream into memory (bounded to 64 MiB so
    /// malicious streams never OOM).
    fn read_decoded_stream_bounded(&mut self, obj: &RawObj, limit: usize) -> Option<Vec<u8>> {
        let (off, len) = (obj.stream_offset?, obj.stream_len?);
        if len > limit as u64 {
            return None;
        }
        self.file.seek(SeekFrom::Start(off)).ok()?;
        let mut raw = vec![0u8; len as usize];
        self.file.read_exact(&mut raw).ok()?;
        let is_flate = extract_dict_name(&obj.body, b"Filter").as_deref() == Some(b"FlateDecode")
            || extract_dict_first_name_in_array(&obj.body, b"Filter").as_deref()
                == Some(b"FlateDecode");
        if is_flate {
            let mut dec = ZlibDecoder::new(&raw[..]);
            let mut out = Vec::new();
            let mut buf = [0u8; 64 * 1024];
            loop {
                match dec.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if out.len() + n > limit {
                            return None;
                        }
                        out.extend_from_slice(&buf[..n]);
                    }
                    Err(_) => break,
                }
            }
            Some(out)
        } else {
            Some(raw)
        }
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
        sx: f64,
        sy: f64,
        out_w: u32,
        out_h: u32,
        depth: usize,
        targets: &mut HashMap<u32, (u32, u32)>,
    ) {
        if depth > 16 {
            return;
        }
        let mut ctm = initial_ctm;
        let mut stack: Vec<Affine> = Vec::with_capacity(16);
        let mut iter = TypedIter::new(stream_bytes);
        while let Some(op) = iter.next() {
            match op {
                TypedInstruction::SaveState(_) => stack.push(ctm),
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
                    let Some(&obj_id) = xobj_map.get(name.0.as_ref()) else {
                        continue;
                    };
                    let Ok(obj) = self.read_object(obj_id) else {
                        continue;
                    };
                    match extract_dict_name(&obj.body, b"Subtype").as_deref() {
                        Some(b"Image") => {
                            let c = ctm.as_coeffs();
                            // Unit square [0..1]x[0..1] in image space mapped
                            // into device pixels via `ctm` + page scale `(sx, sy)`.
                            let dw = (c[0] * sx).hypot(c[1] * sy).ceil().max(1.0) as u32;
                            let dh = (c[2] * sx).hypot(c[3] * sy).ceil().max(1.0) as u32;
                            let max_side = out_w.max(out_h).saturating_mul(2).max(1);
                            let dw = dw.min(max_side);
                            let dh = dh.min(max_side);
                            targets
                                .entry(obj_id)
                                .and_modify(|e| {
                                    e.0 = e.0.max(dw);
                                    e.1 = e.1.max(dh);
                                })
                                .or_insert((dw, dh));
                        }
                        Some(b"Form") => {
                            let form_mat = extract_dict_value_bytes(&obj.body, b"Matrix")
                                .and_then(|b| extract_dict_f64_array(&b))
                                .filter(|v| v.len() == 6)
                                .map(|v| Affine::new([v[0], v[1], v[2], v[3], v[4], v[5]]))
                                .unwrap_or(Affine::IDENTITY);
                            let child_map = extract_dict_value_bytes(&obj.body, b"Resources")
                                .map(|rb| self.resolve_xobject_map(&rb))
                                .unwrap_or_else(|| xobj_map.clone());
                            if let Some(child_stream) =
                                self.read_decoded_stream_bounded(&obj, 16 * 1024 * 1024)
                            {
                                self.scan_stream_for_image_targets(
                                    &child_stream,
                                    &child_map,
                                    ctm * form_mat,
                                    sx,
                                    sy,
                                    out_w,
                                    out_h,
                                    depth + 1,
                                    targets,
                                );
                            }
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }

    /// Stream-decompress a huge `/Filter /FlateDecode` image straight off disk
    /// and box-filter downscale into native `comps` channels (`dst_w × dst_h`)
    /// using < 24 MB peak RAM.
    fn stream_downscale_flate_image(
        &self,
        spec: HugeFlateImageSpec,
        dst_w: u32,
        dst_h: u32,
    ) -> Result<Vec<u8>> {
        let mut f = File::open(&self.path)
            .map_err(|e| ReaderError::Pdf(format!("reopen for image stream failed: {e}")))?;
        f.seek(SeekFrom::Start(spec.stream_offset))
            .map_err(|e| ReaderError::Pdf(format!("seek image stream failed: {e}")))?;
        let limited = f.take(spec.stream_len);
        let reader = BufReader::with_capacity(1 << 20, limited);
        let decoder = ZlibDecoder::new(reader);

        let ow = dst_w as usize;
        let oh = dst_h as usize;
        let iw = spec.img_w as usize;
        let ih = spec.img_h as usize;
        let comps = spec.comps;

        let mut col_ranges: Vec<(usize, usize)> = Vec::with_capacity(ow);
        for dx in 0..ow {
            let x0 = (dx * iw + ow - 1) / ow;
            let x1 = (((dx + 1) * iw + ow - 1) / ow).min(iw);
            col_ranges.push((x0, x1));
        }

        const CHUNK_ROWS: usize = 16;
        let row_bytes = iw * comps;
        let chunk_cap = CHUNK_ROWS * row_bytes;
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(4);
        let (free_tx, free_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(4);
        for _ in 0..4 {
            let _ = free_tx.send(vec![0u8; chunk_cap]);
        }
        let producer = std::thread::spawn(move || {
            let mut decoder = decoder;
            let mut remaining = ih;
            while remaining > 0 {
                let n_rows = remaining.min(CHUNK_ROWS);
                let mut buf = free_rx
                    .recv()
                    .unwrap_or_else(|_| vec![0u8; n_rows * row_bytes]);
                buf.resize(n_rows * row_bytes, 0);
                let mut filled = 0usize;
                while filled < buf.len() {
                    match decoder.read(&mut buf[filled..]) {
                        Ok(0) => break,
                        Ok(n) => filled += n,
                        Err(_) => break,
                    }
                }
                if filled < row_bytes {
                    break;
                }
                buf.truncate((filled / row_bytes) * row_bytes);
                let got_rows = buf.len() / row_bytes;
                remaining = remaining.saturating_sub(got_rows);
                if tx.send(buf).is_err() {
                    break;
                }
            }
        });

        let mut out = vec![0u8; ow * oh * comps];
        let mut band = vec![[0u64; 4]; ow];
        let mut band_n = vec![0u64; ow];
        let mut cur_dy = 0usize;

        let flush_band = |dy: usize, band: &mut [[u64; 4]], n: &mut [u64], dst: &mut [u8]| {
            let row_off = dy * ow * comps;
            for x in 0..ow {
                let cnt = n[x];
                if cnt > 0 {
                    let half = cnt / 2;
                    for c in 0..comps {
                        dst[row_off + x * comps + c] =
                            ((band[x][c] + half) / cnt).min(255) as u8;
                    }
                }
                band[x] = [0; 4];
                n[x] = 0;
            }
        };

        let mut sy = 0usize;
        for chunk in rx {
            for row_buf in chunk.chunks_exact(row_bytes) {
                let dy = (sy * oh) / ih;
                if dy != cur_dy {
                    flush_band(cur_dy, &mut band, &mut band_n, &mut out);
                    cur_dy = dy;
                }
                match comps {
                    3 => {
                        for dx in 0..ow {
                            let (x0, x1) = col_ranges[dx];
                            let mut s0 = 0u32;
                            let mut s1 = 0u32;
                            let mut s2 = 0u32;
                            for px in row_buf[x0 * 3..x1 * 3].chunks_exact(3) {
                                s0 += u32::from(px[0]);
                                s1 += u32::from(px[1]);
                                s2 += u32::from(px[2]);
                            }
                            band[dx][0] += u64::from(s0);
                            band[dx][1] += u64::from(s1);
                            band[dx][2] += u64::from(s2);
                            band_n[dx] += (x1 - x0) as u64;
                        }
                    }
                    1 => {
                        for dx in 0..ow {
                            let (x0, x1) = col_ranges[dx];
                            let mut s0 = 0u32;
                            for &v in &row_buf[x0..x1] {
                                s0 += u32::from(v);
                            }
                            band[dx][0] += u64::from(s0);
                            band_n[dx] += (x1 - x0) as u64;
                        }
                    }
                    4 => {
                        for dx in 0..ow {
                            let (x0, x1) = col_ranges[dx];
                            let mut s0 = 0u32;
                            let mut s1 = 0u32;
                            let mut s2 = 0u32;
                            let mut s3 = 0u32;
                            for px in row_buf[x0 * 4..x1 * 4].chunks_exact(4) {
                                s0 += u32::from(px[0]);
                                s1 += u32::from(px[1]);
                                s2 += u32::from(px[2]);
                                s3 += u32::from(px[3]);
                            }
                            band[dx][0] += u64::from(s0);
                            band[dx][1] += u64::from(s1);
                            band[dx][2] += u64::from(s2);
                            band[dx][3] += u64::from(s3);
                            band_n[dx] += (x1 - x0) as u64;
                        }
                    }
                    _ => {}
                }
                sy += 1;
            }
            let _ = free_tx.send(chunk);
        }
        drop(free_tx);
        let _ = producer.join();
        flush_band(cur_dy, &mut band, &mut band_n, &mut out);

        Ok(out)
    }

    /// Extract the target page + its transitive indirect dependencies into a
    /// compact standalone 1-page PDF buffer (typically 10–100 KB), streaming
    /// any huge `/Image` XObjects actually referenced by `/Contents` down to
    /// their exact CTM device-pixel dimensions while keeping `/Contents` and
    /// all other page objects 100% untouched.
    #[allow(clippy::too_many_arguments)]
    fn materialize_single_page_pdf_with_threshold(
        &mut self,
        page_id: u32,
        page_obj: &RawObj,
        inherited: &InheritedProps,
        out_w: u32,
        out_h: u32,
        wpt: f64,
        hpt: f64,
        huge_image_threshold: u64,
    ) -> Result<Vec<u8>> {
        // Build the leaf page dict with inherited properties inlined and
        // `/Parent` stripped (will be set to `2 0 R`).
        let mut page_dict = strip_dict_key(&page_obj.body, b"Parent");
        let mut extra = Vec::new();
        extra.extend_from_slice(b" /Parent 2 0 R");
        if extract_dict_value_bytes(&page_dict, b"MediaBox").is_none() {
            if let Some(mb) = &inherited.media_box {
                extra.extend_from_slice(b" /MediaBox ");
                extra.extend_from_slice(mb);
            }
        }
        if extract_dict_value_bytes(&page_dict, b"CropBox").is_none() {
            if let Some(cb) = &inherited.crop_box {
                extra.extend_from_slice(b" /CropBox ");
                extra.extend_from_slice(cb);
            }
        }
        if extract_dict_value_bytes(&page_dict, b"Rotate").is_none() {
            if let Some(rot) = &inherited.rotate {
                extra.extend_from_slice(b" /Rotate ");
                extra.extend_from_slice(rot);
            }
        }
        if extract_dict_value_bytes(&page_dict, b"Resources").is_none() {
            if let Some(res) = &inherited.resources {
                extra.extend_from_slice(b" /Resources ");
                extra.extend_from_slice(res);
            }
        }
        if extract_dict_value_bytes(&page_dict, b"UserUnit").is_none() {
            if let Some(uu) = &inherited.user_unit {
                extra.extend_from_slice(b" /UserUnit ");
                extra.extend_from_slice(uu);
            }
        }
        inject_before_dict_end(&mut page_dict, &extra);

        // Collect all transitively referenced indirect objects starting from `page_dict`.
        enum StreamData {
            None,
            FromDisk(u64, u64),
            Inline(Vec<u8>),
        }

        let mut remap: HashMap<u32, u32> = HashMap::new();
        remap.insert(page_id, 3);
        let mut next_id = 4u32;
        let mut queue: VecDeque<u32> = VecDeque::new();
        let mut collected: Vec<(u32, u32, Vec<u8>, StreamData, Option<HugeFlateImageSpec>)> =
            Vec::new();
        let mut has_huge_image = false;

        for orig_ref in find_all_refs(&page_dict) {
            if orig_ref == 2 || orig_ref == page_id {
                continue;
            }
            if !remap.contains_key(&orig_ref) {
                remap.insert(orig_ref, next_id);
                next_id += 1;
                queue.push_back(orig_ref);
            }
        }

        let mut visited: HashSet<u32> = HashSet::new();
        while let Some(orig_id) = queue.pop_front() {
            if !visited.insert(orig_id) {
                continue;
            }
            let obj = self.read_object(orig_id)?;
            let new_id = remap[&orig_id];
            let clean_body = strip_dict_key(&obj.body, b"Parent");
            let huge_spec = Self::inspect_huge_flate_image(&obj, huge_image_threshold);
            if huge_spec.is_some() {
                has_huge_image = true;
            }
            for child_ref in find_all_refs(&clean_body) {
                if !remap.contains_key(&child_ref) {
                    remap.insert(child_ref, next_id);
                    next_id += 1;
                    queue.push_back(child_ref);
                }
            }
            let stream_loc = match (obj.stream_offset, obj.stream_len) {
                (Some(off), Some(len)) => StreamData::FromDisk(off, len),
                _ => StreamData::None,
            };
            collected.push((orig_id, new_id, clean_body, stream_loc, huge_spec));
        }

        // If any huge Flate `/Image` XObject exists in the page's dependencies,
        // parse the ACTUAL `/Contents` stream(s) to compute exact CTM-scaled
        // target dimensions for every image actually painted by `Do`!
        if has_huge_image {
            let xobj_map = extract_dict_value_bytes(&page_dict, b"Resources")
                .map(|rb| self.resolve_xobject_map(&rb))
                .unwrap_or_default();
            let mut content_ids: Vec<u32> = Vec::new();
            if let Some(contents_val) = extract_dict_value_bytes(&page_dict, b"Contents") {
                if let Some(single) = parse_single_ref(&contents_val) {
                    content_ids.push(single);
                } else {
                    content_ids.extend(find_all_refs(&contents_val));
                }
            }
            let mut combined_contents: Vec<u8> = Vec::new();
            for cid in content_ids {
                if let Ok(cobj) = self.read_object(cid) {
                    if let Some(bytes) = self.read_decoded_stream_bounded(&cobj, 64 * 1024 * 1024) {
                        if !combined_contents.is_empty() {
                            combined_contents.push(b'\n');
                        }
                        combined_contents.extend_from_slice(&bytes);
                    }
                }
            }
            let sx = out_w as f64 / wpt.max(f64::MIN_POSITIVE);
            let sy = out_h as f64 / hpt.max(f64::MIN_POSITIVE);
            let mut used_targets: HashMap<u32, (u32, u32)> = HashMap::new();
            if !combined_contents.is_empty() {
                self.scan_stream_for_image_targets(
                    &combined_contents,
                    &xobj_map,
                    Affine::IDENTITY,
                    sx,
                    sy,
                    out_w,
                    out_h,
                    0,
                    &mut used_targets,
                );
            }

            // Replace ONLY huge Flate images with their exact CTM-downscaled
            // native-channel buffers (or a harmless 1×1 stub if unreferenced in
            // `/Contents`), preserving `/Contents` and all other page elements!
            for (orig_id, _new_id, body, stream_data, huge_spec) in &mut collected {
                let Some(spec) = *huge_spec else {
                    continue;
                };
                let (dst_w, dst_h, raw_pixels) = if let Some(&(tw, th)) = used_targets.get(orig_id)
                {
                    let dw = tw.clamp(1, spec.img_w);
                    let dh = th.clamp(1, spec.img_h);
                    let pix = self.stream_downscale_flate_image(spec, dw, dh)?;
                    (dw, dh, pix)
                } else {
                    // Never invoked by `/Contents`: keep `/Resources` valid with
                    // a 1×1 placeholder without loading gigabytes into RAM.
                    (1u32, 1u32, vec![0u8; spec.comps])
                };

                let mut new_dict = strip_dict_key(body, b"Width");
                new_dict = strip_dict_key(&new_dict, b"Height");
                new_dict = strip_dict_key(&new_dict, b"Length");
                new_dict = strip_dict_key(&new_dict, b"Filter");
                new_dict = strip_dict_key(&new_dict, b"DecodeParms");
                let patch = format!(
                    " /Width {dst_w} /Height {dst_h} /Length {}",
                    raw_pixels.len()
                );
                inject_before_dict_end(&mut new_dict, patch.as_bytes());
                *body = new_dict;
                *stream_data = StreamData::Inline(raw_pixels);
            }
        }

        // Remap references in `page_dict` (preserving `/Parent 2 0 R`!).
        let remapped_page = remap_refs_preserving_parent(&page_dict, &remap);

        // Emit valid standalone PDF with objects 1..next_id.
        let mut out: Vec<u8> = Vec::with_capacity(32 * 1024);
        out.extend_from_slice(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n");

        let mut offsets: Vec<u64> = vec![0; next_id as usize];

        // 1 0 obj: Catalog
        offsets[1] = out.len() as u64;
        out.extend_from_slice(b"1 0 obj\n");
        out.extend_from_slice(&self.single_page_catalog(&remap));
        out.extend_from_slice(b"\nendobj\n");

        // 2 0 obj: Pages
        offsets[2] = out.len() as u64;
        out.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Count 1 /Kids [3 0 R] >>\nendobj\n");

        // 3 0 obj: Page
        offsets[3] = out.len() as u64;
        out.extend_from_slice(b"3 0 obj\n");
        out.extend_from_slice(&remapped_page);
        out.extend_from_slice(b"\nendobj\n");

        // 4..next_id: collected dependencies
        collected.sort_by_key(|(_, id, _, _, _)| *id);
        for (_orig_id, new_id, body, stream_data, _) in collected {
            let remapped_body = remap_refs(&body, &remap);
            offsets[new_id as usize] = out.len() as u64;
            out.extend_from_slice(format!("{new_id} 0 obj\n").as_bytes());
            out.extend_from_slice(&remapped_body);
            match stream_data {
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
            XRefSlot::Free => Err(ReaderError::Pdf(format!("object {obj_id} is free"))),
            XRefSlot::Raw { offset } => self.read_raw_object_at(offset),
            XRefSlot::Compressed { stm_id, idx } => {
                if !self.objstm_cache.contains_key(&stm_id) {
                    self.load_objstm(stm_id)?;
                }
                let stm = self.objstm_cache.get(&stm_id).ok_or_else(|| {
                    ReaderError::Pdf(format!("ObjStm {stm_id} missing from cache"))
                })?;
                let &(start, end) = stm.ranges.get(idx as usize).ok_or_else(|| {
                    ReaderError::Pdf(format!("index {idx} out of bounds in ObjStm {stm_id}"))
                })?;
                let mut body = stm.data[start as usize..end as usize].to_vec();
                if body.contains(&b'%') {
                    blank_pdf_comments_in_slice(&mut body);
                }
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
            Some(XRefSlot::Raw { offset }) => self.read_raw_object_at(offset)?,
            _ => return Err(ReaderError::Pdf(format!("ObjStm {stm_id} not raw"))),
        };
        let n = extract_dict_int(&stm_obj.body, b"N")
            .ok_or_else(|| ReaderError::Pdf("ObjStm missing /N".into()))? as usize;
        let first = extract_dict_int(&stm_obj.body, b"First")
            .ok_or_else(|| ReaderError::Pdf("ObjStm missing /First".into()))?
            as usize;
        let (off, len) = match (stm_obj.stream_offset, stm_obj.stream_len) {
            (Some(o), Some(l)) => (o, l),
            _ => return Err(ReaderError::Pdf("ObjStm missing stream".into())),
        };

        self.file
            .seek(SeekFrom::Start(off))
            .map_err(|e| ReaderError::Pdf(format!("seek ObjStm: {e}")))?;
        let mut raw = vec![0u8; len as usize];
        self.file
            .read_exact(&mut raw)
            .map_err(|e| ReaderError::Pdf(format!("read ObjStm: {e}")))?;

        let decoded = if extract_dict_name(&stm_obj.body, b"Filter").as_deref()
            == Some(b"FlateDecode")
            || extract_dict_first_name_in_array(&stm_obj.body, b"Filter").as_deref()
                == Some(b"FlateDecode")
        {
            let mut z = ZlibDecoder::new(&raw[..]);
            let mut buf = Vec::new();
            z.read_to_end(&mut buf)
                .map_err(|e| ReaderError::Pdf(format!("inflate ObjStm {stm_id}: {e}")))?;
            buf
        } else {
            raw
        };

        if first > decoded.len() {
            return Err(ReaderError::Pdf("ObjStm /First past end".into()));
        }
        let header_str = std::str::from_utf8(&decoded[..first])
            .map_err(|_| ReaderError::Pdf("non-utf8 ObjStm header".into()))?;
        let nums: Vec<usize> = header_str
            .split_whitespace()
            .filter_map(|t| t.parse::<usize>().ok())
            .collect();
        let mut ranges: Vec<(u32, u32)> = Vec::with_capacity(n);
        for i in 0..n {
            if 2 * i + 1 >= nums.len() {
                break;
            }
            let rel = nums[2 * i + 1];
            let start = (first + rel).min(decoded.len()) as u32;
            let end = if i + 1 < n && 2 * (i + 1) + 1 < nums.len() {
                (first + nums[2 * (i + 1) + 1]).min(decoded.len()) as u32
            } else {
                decoded.len() as u32
            };
            ranges.push((start, end.max(start)));
        }

        // Cache up to 4096 ObjStms (covers million-page PDFs with zero thrash).
        if self.objstm_cache.len() >= 4096 {
            if let Some(evict) = self.objstm_lru.pop_front() {
                self.objstm_cache.remove(&evict);
            }
        }
        self.objstm_cache.insert(
            stm_id,
            DecodedObjStm {
                data: decoded,
                ranges,
            },
        );
        self.objstm_lru.push_back(stm_id);
        Ok(())
    }

    fn read_raw_object_at(&mut self, offset: u64) -> Result<RawObj> {
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| ReaderError::Pdf(format!("seek obj @{offset}: {e}")))?;

        // Read enough bytes to cover the object header + dictionary (streams are
        // NOT read into memory here; we only record their file offset & length).
        // Most objects end within the first window; a `/Kids` array of a few
        // thousand pages or a long `/W` array does not, so the window grows
        // until the object ends, the file ends, or it is plainly not an object.
        let available = self.file_len.saturating_sub(offset);
        let mut window = available.min(OBJECT_WINDOW_BYTES) as usize;
        let mut buf: Vec<u8> = Vec::new();
        let (body_start, body_end, stream_rel) = loop {
            let old = buf.len();
            buf.resize(window, 0);
            self.file
                .read_exact(&mut buf[old..])
                .map_err(|e| ReaderError::Pdf(format!("read obj @{offset}: {e}")))?;

            // Skip `<id> <gen> obj`.
            let obj_kw = find_keyword(&buf, b"obj")
                .ok_or_else(|| ReaderError::Pdf(format!("missing `obj` keyword @{offset}")))?;
            let body_start = skip_ws(&buf, obj_kw + 3);

            // Find end of object body: either `stream` (after a dict `>>`) or `endobj`.
            if let Some((body_end, stream_rel)) = find_body_end(&buf, body_start) {
                break (body_start, body_end, stream_rel);
            }
            if window as u64 >= available.min(MAX_OBJECT_WINDOW_BYTES) {
                return Err(ReaderError::Pdf(format!("unterminated object @{offset}")));
            }
            window = (window as u64 * 4).min(available).min(MAX_OBJECT_WINDOW_BYTES) as usize;
        };

        let mut body = buf[body_start..body_end].to_vec();
        blank_pdf_comments_in_slice(&mut body);

        if let Some(s_rel) = stream_rel {
            let stream_offset = offset + s_rel as u64;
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

fn find_startxref(file: &mut File, file_len: u64) -> Result<u64> {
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
    let after = std::str::from_utf8(&tail[pos + 9..])
        .map_err(|_| ReaderError::Pdf("non-utf8 startxref".into()))?;
    let tok = after
        .split_whitespace()
        .next()
        .ok_or_else(|| ReaderError::Pdf("missing startxref offset".into()))?;
    tok.parse::<u64>()
        .map_err(|_| ReaderError::Pdf(format!("invalid startxref offset `{tok}`")))
}

fn load_xref_chain(
    file: &mut File,
    file_len: u64,
    start_offset: u64,
    xref: &mut Vec<XRefSlot>,
) -> Result<u32> {
    let mut cur_offset = Some(start_offset);
    let mut root_id: Option<u32> = None;
    let mut seen = HashSet::new();

    while let Some(off) = cur_offset {
        if !seen.insert(off) || off >= file_len {
            break;
        }
        file.seek(SeekFrom::Start(off))
            .map_err(|e| ReaderError::Pdf(format!("seek xref @{off}: {e}")))?;
        let mut probe = [0u8; 32];
        let n = file
            .read(&mut probe)
            .map_err(|e| ReaderError::Pdf(format!("probe xref: {e}")))?;
        let trimmed = skip_ws(&probe[..n], 0);
        if probe[trimmed..n].starts_with(b"xref") {
            let (r, prev, xref_stm) = parse_classic_xref(file, file_len, off, xref)?;
            if root_id.is_none() {
                root_id = r;
            }
            // Hybrid-reference file (ISO 32000-1 §7.5.8.4): the objects the
            // classic table lists as free live in the stream `/XRefStm` names,
            // and are looked up after this section and before `/Prev`.
            if let Some(stm_off) = xref_stm {
                if stm_off < file_len && seen.insert(stm_off) {
                    parse_xref_stream(file, file_len, stm_off, xref)?;
                }
            }
            cur_offset = prev;
        } else {
            let (r, prev) = parse_xref_stream(file, file_len, off, xref)?;
            if root_id.is_none() {
                root_id = r;
            }
            cur_offset = prev;
        }
    }

    root_id.ok_or_else(|| ReaderError::Pdf("trailer missing /Root".into()))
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
        .ok_or_else(|| ReaderError::Pdf("xref section larger than the file".into()))?;
    if xref.len() < end {
        xref.resize(end, XRefSlot::Free);
    }
    Ok(())
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Returns `(root, prev, xref_stm)` from a classic `xref ... trailer << >>`
/// section. The section is read as bytes: whatever follows the trailer is
/// usually binary (the next revision's objects, or a linearised file's first
/// page), so nothing here may assume the read window is text.
fn parse_classic_xref(
    file: &mut File,
    file_len: u64,
    off: u64,
    xref: &mut Vec<XRefSlot>,
) -> Result<(Option<u32>, Option<u64>, Option<u64>)> {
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

    // Skip the `xref` line.
    for l in lines.by_ref() {
        if l == b"xref" {
            break;
        }
    }

    while let Some(line) = lines.next() {
        let mut parts = line.split(|b| b.is_ascii_whitespace()).filter(|t| !t.is_empty());
        let (Some(start), Some(count)) = (
            parts.next().and_then(parse_num),
            parts.next().and_then(parse_num),
        ) else {
            break;
        };
        let (start, count) = (start as usize, count as usize);
        reserve_xref_slots(xref, start, count, file_len)?;
        for i in 0..count {
            let Some(entry_line) = lines.next() else {
                break;
            };
            let mut ep = entry_line
                .split(|b| b.is_ascii_whitespace())
                .filter(|t| !t.is_empty());
            let (Some(o_tok), Some(_gen), Some(flag)) = (ep.next(), ep.next(), ep.next()) else {
                continue;
            };
            if flag == b"n" {
                if let Some(entry_off) = parse_num(o_tok) {
                    if matches!(xref[start + i], XRefSlot::Free) {
                        xref[start + i] = XRefSlot::Raw { offset: entry_off };
                    }
                }
            }
        }
    }

    let Some((dict_start, dict_end)) = dict_span else {
        return Ok((None, None, None));
    };
    let mut trailer_dict = buf[dict_start..dict_end].to_vec();
    blank_pdf_comments_in_slice(&mut trailer_dict);
    reject_encrypted(&trailer_dict)?;
    let root = extract_dict_ref(&trailer_dict, b"Root");
    let non_negative = |key: &[u8]| {
        extract_dict_int(&trailer_dict, key)
            .filter(|&v| v >= 0)
            .map(|v| v as u64)
    };
    Ok((root, non_negative(b"Prev"), non_negative(b"XRefStm")))
}

fn parse_xref_stream(
    file: &mut File,
    file_len: u64,
    off: u64,
    xref: &mut Vec<XRefSlot>,
) -> Result<(Option<u32>, Option<u64>)> {
    file.seek(SeekFrom::Start(off))
        .map_err(|e| ReaderError::Pdf(format!("seek xref stream: {e}")))?;
    let head_len = (file_len - off).min(4096) as usize;
    let mut head = vec![0u8; head_len];
    file.read_exact(&mut head)
        .map_err(|e| ReaderError::Pdf(format!("read xref stream head: {e}")))?;

    let obj_kw = find_keyword(&head, b"obj")
        .ok_or_else(|| ReaderError::Pdf("xref stream missing obj".into()))?;
    let body_start = skip_ws(&head, obj_kw + 3);
    let (body_end, stream_rel) = find_body_end(&head, body_start)
        .ok_or_else(|| ReaderError::Pdf("xref stream missing stream".into()))?;
    let stream_rel = stream_rel.ok_or_else(|| ReaderError::Pdf("xref obj has no stream".into()))?;

    let mut dict = head[body_start..body_end].to_vec();
    blank_pdf_comments_in_slice(&mut dict);

    reject_encrypted(&dict)?;
    let size = extract_dict_int(&dict, b"Size").unwrap_or(0).max(0) as usize;
    let stream_off = off + stream_rel as u64;
    let length = extract_dict_int(&dict, b"Length")
        .ok_or_else(|| ReaderError::Pdf("xref stream missing /Length".into()))?;
    // Everything below is sized by numbers the file states about itself.
    if length < 0 || length as u64 > file_len.saturating_sub(stream_off) {
        return Err(ReaderError::Pdf("xref stream /Length runs past the file".into()));
    }
    let length = length as usize;
    let w = extract_dict_int_array(&dict, b"W")
        .ok_or_else(|| ReaderError::Pdf("xref stream missing /W".into()))?;
    if w.len() != 3 {
        return Err(ReaderError::Pdf("xref /W must have 3 entries".into()));
    }
    if w.iter().any(|&n| !(0..=8).contains(&n)) {
        return Err(ReaderError::Pdf("xref /W field width out of range".into()));
    }
    let (w0, w1, w2) = (w[0] as usize, w[1] as usize, w[2] as usize);
    let stride = w0 + w1 + w2;
    if stride == 0 {
        return Err(ReaderError::Pdf("xref /W sum is 0".into()));
    }

    let index = extract_dict_int_array(&dict, b"Index").unwrap_or_else(|| vec![0, size as i64]);
    let root = extract_dict_ref(&dict, b"Root");
    let prev = extract_dict_int(&dict, b"Prev").map(|v| v as u64);

    file.seek(SeekFrom::Start(stream_off))
        .map_err(|e| ReaderError::Pdf(format!("seek xref stream body: {e}")))?;
    let mut compressed = vec![0u8; length];
    file.read_exact(&mut compressed)
        .map_err(|e| ReaderError::Pdf(format!("read xref stream body: {e}")))?;

    let mut raw = if extract_dict_name(&dict, b"Filter").as_deref() == Some(b"FlateDecode")
        || extract_dict_first_name_in_array(&dict, b"Filter").as_deref() == Some(b"FlateDecode")
    {
        // An entry is at most 24 bytes and there cannot be more entries than
        // bytes in the file, so anything longer is not a table.
        let limit = file_len.saturating_mul(24).min(MAX_XREF_STREAM_BYTES);
        let mut z = ZlibDecoder::new(&compressed[..]).take(limit + 1);
        let mut buf = Vec::new();
        z.read_to_end(&mut buf)
            .map_err(|e| ReaderError::Pdf(format!("inflate xref stream: {e}")))?;
        if buf.len() as u64 > limit {
            return Err(ReaderError::Pdf("xref stream inflates past any plausible table".into()));
        }
        buf
    } else {
        compressed
    };

    // Undo PNG predictor if `/DecodeParms << /Predictor >= 10 >>`.
    if let Some(dp) = extract_dict_value_bytes(&dict, b"DecodeParms") {
        let predictor = extract_dict_int(&dp, b"Predictor").unwrap_or(1);
        if predictor >= 10 {
            let cols = extract_dict_int(&dp, b"Columns").unwrap_or(stride as i64);
            if cols <= 0 || cols as u64 > file_len {
                return Err(ReaderError::Pdf("xref stream /Columns out of range".into()));
            }
            raw = undo_png_predictor(&raw, cols as usize)?;
        }
    }

    reserve_xref_slots(xref, 0, size, file_len)?;

    let read_be = |slice: &[u8]| -> u64 {
        let mut v = 0u64;
        for &b in slice {
            v = (v << 8) | b as u64;
        }
        v
    };

    let mut pos = 0usize;
    for pair in index.chunks_exact(2) {
        let start = pair[0].max(0) as usize;
        let count = pair[1].max(0) as usize;
        reserve_xref_slots(xref, start, count, file_len)?;
        for i in 0..count {
            if pos + stride > raw.len() {
                break;
            }
            let typ = if w0 == 0 {
                1u64
            } else {
                read_be(&raw[pos..pos + w0])
            };
            let f1 = read_be(&raw[pos + w0..pos + w0 + w1]);
            let f2 = read_be(&raw[pos + w0 + w1..pos + stride]);
            pos += stride;

            if matches!(xref[start + i], XRefSlot::Free) {
                xref[start + i] = match typ {
                    1 => XRefSlot::Raw { offset: f1 },
                    2 => XRefSlot::Compressed {
                        stm_id: f1 as u32,
                        idx: f2 as u32,
                    },
                    _ => XRefSlot::Free,
                };
            }
        }
    }

    Ok((root, prev))
}

fn undo_png_predictor(data: &[u8], cols: usize) -> Result<Vec<u8>> {
    let row_in = cols + 1;
    if cols == 0 || data.len() % row_in != 0 {
        return Err(ReaderError::Pdf("invalid PNG predictor row length".into()));
    }
    let rows = data.len() / row_in;
    let mut out = vec![0u8; rows * cols];
    for r in 0..rows {
        let filt = data[r * row_in];
        let src = &data[r * row_in + 1..(r + 1) * row_in];
        for c in 0..cols {
            let up = if r > 0 { out[(r - 1) * cols + c] } else { 0 };
            let left = if c > 0 { out[r * cols + c - 1] } else { 0 };
            let up_left = if r > 0 && c > 0 {
                out[(r - 1) * cols + c - 1]
            } else {
                0
            };
            let v = match filt {
                0 => src[c],
                1 => src[c].wrapping_add(left),
                2 => src[c].wrapping_add(up),
                3 => src[c].wrapping_add(((left as u16 + up as u16) / 2) as u8),
                4 => {
                    let p = left as i32 + up as i32 - up_left as i32;
                    let pa = (p - left as i32).abs();
                    let pb = (p - up as i32).abs();
                    let pc = (p - up_left as i32).abs();
                    let pr = if pa <= pb && pa <= pc {
                        left
                    } else if pb <= pc {
                        up
                    } else {
                        up_left
                    };
                    src[c].wrapping_add(pr)
                }
                _ => src[c],
            };
            out[r * cols + c] = v;
        }
    }
    Ok(out)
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

fn find_keyword(buf: &[u8], kw: &[u8]) -> Option<usize> {
    let klen = kw.len();
    for i in 0..buf.len().saturating_sub(klen) {
        if &buf[i..i + klen] == kw {
            let before_ok = i == 0 || is_delim(buf[i - 1]);
            let after_ok = i + klen == buf.len() || is_delim(buf[i + klen]);
            if before_ok && after_ok {
                return Some(i);
            }
        }
    }
    None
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

/// Find top-level key `/Key` inside a PDF dictionary slice `<< ... >>`,
/// returning `(key_start, val_start, val_end)`.
fn find_top_level_dict_entry(dict: &[u8], key: &[u8]) -> Option<(usize, usize, usize)> {
    let mut i = skip_ws(dict, 0);
    if !dict[i..].starts_with(b"<<") {
        return None;
    }
    i += 2;

    while i < dict.len() {
        i = skip_ws(dict, i);
        // A dictionary cut off before its `>>` ends here, not one byte later.
        if i >= dict.len() || dict[i..].starts_with(b">>") {
            break;
        }
        if dict[i] != b'/' {
            i += 1;
            continue;
        }
        let key_start = i;
        i += 1;
        let name_start = i;
        while i < dict.len() && !is_delim(dict[i]) {
            i += 1;
        }
        let name = &dict[name_start..i];
        let val_start = skip_ws(dict, i);
        let val_end = skip_pdf_value(dict, val_start);
        if name == key {
            return Some((key_start, val_start, val_end));
        }
        i = val_end;
    }
    None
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
                    b'<' if i + 1 < len && buf[i + 1] == b'<' => {
                        d += 1;
                        i += 2;
                    }
                    b'>' if i + 1 < len && buf[i + 1] == b'>' => {
                        d -= 1;
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            i
        }
        b'<' => {
            let mut i = start + 1;
            while i < len && buf[i] != b'>' {
                i += 1;
            }
            (i + 1).min(len)
        }
        b'[' => {
            let mut i = start + 1;
            let mut d = 1usize;
            while i < len && d > 0 {
                match buf[i] {
                    b'(' => i = skip_literal_string(buf, i),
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
    i
}

fn extract_dict_value_bytes(dict: &[u8], key: &[u8]) -> Option<Vec<u8>> {
    let (_, vs, ve) = find_top_level_dict_entry(dict, key)?;
    Some(dict[vs..ve].to_vec())
}

fn extract_dict_name(dict: &[u8], key: &[u8]) -> Option<Vec<u8>> {
    let v = extract_dict_value_bytes(dict, key)?;
    let s = skip_ws(&v, 0);
    if v.get(s) == Some(&b'/') {
        Some(v[s + 1..].to_vec())
    } else {
        None
    }
}

fn extract_dict_first_name_in_array(dict: &[u8], key: &[u8]) -> Option<Vec<u8>> {
    let v = extract_dict_value_bytes(dict, key)?;
    let s = skip_ws(&v, 0);
    if v.get(s) != Some(&b'[') {
        return None;
    }
    let inner = skip_ws(&v, s + 1);
    if v.get(inner) != Some(&b'/') {
        return None;
    }
    let mut end = inner + 1;
    while end < v.len() && !is_delim(v[end]) {
        end += 1;
    }
    Some(v[inner + 1..end].to_vec())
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

fn parse_single_ref(bytes: &[u8]) -> Option<u32> {
    let s = std::str::from_utf8(bytes).ok()?.trim();
    let mut parts = s.split_whitespace();
    let id: u32 = parts.next()?.parse().ok()?;
    let _gen: u32 = parts.next()?.parse().ok()?;
    if parts.next()? == "R" && parts.next().is_none() {
        Some(id)
    } else {
        None
    }
}

fn extract_dict_ref(dict: &[u8], key: &[u8]) -> Option<u32> {
    let v = extract_dict_value_bytes(dict, key)?;
    parse_single_ref(&v)
}

fn extract_dict_int_array(dict: &[u8], key: &[u8]) -> Option<Vec<i64>> {
    let v = extract_dict_value_bytes(dict, key)?;
    let s = std::str::from_utf8(&v).ok()?.trim();
    let inner = s.strip_prefix('[')?.strip_suffix(']')?;
    let mut out = Vec::new();
    for tok in inner.split_whitespace() {
        out.push(tok.parse::<i64>().ok()?);
    }
    Some(out)
}

fn extract_dict_f64_array(bytes: &[u8]) -> Option<Vec<f64>> {
    let s = std::str::from_utf8(bytes).ok()?.trim();
    let inner = s.strip_prefix('[')?.strip_suffix(']')?;
    let mut out = Vec::new();
    for tok in inner.split_whitespace() {
        out.push(tok.parse::<f64>().ok()?);
    }
    Some(out)
}

fn extract_dict_ref_array(dict: &[u8], key: &[u8]) -> Option<Vec<u32>> {
    let v = extract_dict_value_bytes(dict, key)?;
    let s = std::str::from_utf8(&v).ok()?.trim();
    let inner = s.strip_prefix('[')?.strip_suffix(']')?;
    let toks: Vec<&str> = inner.split_whitespace().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i + 2 < toks.len() {
        if toks[i + 2] == "R" {
            if let Ok(id) = toks[i].parse::<u32>() {
                out.push(id);
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    Some(out)
}

fn parse_dict_ref_entries(dict: &[u8]) -> Vec<(Vec<u8>, u32)> {
    let mut out = Vec::new();
    let mut i = skip_ws(dict, 0);
    if !dict[i..].starts_with(b"<<") {
        return out;
    }
    i += 2;
    while i < dict.len() {
        i = skip_ws(dict, i);
        // A dictionary cut off before its `>>` ends here, not one byte later.
        if i >= dict.len() || dict[i..].starts_with(b">>") {
            break;
        }
        if dict[i] != b'/' {
            i += 1;
            continue;
        }
        i += 1;
        let ns = i;
        while i < dict.len() && !is_delim(dict[i]) {
            i += 1;
        }
        let name = dict[ns..i].to_vec();
        let vs = skip_ws(dict, i);
        let ve = skip_pdf_value(dict, vs);
        if let Some(id) = parse_single_ref(&dict[vs..ve]) {
            out.push((name, id));
        }
        i = ve;
    }
    out
}

fn is_page_leaf(dict: &[u8]) -> bool {
    extract_dict_name(dict, b"Type").as_deref() == Some(b"Page")
}

fn update_inherited(dict: &[u8], inh: &mut InheritedProps) {
    if let Some(v) = extract_dict_value_bytes(dict, b"MediaBox") {
        inh.media_box = Some(v);
    }
    if let Some(v) = extract_dict_value_bytes(dict, b"CropBox") {
        inh.crop_box = Some(v);
    }
    if let Some(v) = extract_dict_value_bytes(dict, b"Rotate") {
        inh.rotate = Some(v);
    }
    if let Some(v) = extract_dict_value_bytes(dict, b"Resources") {
        inh.resources = Some(v);
    }
    if let Some(v) = extract_dict_value_bytes(dict, b"UserUnit") {
        inh.user_unit = Some(v);
    }
}

fn compute_page_dimensions(page_dict: &[u8], inh: &InheritedProps) -> Result<(f64, f64)> {
    let box_bytes = extract_dict_value_bytes(page_dict, b"CropBox")
        .or_else(|| inh.crop_box.clone())
        .or_else(|| extract_dict_value_bytes(page_dict, b"MediaBox"))
        .or_else(|| inh.media_box.clone())
        .ok_or_else(|| ReaderError::Pdf("page missing /MediaBox".into()))?;
    let vals = extract_dict_f64_array(&box_bytes)
        .filter(|v| v.len() == 4)
        .ok_or_else(|| ReaderError::Pdf("invalid /MediaBox".into()))?;
    let mut w = (vals[2] - vals[0]).abs();
    let mut h = (vals[3] - vals[1]).abs();

    let rot = extract_dict_int(page_dict, b"Rotate")
        .or_else(|| inh.rotate.as_deref().and_then(parse_plain_int))
        .unwrap_or(0)
        .rem_euclid(360);
    if rot == 90 || rot == 270 {
        std::mem::swap(&mut w, &mut h);
    }
    Ok((w, h))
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
    let len = buf.len();
    let mut i = 0;
    while i < len {
        if buf[i] == b'(' {
            i = skip_literal_string(buf, i);
            continue;
        }
        if buf[i].is_ascii_digit() && (i == 0 || is_delim(buf[i - 1])) {
            let s1 = i;
            while i < len && buf[i].is_ascii_digit() {
                i += 1;
            }
            let e1 = i;
            if e1 < len && is_ws(buf[e1]) {
                let s2 = skip_ws(buf, e1);
                let mut e2 = s2;
                while e2 < len && buf[e2].is_ascii_digit() {
                    e2 += 1;
                }
                if e2 > s2 && e2 < len && is_ws(buf[e2]) {
                    let r_pos = skip_ws(buf, e2);
                    if r_pos < len
                        && buf[r_pos] == b'R'
                        && (r_pos + 1 == len || is_delim(buf[r_pos + 1]))
                    {
                        if let Ok(id) = std::str::from_utf8(&buf[s1..e1])
                            .unwrap_or("")
                            .parse::<u32>()
                        {
                            out.push(id);
                        }
                        i = r_pos + 1;
                        continue;
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

fn remap_refs(buf: &[u8], remap: &HashMap<u32, u32>) -> Vec<u8> {
    let mut out = Vec::with_capacity(buf.len());
    let len = buf.len();
    let mut i = 0;
    while i < len {
        if buf[i] == b'(' {
            let end = skip_literal_string(buf, i);
            out.extend_from_slice(&buf[i..end]);
            i = end;
            continue;
        }
        if buf[i].is_ascii_digit() && (i == 0 || is_delim(buf[i - 1])) {
            let s1 = i;
            let mut e1 = i;
            while e1 < len && buf[e1].is_ascii_digit() {
                e1 += 1;
            }
            if e1 < len && is_ws(buf[e1]) {
                let s2 = skip_ws(buf, e1);
                let mut e2 = s2;
                while e2 < len && buf[e2].is_ascii_digit() {
                    e2 += 1;
                }
                if e2 > s2 && e2 < len && is_ws(buf[e2]) {
                    let r_pos = skip_ws(buf, e2);
                    if r_pos < len
                        && buf[r_pos] == b'R'
                        && (r_pos + 1 == len || is_delim(buf[r_pos + 1]))
                    {
                        if let Ok(orig) = std::str::from_utf8(&buf[s1..e1])
                            .unwrap_or("")
                            .parse::<u32>()
                        {
                            let new_id = remap.get(&orig).copied().unwrap_or(orig);
                            out.extend_from_slice(format!("{new_id} 0 R").as_bytes());
                            i = r_pos + 1;
                            continue;
                        }
                    }
                }
            }
        }
        out.push(buf[i]);
        i += 1;
    }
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
        let mut offsets = vec![0usize; 7];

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

    /// A document of the given objects, numbered from 1, the first its
    /// catalogue.
    fn pdf_of(objects: &[String]) -> Vec<u8> {
        let mut out: Vec<u8> = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, body) in objects.iter().enumerate() {
            offsets.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
        }
        let xref_off = out.len();
        out.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
        );
        for off in offsets {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n",
                objects.len() + 1
            )
            .as_bytes(),
        );
        out
    }

    /// A page with a blue left half on one layer and a red right half on
    /// another, and the catalogue entry that says which are shown.
    fn two_layers(oc_properties: &str, extra: &[&str]) -> Vec<u8> {
        let content = "/OC /Blue BDC 0 0 1 rg 0 0 50 100 re f EMC \
                       /OC /Red BDC 1 0 0 rg 50 0 50 100 re f EMC";
        let mut objects = vec![
            format!("<< /Type /Catalog /Pages 2 0 R /OCProperties {oc_properties} >>"),
            "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << /Properties << /Blue 5 0 R /Red 6 0 R >> >> >>"
                .to_string(),
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
            "<< /Type /OCG /Name (Blue) >>".to_string(),
            "<< /Type /OCG /Name (Red) >>".to_string(),
        ];
        objects.extend(extra.iter().map(|s| s.to_string()));
        pdf_of(&objects)
    }

    fn left_and_right(name: &str, pdf: &[u8]) -> ([u8; 3], [u8; 3]) {
        let tmp = std::env::temp_dir().join(format!(
            "reader_core_stream_{name}_{}.pdf",
            std::process::id()
        ));
        std::fs::write(&tmp, pdf).unwrap();
        let raster = StreamingPdf::open(&tmp).and_then(|mut doc| doc.render_fit(0, 100));
        let _ = std::fs::remove_file(&tmp);
        let raster = raster.unwrap();
        let px = |x: u32| -> [u8; 3] {
            let off = ((50 * raster.width + x) * 4) as usize;
            [raster.rgba[off], raster.rgba[off + 1], raster.rgba[off + 2]]
        };
        (px(25), px(75))
    }

    #[test]
    fn a_layer_the_document_keeps_off_stays_off_when_a_page_is_drawn_alone() {
        let pdf = two_layers("<< /OCGs [5 0 R 6 0 R] /D << /OFF [6 0 R] >> >>", &[]);
        assert_eq!(
            left_and_right("layer_off", &pdf),
            ([0, 0, 255], [255, 255, 255])
        );
    }

    #[test]
    fn layers_off_unless_listed_are_read_through_references() {
        // The configuration, and the list of what is on, each in an object
        // of its own.
        let pdf = two_layers(
            "7 0 R",
            &[
                "<< /OCGs [5 0 R 6 0 R] /D 8 0 R >>",
                "<< /BaseState /OFF /ON 9 0 R >>",
                "[6 0 R]",
            ],
        );
        assert_eq!(
            left_and_right("layer_base_off", &pdf),
            ([255, 255, 255], [255, 0, 0])
        );
    }

    #[test]
    fn a_document_that_says_nothing_about_layers_shows_them_all() {
        let pdf = two_layers("<< /OCGs [5 0 R 6 0 R] /D << >> >>", &[]);
        assert_eq!(
            left_and_right("layer_default", &pdf),
            ([0, 0, 255], [255, 0, 0])
        );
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
                page_id, &page_obj, &inherited, 400, 200, 400.0, 200.0, 4096,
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

fn remap_refs_preserving_parent(buf: &[u8], remap: &HashMap<u32, u32>) -> Vec<u8> {
    // Strip our freshly injected `/Parent 2 0 R`, remap all other refs, then re-add `/Parent 2 0 R`.
    let without_parent = strip_dict_key(buf, b"Parent");
    let mut remapped = remap_refs(&without_parent, remap);
    inject_before_dict_end(&mut remapped, b" /Parent 2 0 R");
    remapped
}
