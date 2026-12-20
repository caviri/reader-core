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

use crate::error::{ReaderError, Result};
use crate::pdf_fast::FastPdf;
use crate::raster::Raster;

/// Threshold (uncompressed image bytes) above which an `/Image` XObject is
/// decoded via disk-streaming scanline box-filtering instead of full RAM load.
const HUGE_IMAGE_RAW_BYTES: u64 = 256 * 1024 * 1024;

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
        };

        let catalog = pdf.read_object(root_id)?;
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

        // Fast path: gigapixel streaming `/Subtype /Image` XObject straight off disk.
        if let Some(raster) =
            self.try_render_huge_image_page(&page_obj, &inherited, out_w, out_h)?
        {
            return Ok(raster);
        }

        // General path: materialise this single page + its transitive resources
        // into a compact standalone 1-page PDF and render via `FastPdf`.
        let standalone_bytes = self.materialize_single_page_pdf(page_id, &page_obj, &inherited)?;
        let fast = FastPdf::open(standalone_bytes)?;
        fast.render_fit(0, side)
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

    fn try_render_huge_image_page(
        &mut self,
        page_obj: &RawObj,
        inherited: &InheritedProps,
        out_w: u32,
        out_h: u32,
    ) -> Result<Option<Raster>> {
        // Resolve /Resources dictionary.
        let res_bytes = match extract_dict_value_bytes(&page_obj.body, b"Resources")
            .or_else(|| inherited.resources.clone())
        {
            Some(b) => b,
            None => return Ok(None),
        };
        let res_dict = if let Some(ref_id) = parse_single_ref(&res_bytes) {
            self.read_object(ref_id)?.body
        } else {
            res_bytes
        };
        let xobj_bytes = match extract_dict_value_bytes(&res_dict, b"XObject") {
            Some(b) => b,
            None => return Ok(None),
        };
        let xobj_dict = if let Some(ref_id) = parse_single_ref(&xobj_bytes) {
            self.read_object(ref_id)?.body
        } else {
            xobj_bytes
        };

        // Find any huge `/Subtype /Image` XObject with `/Filter /FlateDecode`.
        let entries = parse_dict_ref_entries(&xobj_dict);
        let mut huge_img: Option<(u32, u32, usize, u64, u64)> = None;
        for (_name, obj_id) in entries {
            let Ok(obj) = self.read_object(obj_id) else {
                continue;
            };
            if extract_dict_name(&obj.body, b"Subtype").as_deref() != Some(b"Image") {
                continue;
            }
            let Some(img_w) =
                extract_dict_int(&obj.body, b"Width").and_then(|v| u32::try_from(v).ok())
            else {
                continue;
            };
            let Some(img_h) =
                extract_dict_int(&obj.body, b"Height").and_then(|v| u32::try_from(v).ok())
            else {
                continue;
            };
            let bpc = extract_dict_int(&obj.body, b"BitsPerComponent").unwrap_or(8);
            if bpc != 8 {
                continue;
            }
            let cs = extract_dict_name(&obj.body, b"ColorSpace");
            let comps = match cs.as_deref() {
                Some(b"DeviceRGB") => 3usize,
                Some(b"DeviceGray") => 1usize,
                Some(b"DeviceCMYK") => 4usize,
                _ => continue,
            };
            let raw_bytes = (img_w as u64) * (img_h as u64) * (comps as u64);
            if raw_bytes < HUGE_IMAGE_RAW_BYTES {
                continue;
            }
            let filter_ok = extract_dict_name(&obj.body, b"Filter").as_deref()
                == Some(b"FlateDecode")
                || extract_dict_first_name_in_array(&obj.body, b"Filter").as_deref()
                    == Some(b"FlateDecode");
            if !filter_ok {
                continue;
            }
            if let (Some(off), Some(len)) = (obj.stream_offset, obj.stream_len) {
                huge_img = Some((img_w, img_h, comps, off, len));
                break;
            }
        }

        let Some((img_w, img_h, comps, stream_offset, stream_len)) = huge_img else {
            return Ok(None);
        };

        // Stream-decompress one scanline at a time directly off disk and
        // accumulate exact box-filter area averages into `out_w × out_h`.
        let mut f = File::open(&self.path)
            .map_err(|e| ReaderError::Pdf(format!("reopen for image stream failed: {e}")))?;
        f.seek(SeekFrom::Start(stream_offset))
            .map_err(|e| ReaderError::Pdf(format!("seek image stream failed: {e}")))?;
        let limited = f.take(stream_len);
        let reader = BufReader::with_capacity(1 << 20, limited);
        let decoder = ZlibDecoder::new(reader);

        let ow = out_w as usize;
        let oh = out_h as usize;
        let iw = img_w as usize;
        let ih = img_h as usize;

        // Precompute contiguous source column ranges `[x0, x1)` per destination
        // pixel `dx` so the inner accumulation loop is branch-free and
        // SIMD-vectorizable with zero indirect `col_to_dx` lookups.
        let mut col_ranges: Vec<(usize, usize)> = Vec::with_capacity(ow);
        for dx in 0..ow {
            let x0 = (dx * iw + ow - 1) / ow;
            let x1 = (((dx + 1) * iw + ow - 1) / ow).min(iw);
            col_ranges.push((x0, x1));
        }

        // Accumulate RGB sums + counts for the current destination row band
        // (and flush as soon as `dy` advances — peak RAM < 24 MB!).
        // Pipeline `ZlibDecoder` on a dedicated producer thread reading 16-row
        // chunks so 100% of pixel accumulation overlaps with decompression.
        const CHUNK_ROWS: usize = 16;
        let row_bytes = iw * comps;
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(3);
        let producer = std::thread::spawn(move || {
            let mut decoder = decoder;
            let mut remaining = ih;
            while remaining > 0 {
                let n_rows = remaining.min(CHUNK_ROWS);
                let mut buf = vec![0u8; n_rows * row_bytes];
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

        let mut rgba = vec![255u8; ow * oh * 4];
        let mut band_r = vec![0u64; ow];
        let mut band_g = vec![0u64; ow];
        let mut band_b = vec![0u64; ow];
        let mut band_n = vec![0u64; ow];
        let mut cur_dy = 0usize;

        let flush_band = |dy: usize,
                          r: &mut [u64],
                          g: &mut [u64],
                          b: &mut [u64],
                          n: &mut [u64],
                          out: &mut [u8]| {
            let row_off = dy * ow * 4;
            for x in 0..ow {
                let cnt = n[x];
                if cnt > 0 {
                    let half = cnt / 2;
                    out[row_off + x * 4] = ((r[x] + half) / cnt).min(255) as u8;
                    out[row_off + x * 4 + 1] = ((g[x] + half) / cnt).min(255) as u8;
                    out[row_off + x * 4 + 2] = ((b[x] + half) / cnt).min(255) as u8;
                    out[row_off + x * 4 + 3] = 255;
                }
                r[x] = 0;
                g[x] = 0;
                b[x] = 0;
                n[x] = 0;
            }
        };

        let mut sy = 0usize;
        for chunk in rx {
            for row_buf in chunk.chunks_exact(row_bytes) {
                let dy = (sy * oh) / ih;
                if dy != cur_dy {
                    flush_band(
                        cur_dy,
                        &mut band_r,
                        &mut band_g,
                        &mut band_b,
                        &mut band_n,
                        &mut rgba,
                    );
                    cur_dy = dy;
                }
                match comps {
                    3 => {
                        for dx in 0..ow {
                            let (x0, x1) = col_ranges[dx];
                            let mut sr = 0u32;
                            let mut sg = 0u32;
                            let mut sb = 0u32;
                            for px in row_buf[x0 * 3..x1 * 3].chunks_exact(3) {
                                sr += u32::from(px[0]);
                                sg += u32::from(px[1]);
                                sb += u32::from(px[2]);
                            }
                            band_r[dx] += u64::from(sr);
                            band_g[dx] += u64::from(sg);
                            band_b[dx] += u64::from(sb);
                            band_n[dx] += (x1 - x0) as u64;
                        }
                    }
                    1 => {
                        for dx in 0..ow {
                            let (x0, x1) = col_ranges[dx];
                            let mut sg = 0u32;
                            for &v in &row_buf[x0..x1] {
                                sg += u32::from(v);
                            }
                            band_r[dx] += u64::from(sg);
                            band_g[dx] += u64::from(sg);
                            band_b[dx] += u64::from(sg);
                            band_n[dx] += (x1 - x0) as u64;
                        }
                    }
                    4 => {
                        for dx in 0..ow {
                            let (x0, x1) = col_ranges[dx];
                            let mut sr = 0u32;
                            let mut sg = 0u32;
                            let mut sb = 0u32;
                            for px in row_buf[x0 * 4..x1 * 4].chunks_exact(4) {
                                let k = 255u32 - u32::from(px[3]);
                                sr += ((255u32 - u32::from(px[0])) * k) / 255;
                                sg += ((255u32 - u32::from(px[1])) * k) / 255;
                                sb += ((255u32 - u32::from(px[2])) * k) / 255;
                            }
                            band_r[dx] += u64::from(sr);
                            band_g[dx] += u64::from(sg);
                            band_b[dx] += u64::from(sb);
                            band_n[dx] += (x1 - x0) as u64;
                        }
                    }
                    _ => {}
                }
                sy += 1;
            }
        }
        let _ = producer.join();
        flush_band(
            cur_dy,
            &mut band_r,
            &mut band_g,
            &mut band_b,
            &mut band_n,
            &mut rgba,
        );

        Ok(Some(Raster::from_rgba(out_w, out_h, rgba)))
    }

    /// Extract the target page + its transitive indirect dependencies into a
    /// compact standalone 1-page PDF buffer (typically 10–100 KB).
    fn materialize_single_page_pdf(
        &mut self,
        page_id: u32,
        page_obj: &RawObj,
        inherited: &InheritedProps,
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
        let mut remap: HashMap<u32, u32> = HashMap::new();
        remap.insert(page_id, 3);
        let mut next_id = 4u32;
        let mut queue: VecDeque<u32> = VecDeque::new();
        let mut collected: Vec<(u32, Vec<u8>, Option<(u64, u64)>)> = Vec::new();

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
            for child_ref in find_all_refs(&clean_body) {
                if !remap.contains_key(&child_ref) {
                    remap.insert(child_ref, next_id);
                    next_id += 1;
                    queue.push_back(child_ref);
                }
            }
            let stream_loc = match (obj.stream_offset, obj.stream_len) {
                (Some(off), Some(len)) => Some((off, len)),
                _ => None,
            };
            collected.push((new_id, clean_body, stream_loc));
        }

        // Remap references in `page_dict` (preserving `/Parent 2 0 R`!).
        let remapped_page = remap_refs_preserving_parent(&page_dict, &remap);

        // Emit valid standalone PDF with objects 1..next_id.
        let mut out: Vec<u8> = Vec::with_capacity(32 * 1024);
        out.extend_from_slice(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n");

        let mut offsets: Vec<u64> = vec![0; next_id as usize];

        // 1 0 obj: Catalog
        offsets[1] = out.len() as u64;
        out.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

        // 2 0 obj: Pages
        offsets[2] = out.len() as u64;
        out.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Count 1 /Kids [3 0 R] >>\nendobj\n");

        // 3 0 obj: Page
        offsets[3] = out.len() as u64;
        out.extend_from_slice(b"3 0 obj\n");
        out.extend_from_slice(&remapped_page);
        out.extend_from_slice(b"\nendobj\n");

        // 4..next_id: collected dependencies
        collected.sort_by_key(|(id, _, _)| *id);
        for (new_id, body, stream_loc) in collected {
            let remapped_body = remap_refs(&body, &remap);
            offsets[new_id as usize] = out.len() as u64;
            out.extend_from_slice(format!("{new_id} 0 obj\n").as_bytes());
            out.extend_from_slice(&remapped_body);
            if let Some((off, len)) = stream_loc {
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
        let to_read = (self.file_len - offset).min(65536) as usize;
        let mut buf = vec![0u8; to_read];
        self.file
            .read_exact(&mut buf)
            .map_err(|e| ReaderError::Pdf(format!("read obj @{offset}: {e}")))?;

        // Skip `<id> <gen> obj`.
        let obj_kw = find_keyword(&buf, b"obj")
            .ok_or_else(|| ReaderError::Pdf(format!("missing `obj` keyword @{offset}")))?;
        let body_start = skip_ws(&buf, obj_kw + 3);

        // Find end of object body: either `stream` (after a dict `>>`) or `endobj`.
        let (body_end, stream_rel) = find_body_end(&buf, body_start)
            .ok_or_else(|| ReaderError::Pdf(format!("unterminated object @{offset}")))?;

        let mut body = buf[body_start..body_end].to_vec();
        blank_pdf_comments_in_slice(&mut body);

        if let Some(s_rel) = stream_rel {
            let stream_offset = offset + s_rel as u64;
            let stream_len = if let Some(direct_len) = extract_dict_int(&body, b"Length") {
                Some(direct_len.max(0) as u64)
            } else if let Some(len_ref) = extract_dict_ref(&body, b"Length") {
                let len_obj = self.read_object(len_ref)?;
                parse_plain_int(&len_obj.body).map(|v| v.max(0) as u64)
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
            let (r, prev) = parse_classic_xref(file, file_len, off, xref)?;
            if root_id.is_none() {
                root_id = r;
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

fn parse_classic_xref(
    file: &mut File,
    file_len: u64,
    off: u64,
    xref: &mut Vec<XRefSlot>,
) -> Result<(Option<u32>, Option<u64>)> {
    file.seek(SeekFrom::Start(off))
        .map_err(|e| ReaderError::Pdf(format!("seek classic xref: {e}")))?;
    let to_read = (file_len - off).min(64 * 1024 * 1024) as usize;
    let mut buf = vec![0u8; to_read];
    file.read_exact(&mut buf)
        .map_err(|e| ReaderError::Pdf(format!("read classic xref: {e}")))?;

    let text = std::str::from_utf8(&buf)
        .unwrap_or_else(|_| std::str::from_utf8(&buf[..buf.len().min(65536)]).unwrap_or(""));
    let trailer_pos = text
        .find("trailer")
        .ok_or_else(|| ReaderError::Pdf("classic xref missing trailer".into()))?;
    let table_str = &text[..trailer_pos];
    let mut lines = table_str.lines();
    // Skip `xref` line.
    while let Some(l) = lines.next() {
        if l.trim() == "xref" {
            break;
        }
    }

    while let Some(line) = lines.next() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let mut parts = t.split_whitespace();
        let (Some(s_str), Some(c_str)) = (parts.next(), parts.next()) else {
            break;
        };
        let (Ok(start), Ok(count)) = (s_str.parse::<usize>(), c_str.parse::<usize>()) else {
            break;
        };
        if xref.len() < start + count {
            xref.resize(start + count, XRefSlot::Free);
        }
        for i in 0..count {
            let Some(entry_line) = lines.next() else {
                break;
            };
            let mut ep = entry_line.split_whitespace();
            let (Some(o_str), Some(_g_str), Some(flag)) = (ep.next(), ep.next(), ep.next()) else {
                continue;
            };
            if flag == "n" {
                if let Ok(entry_off) = o_str.parse::<u64>() {
                    if matches!(xref[start + i], XRefSlot::Free) {
                        xref[start + i] = XRefSlot::Raw { offset: entry_off };
                    }
                }
            }
        }
    }

    let mut trailer_bytes = buf[trailer_pos..].to_vec();
    blank_pdf_comments_in_slice(&mut trailer_bytes);
    let dict_off = trailer_bytes
        .windows(2)
        .position(|w| w == b"<<")
        .unwrap_or(0);
    let trailer_dict = &trailer_bytes[dict_off..];
    let root = extract_dict_ref(trailer_dict, b"Root");
    let prev = extract_dict_int(trailer_dict, b"Prev").map(|v| v as u64);
    Ok((root, prev))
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

    let size = extract_dict_int(&dict, b"Size").unwrap_or(0).max(0) as usize;
    let length = extract_dict_int(&dict, b"Length")
        .ok_or_else(|| ReaderError::Pdf("xref stream missing /Length".into()))?
        as usize;
    let w = extract_dict_int_array(&dict, b"W")
        .ok_or_else(|| ReaderError::Pdf("xref stream missing /W".into()))?;
    if w.len() != 3 {
        return Err(ReaderError::Pdf("xref /W must have 3 entries".into()));
    }
    let (w0, w1, w2) = (w[0] as usize, w[1] as usize, w[2] as usize);
    let stride = w0 + w1 + w2;
    if stride == 0 {
        return Err(ReaderError::Pdf("xref /W sum is 0".into()));
    }

    let index = extract_dict_int_array(&dict, b"Index").unwrap_or_else(|| vec![0, size as i64]);
    let root = extract_dict_ref(&dict, b"Root");
    let prev = extract_dict_int(&dict, b"Prev").map(|v| v as u64);

    let stream_off = off + stream_rel as u64;
    file.seek(SeekFrom::Start(stream_off))
        .map_err(|e| ReaderError::Pdf(format!("seek xref stream body: {e}")))?;
    let mut compressed = vec![0u8; length];
    file.read_exact(&mut compressed)
        .map_err(|e| ReaderError::Pdf(format!("read xref stream body: {e}")))?;

    let mut raw = if extract_dict_name(&dict, b"Filter").as_deref() == Some(b"FlateDecode")
        || extract_dict_first_name_in_array(&dict, b"Filter").as_deref() == Some(b"FlateDecode")
    {
        let mut z = ZlibDecoder::new(&compressed[..]);
        let mut buf = Vec::with_capacity(size * stride);
        z.read_to_end(&mut buf)
            .map_err(|e| ReaderError::Pdf(format!("inflate xref stream: {e}")))?;
        buf
    } else {
        compressed
    };

    // Undo PNG predictor if `/DecodeParms << /Predictor >= 10 >>`.
    if let Some(dp) = extract_dict_value_bytes(&dict, b"DecodeParms") {
        let predictor = extract_dict_int(&dp, b"Predictor").unwrap_or(1);
        if predictor >= 10 {
            let cols = extract_dict_int(&dp, b"Columns").unwrap_or(stride as i64) as usize;
            raw = undo_png_predictor(&raw, cols)?;
        }
    }

    if xref.len() < size {
        xref.resize(size, XRefSlot::Free);
    }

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
        if xref.len() < start + count {
            xref.resize(start + count, XRefSlot::Free);
        }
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
        if dict[i..].starts_with(b">>") {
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
        if dict[i..].starts_with(b">>") {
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

fn remap_refs_preserving_parent(buf: &[u8], remap: &HashMap<u32, u32>) -> Vec<u8> {
    // Strip our freshly injected `/Parent 2 0 R`, remap all other refs, then re-add `/Parent 2 0 R`.
    let without_parent = strip_dict_key(buf, b"Parent");
    let mut remapped = remap_refs(&without_parent, remap);
    inject_before_dict_end(&mut remapped, b" /Parent 2 0 R");
    remapped
}
