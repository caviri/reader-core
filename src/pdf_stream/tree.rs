//! Random access to arbitrary-depth page trees. A sparse index retains
//! inherited values at subtree boundaries, never a copy of every page.

use std::borrow::Cow;
use std::collections::BTreeMap;

use hayro::hayro_syntax::page::Rotation;
use hayro::kurbo::{Affine, Rect};

use super::{
    append_all_refs, blank_pdf_comments_in_slice, dictionary_entries, extract_dict_ref,
    null_undefined_references, parse_plain_int, parse_single_ref, skip_pdf_value, skip_ws,
    InheritedProps, Name, RawObj, StreamingPdf, XRefSlot,
};
use crate::{ReaderError, Result};

const MAX_ANCHORS: usize = 4096;

#[derive(Default)]
pub(super) struct PageIndex {
    /// First page -> (exclusive end, subtree root, inherited entries).
    anchors: BTreeMap<usize, (usize, u32, InheritedProps)>,
    /// A few recently visited parents. Each keeps its local attributes
    /// and the child ranges actually visited, never the child dictionaries.
    wide: Vec<Branch>,
}

const MAX_CACHED_CHILDREN: usize = 1 << 20;
const MAX_BRANCHES: usize = 16;

#[derive(Default)]
struct Branch {
    id: u32,
    attributes: InheritedProps,
    count: Option<usize>,
    kids: Vec<u32>,
    /// Exclusive ends relative to this node. No end is needed for the
    /// final child. The live xref limit bounds the total below u32::MAX.
    ends: Vec<u32>,
}

impl Branch {
    fn child(&mut self, pdf: &mut StreamingPdf, remaining: &mut usize, cache: bool) -> Result<u32> {
        let Some((&last, earlier)) = self.kids.split_last() else {
            return Err(ReaderError::Pdf(
                "missing or empty /Kids in /Pages node".into(),
            ));
        };
        let i = self.ends.partition_point(|&end| end as usize <= *remaining);
        let mut start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        if i < self.ends.len() {
            *remaining -= start;
            return Ok(earlier[i]);
        }
        // Extend lazily. A broken later sibling must not prevent access
        // to the beginning of this subtree.
        for &id in &earlier[i..] {
            let count = pdf.child_count(id)?;
            let end = start.saturating_add(count).min(pdf.page_count);
            if cache {
                self.ends.push(end as u32);
            }
            if *remaining < end {
                *remaining -= start;
                return Ok(id);
            }
            start = end;
        }
        *remaining -= start;
        Ok(last)
    }
}

impl PageIndex {
    fn remember(&mut self, node: Branch) {
        let mut len =
            self.wide.iter().map(|n| n.kids.capacity()).sum::<usize>() + node.kids.capacity();
        while self.wide.len() >= MAX_BRANCHES || len > MAX_CACHED_CHILDREN {
            len -= self.wide.remove(0).kids.capacity();
        }
        self.wide.push(node);
    }
}

fn is_page(value: &[u8]) -> bool {
    value == b"/Page"
        || (value.contains(&b'#')
            && value.strip_prefix(b"/").and_then(Name::new).as_deref() == Some(b"Page"))
}

fn descendant_count(body: &[u8]) -> Option<usize> {
    for (key, _, start, end) in dictionary_entries(body) {
        let value = &body[start..end];
        match key.as_ref() {
            b"Type" if is_page(value) => return Some(1),
            b"Count" => return usize::try_from(parse_plain_int(value)?).ok(),
            _ => {}
        }
    }
    None
}

impl InheritedProps {
    /// Keep the original spelling for remapping. Only resolve a reference
    /// here if it could mask a value that should survive an indirect null.
    fn inherit(&mut self, node: Self, pdf: &mut StreamingPdf) -> Result<()> {
        for (current, next) in [
            (&mut self.media_box, node.media_box),
            (&mut self.crop_box, node.crop_box),
            (&mut self.rotate, node.rotate),
            (&mut self.resources, node.resources),
        ] {
            let Some(value) = next else { continue };
            if let Some(previous) = current {
                if previous == &value {
                    continue;
                }
                if let Some(id) = parse_single_ref(&value) {
                    if pdf.tree_body(id)?.trim_ascii() == b"null" {
                        continue;
                    }
                }
            }
            *current = Some(value);
        }
        Ok(())
    }

    fn cacheable(&self) -> bool {
        [
            &self.media_box,
            &self.crop_box,
            &self.rotate,
            &self.resources,
        ]
        .into_iter()
        .flatten()
        .map(Vec::len)
        .sum::<usize>()
            <= 4096
    }
}

impl StreamingPdf {
    fn page_value<'a>(&mut self, value: &'a [u8]) -> Option<Cow<'a, [u8]>> {
        match parse_single_ref(value) {
            Some(id) => Some(Cow::Owned(self.read_object(id).ok()?.body)),
            None => Some(Cow::Borrowed(value)),
        }
    }

    /// Both a rectangle or matrix and its individual numbers may be indirect.
    pub(super) fn number_array<const N: usize>(&mut self, value: &[u8]) -> Option<[f64; N]> {
        let bytes = self.page_value(value)?;
        let array = bytes.trim_ascii().strip_prefix(b"[")?.strip_suffix(b"]")?;
        let mut offset = 0;
        let mut coords = [0.; N];
        for coord in &mut coords {
            let start = skip_ws(array, offset);
            offset = skip_pdf_value(array, start);
            let number = self.page_value(array.get(start..offset)?)?;
            *coord = std::str::from_utf8(&number).ok()?.trim().parse().ok()?;
        }
        (skip_ws(array, offset) == array.len()).then_some(coords)
    }

    fn page_box(&mut self, value: Option<&[u8]>) -> Option<Rect> {
        let [x0, y0, x1, y1] = self.number_array(value?)?;
        Some(Rect::new(x0, y0, x1, y1).abs())
    }

    pub(super) fn page_geometry(&mut self, props: &InheritedProps) -> (f64, f64, Affine) {
        // locate_page applies leaf overrides last. Only resolve the final
        // values, keeping the original references for page materialization.
        let view = crate::pdf::visible_box(
            self.page_box(props.media_box.as_deref()),
            self.page_box(props.crop_box.as_deref()),
        );
        let rotation = props
            .rotate
            .as_deref()
            .and_then(|value| self.page_value(value))
            .and_then(|angle| parse_plain_int(&angle))
            .unwrap_or(0)
            .rem_euclid(360);
        let rotation = match rotation {
            90 => Rotation::Horizontal,
            180 => Rotation::Flipped,
            270 => Rotation::FlippedHorizontal,
            _ => Rotation::None,
        };
        crate::pdf::box_geometry(view, rotation)
    }

    // Normalize an object only when visited. A single compressed stream
    // can hold many unrelated pages with references scattered across the xref.
    fn compressed_entry(
        &mut self,
        id: u32,
        stm_id: u32,
        idx: u32,
    ) -> Result<(&mut [u8], &[XRefSlot])> {
        if !self.objstm_cache.contains_key(&stm_id) {
            self.load_objstm(stm_id)?;
        }
        let stm = self
            .objstm_cache
            .get_mut(&stm_id)
            .ok_or_else(|| ReaderError::Pdf(format!("ObjStm {stm_id} missing from cache")))?;
        let &(number, start) = stm.entries.get(idx as usize).ok_or_else(|| {
            ReaderError::Pdf(format!("index {idx} out of bounds in ObjStm {stm_id}"))
        })?;
        if number != id {
            return Err(ReaderError::Pdf(format!(
                "object {id} disagrees with ObjStm {stm_id} index {idx}"
            )));
        }
        let end = stm
            .entries
            .get(idx as usize + 1)
            .map_or(stm.data.len(), |&(_, next)| next as usize);
        let body = &mut stm.data[start as usize..end];
        if body.contains(&b'%') {
            blank_pdf_comments_in_slice(body);
        }
        Ok((body, &self.xref))
    }

    pub(super) fn compressed_body(
        &mut self,
        id: u32,
        stm_id: u32,
        idx: u32,
    ) -> Result<Cow<'_, [u8]>> {
        let (body, xref) = self.compressed_entry(id, stm_id, idx)?;
        null_undefined_references(body, xref);
        Ok(Cow::Borrowed(body))
    }

    fn tree_body(&mut self, id: u32) -> Result<Cow<'_, [u8]>> {
        if let Some(&XRefSlot::Compressed { stm_id, idx }) = self.xref.get(id as usize) {
            self.compressed_body(id, stm_id, idx)
        } else {
            Ok(Cow::Owned(self.read_object(id)?.body))
        }
    }

    fn child_count(&mut self, child: u32) -> Result<usize> {
        if let Some(&XRefSlot::Compressed { stm_id, idx }) = self.xref.get(child as usize) {
            // Skipping a sibling needs just a direct Type or Count. Avoid
            // walking references to its parent, contents and resources.
            let (body, _) = self.compressed_entry(child, stm_id, idx)?;
            if let Some(n) = descendant_count(body) {
                return Ok(n);
            }
        }
        let body = self.tree_body(child)?;
        if let Some(n) = descendant_count(&body) {
            return Ok(n);
        }
        if let Some(count) = extract_dict_ref(&body, b"Count") {
            return parse_plain_int(&self.tree_body(count)?)
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| ReaderError::Pdf("invalid child /Count".into()));
        }
        if let Some(kind) = extract_dict_ref(&body, b"Type") {
            if is_page(self.tree_body(kind)?.trim_ascii()) {
                return Ok(1);
            }
        }
        Err(ReaderError::Pdf("missing child /Count".into()))
    }

    fn read_node(&mut self, id: u32, node: &mut Branch) -> Result<Option<Vec<u8>>> {
        if let Some(i) = self.page_index.wide.iter().position(|b| b.id == id) {
            *node = self.page_index.wide.remove(i);
            return Ok(None);
        }
        let body = self.tree_body(id)?;
        let mut leaf = false;
        let mut type_ref = None;
        let mut attributes = InheritedProps::default();
        let mut count = None;
        let mut kids_ref = None;
        node.kids.clear();
        for (key, _, start, end) in dictionary_entries(&body) {
            let value = &body[start..end];
            match key.as_ref() {
                b"Type" if value.starts_with(b"/") => leaf = is_page(value),
                b"Type" => type_ref = parse_single_ref(value),
                b"Count" => count = parse_plain_int(value).and_then(|n| usize::try_from(n).ok()),
                b"Kids" if value.starts_with(b"[") => append_all_refs(value, &mut node.kids),
                b"Kids" => kids_ref = parse_single_ref(value),
                b"MediaBox" => attributes.media_box = Some(value.to_vec()),
                b"CropBox" => attributes.crop_box = Some(value.to_vec()),
                b"Rotate" => attributes.rotate = Some(value.to_vec()),
                b"Resources" => attributes.resources = Some(value.to_vec()),
                _ => {}
            }
        }
        // Release the borrow of the current object stream before
        // fetching another object (possibly in a different stream).
        let page_body = (leaf || type_ref.is_some()).then(|| body.into_owned());
        if let Some(kind) = type_ref {
            leaf = is_page(self.tree_body(kind)?.trim_ascii());
        }
        node.id = id;
        node.attributes = attributes;
        node.count = count;
        if !leaf {
            if let Some(array) = kids_ref {
                append_all_refs(&self.tree_body(array)?, &mut node.kids);
            }
        }
        Ok(page_body.filter(|_| leaf))
    }

    pub(super) fn locate_page(&mut self, target: usize) -> Result<(u32, RawObj, InheritedProps)> {
        if let Some((cached, id, obj, props)) = &self.last_located {
            if *cached == target {
                return Ok((*id, obj.clone(), props.clone()));
            }
        }
        if target >= self.page_count {
            return Err(ReaderError::PageOutOfRange {
                requested: target,
                total: self.page_count,
            });
        }
        let mut id = self.pages_root_id;
        let mut remaining = target;
        let mut inherited = InheritedProps::default();
        if let Some((&first, (_, root, props))) = self
            .page_index
            .anchors
            .range(..=target)
            .rev()
            .find(|(_, (end, _, _))| target < *end)
        {
            id = *root;
            remaining = target - first;
            inherited = props.clone();
        }
        let stride = self.page_count.div_ceil(MAX_ANCHORS).max(64);
        let mut node = Branch::default();
        let mut cycle_anchor = id;
        for depth in 1..=self.xref.len() {
            let body = self.read_node(id, &mut node)?;
            let cache = body.is_none()
                && node.kids.len() >= 32
                && node.kids.capacity() <= MAX_CACHED_CHILDREN
                && node.attributes.cacheable();
            let attributes = if cache {
                node.attributes.clone()
            } else {
                std::mem::take(&mut node.attributes)
            };
            inherited.inherit(attributes, self)?;
            if let Some(body) = body {
                if remaining != 0 {
                    return Err(ReaderError::Pdf("page index exceeds subtree".into()));
                }
                let obj = RawObj {
                    body,
                    stream_offset: None,
                    stream_len: None,
                };
                self.last_located = Some((target, id, obj.clone(), inherited.clone()));
                return Ok((id, obj, inherited));
            }
            if depth.is_multiple_of(stride)
                && self.page_index.anchors.len() < MAX_ANCHORS
                && inherited.cacheable()
            {
                let first = target - remaining;
                if let Some(end) = node
                    .count
                    .and_then(|n| first.checked_add(n))
                    .filter(|&end| target < end && end <= self.page_count)
                {
                    self.page_index
                        .anchors
                        .insert(first, (end, id, inherited.clone()));
                }
            }
            let next = node.child(self, &mut remaining, cache)?;
            if cache {
                self.page_index.remember(std::mem::take(&mut node));
            }
            // Detect cycles with constant space. A valid chain can be much
            // deeper than its page count (one child per intermediate node).
            if next == cycle_anchor {
                break;
            }
            if depth.is_power_of_two() {
                cycle_anchor = next;
            }
            id = next;
        }
        Err(ReaderError::Pdf("cycle in /Pages tree".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf_stream::test_pdf;
    use std::io::Cursor;

    fn open(objects: &[Vec<u8>]) -> StreamingPdf {
        StreamingPdf::from_source(Box::new(Cursor::new(test_pdf(objects)))).unwrap()
    }

    #[test]
    fn impossible_page_counts_are_rejected_before_enumeration() {
        for count in ["-1", "5", "4294967295", "9007199254740991"] {
            let bytes = test_pdf(&[
                b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
                format!("<< /Type /Pages /Count {count} /Kids [3 0 R] >>").into_bytes(),
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 80] >>".to_vec(),
            ]);
            assert!(StreamingPdf::from_bytes(bytes).is_err(), "{count}");
        }
    }

    #[test]
    fn wide_tree_enumeration_reuses_the_sibling_ranges() {
        use std::io::{Read, Seek, SeekFrom};
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        };

        struct Source(Cursor<Vec<u8>>, Arc<AtomicUsize>);
        impl Read for Source {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.1.fetch_add(1, Ordering::Relaxed);
                self.0.read(buf)
            }
        }
        impl Seek for Source {
            fn seek(&mut self, off: SeekFrom) -> std::io::Result<u64> {
                self.0.seek(off)
            }
        }

        const N: usize = 256;
        let refs: String = (4..4 + N).map(|id| format!("{id} 0 R ")).collect();
        let mut objects = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            format!("<< /Type /Pages /Count {N} /Kids 3 0 R /Rotate 90 >>").into_bytes(),
            format!("[{refs}]").into_bytes(),
        ];
        for i in 0..N {
            objects.push(
                format!(
                    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 42 {}] >>",
                    i + 1
                )
                .into_bytes(),
            );
        }
        let reads = Arc::new(AtomicUsize::new(0));
        let source = Source(Cursor::new(test_pdf(&objects)), reads.clone());
        let mut doc = StreamingPdf::from_source(Box::new(source)).unwrap();
        reads.store(0, Ordering::Relaxed);
        assert_eq!(doc.page_size(0).unwrap(), (1., 42.));
        // Finding page 1 must not visit unrelated subtrees.
        assert!(reads.load(Ordering::Relaxed) < 10);
        for i in (0..N).chain((0..N).rev()) {
            assert_eq!(doc.page_size(i).unwrap(), ((i + 1) as f32, 42.));
        }
        let total = reads.load(Ordering::Relaxed);
        assert!(total < 6 * N, "needed {total} reads for {N} pages");
    }

    #[test]
    fn mixed_subtree_widths_keep_their_local_inheritance_after_eviction() {
        let mut objects = vec![b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(), Vec::new()];
        let mut expect = Vec::new();
        let mut parents = String::new();
        for i in 0..37 {
            let id = objects.len() + 1;
            parents.push_str(&format!("{id} 0 R "));
            let width = 100 + i;
            let rotate = if i % 2 == 0 { "/Rotate 90" } else { "" };
            let count = if i == 17 { 1 } else { 32 + i % 5 };
            let kids: String = (1..=count).map(|n| format!("{} 0 R ", id + n)).collect();
            objects.push(format!("<< /Type /Pages /Parent 2 0 R /Count {count} /Kids [{kids}] /MediaBox [0 0 {width} 80] {rotate} >>").into_bytes());
            for n in 1..=count {
                let leaf = if n == 1 { "/Rotate 0" } else { "" };
                objects.push(format!("<< /Type /Page /Parent {id} 0 R {leaf} >>").into_bytes());
                expect.push(if n > 1 && i % 2 == 0 {
                    (80., width as f32)
                } else {
                    (width as f32, 80.)
                });
            }
        }
        let n = expect.len();
        objects[1] = format!("<< /Type /Pages /Count {n} /Kids [{parents}] >>").into_bytes();
        let mut doc = open(&objects);
        for i in (0..n).rev().step_by(7).chain(0..n) {
            assert_eq!(doc.page_size(i).unwrap(), expect[i], "page {i}");
        }
        assert!(doc.page_index.wide.len() <= MAX_BRANCHES);
    }

    #[test]
    fn indirect_counts_can_skip_a_complete_branch() {
        let mut objects = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 6 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [5 0 R] /Parent 2 0 R /Count 7 0 R >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 90 40] >>".to_vec(),
            b"<< /Type /Page /Parent 3 0 R /MediaBox [0 0 10 20] >>".to_vec(),
            b"2".to_vec(),
            b"1".to_vec(),
        ];
        let mut pdf = open(&objects);
        assert_eq!(pdf.page_count(), 2);
        assert_eq!(pdf.page_size(1).unwrap(), (90., 40.));
        assert_eq!(pdf.page_size(0).unwrap(), (10., 20.));
        objects[6] = b"7 0 R".to_vec();
        assert!(open(&objects).page_size(1).is_err());
    }

    #[test]
    fn inherited_indirect_boxes_and_leaf_rotation_match_materialized_pages() {
        let mut objects = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox 4 0 R /CropBox 5 0 R /Rotate 180 >>"
                .to_vec(),
            b"<< /Type /Page /Parent 2 0 R /Rotate 6 0 R /Contents 8 0 R >>".to_vec(),
            b"[0 0 120 90]".to_vec(),
            b"[30 10 180 7 0 R]".to_vec(),
            b"-90".to_vec(),
            b"60".to_vec(),
            b"<< /Length 15 >>\nstream\n0 0 120 90 re f\nendstream".to_vec(),
        ];
        let mut pdf = open(&objects);
        assert_eq!(pdf.page_size(0).unwrap(), (50., 90.));
        let image = pdf.render_fit(0, 180).unwrap();
        assert_eq!((image.width, image.height), (100, 180));
        assert_eq!(&image.rgba[(90 * 100 + 50) * 4..][..3], [0; 3]);
        for crop in [b"[0 0 0 0]".as_slice(), b"[500 0 600 100]"] {
            objects[4] = crop.to_vec();
            assert_eq!(open(&objects).page_size(0).unwrap(), (90., 120.));
        }
    }

    #[test]
    fn sparse_index_recovers_inherited_values_across_subtrees() {
        // Two disjoint branches, an indirect Kids array and a rotation
        // inherited from an interior node. The deep branch comes first in
        // one subtree and last in the other.
        let mut objects = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids 3 0 R /Count 300 /MediaBox [0 0 20 30] >>".to_vec(),
            b"[4 0 R 304 0 R]".to_vec(),
        ];
        for branch in 0..2 {
            for depth in 0..150 {
                let id = objects.len() + 1;
                let leaf = id + 1;
                let rest = id + 2;
                let parent = if depth == 0 { 2 } else { id - 2 };
                let children = if depth == 149 {
                    format!("{leaf} 0 R")
                } else if branch == 0 {
                    format!("{leaf} 0 R {rest} 0 R")
                } else {
                    format!("{rest} 0 R {leaf} 0 R")
                };
                let extra = match (branch, depth) {
                    (0, 42) => "/Rotate 90",
                    (1, 0) => "/MediaBox [0 0 63 42]",
                    (1, 73) => "/Rotate 270",
                    _ => "",
                };
                objects.push(format!("<< /Count {} /Kids [{children}] /Parent {parent} 0 R /Type /Pages {extra} >>", 150 - depth).into_bytes());
                objects.push(format!("<< /Type /P#61ge /Parent {id} 0 R >>").into_bytes());
            }
        }
        let mut doc = open(&objects);
        for n in [149, 150, 282, 71, 223, 204, 149, 88, 41, 42, 226, 227, 299] {
            let expected = match n {
                0..=41 => (20., 30.),
                42..=149 => (30., 20.),
                150..=226 => (42., 63.),
                _ => (63., 42.),
            };
            assert_eq!(doc.page_size(n).unwrap(), expected, "page {n}");
            let (id, ..) = doc.locate_page(n).unwrap();
            let expected_id = if n < 150 {
                5 + 2 * n
            } else {
                305 + 2 * (299 - n)
            };
            assert_eq!(id as usize, expected_id);
        }
        assert!(!doc.page_index.anchors.is_empty());
    }

    #[test]
    fn one_leaf_can_have_many_ancestors_but_a_cycle_stops() {
        let mut objects = vec![b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()];
        for id in 2..=203 {
            let parent = if id == 2 {
                String::new()
            } else {
                format!("/Parent {} 0 R", id - 1)
            };
            objects.push(
                format!(
                    "<< /Type /Pages /Count 1 /Kids [{} 0 R] {parent} >>",
                    id + 1
                )
                .into_bytes(),
            );
        }
        objects.push(b"<< /Type /Page /Parent 203 0 R /MediaBox [0 0 19 37] >>".to_vec());
        assert_eq!(open(&objects).page_size(0).unwrap(), (19., 37.));
        objects[203] = b"<< /Type /Pages /Count 1 /Kids [67 0 R] >>".to_vec();
        assert!(open(&objects).page_size(0).is_err());
    }

    #[test]
    fn dishonest_object_counts_and_stream_sizes_fail_before_allocation() {
        let mut objects = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>".to_vec(),
            b"<< /Length 9223372036854775807 >>\nstream\nX\nendstream".to_vec(),
        ];
        assert!(open(&objects).render_fit(0, 100).is_err());
        objects[3] = b"<< /Type /ObjStm /N 9223372036854775807 /First 4 /Length 5 >>\nstream\n5 0 X\nendstream".to_vec();
        assert!(open(&objects).load_objstm(4).is_err());
    }

    fn inherited_drawing() -> Vec<Vec<u8>> {
        let stream = |ops: &str, entries: &str| {
            format!(
                "<< /Length {} {entries} >>\nstream\n{ops}\nendstream",
                ops.len()
            )
            .into_bytes()
        };
        vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [-10 -20 180 100] \
                /CropBox 5 0 R /Rotate 90 /Resources 6 0 R >>"
                .to_vec(),
            b"<< /Type /Pages /Parent 2 0 R /Kids [4 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 3 0 R /Contents 7 0 R /UserUnit 11 0 R >>".to_vec(),
            b"[10 0 170 80]".to_vec(),
            b"<< /XObject << /Stamp 10 0 R >> >>".to_vec(),
            b"[8 0 R 9 0 R]".to_vec(),
            stream("q 1 0", ""),
            stream("0 rg 10 0 80 40 re f 1 0 0 1 30 20 cm /Stamp Do Q", ""),
            stream(
                "0 0 1 rg 0 0 20 10 re f",
                "/Type /XObject /Subtype /Form /BBox [0 0 20 10] /Resources << >>",
            ),
            b"2.5".to_vec(),
            b"null".to_vec(),
            b"/Page".to_vec(),
        ]
    }

    #[test]
    fn null_entries_keep_the_nearest_inherited_geometry_and_resources() {
        let mut objects = inherited_drawing();
        let expected = crate::FastPdf::open(test_pdf(&objects))
            .unwrap()
            .render_fit(0, 320)
            .unwrap();
        assert!(expected.rgba.chunks_exact(4).any(|p| p == [0, 0, 255, 255]));
        for null in ["null", "12 0 R"] {
            for level in [2, 3] {
                let old = objects[level].clone();
                let mut body = old.clone();
                super::super::inject_before_dict_end(
                    &mut body,
                    format!(" /MediaBox {null} /CropBox {null} /Rotate {null} /Resources {null}")
                        .as_bytes(),
                );
                objects[level] = body;
                let mut doc = open(&objects);
                assert_eq!(doc.page_size(0).unwrap(), (200., 400.), "{null} {level}");
                let image = doc.render_fit(0, 320).unwrap();
                assert_eq!((image.width, image.height), (160, 320), "{null} {level}");
                assert!(image.rgba == expected.rgba, "{null} {level}");
                objects[level] = old;
            }
        }
    }

    #[test]
    fn an_indirect_page_type_works_for_the_target_and_its_siblings() {
        let mut objects = inherited_drawing();
        objects[2] = b"<< /Type /Pages /Parent 2 0 R /Kids [4 0 R 14 0 R] /Count 2 >>".to_vec();
        objects[1] = String::from_utf8(objects[1].clone())
            .unwrap()
            .replace("/Count 1", "/Count 2")
            .into_bytes();
        objects[3] = b"<< /Type 13 0 R /Parent 3 0 R /Contents 7 0 R /UserUnit 11 0 R >>".to_vec();
        objects.push(b"<< /Type /Page /Parent 3 0 R /Rotate 0 /Contents 7 0 R >>".to_vec());
        let mut doc = open(&objects);
        let fast = crate::FastPdf::open(test_pdf(&objects)).unwrap();
        for page in [1, 0] {
            assert_eq!(doc.page_size(page).unwrap(), fast.page_size(page).unwrap());
            assert!(
                doc.render_fit(page, 320).unwrap().rgba == fast.render_fit(page, 320).unwrap().rgba
            );
        }
    }

    #[test]
    fn compact_hex_strings_do_not_consume_the_end_of_the_resources_dictionary() {
        let mut objects = inherited_drawing();
        let mut page = objects[3].clone();
        super::super::inject_before_dict_end(&mut page,
          b" /Resources<</XObject<</Stamp 10 0 R>>/Properties<</Label<</ActualText<54657374>>>>>>>");
        objects[3] = page;
        let fast = crate::FastPdf::open(test_pdf(&objects))
            .unwrap()
            .render_fit(0, 320)
            .unwrap();
        let stream = open(&objects).render_fit(0, 320).unwrap();
        assert!(stream.rgba == fast.rgba);
    }
}
