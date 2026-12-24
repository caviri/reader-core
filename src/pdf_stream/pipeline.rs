//! Lossless stream filters in PDF order (§§7.3.8, 7.4, 7.5.7–8).
use super::{
    brotli, extract_dict_value_bytes, filter_entries, filters, find_top_level_dict_entry,
    inject_before_dict_end, parse_plain_int, parse_single_ref, strip_dict_key, PdfSource, RawObj,
    StreamingPdf, MAX_LENGTH_INDIRECTION,
};
use crate::{ReaderError, Result};
use hayro::hayro_syntax::object::Name;
use std::borrow::Cow;
use std::io::SeekFrom;

fn invalid() -> ReaderError {
    ReaderError::Pdf("invalid stream filter or decode parameters".into())
}

fn too_large() -> ReaderError {
    ReaderError::Pdf("stream exceeds the decoding budget".into())
}

/// A metadata stream must decode completely. For ordinary stream
/// objects materialize only the prefix through the last Brotli filter.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Goal {
    Complete,
    ThroughBrotli,
}

struct Stage {
    name: Vec<u8>,
    params: filters::Params,
}

pub(super) struct Plan {
    stages: Vec<Stage>,
    tail: Vec<u8>,
}

fn resolved(bytes: &[u8], lookup: &mut impl FnMut(u32) -> Option<Vec<u8>>) -> Option<Vec<u8>> {
    const MAX_FILTER_INFO: usize = 1 << 20;
    if bytes.len() > MAX_FILTER_INFO {
        return None;
    }
    match parse_single_ref(bytes) {
        Some(id) => lookup(id).filter(|obj| obj.len() <= MAX_FILTER_INFO),
        None => Some(bytes.to_vec()),
    }
}

fn is_brotli(value: &[u8]) -> bool {
    value
        .trim_ascii()
        .strip_prefix(b"/")
        .and_then(Name::new)
        .as_deref()
        == Some(b"BrotliDecode")
}

impl Plan {
    pub(super) fn xref(dict: &[u8]) -> Result<Option<Self>> {
        // §7.5.8.2. All filter names, array entries and parameters must
        // be direct. The cross-reference table is not yet available.
        Self::parse(dict, |_| None, Goal::Complete)
    }

    fn parse(
        dict: &[u8],
        mut lookup: impl FnMut(u32) -> Option<Vec<u8>>,
        goal: Goal,
    ) -> Result<Option<Self>> {
        if goal == Goal::Complete && find_top_level_dict_entry(dict, b"F").is_some() {
            return Err(ReaderError::Pdf(
                "external stream data is unsupported".into(),
            ));
        }
        let Some((_, start, end)) = find_top_level_dict_entry(dict, b"Filter") else {
            return Ok(None);
        };
        let filter = &dict[start..end];
        let partial = goal == Goal::ThroughBrotli;
        if partial && filter.starts_with(b"/") && !is_brotli(filter) {
            return Ok(None);
        }
        let Some(raw) = resolved(filter, &mut lookup) else {
            return if partial { Ok(None) } else { Err(invalid()) };
        };
        if raw.trim_ascii() == b"null" {
            return Ok(None);
        }
        let Some(list) = filter_entries(&raw) else {
            return if partial { Ok(None) } else { Err(invalid()) };
        };
        let names: Vec<_> = list
            .into_iter()
            .map(|v| resolved(v, &mut lookup).unwrap_or_default())
            .collect();
        let count = if partial {
            let Some(last) = names.iter().rposition(|n| is_brotli(n)) else {
                return Ok(None);
            };
            last + 1
        } else {
            names.len()
        };
        let dp = extract_dict_value_bytes(dict, b"DecodeParms")
            .map(|v| resolved(&v, &mut lookup).ok_or_else(invalid))
            .transpose()?;
        let params = match &dp {
            Some(p) if p.trim_ascii() != b"null" => filter_entries(p)
                .filter(|p| p.len() == names.len())
                .ok_or_else(invalid)?,
            _ => vec![b"null".as_slice(); names.len()],
        };
        let mut tail = Vec::new();
        if count < names.len() {
            tail.extend_from_slice(b" /Filter [");
            for name in &names[count..] {
                tail.extend_from_slice(name);
                tail.push(b' ');
            }
            tail.push(b']');
            if dp.is_some() {
                tail.extend_from_slice(b" /DecodeParms [");
                for param in &params[count..] {
                    tail.extend_from_slice(param);
                    tail.push(b' ');
                }
                tail.push(b']');
            }
        }
        let mut stages = Vec::new();
        for (name, param) in names.iter().zip(params).take(count) {
            let name = Name::new(name.trim_ascii().strip_prefix(b"/").ok_or_else(invalid)?)
                .ok_or_else(invalid)?;
            let params = if param.trim_ascii() == b"null" {
                filters::Params::default()
            } else {
                let dict = resolved(param, &mut lookup).ok_or_else(invalid)?;
                if !dict.trim_ascii().starts_with(b"<<") && dict.trim_ascii() != b"null" {
                    return Err(invalid());
                }
                filters::Params::read(&name, |key, default| {
                    let Some(n) = extract_dict_value_bytes(&dict, key) else {
                        return Some(default);
                    };
                    let raw = resolved(&n, &mut lookup)?;
                    if raw.trim_ascii() == b"null" {
                        Some(default)
                    } else {
                        parse_plain_int(&raw)
                    }
                })
                .ok_or_else(invalid)?
            };
            stages.push(Stage {
                name: name.to_vec(),
                params,
            });
        }
        Ok(Some(Self { stages, tail }))
    }

    fn limit(&self, budget: usize) -> usize {
        if self.stages.iter().any(|s| s.name == b"BrotliDecode") {
            budget.min(brotli::MAX_STREAM)
        } else {
            budget
        }
    }

    pub(super) fn read(
        plan: Option<&Self>,
        source: &mut impl PdfSource,
        offset: u64,
        length: u64,
        budget: usize,
    ) -> Result<Vec<u8>> {
        let limit = plan.map_or(budget, |p| p.limit(budget));
        if length > limit as u64 {
            return Err(too_large());
        }
        let mut bytes = vec![0; length as usize];
        source
            .seek(SeekFrom::Start(offset))
            .and_then(|_| source.read_exact(&mut bytes))
            .map_err(|e| ReaderError::Pdf(format!("read stream: {e}")))?;
        if let Some(plan) = plan {
            // Allow a full intermediate and a full decoded output. A long
            // chain may not run up the entire byte budget at every stage.
            let mut left = limit.saturating_mul(2);
            bytes = plan
                .decode(Cow::Owned(bytes), limit, &mut left)?
                .into_owned();
        }
        Ok(bytes)
    }

    fn decode<'a>(
        &self,
        mut bytes: Cow<'a, [u8]>,
        limit: usize,
        budget: &mut usize,
    ) -> Result<Cow<'a, [u8]>> {
        for stage in &self.stages {
            let max = limit.min(*budget);
            let result = filters::decode(&stage.name, &bytes, max, stage.params);
            // An unsuccessful decoder may still have used its entire allowance.
            *budget -= result.as_ref().map_or(max, |(samples, _)| samples.len());
            bytes = Cow::Owned(result?.0);
        }
        Ok(bytes)
    }

    fn normalized(&self, body: &[u8], len: usize) -> Vec<u8> {
        let mut dict = strip_dict_key(body, b"Filter");
        for key in [b"DecodeParms".as_slice(), b"Length"] {
            dict = strip_dict_key(&dict, key);
        }
        let mut entries = format!(" /Length {len}").into_bytes();
        entries.extend_from_slice(&self.tail);
        entries.push(b' ');
        inject_before_dict_end(&mut dict, &entries);
        dict
    }
}

impl StreamingPdf {
    fn filter_plan(&mut self, body: &[u8], goal: Goal) -> Result<Option<Plan>> {
        Plan::parse(
            body,
            |id| {
                if self.length_depth >= MAX_LENGTH_INDIRECTION {
                    return None;
                }
                self.length_depth += 1;
                let object = self.read_object(id);
                self.length_depth -= 1;
                Some(object.ok()?.body)
            },
            goal,
        )
    }

    pub(super) fn read_lossless(&mut self, obj: &RawObj, budget: usize) -> Result<Vec<u8>> {
        let offset = obj.stream_offset.ok_or_else(invalid)?;
        let length = obj.stream_len.ok_or_else(invalid)?;
        let plan = self.filter_plan(&obj.body, Goal::Complete)?;
        Plan::read(plan.as_ref(), &mut self.file, offset, length, budget)
    }

    /// Each lossless wrapper has its own parameters. Leave the final
    /// JPEG 2000 payload to the codec and charge each intermediate once.
    pub(super) fn jpx_payload<'a>(
        &mut self,
        body: &[u8],
        bytes: Cow<'a, [u8]>,
        limit: usize,
        budget: &mut usize,
    ) -> Option<Cow<'a, [u8]>> {
        let mut plan = self.filter_plan(body, Goal::Complete).ok()??;
        if plan.stages.pop()?.name != b"JPXDecode" || plan.stages.len() > 3 {
            return None;
        }
        plan.decode(bytes, limit, budget).ok()
    }

    pub(super) fn brotli_stream(
        &mut self,
        obj: &RawObj,
        body: &mut Vec<u8>,
        budget: usize,
    ) -> Result<Option<Vec<u8>>> {
        let (Some(off), Some(len)) = (obj.stream_offset, obj.stream_len) else {
            return Ok(None);
        };
        let Some(plan) = self.filter_plan(body, Goal::ThroughBrotli)? else {
            return Ok(None);
        };
        let decoded = Plan::read(Some(&plan), &mut self.file, off, len, budget)?;
        *body = plan.normalized(body, decoded.len());
        Ok(Some(decoded))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_may_resolve_indirect_parameters_only_after_the_xref() {
        let dict = b"<< /Filter 5 0 R /DecodeParms 6 0 R >>";
        let plan = Plan::parse(
            dict,
            |id| {
                Some(match id {
                    5 => b"[/ASCII85Decode 8 0 R]".to_vec(),
                    6 => b"[null 9 0 R]".to_vec(),
                    7 => b"0".to_vec(),
                    8 => b"/LZWDecode".to_vec(),
                    9 => b"<< /EarlyChange 7 0 R /Columns 13 /Predictor 12 >>".to_vec(),
                    _ => return None,
                })
            },
            Goal::Complete,
        )
        .unwrap()
        .unwrap();
        assert_eq!(plan.stages.len(), 2);
        assert_eq!(plan.stages[0].name, b"ASCII85Decode");
        assert_eq!(plan.stages[1].name, b"LZWDecode");
        assert_eq!(plan.stages[1].params.predictor, [12, 1, 13, 8]);
        assert!(!plan.stages[1].params.early_change);
        assert!(Plan::xref(dict).is_err());
    }

    #[test]
    fn null_means_absent_and_external_files_are_never_opened() {
        for dict in [b"<< /Filter null >>".as_slice(), b"<< /F null >>"] {
            assert!(Plan::xref(dict).unwrap().is_none());
        }
        for dict in [
            b"<< /F (plane.bin) >>".as_slice(),
            b"<< /Filter [/FlateDecode 4 0 R] >>",
            b"<< /Filter [/ASCII85Decode /LZWDecode] /DecodeParms [null] >>",
            b"<< /Filter /LZWDecode /DecodeParms << /EarlyChange 2 >> >>",
            b"<< /Filter /LZWDecode /DecodeParms << /EarlyChange 4 0 R >> >>",
        ] {
            assert!(Plan::xref(dict).is_err());
        }
    }
}
