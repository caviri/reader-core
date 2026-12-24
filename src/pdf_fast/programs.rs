//! Preserve page geometry and resolve operators once per Form. Edits enter
//! only the reader's standalone copy, never the original document. A Form
//! without Resources in a legacy PDF uses the page scope (§§7.8.3, 8.10).
use super::{input, polygons, resources::Nested, spot, HashSet, ObjectIdentifier, ProgramEdits};
use hayro::hayro_interpret::InterpreterSettings;
use hayro::hayro_syntax::object::Stream;
use hayro::hayro_syntax::page::{Page, Resources};
#[cfg(feature = "unicode-fallback")]
use hayro::hayro_syntax::xref::XRef;

struct Budget {
    remaining: usize,
    seen: HashSet<ObjectIdentifier>,
}

impl Budget {
    fn new() -> Self {
        Self {
            remaining: 16 << 20,
            seen: HashSet::new(),
        }
    }

    fn start(&mut self, id: ObjectIdentifier) -> bool {
        self.remaining > 0 && self.seen.len() < 1024 && self.seen.insert(id)
    }

    fn charge(&mut self, size: usize) -> bool {
        let fits = size <= self.remaining;
        self.remaining = self.remaining.saturating_sub(size);
        fits
    }
}

pub(super) struct Programs<'a> {
    legacy: Option<Resources<'a>>,
    resources: Budget,
    geometry: Budget,
    paint: bool,
    #[cfg(feature = "unicode-fallback")]
    xref: &'a XRef,
    #[cfg(feature = "unicode-fallback")]
    settings: InterpreterSettings,
    edits: ProgramEdits,
}

impl<'a> Programs<'a> {
    pub fn new(
        page: &Page<'a>,
        _settings: &InterpreterSettings,
        paint: bool,
        nested: &Nested<'a>,
    ) -> Self {
        let res = page.resources();
        let legacy = (paint && spot::has_defaults(&res.color_spaces)) || nested.may_substitute(res);
        Self {
            legacy: legacy.then(|| res.clone()),
            resources: Budget::new(),
            geometry: Budget::new(),
            paint,
            #[cfg(feature = "unicode-fallback")]
            xref: page.xref(),
            #[cfg(feature = "unicode-fallback")]
            settings: _settings.clone(),
            edits: ProgramEdits::default(),
        }
    }

    pub fn uses_page_defaults(&self) -> bool {
        self.legacy.is_some()
    }

    pub fn finish(mut self, page: &Page<'_>) -> ProgramEdits {
        if self.paint {
            self.edits.page = page.page_stream().and_then(polygons::preserve_quads);
        }
        self.edits
    }

    pub fn inspect(&mut self, form: &Stream<'a>, own: Option<&Resources<'a>>, nested: &Nested<'a>) {
        let id = form.obj_id();
        if id.obj_number == 0 {
            return;
        }
        let res = own.or(self.legacy.as_ref());
        let colors = res.filter(|res| self.paint && spot::has_defaults(&res.color_spaces));
        let clips = res.filter(|res| nested.may_substitute(res));
        // Reserve independent Form counts and byte allowances. Pages with
        // many small paths must still resolve a later Form's colors or text.
        let scoped = colors.is_some() || clips.is_some();
        let budget = if scoped {
            &mut self.resources
        } else if self.paint {
            &mut self.geometry
        } else {
            return;
        };
        if !budget.start(id) {
            return;
        }
        let cap = budget.remaining.min(spot::MAX_CONTENT);
        let Some(data) = input::limited_bytes(form.clone(), cap) else {
            budget.charge(cap);
            return;
        };
        budget.charge(data.len());
        let updated = colors.and_then(|res| spot::rewrite(res, &data, true));
        #[cfg(feature = "unicode-fallback")]
        let updated = if let Some(res) = clips {
            let data = updated.as_deref().unwrap_or(&data);
            crate::pdf::glyph::clip::resolve(res, self.xref, &self.settings, data).or(updated)
        } else {
            updated
        };
        let mut updated = updated.filter(|bytes| budget.charge(bytes.len()));
        let source = updated.as_deref().unwrap_or(&data);
        // An optional geometry edit must never displace an earlier edit.
        if self.paint
            && (!scoped || (self.geometry.start(id) && self.geometry.charge(source.len())))
        {
            if let Some(bytes) =
                polygons::preserve_quads(source).filter(|bytes| self.geometry.charge(bytes.len()))
            {
                updated = Some(bytes);
            }
        }
        if let Some(bytes) = updated {
            self.edits.forms.insert(id, bytes);
        }
    }
}
