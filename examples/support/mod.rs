//! Differential reference for fitting a page, including fractional page
//! dimensions. Round only the bitmap size, keeping the document scale uniform.

use hayro::hayro_interpret::{InterpreterSettings, TransformExt};
use hayro::hayro_syntax::page::Page;
use hayro::kurbo::Affine;
use hayro::vello_cpu::{
    color::AlphaColor, Pixmap, RasterizerSettings, RenderContext, Resources, TargetInit,
};
use hayro::{RenderCache, RenderSettings};

pub fn render<'a>(page: &'a Page<'a>, cache: &RenderCache<'a>, width: u32, height: u32) -> Pixmap {
    let (wpt, hpt) = page.render_dimensions();
    let scale = f64::from(width.max(height)) / f64::from(wpt.max(hpt));
    let transform = Affine::scale(scale) * page.initial_transform(true).to_kurbo();
    let mut ctx = RenderContext::new(width.try_into().unwrap(), height.try_into().unwrap());
    hayro::render_into(
        page,
        cache,
        &InterpreterSettings::default(),
        &RenderSettings {
            hinting: false,
            glyph_caching: false,
            ..Default::default()
        },
        &mut ctx,
        transform,
    );
    ctx.flush();
    let mut pixmap = Pixmap::new(ctx.width(), ctx.height());
    ctx.render_with(
        &mut pixmap,
        &mut Resources::new(),
        RasterizerSettings {
            target_init: TargetInit::Clear(AlphaColor::WHITE),
            ..Default::default()
        },
    );
    pixmap
}
