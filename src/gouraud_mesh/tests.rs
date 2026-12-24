use super::parse_type5_spec;
use crate::pdf_fast::test_pdf::{page, stream};
use crate::{EngineDoc, Raster, RenderPath};
use hayro::hayro_syntax::object::{Dict, FromBytes};

/// Two rows of evenly spaced vertices. Alternate the low padding bits so a
/// decoder cannot mistake them for part of the next vertex.
fn mesh(space: &str, bits: u8, color: &[u8], content: &str, bounds: &str) -> Vec<u8> {
    let mut vertices = Vec::new();
    for y in [0u8, 255] {
        for x in 0..=32 {
            vertices.extend_from_slice(&[(x * 255 / 32) as u8, y]);
            vertices.extend_from_slice(color);
            if bits == 1 && x % 2 == 0 {
                *vertices.last_mut().unwrap() |= 0x1f;
            }
        }
    }
    let channels = if space == "DeviceCMYK" { 4 } else { 3 };
    let mesh = stream(
        &format!(
            "/ShadingType 5 /ColorSpace /{space} /VerticesPerRow 33 /BitsPerCoordinate 8 \
         /BitsPerComponent {bits} /Decode [0 100 0 100 {}]",
            "0 1 ".repeat(channels)
        ),
        &"~".repeat(vertices.len()),
    );
    let form = stream(
        &format!(
            "/Subtype /Form /BBox [{bounds}] /Group << /S /Transparency /CS /DeviceRGB >> \
         /Resources << /Shading << /Grid 5 0 R >> >>"
        ),
        "/Grid sh",
    );
    let mut pdf = page(
        "/Shading << /Grid 5 0 R >> /ExtGState << /Mask << /SMask << /S /Alpha /G 6 0 R >> >> \
         /Fade << /ca .5 >> /Clear << /SMask /None >> /Screen << /BM /Screen >> >>",
        content,
        &[mesh, form],
    );
    let offset = pdf.iter().position(|&b| b == b'~').unwrap();
    pdf[offset..offset + vertices.len()].copy_from_slice(&vertices);
    pdf
}

fn draw(data: Vec<u8>) -> Raster {
    let mut doc = EngineDoc::from_bytes(data).unwrap();
    let mut session = doc.session();
    let raster = session.render_fit(0, 100).unwrap();
    assert_eq!(session.last_path(), Some(RenderPath::GouraudMesh));
    raster
}

fn at(raster: &Raster, x: usize, y: usize) -> &[u8] {
    let i = (100 * y + x) * 4;
    &raster.rgba[i..i + 3]
}

#[test]
fn every_vertex_starts_on_a_byte_boundary() {
    let r = draw(mesh(
        "DeviceRGB",
        1,
        &[0b1010_0000],
        "/Grid sh",
        "0 0 100 100",
    ));
    for x in 1..99 {
        for y in [7, 50, 92] {
            assert_eq!(at(&r, x, y), [255, 0, 255], "{x},{y}");
        }
    }
}

#[test]
fn cmyk_mesh_applies_device_conversion_at_the_vertices() {
    let r = draw(mesh(
        "DeviceCMYK",
        8,
        &[64, 96, 164, 64],
        "/Grid sh",
        "0 0 100 100",
    ));
    assert_eq!(at(&r, 58, 41), [127, 95, 27]);
}

#[test]
fn screen_blends_with_the_page_group_before_the_paper() {
    // A half-opaque red backdrop exists on the left only. On the right,
    // an opaque Screen layer over transparency has its own original colour.
    let content = "q .5 0 0 1 0 0 cm /Fade gs /Grid sh Q /Screen gs /Grid sh";
    let r = draw(mesh("DeviceRGB", 8, &[128, 0, 0], content, "0 0 100 100"));
    assert_eq!(at(&r, 75, 42), [128, 0, 0]);
    // Screen(.5,.5) = .75. Equal weights of .5 and .75 give .625.
    assert_eq!(at(&r, 25, 42), [160, 0, 0]);
}

#[test]
fn soft_mask_remembers_the_ctm_and_survives_a_later_alpha_change() {
    let content = "0.5 0 0 1 0 0 cm /Mask gs 2 0 0 1 0 0 cm /Fade gs /Grid sh";
    let r = draw(mesh("DeviceRGB", 8, &[255, 0, 0], content, "0 0 100 100"));
    assert_eq!(at(&r, 25, 42), [255, 128, 128]);
    assert_eq!(at(&r, 75, 42), [255; 3]);
}

#[test]
fn soft_mask_observes_its_own_form_box() {
    let r = draw(mesh(
        "DeviceRGB",
        8,
        &[0, 0, 255],
        "/Mask gs /Grid sh",
        "15 20 85 80",
    ));
    assert_eq!(at(&r, 50, 50), [0, 0, 255]);
    assert_eq!(at(&r, 10, 50), [255; 3]);
    assert_eq!(at(&r, 50, 90), [255; 3]);
}

#[test]
fn impossible_row_sizes_and_wrapping_precision_values_are_rejected_before_allocation() {
    for (vpr, bits) in [(-2, 8), (2147483647, 8), (32, 264), (32, -248)] {
        let data = format!("<< /ShadingType 5 /ColorSpace /DeviceRGB /VerticesPerRow {vpr} \
                        /BitsPerCoordinate 16 /BitsPerComponent {bits} /Decode [0 1 0 1 0 1 0 1 0 1] >>");
        assert!(parse_type5_spec(&Dict::from_bytes(data.as_bytes()).unwrap()).is_none());
    }
}
