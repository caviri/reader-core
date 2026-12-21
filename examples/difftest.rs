//! `difftest` — render pages with `reader-core` and with stock `hayro`, and
//! say where the two disagree.
//!
//! ```text
//! difftest [--side PX] [--pages N] [--fail-over PCT] <FILE.pdf | DIRECTORY>...
//! ```
//!
//! Every accelerated path in this crate replaces `hayro::render` for the
//! pages it accepts. This is the check that it was right to: the same page
//! through both, compared pixel for pixel, with the path that drew it named.
//! A path that never fires on a corpus shows as a row of zero pages, which is
//! also worth knowing.
//!
//! A page is *off* when more than `--fail-over` percent of its pixels (5 by
//! default) differ from `hayro`'s by more than 48 levels in some channel;
//! antialiasing differences stay well under that. The exit status is 1 if any
//! page is off, or if this crate refuses a file that `hayro` opens.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use hayro::hayro_interpret::InterpreterSettings;
use hayro::hayro_syntax::Pdf;
use hayro::vello_cpu::color::AlphaColor;
use hayro::{RenderCache, RenderSettings};
use reader_core::{EngineDoc, RenderPath};

/// Channel difference past which a pixel counts as different.
const PIXEL_LEVELS: i32 = 48;

/// Files past this size are rendered but not compared: the reference needs
/// the whole file in memory.
const MAX_REFERENCE_BYTES: u64 = 1024 * 1024 * 1024;

struct Options {
    side: u32,
    pages: usize,
    fail_over: f64,
    inputs: Vec<PathBuf>,
}

struct PageResult {
    file: String,
    page: usize,
    streaming: bool,
    path: Option<RenderPath>,
    engine_ms: f64,
    hayro_ms: f64,
    /// Percentage of pixels that differ, or `None` when the sizes disagree.
    differing: Option<f64>,
    sizes: ((u32, u32), (u32, u32)),
}

fn parse_args() -> Options {
    let mut opts = Options {
        side: 1000,
        pages: 5,
        fail_over: 5.0,
        inputs: Vec::new(),
    };
    let mut args = std::env::args().skip(1);
    let usage =
        "usage: difftest [--side PX] [--pages N] [--fail-over PCT] <FILE.pdf | DIRECTORY>...";
    while let Some(arg) = args.next() {
        let mut value = |name: &str| -> String {
            args.next().unwrap_or_else(|| {
                eprintln!("difftest: {name} needs a value\n{usage}");
                std::process::exit(2);
            })
        };
        match arg.as_str() {
            "--side" => opts.side = value("--side").parse().unwrap_or(1000),
            "--pages" => opts.pages = value("--pages").parse().unwrap_or(5),
            "--fail-over" => opts.fail_over = value("--fail-over").parse().unwrap_or(5.0),
            _ => opts.inputs.push(PathBuf::from(arg)),
        }
    }
    if opts.inputs.is_empty() || opts.side == 0 || opts.pages == 0 {
        eprintln!("{usage}");
        std::process::exit(2);
    }
    opts
}

fn collect_pdfs(inputs: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for input in inputs {
        if input.is_dir() {
            let Ok(entries) = std::fs::read_dir(input) else {
                continue;
            };
            let mut found: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    let is_pdf = p
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("pdf"));
                    // `._name.pdf` is macOS metadata that travelled with the file.
                    let is_sidecar = p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("._"));
                    is_pdf && !is_sidecar && p.is_file()
                })
                .collect();
            found.sort();
            out.extend(found);
        } else {
            out.push(input.clone());
        }
    }
    out
}

/// `count` page indices spread evenly through a document of `total` pages.
fn sample(total: usize, count: usize) -> Vec<usize> {
    let mut picked: Vec<usize> = (0..count).map(|k| k * total / count).collect();
    picked.dedup();
    picked.retain(|&i| i < total);
    picked
}

fn label(path: Option<RenderPath>, streaming: bool) -> String {
    let name = match path {
        Some(p) => format!("{p:?}"),
        None => "(none)".to_string(),
    };
    if streaming {
        format!("{name}, streamed")
    } else {
        name
    }
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    values[values.len() / 2]
}

fn main() {
    let opts = parse_args();
    let files = collect_pdfs(&opts.inputs);
    let mut results: Vec<PageResult> = Vec::new();
    let mut refused: Vec<String> = Vec::new();
    let mut errors: Vec<String> = Vec::new();

    for path in &files {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        run_file(path, &name, &opts, &mut results, &mut refused, &mut errors);
    }

    report(&opts, files.len(), &results, &refused, &errors);
    let off = results
        .iter()
        .filter(|r| r.differing.is_none_or(|d| d > opts.fail_over))
        .count();
    std::process::exit(if off > 0 || !refused.is_empty() { 1 } else { 0 });
}

fn run_file(
    path: &Path,
    name: &str,
    opts: &Options,
    results: &mut Vec<PageResult>,
    refused: &mut Vec<String>,
    errors: &mut Vec<String>,
) {
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let reference = if size <= MAX_REFERENCE_BYTES {
        std::fs::read(path)
            .ok()
            .and_then(|data| Pdf::new(Arc::new(data)).ok())
    } else {
        None
    };

    let mut doc = match EngineDoc::open(path) {
        Ok(doc) => doc,
        Err(e) => {
            // Only a refusal `hayro` does not share is this crate's own.
            if let Some(pdf) = &reference {
                refused.push(format!(
                    "{name}: {e} (hayro opens it: {} pages)",
                    pdf.pages().len()
                ));
            }
            return;
        }
    };
    let streaming = !matches!(doc, EngineDoc::InMemory(_));
    let picked = sample(doc.page_count(), opts.pages);

    let mut rendered = Vec::new();
    {
        let mut session = doc.session();
        for &index in &picked {
            let started = Instant::now();
            let raster = session.render_fit(index, opts.side);
            let ms = started.elapsed().as_secs_f64() * 1e3;
            match raster {
                Ok(raster) => rendered.push((index, ms, session.last_path(), raster)),
                Err(e) => errors.push(format!("{name} p{}: {e}", index + 1)),
            }
        }
    }
    drop(doc);

    let Some(pdf) = reference else {
        return;
    };
    let cache = RenderCache::new();
    let pages = pdf.pages();
    for (index, engine_ms, path_used, raster) in rendered {
        let Some(page) = pages.get(index) else {
            continue;
        };
        let (wpt, hpt) = page.render_dimensions();
        // The page stretched to exactly the size the engine drew, which is how
        // the engine maps it: a whole number of pixels on each axis.
        let (width, height) = (raster.width, raster.height);
        let settings = RenderSettings {
            x_scale: (f64::from(width) / f64::from(wpt).max(f64::MIN_POSITIVE)) as f32,
            y_scale: (f64::from(height) / f64::from(hpt).max(f64::MIN_POSITIVE)) as f32,
            width: u16::try_from(width).ok(),
            height: u16::try_from(height).ok(),
            bg_color: AlphaColor::from_rgba8(0xFF, 0xFF, 0xFF, 0xFF),
        };
        let started = Instant::now();
        let pixmap = hayro::render(page, &cache, &InterpreterSettings::default(), &settings);
        let hayro_ms = started.elapsed().as_secs_f64() * 1e3;

        let theirs = (u32::from(pixmap.width()), u32::from(pixmap.height()));
        let ours = (raster.width, raster.height);
        let differing = (ours == theirs).then(|| {
            let different = raster
                .rgba
                .chunks_exact(4)
                .zip(pixmap.data_as_u8_slice().chunks_exact(4))
                .filter(|(a, b)| {
                    (0..3).any(|c| (i32::from(a[c]) - i32::from(b[c])).abs() > PIXEL_LEVELS)
                })
                .count();
            different as f64 * 100.0 / (f64::from(ours.0) * f64::from(ours.1)).max(1.0)
        });
        results.push(PageResult {
            file: name.to_string(),
            page: index + 1,
            streaming,
            path: path_used,
            engine_ms,
            hayro_ms,
            differing,
            sizes: (ours, theirs),
        });
    }
}

fn report(
    opts: &Options,
    files: usize,
    results: &[PageResult],
    refused: &[String],
    errors: &[String],
) {
    println!(
        "{files} files, {} pages compared at {} px",
        results.len(),
        opts.side
    );

    let mut groups: Vec<String> = results.iter().map(|r| label(r.path, r.streaming)).collect();
    groups.sort();
    groups.dedup();

    println!();
    println!(
        "{:<28} {:>6} {:>10} {:>10} {:>8} {:>6}",
        "drawn by", "pages", "ms (med)", "hayro ms", "ratio", "off"
    );
    for group in &groups {
        let rows: Vec<&PageResult> = results
            .iter()
            .filter(|r| &label(r.path, r.streaming) == group)
            .collect();
        let mut ours: Vec<f64> = rows.iter().map(|r| r.engine_ms).collect();
        let mut theirs: Vec<f64> = rows.iter().map(|r| r.hayro_ms).collect();
        let mut ratios: Vec<f64> = rows
            .iter()
            .map(|r| r.engine_ms / r.hayro_ms.max(0.01))
            .collect();
        let off = rows
            .iter()
            .filter(|r| r.differing.is_none_or(|d| d > opts.fail_over))
            .count();
        println!(
            "{:<28} {:>6} {:>10.1} {:>10.1} {:>8.2} {:>6}",
            group,
            rows.len(),
            median(&mut ours),
            median(&mut theirs),
            median(&mut ratios),
            off
        );
    }

    let total_ours: f64 = results.iter().map(|r| r.engine_ms).sum();
    let total_theirs: f64 = results.iter().map(|r| r.hayro_ms).sum();
    println!();
    println!(
        "total {:.1} s against {:.1} s for hayro",
        total_ours / 1e3,
        total_theirs / 1e3
    );

    let mut worst: Vec<&PageResult> = results
        .iter()
        .filter(|r| r.differing.is_none_or(|d| d > opts.fail_over))
        .collect();
    worst.sort_by(|a, b| {
        b.differing
            .unwrap_or(100.0)
            .total_cmp(&a.differing.unwrap_or(100.0))
    });
    if !worst.is_empty() {
        println!();
        println!("pages off by more than {}%:", opts.fail_over);
        for r in worst.iter().take(40) {
            match r.differing {
                Some(d) => println!(
                    "  {d:5.1}%  {:<28} p{:<5} {}",
                    label(r.path, r.streaming),
                    r.page,
                    r.file
                ),
                None => println!(
                    "  size {:?} against {:?}  {:<28} p{:<5} {}",
                    r.sizes.0,
                    r.sizes.1,
                    label(r.path, r.streaming),
                    r.page,
                    r.file
                ),
            }
        }
        if worst.len() > 40 {
            println!("  ... and {} more", worst.len() - 40);
        }
    }
    if !refused.is_empty() {
        println!();
        println!("refused here, opened by hayro:");
        for line in refused {
            println!("  {line}");
        }
    }
    if !errors.is_empty() {
        println!();
        println!("pages that failed to render:");
        for line in errors.iter().take(40) {
            println!("  {line}");
        }
    }
}
