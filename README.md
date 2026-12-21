# reader-core

PDFs should be dead by now. We have computers to make interactive experiences. Fuck PDFs. Buy zines.

`reader-core` is a pure-Rust PDF rendering engine and darkroom WebAssembly desk with no C toolchains.

![reader-core darkroom 2D grid displaying Whole Earth Catalog behind the translucent 1-bit Bayer dithered top bar](docs/reader.png)

## Usage

### Run the WebAssembly Demo

Build the optional WebAssembly package and serve `demo/` from any static HTTP server:

```bash
wasm-pack build --target web --out-dir demo/pkg --release --features wasm
python3 -m http.server -d demo 8088
```

Then open `http://localhost:8088`, drop any PDF onto the page, or open the bundled *Whole Earth Catalog (1971)* specimen.

![reader-core 1-bit dithered controls manual showing mouse, keyboard, and touch interactions](docs/help-menu.png)

**Controls**

- **Click / double-click a page** (or **tap** on phones) to jump into single or double-page spread view — click or tap again to return to the 2D grid anchored to the exact point under your cursor.
- **Left drag** (or **1-finger drag**) to pan freely across the desk.
- **Hold right-click + wheel**, **`Ctrl` + wheel**, **double right-click** (persistent smooth zoom), **hold middle-click** (peek zoom while pressed), or **2-finger pinch** to zoom smoothly at the cursor.
- **`←` / `→` / `Space`** to turn slides, **`G` / `P` / `T` / `N`** for Grid, Paired spreads, Text select, and Paper/Darkroom theme, and **`?`** to open the controls manual anytime.

### Use as a Rust Library

```toml
[dependencies]
reader-core = { git = "https://github.com/caviri/reader-core" }
```

```rust
use reader_core::EngineDoc;

let doc = EngineDoc::open_file("book.pdf")?;
let page = doc.render_page(0, 1600)?;
```

### Check It Against `hayro`

Every accelerated path replaces `hayro::render` for the pages it takes. `difftest` renders the same pages both ways and says which renderer drew each one, how long each took, and where the two pictures disagree:

```bash
cargo run --release --example difftest -- --side 1000 --pages 5 path/to/pdfs
```

It exits with status 1 if any page differs from `hayro` over more than 5% of its pixels (`--fail-over`), or if a file `hayro` opens is refused. `cargo test` holds the small cases: for each path, a page it must take and one it must hand back.

## License

Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE).
