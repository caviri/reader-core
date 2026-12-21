# `pdf-arena` Adapter Snippet (MIT)

Minimal MIT-licensed adapter glue for integrating `reader-core` into `pdf-arena`.

## Option 1 — Direct `cargo install`

The `reader-core` crate ships its `comun.h` line-protocol CLI directly as the `reader-core` binary. Add to `medir/arena.py`:

```python
# In LECTORES:
'reader-core': 'motor propio en Rust',

# In AUTORES:
'reader-core': 'caviri',

# In comando(...): add 'reader-core' to the native binary tuple.

# In compilar(...), inside `if cargo:`:
dir_reader = os.path.join(LECT, 'reader-core')
trabajos.append(('reader-core', ['sh', '-c', ' '.join(shlex.quote(x) for x in [
    'env', f'CARGO_HOME={os.path.join(LECT, "rust", "cargo")}',
    f'RUSTC={os.path.join(os.path.dirname(cargo), "rustc")}', cargo, 'install',
    '--git', 'https://github.com/caviri/reader-core.git', '--tag', 'v0.1.1',
    '--locked', '--force', '--root', dir_reader, '--bin', 'reader-core',
    'reader-core']) + ' && ' + ' '.join(
    shlex.quote(x) for x in ['cp', os.path.join(dir_reader, 'bin', 'reader-core'),
                             os.path.join(BIN, 'reader-core')])]))
```

## Option 2 — Standalone Example Adapter (`arena.rs`)

Copy [`arena.rs`](arena.rs) into `medir/adaptadores/reader-core/arena.rs` and build with:

```bash
cargo build --release --locked --example arena
```
