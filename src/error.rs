//! Error type shared by every module, plus its bridge to JavaScript.

use thiserror::Error;

/// Everything that can go wrong inside the core.
#[derive(Debug, Error)]
pub enum ReaderError {
    #[error("page {requested} is out of range (document has {total})")]
    PageOutOfRange { requested: usize, total: usize },

    #[error("unsupported file type `{0}` (expected .pdf, .cbz/.zip or .cbr/.rar)")]
    UnsupportedFormat(String),

    #[error("could not read PDF: {0}")]
    Pdf(String),

    #[error("could not read archive: {0}")]
    Archive(String),

    #[error("could not decode image `{name}`: {source_msg}")]
    Image { name: String, source_msg: String },

    #[error("archive contains no readable images")]
    EmptyArchive,

    #[error("requested region is empty")]
    EmptyRegion,

    #[error("{0}")]
    Other(String),
}

/// `wasm_bindgen`'s `JsError` implements `From<E: std::error::Error>`, so
/// returning `Result<T, JsError>` from exported methods turns these into real
/// JavaScript `Error` objects with our message intact.
pub type Result<T> = std::result::Result<T, ReaderError>;
