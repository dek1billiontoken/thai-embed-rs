//! Custom error types for `thai-embed-core` (zero external dependencies).

use std::fmt;
use std::io;

/// Alias for `std::result::Result` using [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// Primary error type for Thai embedding operations.
#[derive(Debug)]
pub enum Error {
    /// I/O error reading/writing corpus or binary `.temb` model files.
    Io(io::Error),
    /// Invalid configuration or corrupted binary model data.
    InvalidModel(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::InvalidModel(msg) => write!(f, "invalid model: {msg}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::InvalidModel(_) => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}
