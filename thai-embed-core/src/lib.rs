//! Zero-dependency Pure Rust Thai Embedding Engine (`std` only).
//!
//! Provides FastText-style subword/character/sentence embeddings, Skip-gram Negative Sampling
//! (SGNS) training, compact `f32`/`int8` binary serialization (`.temb`), and cosine vector search.

pub mod error;
pub mod index;
pub mod math;
pub mod model;
pub mod subword;

pub use error::{Error, Result};
pub use index::{SearchHit, SemanticIndex};
pub use math::{cosine_similarity, dot, l2_norm, l2_normalize_in_place};
pub use model::{ThaiEmbedModel, TrainConfig};
pub use subword::{char_bucket, extract_subword_buckets, fnv1a_64};
