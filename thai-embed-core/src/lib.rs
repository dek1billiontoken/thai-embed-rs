//! Zero-dependency Pure Rust Thai Embedding & Neural Character-Viterbi Engine (`std` only).
//!
//! Provides FastText-style subword/character/sentence embeddings, Skip-gram Negative Sampling
//! (SGNS) training, compact `f32`/`int8` binary serialization (`.temb`), cosine vector search,
//! and a Pure Rust Neural Character-Embedding + Viterbi word segmenter (`.tseg`).

pub mod error;
pub mod index;
pub mod math;
pub mod model;
pub mod segmenter;
pub mod subword;

pub use error::{Error, Result};
pub use index::{SearchHit, SemanticIndex};
pub use math::{cosine_similarity, dot, l2_norm, l2_normalize_in_place};
pub use model::{ThaiEmbedModel, TrainConfig};
pub use segmenter::{CharViterbiSegmenter, SegEvalMetrics, SegTrainConfig};
pub use subword::{char_bucket, extract_subword_buckets, fnv1a_64};
