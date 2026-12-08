//! Zero-dependency Pure Rust Thai Embedding, Hybrid RAG & Neural Character-Viterbi Engine (`std` only).

pub mod error;
pub mod hybrid;
pub mod index;
pub mod math;
pub mod model;
pub mod segmenter;
pub mod subword;

pub use error::{Error, Result};
pub use hybrid::{FusionMode, HybridHit, HybridIndex};
pub use index::{SearchHit, SemanticIndex};
pub use math::{cosine_similarity, dot, l2_norm, l2_normalize_in_place};
pub use model::{ThaiEmbedModel, TrainConfig};
pub use segmenter::{CharViterbiSegmenter, SegEvalMetrics, SegTrainConfig};
pub use subword::{char_bucket, extract_subword_buckets, fnv1a_64};
