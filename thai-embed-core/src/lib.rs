//! Zero-dependency Pure Rust Thai Embedding, Hybrid RAG, ColBERT MaxSim,
//! Long-Document Chunker, Thai Royal Vocabulary & Neural Character-Viterbi Engine (`std` only).

pub mod chunker;
pub mod cluster;
pub mod colbert;
pub mod error;
pub mod hybrid;
pub mod index;
pub mod math;
pub mod model;
pub mod royal;
pub mod segmenter;
pub mod subword;
pub mod units;

pub use chunker::{chunk_text, ChunkConfig, TextChunk};
pub use cluster::{cluster_table, cluster_table_top, spherical_kmeans};
pub use colbert::{encode_contextual_tokens, ColbertHit, ColbertIndex};
pub use error::{Error, Result};
pub use hybrid::{FusionMode, HybridHit, HybridIndex};
pub use index::{SearchHit, SemanticIndex};
pub use math::{cosine_similarity, dot, l2_norm, l2_normalize_in_place};
pub use model::{ThaiEmbedModel, TrainConfig};
pub use royal::{
    is_royal_vocab, lookup_royal, royal_alignment_pairs, royal_to_common, RoyalEntry, ROYAL_LEXICON,
};
pub use segmenter::{CharViterbiSegmenter, SegEvalMetrics, SegTrainConfig};
pub use subword::{char_bucket, extract_subword_buckets, fnv1a_64};
