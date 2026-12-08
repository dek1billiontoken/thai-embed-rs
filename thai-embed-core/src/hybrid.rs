//! Pure Rust Hybrid Retrieval Engine: Dense Subword Cosine + Sparse BM25 + RRF Fusion
//! (BGE-M3-inspired hybrid search in 100% pure Rust `std` only).

use std::collections::HashMap;

use crate::math::dot;
use crate::model::ThaiEmbedModel;

/// A single ranked result returned by [`HybridIndex`].
#[derive(Debug, Clone, PartialEq)]
pub struct HybridHit {
    /// Document index in insertion order.
    pub doc_id: usize,
    /// Fused ranking score (higher is better).
    pub score: f32,
    /// Dense cosine similarity component.
    pub dense_score: f32,
    /// Sparse BM25 lexical score component.
    pub bm25_score: f32,
    /// Original document text.
    pub text: String,
}

/// Fusion strategy for combining Dense and Sparse BM25 rankings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FusionMode {
    /// Reciprocal Rank Fusion: `1/(k + rank_dense) + 1/(k + rank_bm25)` (default `k = 60.0`).
    Rrf {
        /// Smoothing constant `k` (typically 60.0).
        k: f32,
    },
    /// Linear score combination: `alpha * dense + (1 - alpha) * normalized_bm25`.
    Weighted {
        /// Weight for dense cosine score in `[0.0, 1.0]`.
        alpha: f32,
    },
}

impl Default for FusionMode {
    fn default() -> Self {
        Self::Rrf { k: 60.0 }
    }
}

/// Hybrid vector + BM25 inverted index for Thai / cross-lingual RAG and semantic search.
#[derive(Debug, Clone)]
pub struct HybridIndex {
    dim: usize,
    docs: Vec<String>,
    doc_lens: Vec<usize>,
    total_tokens: usize,
    /// Row-major L2-normalized dense document vectors (`docs.len() * dim`).
    vectors: Vec<f32>,
    /// Inverted index: `term -> Vec<(doc_id, term_freq)>`.
    postings: HashMap<String, Vec<(usize, u32)>>,
    k1: f32,
    b: f32,
}

impl HybridIndex {
    /// Creates an empty `HybridIndex` with standard BM25 parameters (`k1 = 1.5`, `b = 0.75`).
    #[must_use]
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            docs: Vec::new(),
            doc_lens: Vec::new(),
            total_tokens: 0,
            vectors: Vec::new(),
            postings: HashMap::new(),
            k1: 1.5,
            b: 0.75,
        }
    }

    /// Adds a tokenized document to both the dense vector store and the BM25 inverted index.
    pub fn add_document<S: AsRef<str>>(
        &mut self,
        model: &ThaiEmbedModel,
        text: &str,
        tokens: &[S],
    ) {
        let vec = model.embed_sentence_sif(tokens);
        if vec.len() != self.dim {
            return;
        }

        let doc_id = self.docs.len();
        self.docs.push(text.to_owned());
        self.vectors.extend_from_slice(&vec);

        let mut tf: HashMap<String, u32> = HashMap::new();
        let mut count = 0usize;
        for tok in tokens {
            let w = tok.as_ref().trim().to_lowercase();
            if w.is_empty() {
                continue;
            }
            *tf.entry(w).or_insert(0) += 1;
            count += 1;
        }

        self.doc_lens.push(count);
        self.total_tokens += count;

        for (term, freq) in tf {
            self.postings.entry(term).or_default().push((doc_id, freq));
        }
    }

    /// Computes raw BM25 scores across all documents for `query_tokens`.
    fn score_bm25<S: AsRef<str>>(&self, query_tokens: &[S]) -> Vec<f32> {
        let n = self.docs.len();
        let mut scores = vec![0.0f32; n];
        if n == 0 {
            return scores;
        }

        let avgdl = (self.total_tokens as f32 / n as f32).max(1.0);
        let n_f = n as f32;

        for tok in query_tokens {
            let term = tok.as_ref().trim().to_lowercase();
            if term.is_empty() {
                continue;
            }
            if let Some(list) = self.postings.get(&term) {
                let df = list.len() as f32;
                let idf = ((n_f - df + 0.5) / (df + 0.5) + 1.0).ln();
                for &(doc_id, tf) in list {
                    let dl = self.doc_lens.get(doc_id).copied().unwrap_or(1) as f32;
                    let tf_f = tf as f32;
                    let denom = tf_f + self.k1 * (1.0 - self.b + self.b * (dl / avgdl));
                    if let Some(slot) = scores.get_mut(doc_id) {
                        *slot += idf * ((tf_f * (self.k1 + 1.0)) / denom);
                    }
                }
            }
        }
        scores
    }

    /// Searches using Dense + Sparse BM25 fusion (`Rrf` or `Weighted`).
    #[must_use]
    pub fn search<S: AsRef<str>>(
        &self,
        model: &ThaiEmbedModel,
        query_tokens: &[S],
        top_k: usize,
        mode: FusionMode,
    ) -> Vec<HybridHit> {
        let n = self.docs.len();
        if top_k == 0 || n == 0 {
            return Vec::new();
        }

        // 1. Dense cosine scores
        let qvec = model.embed_sentence_sif(query_tokens);
        let mut dense_scores = Vec::with_capacity(n);
        for doc_id in 0..n {
            let base = doc_id * self.dim;
            let s = self
                .vectors
                .get(base..base + self.dim)
                .map_or(0.0, |dvec| dot(&qvec, dvec));
            dense_scores.push(s);
        }

        // 2. Sparse BM25 scores
        let bm25_scores = self.score_bm25(query_tokens);

        // 3. Fuse scores
        let mut fused: Vec<(usize, f32)> = Vec::with_capacity(n);
        match mode {
            FusionMode::Rrf { k } => {
                let mut dense_order: Vec<usize> = (0..n).collect();
                dense_order.sort_by(|&a, &b| dense_scores[b].total_cmp(&dense_scores[a]));
                let mut dense_rank = vec![n; n];
                for (rank, &doc_id) in dense_order.iter().enumerate() {
                    dense_rank[doc_id] = rank + 1;
                }

                let mut bm25_order: Vec<usize> = (0..n).collect();
                bm25_order.sort_by(|&a, &b| bm25_scores[b].total_cmp(&bm25_scores[a]));
                let mut bm25_rank = vec![n; n];
                for (rank, &doc_id) in bm25_order.iter().enumerate() {
                    bm25_rank[doc_id] = rank + 1;
                }

                let k_safe = k.max(1.0);
                for doc_id in 0..n {
                    let r_dense = 1.0 / (k_safe + dense_rank[doc_id] as f32);
                    // Only reward BM25 rank if there was an actual lexical match (> 0.0)
                    let r_bm25 = if bm25_scores[doc_id] > 0.0 {
                        1.0 / (k_safe + bm25_rank[doc_id] as f32)
                    } else {
                        0.0
                    };
                    fused.push((doc_id, r_dense + r_bm25));
                }
            }
            FusionMode::Weighted { alpha } => {
                let a = alpha.clamp(0.0, 1.0);
                let max_bm25 = bm25_scores
                    .iter()
                    .fold(0.0f32, |acc, &v| acc.max(v))
                    .max(1e-6);
                for doc_id in 0..n {
                    let norm_bm25 = bm25_scores[doc_id] / max_bm25;
                    let score = a * dense_scores[doc_id] + (1.0 - a) * norm_bm25;
                    fused.push((doc_id, score));
                }
            }
        }

        fused.sort_by(|a, b| b.1.total_cmp(&a.1));
        fused.truncate(top_k);

        fused
            .into_iter()
            .filter_map(|(doc_id, score)| {
                self.docs.get(doc_id).map(|text| HybridHit {
                    doc_id,
                    score,
                    dense_score: dense_scores[doc_id],
                    bm25_score: bm25_scores[doc_id],
                    text: text.clone(),
                })
            })
            .collect()
    }

    /// Returns the number of indexed documents.
    #[must_use]
    pub fn len(&self) -> usize {
        self.docs.len()
    }

    /// Returns `true` if the index has no documents.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_search_handles_cross_lingual_dialect_and_exact_terms() {
        let model = ThaiEmbedModel::default_thai();
        let mut idx = HybridIndex::new(model.dim());

        idx.add_document(
            &model,
            "วิศวกร พัฒนา ซอฟต์แวร์ และ ฐานข้อมูล Rust รุ่น 1.63",
            &[
                "วิศวกร",
                "พัฒนา",
                "ซอฟต์แวร์",
                "และ",
                "ฐานข้อมูล",
                "Rust",
                "รุ่น",
                "1.63",
            ],
        );
        idx.add_document(
            &model,
            "ส้มตำ ต้มยำกุ้ง อาหาร ไทย รสชาติ อร่อย มาก",
            &["ส้มตำ", "ต้มยำกุ้ง", "อาหาร", "ไทย", "รสชาติ", "อร่อย", "มาก"],
        );
        idx.add_document(
            &model,
            "นักท่องเที่ยว ขึ้น รถไฟฟ้า ไป สนามบิน เชียงใหม่",
            &["นักท่องเที่ยว", "ขึ้น", "รถไฟฟ้า", "ไป", "สนามบิน", "เชียงใหม่"],
        );

        // 1. Cross-lingual English -> Thai query (zero lexical overlap, dense rescues!)
        let en_hits = idx.search(&model, &["software", "database"], 1, FusionMode::default());
        assert_eq!(en_hits[0].doc_id, 0);

        // 2. Cross-dialect Isan/Southern -> Central Thai query
        let dialect_hits = idx.search(&model, &["แซ่บ", "หรอย", "food"], 1, FusionMode::default());
        assert_eq!(dialect_hits[0].doc_id, 1);

        // 3. Exact rare version/code query (BM25 boosts exact lexical match!)
        let exact_hits = idx.search(&model, &["1.63"], 1, FusionMode::default());
        assert_eq!(exact_hits[0].doc_id, 0);
        assert!(exact_hits[0].bm25_score > 0.0);
    }
}
