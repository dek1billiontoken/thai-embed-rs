//! Lightweight in-memory cosine similarity vector index for Thai semantic search / RAG.

use crate::math::dot;
use crate::model::ThaiEmbedModel;

/// A single search hit returned by [`SemanticIndex::search`].
#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    /// Document index in insertion order.
    pub doc_id: usize,
    /// Cosine similarity score in `[-1.0, 1.0]`.
    pub score: f32,
    /// Original document text.
    pub text: String,
}

/// Flat row-major L2-normalized vector index for fast Top-K semantic search.
#[derive(Debug, Clone)]
pub struct SemanticIndex {
    dim: usize,
    docs: Vec<String>,
    /// Row-major L2-normalized vectors: `docs.len() * dim`.
    vectors: Vec<f32>,
}

impl SemanticIndex {
    /// Creates an empty index matching `dim`.
    #[must_use]
    pub const fn new(dim: usize) -> Self {
        Self {
            dim,
            docs: Vec::new(),
            vectors: Vec::new(),
        }
    }

    /// Adds a tokenized document to the index using `model`.
    pub fn add_document<S: AsRef<str>>(
        &mut self,
        model: &ThaiEmbedModel,
        text: &str,
        tokens: &[S],
    ) {
        let vec = model.embed_sentence(tokens);
        if vec.len() == self.dim {
            self.docs.push(text.to_owned());
            self.vectors.extend_from_slice(&vec);
        }
    }

    /// Searches the index for the `top_k` documents most similar to `query_tokens`.
    #[must_use]
    pub fn search<S: AsRef<str>>(
        &self,
        model: &ThaiEmbedModel,
        query_tokens: &[S],
        top_k: usize,
    ) -> Vec<SearchHit> {
        if top_k == 0 || self.docs.is_empty() {
            return Vec::new();
        }
        let qvec = model.embed_sentence(query_tokens);
        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(self.docs.len());

        for doc_id in 0..self.docs.len() {
            let base = doc_id * self.dim;
            if let Some(dvec) = self.vectors.get(base..base + self.dim) {
                // Both vectors are already L2-normalized, so dot product == cosine similarity.
                scored.push((doc_id, dot(&qvec, dvec)));
            }
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(top_k);

        scored
            .into_iter()
            .filter_map(|(doc_id, score)| {
                self.docs.get(doc_id).map(|text| SearchHit {
                    doc_id,
                    score,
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

    /// Returns `true` if the index is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retrieves_top_matching_thai_document() {
        let model = ThaiEmbedModel::default_thai();
        let mut idx = SemanticIndex::new(model.dim());

        idx.add_document(
            &model,
            "กิน ส้มตำ ข้าวผัด อร่อย",
            &["กิน", "ส้มตำ", "ข้าวผัด", "อร่อย"],
        );
        idx.add_document(
            &model,
            "เขียน โปรแกรม ภาษา Rust เร็ว",
            &["เขียน", "โปรแกรม", "ภาษา", "Rust", "เร็ว"],
        );
        idx.add_document(
            &model,
            "ขึ้น รถไฟฟ้า ไป สนามบิน",
            &["ขึ้น", "รถไฟฟ้า", "ไป", "สนามบิน"],
        );

        let hits = idx.search(&model, &["ซอฟต์แวร์", "Rust", "โปรแกรม"], 2);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].doc_id, 1);
    }
}
