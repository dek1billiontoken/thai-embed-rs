//! ColBERT-style Late Interaction (`MaxSim`) Multi-Vector Index with `int8` token quantization
//! and local contextual negation/order encoding (100% pure Rust `std` only).

use crate::chunker::{chunk_text, ChunkConfig};
use crate::hybrid::{FusionMode, HybridIndex};
use crate::math::{dot, l2_normalize_in_place};
use crate::model::ThaiEmbedModel;
use crate::segmenter::CharViterbiSegmenter;

/// Thai and regional negation markers that flip/shift the following token's contextual direction.
const NEGATION_WORDS: &[&str] = &["ไม่", "บ่", "บ่า", "ม่าย", "มิ", "มิได้", "ห้าม", "ไร้", "ขาด"];

#[inline]
fn is_negation(tok: &str) -> bool {
    NEGATION_WORDS.contains(&tok)
}

/// A single int8-quantized token vector (4× smaller RAM than `f32`).
#[derive(Debug, Clone)]
struct QuantizedVec {
    scale: f32,
    data: Vec<i8>,
}

impl QuantizedVec {
    fn quantize(v: &[f32]) -> Self {
        let max_abs = v.iter().fold(0.0f32, |acc, &x| acc.max(x.abs()));
        let scale = if max_abs > 1e-12 {
            max_abs / 127.0
        } else {
            1.0
        };
        let inv = 1.0 / scale;
        let data = v
            .iter()
            .map(|&x| (x * inv).round().clamp(-127.0, 127.0) as i8)
            .collect();
        Self { scale, data }
    }

    #[inline]
    fn dot_f32(&self, query: &[f32]) -> f32 {
        let mut acc = 0.0f32;
        for (&q, &d) in query.iter().zip(self.data.iter()) {
            acc += q * (d as f32);
        }
        acc * self.scale
    }
}

/// Encodes tokens into context-aware unit vectors:
/// - Mixes immediate neighbors (`0.15 * prev + 0.70 * curr + 0.15 * next`) to capture word order
/// - Applies signed negation reflection when preceded by a Thai/dialect negation marker (`ไม่`, `บ่`, `ห้าม`)
#[must_use]
pub fn encode_contextual_tokens<S: AsRef<str>>(
    model: &ThaiEmbedModel,
    tokens: &[S],
) -> Vec<Vec<f32>> {
    let dim = model.dim();
    let base_vecs: Vec<Vec<f32>> = tokens
        .iter()
        .map(|t| model.embed_word(t.as_ref()))
        .collect();

    let n = base_vecs.len();
    let mut ctx_vecs = Vec::with_capacity(n);

    for i in 0..n {
        let mut v = vec![0.0f32; dim];
        let curr = &base_vecs[i];
        let prev_is_neg = i > 0 && is_negation(tokens[i - 1].as_ref().trim());

        for d in 0..dim {
            let mut val = 0.75 * curr[d];
            if i > 0 {
                val += 0.15 * base_vecs[i - 1][d];
            }
            if i + 1 < n {
                val += 0.10 * base_vecs[i + 1][d];
            }
            // Negation flips polarity of the negated predicate/adjective
            if prev_is_neg {
                val = -val;
            }
            v[d] = val;
        }
        l2_normalize_in_place(&mut v);
        ctx_vecs.push(v);
    }

    ctx_vecs
}

/// Computes ColBERT-style Late Interaction `MaxSim(Q, D)` over quantized document token vectors.
#[inline]
fn maxsim_quantized(query_vecs: &[Vec<f32>], doc_vecs: &[QuantizedVec]) -> f32 {
    if query_vecs.is_empty() || doc_vecs.is_empty() {
        return 0.0;
    }
    let mut total = 0.0f32;
    for q in query_vecs {
        let mut best = f32::NEG_INFINITY;
        for d in doc_vecs {
            let s = d.dot_f32(q);
            if s > best {
                best = s;
            }
        }
        if best.is_finite() {
            total += best;
        }
    }
    total / (query_vecs.len() as f32)
}

/// A search hit returned by [`ColbertIndex::search`].
#[derive(Debug, Clone, PartialEq)]
pub struct ColbertHit {
    /// Document index in insertion order.
    pub doc_id: usize,
    /// Final reranked score combining Hybrid Stage 1 + ColBERT `MaxSim` Stage 2.
    pub score: f32,
    /// ColBERT `MaxSim` late-interaction score.
    pub maxsim_score: f32,
    /// Original document text.
    pub text: String,
}

/// BGE-M3-inspired 2-Stage Retrieval Engine:
/// Stage 1: Fast `HybridIndex` (SIF Dense + BM25 + RRF) selects Top-N candidates.
/// Stage 2: Int8-quantized ColBERT `MaxSim` Late Interaction reranks candidates with contextual token vectors.
#[derive(Debug, Clone)]
pub struct ColbertIndex {
    hybrid: HybridIndex,
    docs: Vec<String>,
    /// Per-document `int8`-quantized contextual token vectors.
    doc_tokens: Vec<Vec<QuantizedVec>>,
}

impl ColbertIndex {
    /// Creates an empty 2-stage `ColbertIndex` matching `dim`.
    #[must_use]
    pub fn new(dim: usize) -> Self {
        Self {
            hybrid: HybridIndex::new(dim),
            docs: Vec::new(),
            doc_tokens: Vec::new(),
        }
    }

    /// Indexes a tokenized document into both Stage 1 (`HybridIndex`) and Stage 2 (`int8` token store).
    pub fn add_document<S: AsRef<str>>(
        &mut self,
        model: &ThaiEmbedModel,
        text: &str,
        tokens: &[S],
    ) {
        self.hybrid.add_document(model, text, tokens);
        let ctx_vecs = encode_contextual_tokens(model, tokens);
        let q_vecs: Vec<QuantizedVec> =
            ctx_vecs.iter().map(|v| QuantizedVec::quantize(v)).collect();
        self.docs.push(text.to_owned());
        self.doc_tokens.push(q_vecs);
    }

    /// Chunks a raw unsegmented long Thai document, segments each chunk with
    /// [`CharViterbiSegmenter`], and indexes every chunk into Stage 1 + Stage 2.
    ///
    /// Returns the number of chunks indexed.
    pub fn add_long_document(
        &mut self,
        model: &ThaiEmbedModel,
        segmenter: &CharViterbiSegmenter,
        raw_text: &str,
        config: ChunkConfig,
    ) -> usize {
        let chunks = chunk_text(raw_text, config);
        let count = chunks.len();
        for ch in chunks {
            let tokens = segmenter.segment(ch.text);
            self.add_document(model, ch.text, &tokens);
        }
        count
    }

    /// Runs 2-stage Retrieve-then-Rerank:
    /// fetches `candidate_k` hits from `HybridIndex`, then reranks via ColBERT `MaxSim`.
    #[must_use]
    pub fn search<S: AsRef<str>>(
        &self,
        model: &ThaiEmbedModel,
        query_tokens: &[S],
        top_k: usize,
        candidate_k: usize,
    ) -> Vec<ColbertHit> {
        if top_k == 0 || self.docs.is_empty() {
            return Vec::new();
        }

        let fetch_k = candidate_k.max(top_k).min(self.docs.len());
        let stage1 = self
            .hybrid
            .search(model, query_tokens, fetch_k, FusionMode::default());
        let q_vecs = encode_contextual_tokens(model, query_tokens);

        let mut hits: Vec<ColbertHit> = Vec::with_capacity(stage1.len());
        for cand in stage1 {
            let maxsim = self
                .doc_tokens
                .get(cand.doc_id)
                .map_or(0.0, |dvecs| maxsim_quantized(&q_vecs, dvecs));
            // Combine Stage 1 RRF signal + Stage 2 MaxSim fine-grained token alignment
            let combined = 0.70 * maxsim
                + 0.30 * (cand.dense_score + (cand.bm25_score > 0.0) as u8 as f32 * 0.25);
            hits.push(ColbertHit {
                doc_id: cand.doc_id,
                score: combined,
                maxsim_score: maxsim,
                text: cand.text,
            });
        }

        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        hits.truncate(top_k);
        hits
    }

    /// Computes contextual similarity between two tokenized phrases (negation- & order-aware).
    #[must_use]
    pub fn contextual_maxsim<S1: AsRef<str>, S2: AsRef<str>>(
        model: &ThaiEmbedModel,
        a: &[S1],
        b: &[S2],
    ) -> f32 {
        let va = encode_contextual_tokens(model, a);
        let vb = encode_contextual_tokens(model, b);
        if va.is_empty() || vb.is_empty() {
            return 0.0;
        }
        let mut total = 0.0f32;
        for q in &va {
            let mut best = f32::NEG_INFINITY;
            for d in &vb {
                let s = dot(q, d);
                if s > best {
                    best = s;
                }
            }
            if best.is_finite() {
                total += best;
            }
        }
        total / (va.len() as f32)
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
    fn negation_flips_contextual_similarity() {
        let model = ThaiEmbedModel::default_thai();
        let pos = ColbertIndex::contextual_maxsim(&model, &["อาหาร", "อร่อย"], &["อาหาร", "อร่อย"]);
        let neg =
            ColbertIndex::contextual_maxsim(&model, &["อาหาร", "ไม่", "อร่อย"], &["อาหาร", "อร่อย"]);
        assert!(
            pos > neg + 0.15,
            "expected positive ({pos}) significantly > negated ({neg})"
        );
    }

    #[test]
    fn colbert_retrieves_royal_vocab_and_long_documents() {
        let model = ThaiEmbedModel::default_thai();
        let mut idx = ColbertIndex::new(model.dim());

        idx.add_document(
            &model,
            "เสวย พระกระยาหาร ที่ พระตำหนัก อย่าง เรียบง่าย",
            &["เสวย", "พระกระยาหาร", "ที่", "พระตำหนัก", "อย่าง", "เรียบง่าย"],
        );
        idx.add_document(
            &model,
            "วิศวกร เขียน โปรแกรม ภาษา Rust และ ฐานข้อมูล บน เซิร์ฟเวอร์",
            &[
                "วิศวกร",
                "เขียน",
                "โปรแกรม",
                "ภาษา",
                "Rust",
                "และ",
                "ฐานข้อมูล",
                "บน",
                "เซิร์ฟเวอร์",
            ],
        );
        idx.add_document(
            &model,
            "เสด็จพระราชดำเนิน ไป เยี่ยม ประชาชน ใน จังหวัด เชียงใหม่",
            &[
                "เสด็จพระราชดำเนิน",
                "ไป",
                "เยี่ยม",
                "ประชาชน",
                "ใน",
                "จังหวัด",
                "เชียงใหม่",
            ],
        );

        // Query in everyday Thai -> retrieves Royal Vocabulary document #0!
        let hits = idx.search(&model, &["กิน", "อาหาร", "บ้าน"], 2, 3);
        assert_eq!(hits[0].doc_id, 0);
    }
}
