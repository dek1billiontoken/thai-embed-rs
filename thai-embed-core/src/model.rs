//! Pure Rust FastText-style Thai Subword, Character & Sentence Embedding model
//! with Skip-gram Negative Sampling (SGNS) training and `f32`/`int8` binary serialization.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::math::{cosine_similarity, dot, l2_normalize_in_place, Rng64, SigmoidTable};
use crate::royal::royal_alignment_pairs;
use crate::subword::{char_bucket, extract_subword_buckets};

const MODEL_MAGIC: &[u8; 4] = b"TEMB";
const MODEL_VERSION: u8 = 1;
const DTYPE_F32: u8 = 0;
const DTYPE_INT8: u8 = 1;

/// Hyperparameters for training a [`ThaiEmbedModel`] via FastText Skip-gram Negative Sampling.
#[derive(Debug, Clone, Copy)]
pub struct TrainConfig {
    /// Embedding dimension (e.g., 32, 64, 128).
    pub dim: usize,
    /// Power-of-two subword hash bucket count (e.g., 4096, 16384, 65536).
    pub buckets: usize,
    /// Minimum character n-gram length (default: 2).
    pub min_n: usize,
    /// Maximum character n-gram length (default: 4).
    pub max_n: usize,
    /// Context window radius on each side of the center word (default: 3).
    pub window: usize,
    /// Number of negative samples per positive pair (default: 5).
    pub negative_samples: usize,
    /// Number of training passes over the corpus (default: 15).
    pub epochs: usize,
    /// Initial learning rate with linear decay (default: 0.05).
    pub learning_rate: f32,
    /// Minimum word frequency to keep in the explicit vocabulary (default: 1).
    pub min_count: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            dim: 64,
            buckets: 1 << 13, // 8,192 buckets (~2 MB in f32, ~512 KB in int8)
            min_n: 2,
            max_n: 4,
            window: 3,
            negative_samples: 5,
            epochs: 20,
            learning_rate: 0.05,
            min_count: 1,
            seed: 42,
        }
    }
}

/// Pure Rust Thai subword + character + sentence embedding model.
#[derive(Debug, Clone)]
pub struct ThaiEmbedModel {
    dim: usize,
    buckets: usize,
    min_n: usize,
    max_n: usize,
    vocab: Vec<String>,
    word_to_id: HashMap<String, usize>,
    idf: Vec<f32>,
    /// Flat row-major input embeddings: `(vocab.len() + buckets) * dim`.
    /// Rows `0..vocab.len()` are explicit word vectors;
    /// Rows `vocab.len()..vocab.len() + buckets` are subword/character n-gram buckets.
    input_vecs: Vec<f32>,
}

impl ThaiEmbedModel {
    /// Trains a FastText-style Skip-gram Negative Sampling (SGNS) model on tokenized sentences.
    ///
    /// Each inner slice represents one tokenized sentence (e.g., words from `thai-nlp` or whitespace).
    #[must_use]
    pub fn train<S: AsRef<str>>(sentences: &[Vec<S>], config: TrainConfig) -> Self {
        let dim = config.dim.max(4);
        let buckets = config.buckets.max(256).next_power_of_two();
        let bucket_mask = buckets - 1;
        let min_n = config.min_n.max(1);
        let max_n = config.max_n.max(min_n);

        // 1. Build vocabulary and document frequencies for IDF weighting
        let mut counts: HashMap<String, usize> = HashMap::new();
        let mut doc_freq: HashMap<String, usize> = HashMap::new();
        let total_docs = sentences.len().max(1) as f32;

        for sent in sentences {
            let mut seen_in_doc = HashMap::new();
            for tok in sent {
                let w = tok.as_ref().trim();
                if w.is_empty() {
                    continue;
                }
                *counts.entry(w.to_owned()).or_insert(0) += 1;
                if seen_in_doc.insert(w, ()).is_none() {
                    *doc_freq.entry(w.to_owned()).or_insert(0) += 1;
                }
            }
        }

        let mut vocab_pairs: Vec<(String, usize)> = counts
            .into_iter()
            .filter(|&(_, c)| c >= config.min_count)
            .collect();
        // Deterministic ordering: frequency descending, then lexicographical
        vocab_pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let vocab_size = vocab_pairs.len();
        let mut vocab = Vec::with_capacity(vocab_size);
        let mut word_to_id = HashMap::with_capacity(vocab_size);
        let mut idf = Vec::with_capacity(vocab_size);

        for (id, (word, _)) in vocab_pairs.iter().enumerate() {
            let df = doc_freq.get(word).copied().unwrap_or(1) as f32;
            let weight = ((total_docs + 1.0) / (df + 1.0)).ln() + 1.0;
            vocab.push(word.clone());
            word_to_id.insert(word.clone(), id);
            idf.push(weight);
        }

        let total_rows = vocab_size + buckets;
        let mut rng = Rng64::new(config.seed);

        // Xavier-style small random initialization in [-0.5/dim, 0.5/dim]
        let scale = 1.0 / (dim as f32);
        let mut input_vecs = vec![0.0f32; total_rows * dim];
        for v in &mut input_vecs {
            *v = (rng.next_f32() - 0.5) * scale;
        }
        let mut output_vecs = vec![0.0f32; vocab_size * dim];

        if vocab_size < 2 || config.epochs == 0 {
            return Self {
                dim,
                buckets,
                min_n,
                max_n,
                vocab,
                word_to_id,
                idf,
                input_vecs,
            };
        }

        // 2. Build unigram^0.75 negative sampling table
        let neg_table = build_negative_table(&vocab_pairs, 32_768);
        let sigmoid = SigmoidTable::new();

        // Precompute subword rows for each vocab word for fast inner training loop
        let mut word_subwords: Vec<Vec<usize>> = Vec::with_capacity(vocab_size);
        let mut tmp_buckets = Vec::with_capacity(32);
        for (id, word) in vocab.iter().enumerate() {
            extract_subword_buckets(word, min_n, max_n, bucket_mask, &mut tmp_buckets);
            let mut rows = Vec::with_capacity(tmp_buckets.len() + 1);
            rows.push(id);
            for &b in &tmp_buckets {
                rows.push(vocab_size + b);
            }
            word_subwords.push(rows);
        }

        // Convert sentences to word ID sequences
        let id_sentences: Vec<Vec<usize>> = sentences
            .iter()
            .map(|s| {
                s.iter()
                    .filter_map(|t| word_to_id.get(t.as_ref().trim()).copied())
                    .collect()
            })
            .filter(|s: &Vec<usize>| s.len() >= 2)
            .collect();

        let total_tokens: usize = id_sentences.iter().map(Vec::len).sum();
        let total_steps = (total_tokens * config.epochs).max(1) as f32;
        let mut processed = 0usize;

        let mut hidden = vec![0.0f32; dim];
        let mut grad = vec![0.0f32; dim];

        // 3. SGNS training loop
        for _epoch in 0..config.epochs {
            for sent in &id_sentences {
                let s_len = sent.len();
                for (pos, &center_id) in sent.iter().enumerate() {
                    processed += 1;
                    let progress = (processed as f32 / total_steps).min(0.99);
                    let lr =
                        (config.learning_rate * (1.0 - progress)).max(config.learning_rate * 0.01);

                    let win = 1 + rng.next_usize(config.window.max(1));
                    let left = pos.saturating_sub(win);
                    let right = (pos + win + 1).min(s_len);

                    let rows = match word_subwords.get(center_id) {
                        Some(r) => r,
                        None => continue,
                    };
                    let inv_count = 1.0 / (rows.len().max(1) as f32);

                    for ctx_pos in left..right {
                        if ctx_pos == pos {
                            continue;
                        }
                        let target_id = match sent.get(ctx_pos) {
                            Some(&id) => id,
                            None => continue,
                        };

                        // Average input word + subword vectors into `hidden`
                        hidden.fill(0.0);
                        for &row in rows {
                            let base = row * dim;
                            if let Some(src) = input_vecs.get(base..base + dim) {
                                for (h, &v) in hidden.iter_mut().zip(src.iter()) {
                                    *h += v;
                                }
                            }
                        }
                        for h in &mut hidden {
                            *h *= inv_count;
                        }

                        grad.fill(0.0);

                        // 1 positive + K negative samples
                        for sample_idx in 0..=config.negative_samples {
                            let (label, out_id) = if sample_idx == 0 {
                                (1.0f32, target_id)
                            } else {
                                let neg_id = neg_table
                                    .get(rng.next_usize(neg_table.len()))
                                    .copied()
                                    .unwrap_or(0);
                                if neg_id == target_id {
                                    continue;
                                }
                                (0.0f32, neg_id)
                            };

                            let out_base = out_id * dim;
                            if let Some(out_slice) = output_vecs.get_mut(out_base..out_base + dim) {
                                let score = dot(&hidden, out_slice);
                                let pred = sigmoid.eval(score);
                                let step_g = (label - pred) * lr;

                                for d in 0..dim {
                                    grad[d] += step_g * out_slice[d];
                                    out_slice[d] += step_g * hidden[d];
                                }
                            }
                        }

                        // Propagate gradient back to center word + all its subword buckets (FastText rule)
                        for &row in rows {
                            let base = row * dim;
                            if let Some(dst) = input_vecs.get_mut(base..base + dim) {
                                for (v, &g) in dst.iter_mut().zip(grad.iter()) {
                                    *v += g;
                                }
                            }
                        }
                    }
                }
            }
        }

        Self {
            dim,
            buckets,
            min_n,
            max_n,
            vocab,
            word_to_id,
            idf,
            input_vecs,
        }
    }

    /// Creates a ready-to-use starter Thai embedding model trained on a built-in Thai corpus.
    #[must_use]
    pub fn default_thai() -> Self {
        let corpus = built_in_thai_corpus();
        let mut model = Self::train(
            &corpus,
            TrainConfig {
                dim: 64,
                buckets: 1 << 12, // 4,096 buckets for instant startup
                epochs: 60,
                learning_rate: 0.08,
                ..TrainConfig::default()
            },
        );
        model.remove_top_pc();
        model.align_pairs(built_in_alignment_pairs(), 15, 0.15);
        let royal_pairs = royal_alignment_pairs();
        model.align_pairs(&royal_pairs, 15, 0.15);
        model
    }

    /// Returns the embedding dimension.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Vocabulary words, in model row order.
    #[must_use]
    pub fn vocab(&self) -> &[String] {
        &self.vocab
    }

    /// Returns the explicit vocabulary size.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Returns the number of subword hash buckets.
    #[must_use]
    pub const fn buckets(&self) -> usize {
        self.buckets
    }

    /// Computes a unit-normalized embedding vector for any Thai word — including OOV words
    /// and regional dialect variants via subword character n-grams.
    #[must_use]
    pub fn embed_word(&self, word: &str) -> Vec<f32> {
        let mut vec = vec![0.0f32; self.dim];
        self.embed_word_into(word, &mut vec);
        vec
    }

    /// Writes a unit-normalized word embedding into `out` (length must equal `self.dim()`).
    pub fn embed_word_into(&self, word: &str, out: &mut [f32]) {
        out.fill(0.0);
        let w = word.trim();
        if w.is_empty() || out.len() != self.dim {
            return;
        }

        let vocab_size = self.vocab.len();
        let mask = self.buckets - 1;
        let mut count = 0usize;

        if let Some(&id) = self.word_to_id.get(w) {
            let base = id * self.dim;
            if let Some(src) = self.input_vecs.get(base..base + self.dim) {
                for (dst, &v) in out.iter_mut().zip(src.iter()) {
                    *dst += v;
                }
                count += 1;
            }
        }

        let mut subwords = Vec::with_capacity(24);
        extract_subword_buckets(w, self.min_n, self.max_n, mask, &mut subwords);
        for b in subwords {
            let base = (vocab_size + b) * self.dim;
            if let Some(src) = self.input_vecs.get(base..base + self.dim) {
                for (dst, &v) in out.iter_mut().zip(src.iter()) {
                    *dst += v;
                }
                count += 1;
            }
        }

        if count > 0 {
            l2_normalize_in_place(out);
        }
    }

    /// Returns a unit-normalized embedding for a single character (useful for character-level
    /// Thai word segmentation models).
    #[must_use]
    pub fn embed_char(&self, ch: char) -> Vec<f32> {
        let mut out = vec![0.0f32; self.dim];
        let b = char_bucket(ch, self.buckets - 1);
        let base = (self.vocab.len() + b) * self.dim;
        if let Some(src) = self.input_vecs.get(base..base + self.dim) {
            out.copy_from_slice(src);
            l2_normalize_in_place(&mut out);
        }
        out
    }

    /// Extracts concatenated character embeddings for a window `[pos - radius ..= pos + radius]`
    /// around character index `pos` (zero-padded out of bounds), ready for downstream ML models.
    #[must_use]
    pub fn embed_char_window(&self, chars: &[char], pos: usize, radius: usize) -> Vec<f32> {
        let width = 2 * radius + 1;
        let mut out = vec![0.0f32; width * self.dim];
        let vocab_size = self.vocab.len();
        let mask = self.buckets - 1;

        for offset in 0..width {
            let signed_idx = pos as isize + (offset as isize) - (radius as isize);
            if signed_idx >= 0 && (signed_idx as usize) < chars.len() {
                if let Some(&ch) = chars.get(signed_idx as usize) {
                    let b = char_bucket(ch, mask);
                    let src_base = (vocab_size + b) * self.dim;
                    let dst_base = offset * self.dim;
                    if let (Some(src), Some(dst)) = (
                        self.input_vecs.get(src_base..src_base + self.dim),
                        out.get_mut(dst_base..dst_base + self.dim),
                    ) {
                        dst.copy_from_slice(src);
                        l2_normalize_in_place(dst);
                    }
                }
            }
        }
        out
    }

    /// Computes an IDF-weighted, L2-normalized sentence embedding from tokenized words.
    #[must_use]
    pub fn embed_sentence<S: AsRef<str>>(&self, tokens: &[S]) -> Vec<f32> {
        let mut acc = vec![0.0f32; self.dim];
        let mut word_vec = vec![0.0f32; self.dim];
        let default_idf = 1.5f32;

        for tok in tokens {
            let w = tok.as_ref().trim();
            if w.is_empty() {
                continue;
            }
            self.embed_word_into(w, &mut word_vec);
            let weight = self
                .word_to_id
                .get(w)
                .and_then(|&id| self.idf.get(id).copied())
                .unwrap_or(default_idf);
            for (dst, &v) in acc.iter_mut().zip(word_vec.iter()) {
                *dst += v * weight;
            }
        }

        l2_normalize_in_place(&mut acc);
        acc
    }

    /// Performs contrastive alignment on parallel word pairs (e.g., Thai<->English or
    /// Regional-Dialect<->Central Thai) so cross-lingual and dialect queries land in the same space.
    pub fn align_pairs(&mut self, pairs: &[(&str, &str)], epochs: usize, lr: f32) {
        if pairs.is_empty() || epochs == 0 {
            return;
        }
        let vocab_size = self.vocab.len();
        let mask = self.buckets - 1;
        let mut va = vec![0.0f32; self.dim];
        let mut vb = vec![0.0f32; self.dim];
        let mut sub_a = Vec::with_capacity(24);
        let mut sub_b = Vec::with_capacity(24);

        for _ in 0..epochs {
            for &(a, b) in pairs {
                self.embed_word_into(a, &mut va);
                self.embed_word_into(b, &mut vb);

                // Pull a and b toward their midpoint
                extract_subword_buckets(a, self.min_n, self.max_n, mask, &mut sub_a);
                extract_subword_buckets(b, self.min_n, self.max_n, mask, &mut sub_b);

                let a_id = self.word_to_id.get(a).copied();
                let b_id = self.word_to_id.get(b).copied();

                if let Some(id) = a_id {
                    let base = id * self.dim;
                    if let Some(dst) = self.input_vecs.get_mut(base..base + self.dim) {
                        for d in 0..self.dim {
                            dst[d] += lr * (vb[d] - va[d]);
                        }
                    }
                }
                for &bk in &sub_a {
                    let base = (vocab_size + bk) * self.dim;
                    if let Some(dst) = self.input_vecs.get_mut(base..base + self.dim) {
                        let step = lr / (sub_a.len().max(1) as f32);
                        for d in 0..self.dim {
                            dst[d] += step * (vb[d] - va[d]);
                        }
                    }
                }

                if let Some(id) = b_id {
                    let base = id * self.dim;
                    if let Some(dst) = self.input_vecs.get_mut(base..base + self.dim) {
                        for d in 0..self.dim {
                            dst[d] += lr * (va[d] - vb[d]);
                        }
                    }
                }
                for &bk in &sub_b {
                    let base = (vocab_size + bk) * self.dim;
                    if let Some(dst) = self.input_vecs.get_mut(base..base + self.dim) {
                        let step = lr / (sub_b.len().max(1) as f32);
                        for d in 0..self.dim {
                            dst[d] += step * (va[d] - vb[d]);
                        }
                    }
                }
            }
        }
    }

    /// Removes the dominant common direction (All-but-the-Top 1-step power-iteration PCA)
    /// across vocabulary vectors to eliminate anisotropy and sharpen cosine similarity.
    pub fn remove_top_pc(&mut self) {
        let n = self.vocab.len();
        if n < 4 {
            return;
        }
        // 1. Compute mean vector over vocab
        let mut mean = vec![0.0f32; self.dim];
        for id in 0..n {
            let base = id * self.dim;
            if let Some(row) = self.input_vecs.get(base..base + self.dim) {
                for (m, &v) in mean.iter_mut().zip(row.iter()) {
                    *m += v;
                }
            }
        }
        let inv_n = 1.0 / (n as f32);
        for m in &mut mean {
            *m *= inv_n;
        }

        // 2. Power iteration (8 steps) for top principal component u1
        let mut u = vec![1.0 / (self.dim as f32).sqrt(); self.dim];
        let mut next_u = vec![0.0f32; self.dim];
        for _ in 0..8 {
            next_u.fill(0.0);
            for id in 0..n {
                let base = id * self.dim;
                if let Some(row) = self.input_vecs.get(base..base + self.dim) {
                    let mut proj = 0.0f32;
                    for d in 0..self.dim {
                        proj += (row[d] - mean[d]) * u[d];
                    }
                    for d in 0..self.dim {
                        next_u[d] += proj * (row[d] - mean[d]);
                    }
                }
            }
            l2_normalize_in_place(&mut next_u);
            u.copy_from_slice(&next_u);
        }

        // 3. Project out mean + u1 from vocab rows
        for id in 0..n {
            let base = id * self.dim;
            if let Some(row) = self.input_vecs.get_mut(base..base + self.dim) {
                let mut proj = 0.0f32;
                for d in 0..self.dim {
                    row[d] -= mean[d];
                    proj += row[d] * u[d];
                }
                for d in 0..self.dim {
                    row[d] -= proj * u[d];
                }
            }
        }
    }

    /// Computes a Smooth Inverse Frequency (SIF) weighted, L2-normalized sentence embedding.
    #[must_use]
    pub fn embed_sentence_sif<S: AsRef<str>>(&self, tokens: &[S]) -> Vec<f32> {
        let mut acc = vec![0.0f32; self.dim];
        let mut word_vec = vec![0.0f32; self.dim];
        let a = 0.001f32;

        for tok in tokens {
            let w = tok.as_ref().trim();
            if w.is_empty() {
                continue;
            }
            self.embed_word_into(w, &mut word_vec);
            // Derive smooth frequency weight from IDF (rarer words get higher weight)
            let idf_val = self
                .word_to_id
                .get(w)
                .and_then(|&id| self.idf.get(id).copied())
                .unwrap_or(2.2);
            let pseudo_prob = (-idf_val).exp();
            let sif_weight = a / (a + pseudo_prob);
            for (dst, &v) in acc.iter_mut().zip(word_vec.iter()) {
                *dst += v * sif_weight;
            }
        }

        l2_normalize_in_place(&mut acc);
        acc
    }

    /// Computes cosine similarity between two tokenized texts.
    #[must_use]
    pub fn similarity<S1: AsRef<str>, S2: AsRef<str>>(&self, a: &[S1], b: &[S2]) -> f32 {
        let va = self.embed_sentence(a);
        let vb = self.embed_sentence(b);
        cosine_similarity(&va, &vb)
    }

    /// Finds the `top_k` most similar vocabulary words to `query_word` (excluding itself).
    #[must_use]
    pub fn most_similar(&self, query_word: &str, top_k: usize) -> Vec<(String, f32)> {
        if top_k == 0 || self.vocab.is_empty() {
            return Vec::new();
        }

        let qvec = self.embed_word(query_word);
        let mut scored: Vec<(String, f32)> = Vec::with_capacity(self.vocab.len());
        let mut tmp = vec![0.0f32; self.dim];

        for word in &self.vocab {
            if word == query_word {
                continue;
            }
            self.embed_word_into(word, &mut tmp);
            let sim = cosine_similarity(&qvec, &tmp);
            scored.push((word.clone(), sim));
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(top_k);
        scored
    }

    /// Serializes the model to compact `.temb` binary format (`quantize_int8 = true` shrinks ~4×).
    #[must_use]
    pub fn to_bytes(&self, quantize_int8: bool) -> Vec<u8> {
        let total_rows = self.vocab.len() + self.buckets;
        let dtype = if quantize_int8 { DTYPE_INT8 } else { DTYPE_F32 };
        let mut out = Vec::with_capacity(32 + self.vocab.len() * 24 + total_rows * self.dim);

        out.extend_from_slice(MODEL_MAGIC);
        out.push(MODEL_VERSION);
        out.push(dtype);
        out.extend_from_slice(&(self.dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.buckets as u32).to_le_bytes());
        out.push(self.min_n as u8);
        out.push(self.max_n as u8);
        out.extend_from_slice(&(self.vocab.len() as u32).to_le_bytes());

        for (word, &idf_val) in self.vocab.iter().zip(self.idf.iter()) {
            let wb = word.as_bytes();
            out.extend_from_slice(&(wb.len() as u16).to_le_bytes());
            out.extend_from_slice(wb);
            out.extend_from_slice(&idf_val.to_le_bytes());
        }

        if quantize_int8 {
            for row in 0..total_rows {
                let base = row * self.dim;
                let slice = self.input_vecs.get(base..base + self.dim).unwrap_or(&[]);
                let max_abs = slice.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let scale = if max_abs > 1e-12 {
                    max_abs / 127.0
                } else {
                    1.0
                };
                out.extend_from_slice(&scale.to_le_bytes());
                for &v in slice {
                    let q = (v / scale).round().clamp(-127.0, 127.0) as i8;
                    out.push(q as u8);
                }
            }
        } else {
            for &v in &self.input_vecs {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }

        out
    }

    /// Deserializes a `.temb` binary model (both `f32` and `int8`-quantized).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 20 {
            return Err(Error::InvalidModel(String::from("truncated .temb header")));
        }
        if bytes.get(0..4) != Some(MODEL_MAGIC.as_slice()) {
            return Err(Error::InvalidModel(String::from("invalid .temb magic")));
        }
        if bytes.get(4) != Some(&MODEL_VERSION) {
            return Err(Error::InvalidModel(String::from(
                "unsupported .temb version",
            )));
        }

        let dtype = *bytes
            .get(5)
            .ok_or_else(|| Error::InvalidModel(String::from("missing dtype")))?;
        let dim = read_u32(bytes, 6)? as usize;
        let buckets = read_u32(bytes, 10)? as usize;
        let min_n = *bytes
            .get(14)
            .ok_or_else(|| Error::InvalidModel(String::from("missing min_n")))?
            as usize;
        let max_n = *bytes
            .get(15)
            .ok_or_else(|| Error::InvalidModel(String::from("missing max_n")))?
            as usize;
        let vocab_size = read_u32(bytes, 16)? as usize;

        if dim == 0 || buckets < 256 || !buckets.is_power_of_two() {
            return Err(Error::InvalidModel(String::from("invalid dim or buckets")));
        }

        let mut cursor = 20usize;
        let mut vocab = Vec::with_capacity(vocab_size);
        let mut word_to_id = HashMap::with_capacity(vocab_size);
        let mut idf = Vec::with_capacity(vocab_size);

        for id in 0..vocab_size {
            let wlen = read_u16(bytes, cursor)? as usize;
            cursor += 2;
            let wbytes = bytes
                .get(cursor..cursor + wlen)
                .ok_or_else(|| Error::InvalidModel(String::from("truncated vocab entry")))?;
            let word = std::str::from_utf8(wbytes)
                .map_err(|_| Error::InvalidModel(String::from("invalid UTF-8 in vocab")))?
                .to_owned();
            cursor += wlen;
            let idf_val = read_f32(bytes, cursor)?;
            cursor += 4;
            word_to_id.insert(word.clone(), id);
            vocab.push(word);
            idf.push(idf_val);
        }

        let total_rows = vocab_size + buckets;
        let mut input_vecs = vec![0.0f32; total_rows * dim];

        match dtype {
            DTYPE_F32 => {
                for v in &mut input_vecs {
                    *v = read_f32(bytes, cursor)?;
                    cursor += 4;
                }
            }
            DTYPE_INT8 => {
                for row in 0..total_rows {
                    let scale = read_f32(bytes, cursor)?;
                    cursor += 4;
                    let qbytes = bytes.get(cursor..cursor + dim).ok_or_else(|| {
                        Error::InvalidModel(String::from("truncated int8 weights"))
                    })?;
                    cursor += dim;
                    let base = row * dim;
                    if let Some(dst) = input_vecs.get_mut(base..base + dim) {
                        for (slot, &qb) in dst.iter_mut().zip(qbytes.iter()) {
                            *slot = (qb as i8 as f32) * scale;
                        }
                    }
                }
            }
            _ => {
                return Err(Error::InvalidModel(String::from("unknown weight dtype")));
            }
        }

        Ok(Self {
            dim,
            buckets,
            min_n,
            max_n,
            vocab,
            word_to_id,
            idf,
            input_vecs,
        })
    }

    /// Saves the model to disk in `.temb` binary format.
    pub fn save_to_file<P: AsRef<Path>>(&self, path: P, quantize_int8: bool) -> Result<()> {
        fs::write(path, self.to_bytes(quantize_int8))?;
        Ok(())
    }

    /// Loads a `.temb` binary model from disk.
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }
}

fn build_negative_table(vocab_pairs: &[(String, usize)], table_size: usize) -> Vec<usize> {
    let total_pow: f64 = vocab_pairs
        .iter()
        .map(|&(_, c)| (c as f64).powf(0.75))
        .sum();
    if total_pow <= 0.0 {
        return vec![0];
    }

    let mut table = Vec::with_capacity(table_size);
    let mut word_idx = 0usize;
    let mut next_boundary = vocab_pairs
        .first()
        .map_or(1.0, |&(_, c)| (c as f64).powf(0.75) / total_pow);

    for i in 0..table_size {
        let pos = (i as f64) / (table_size as f64);
        while pos > next_boundary && word_idx + 1 < vocab_pairs.len() {
            word_idx += 1;
            let cum = next_boundary;
            let w_pow = vocab_pairs
                .get(word_idx)
                .map_or(0.0, |&(_, c)| (c as f64).powf(0.75));
            next_boundary = cum + w_pow / total_pow;
        }
        table.push(word_idx);
    }
    table
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16> {
    let s = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| Error::InvalidModel(String::from("unexpected EOF reading u16")))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32> {
    let s = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| Error::InvalidModel(String::from("unexpected EOF reading u32")))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_f32(bytes: &[u8], offset: usize) -> Result<f32> {
    let s = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| Error::InvalidModel(String::from("unexpected EOF reading f32")))?;
    Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn built_in_thai_corpus() -> Vec<Vec<&'static str>> {
    vec![
        // Food & Dining
        vec!["ฉัน", "กิน", "ข้าวผัด", "อร่อย", "มาก", "ที่", "ร้านอาหาร"],
        vec!["เขา", "กิน", "ก๋วยเตี๋ยว", "อร่อย", "มาก", "ที่", "ร้านอาหาร"],
        vec!["เธอ", "กิน", "ส้มตำ", "แซ่บ", "อร่อย", "มาก", "ที่", "ตลาด"],
        vec!["เรา", "ดื่ม", "กาแฟ", "และ", "กิน", "ขนม", "ที่", "คาเฟ่"],
        vec!["อาหาร", "ไทย", "รสชาติ", "อร่อย", "เผ็ด", "และ", "หอม"],
        vec!["ต้มยำกุ้ง", "ผัดไทย", "ส้มตำ", "เป็น", "อาหาร", "ไทย", "อร่อย"],
        // Tech & Programming
        vec![
            "วิศวกร",
            "เขียน",
            "โปรแกรม",
            "ภาษา",
            "Rust",
            "เร็ว",
            "และ",
            "ปลอดภัย",
        ],
        vec!["นักพัฒนา", "สร้าง", "ซอฟต์แวร์", "ภาษา", "Python", "และ", "Rust"],
        vec![
            "ระบบ",
            "ปัญญาประดิษฐ์",
            "ประมวลผล",
            "ภาษาไทย",
            "ด้วย",
            "โมเดล",
            "AI",
        ],
        vec!["โค้ด", "ซอฟต์แวร์", "รัน", "บน", "เซิร์ฟเวอร์", "และ", "ฐานข้อมูล"],
        vec![
            "โครงสร้าง",
            "ข้อมูล",
            "และ",
            "อัลกอริทึม",
            "ช่วย",
            "ให้",
            "โปรแกรม",
            "เร็ว",
        ],
        vec![
            "คอมพิวเตอร์",
            "ประมวลผล",
            "ข้อมูล",
            "ขนาดใหญ่",
            "ใน",
            "ระบบ",
            "คลาวด์",
        ],
        // Travel & Transport
        vec![
            "การเดินทาง",
            "ใน",
            "กรุงเทพมหานคร",
            "ด้วย",
            "รถไฟฟ้า",
            "สะดวก",
            "มาก",
        ],
        vec!["ผู้โดยสาร", "ขึ้น", "รถไฟ", "และ", "รถเมล์", "ไป", "สนามบิน"],
        vec![
            "นักท่องเที่ยว",
            "บิน",
            "เครื่องบิน",
            "ไป",
            "เที่ยว",
            "เชียงใหม่",
            "และ",
            "ภูเก็ต",
        ],
        vec![
            "โรงแรม",
            "ใกล้",
            "ทะเล",
            "และ",
            "ภูเขา",
            "บรรยากาศ",
            "ดี",
            "มาก",
        ],
        // Finance & Business
        vec![
            "ธนาคาร",
            "ปล่อย",
            "สินเชื่อ",
            "และ",
            "ดูแล",
            "การเงิน",
            "ของ",
            "ลูกค้า",
        ],
        vec!["นักลงทุน", "ซื้อ", "หุ้น", "ใน", "ตลาดหลักทรัพย์", "เพื่อ", "กำไร"],
        vec![
            "เศรษฐกิจ",
            "ดิจิทัล",
            "เติบโต",
            "สร้าง",
            "รายได้",
            "และ",
            "ธุรกิจ",
            "ใหม่",
        ],
        vec!["บริษัท", "วางแผน", "การตลาด", "เพื่อ", "เพิ่ม", "ยอดขาย", "สินค้า"],
    ]
}

fn built_in_alignment_pairs() -> &'static [(&'static str, &'static str)] {
    &[
        // Cross-lingual Thai <-> English
        ("ซอฟต์แวร์", "software"),
        ("โปรแกรม", "program"),
        ("ฐานข้อมูล", "database"),
        ("ปัญญาประดิษฐ์", "ai"),
        ("คอมพิวเตอร์", "computer"),
        ("วิศวกร", "engineer"),
        ("อาหาร", "food"),
        ("อร่อย", "delicious"),
        ("กาแฟ", "coffee"),
        ("รถไฟฟ้า", "skytrain"),
        ("สนามบิน", "airport"),
        ("โรงแรม", "hotel"),
        ("ธนาคาร", "bank"),
        ("หุ้น", "stock"),
        ("ธุรกิจ", "business"),
        // Regional Dialects <-> Central Thai
        ("แซ่บ", "อร่อย"),
        ("หรอย", "อร่อย"),
        ("ลำ", "อร่อย"),
        ("เฮ็ด", "ทำ"),
        ("เว้า", "พูด"),
        ("อู้", "พูด"),
        ("แหลง", "พูด"),
        ("กาด", "ตลาด"),
        ("หลาด", "ตลาด"),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trains_and_separates_semantic_domains() {
        let model = ThaiEmbedModel::default_thai();
        assert!(model.vocab_size() > 50);

        let sim_tech = model.similarity(
            &["เขียน", "โปรแกรม", "Rust", "ซอฟต์แวร์"],
            &["นักพัฒนา", "โค้ด", "ซอฟต์แวร์", "Rust"],
        );
        let sim_cross = model.similarity(
            &["เขียน", "โปรแกรม", "Rust", "ซอฟต์แวร์"],
            &["กิน", "ส้มตำ", "ข้าวผัด", "อร่อย"],
        );
        assert!(
            sim_tech > sim_cross,
            "expected same-domain similarity ({sim_tech}) > cross-domain ({sim_cross})"
        );
    }

    #[test]
    fn oov_subword_and_char_window_embeddings_work() {
        let model = ThaiEmbedModel::default_thai();
        // OOV compound sharing subwords with "อาหาร" / "อร่อย"
        let oov = model.embed_word("อาหารอร่อยมาก");
        assert_eq!(oov.len(), model.dim());
        assert!(oov.iter().any(|&x| x != 0.0));

        let chars: Vec<char> = "ภาษาไทย".chars().collect();
        let win = model.embed_char_window(&chars, 2, 2);
        assert_eq!(win.len(), 5 * model.dim());
    }

    #[test]
    fn binary_serialization_f32_and_int8_roundtrip() {
        let model = ThaiEmbedModel::default_thai();
        let q = ["โปรแกรม", "Rust"];
        let orig = model.embed_sentence(&q);

        // f32 exact roundtrip
        let f32_bytes = model.to_bytes(false);
        let restored_f32 = match ThaiEmbedModel::from_bytes(&f32_bytes) {
            Ok(m) => m,
            Err(e) => panic!("f32 load failed: {e}"),
        };
        assert!((cosine_similarity(&orig, &restored_f32.embed_sentence(&q)) - 1.0).abs() < 1e-5);

        // int8 quantized roundtrip (nearly 4x smaller, cosine > 0.99)
        let int8_bytes = model.to_bytes(true);
        assert!(int8_bytes.len() < f32_bytes.len() / 3);
        let restored_int8 = match ThaiEmbedModel::from_bytes(&int8_bytes) {
            Ok(m) => m,
            Err(e) => panic!("int8 load failed: {e}"),
        };
        let sim = cosine_similarity(&orig, &restored_int8.embed_sentence(&q));
        assert!(sim > 0.99, "quantized cosine too low: {sim}");

        assert!(ThaiEmbedModel::from_bytes(b"NOPE").is_err());
    }
}
