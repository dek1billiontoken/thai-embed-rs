//! Pure Rust Neural Character-Embedding + Bigram-Embedding + Viterbi Word Segmenter
//! with Polyak weight averaging, `std::thread::scope` parallel batch inference, and `.tseg` I/O.

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::thread;

use crate::error::{Error, Result};
use crate::math::Rng64;
use crate::subword::{char_bucket, fnv1a_64};

const SEG_MAGIC: &[u8; 4] = b"TSEG";
const SEG_VERSION: u8 = 1;

const STATE_I: usize = 0;
const STATE_B: usize = 1;
const NUM_CHAR_CLASSES: usize = 7;

/// Span-level word segmentation evaluation metrics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SegEvalMetrics {
    /// Exact word span matches.
    pub true_positives: usize,
    /// Total predicted words.
    pub predicted_count: usize,
    /// Total gold-standard words.
    pub gold_count: usize,
    /// Precision in `[0.0, 1.0]`.
    pub precision: f64,
    /// Recall in `[0.0, 1.0]`.
    pub recall: f64,
    /// Harmonic mean F1 in `[0.0, 1.0]`.
    pub f1: f64,
}

/// Hyperparameters for training [`CharViterbiSegmenter`].
#[derive(Debug, Clone, Copy)]
pub struct SegTrainConfig {
    /// Dimension of each character embedding (default: 16).
    pub char_dim: usize,
    /// Dimension of each character bigram embedding (default: 16).
    pub bigram_dim: usize,
    /// Context window radius around the center character (default: 3 -> 7-char window).
    pub radius: usize,
    /// Hidden layer width of the MLP (default: 64).
    pub hidden_dim: usize,
    /// Power-of-two hash buckets for single characters (default: 1024).
    pub char_buckets: usize,
    /// Power-of-two hash buckets for character bigrams (default: 16384).
    pub bigram_buckets: usize,
    /// Training epochs (default: 25).
    pub epochs: usize,
    /// Initial learning rate with linear decay (default: 0.03).
    pub learning_rate: f32,
    /// Unused since training switched to per-character cross-entropy; kept for API compatibility.
    pub margin: f32,
    /// Enable Polyak weight averaging across the second half of epochs for better generalization.
    pub polyak_average: bool,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for SegTrainConfig {
    fn default() -> Self {
        Self {
            char_dim: 16,
            bigram_dim: 16,
            radius: 3,
            hidden_dim: 64,
            char_buckets: 1024,
            bigram_buckets: 16384,
            epochs: 25,
            learning_rate: 0.03,
            margin: 0.5,
            polyak_average: true,
            seed: 1337,
        }
    }
}

#[inline]
fn softmax2(z: [f32; 2]) -> [f32; 2] {
    let m = z[0].max(z[1]);
    let a = (z[0] - m).exp();
    let b = (z[1] - m).exp();
    let s = a + b;
    [a / s, b / s]
}

#[inline]
fn bigram_bucket(a: char, b: char, mask: usize) -> usize {
    let mut buf = [0u8; 8];
    let la = a.encode_utf8(&mut buf[..4]).len();
    let lb = b.encode_utf8(&mut buf[la..la + 4]).len();
    (fnv1a_64(&buf[..la + lb]) as usize) & mask
}

#[inline]
fn char_class_id(c: char) -> usize {
    match c {
        '\u{0E01}'..='\u{0E2E}' => 0,
        '\u{0E40}'..='\u{0E44}' => 1,
        '\u{0E30}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}' => 2,
        '0'..='9' | '\u{0E50}'..='\u{0E59}' => 3,
        _ if c.is_ascii_alphabetic() => 4,
        _ if c.is_whitespace() => 5,
        _ => 6,
    }
}

/// Pure Rust Neural Character-Embedding + Viterbi Word Segmenter.
#[derive(Debug, Clone)]
pub struct CharViterbiSegmenter {
    char_dim: usize,
    bigram_dim: usize,
    radius: usize,
    hidden_dim: usize,
    char_buckets: usize,
    bigram_buckets: usize,
    input_dim: usize,
    char_emb: Vec<f32>,
    bigram_emb: Vec<f32>,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: [f32; 2],
    trans: [[f32; 2]; 2],
}

impl CharViterbiSegmenter {
    /// Trains a neural character-embedding + Viterbi segmenter from tokenized sentences.
    #[must_use]
    pub fn train<S: AsRef<str>>(sentences: &[Vec<S>], config: SegTrainConfig) -> Self {
        let char_dim = config.char_dim.max(4);
        let bigram_dim = config.bigram_dim.max(2);
        let radius = config.radius.max(1);
        let hidden_dim = config.hidden_dim.max(8);
        let char_buckets = config.char_buckets.max(128).next_power_of_two();
        let bigram_buckets = config.bigram_buckets.max(256).next_power_of_two();
        let win_width = 2 * radius + 1;
        let num_bigrams = win_width - 1;
        let input_dim = win_width * char_dim + num_bigrams * bigram_dim + NUM_CHAR_CLASSES;

        let mut rng = Rng64::new(config.seed);
        let init_scale = (2.0 / (input_dim as f32)).sqrt();

        let mut char_emb = vec![0.0f32; char_buckets * char_dim];
        for v in &mut char_emb {
            *v = (rng.next_f32() - 0.5) * 0.2;
        }
        let mut bigram_emb = vec![0.0f32; bigram_buckets * bigram_dim];
        for v in &mut bigram_emb {
            *v = (rng.next_f32() - 0.5) * 0.2;
        }
        let mut w1 = vec![0.0f32; hidden_dim * input_dim];
        for v in &mut w1 {
            *v = (rng.next_f32() - 0.5) * init_scale;
        }
        let b1 = vec![0.0f32; hidden_dim];
        let mut w2 = vec![0.0f32; 2 * hidden_dim];
        for v in &mut w2 {
            *v = (rng.next_f32() - 0.5) * (2.0 / (hidden_dim as f32)).sqrt();
        }

        let mut model = Self {
            char_dim,
            bigram_dim,
            radius,
            hidden_dim,
            char_buckets,
            bigram_buckets,
            input_dim,
            char_emb,
            bigram_emb,
            w1,
            b1,
            w2,
            b2: [0.0, 0.0],
            trans: [[0.0, 0.0], [0.0, 0.0]],
        };

        let mut dataset: Vec<(Vec<char>, Vec<usize>)> = Vec::with_capacity(sentences.len());
        for sent in sentences {
            let mut chars = Vec::new();
            let mut labels = Vec::new();
            for word in sent {
                let w = word.as_ref();
                if w.is_empty() {
                    continue;
                }
                for (ci, ch) in w.chars().enumerate() {
                    chars.push(ch);
                    labels.push(if ci == 0 { STATE_B } else { STATE_I });
                }
            }
            if chars.len() >= 2 {
                dataset.push((chars, labels));
            }
        }

        if dataset.is_empty() || config.epochs == 0 {
            return model;
        }

        // Transitions: log P(state | previous state) from the gold labels
        // (add-one smoothed), so emissions and transitions share one scale.
        let mut counts = [[1.0f32; 2]; 2];
        for (_, labels) in &dataset {
            for w in labels.windows(2) {
                counts[w[0]][w[1]] += 1.0;
            }
        }
        for row in &mut counts {
            let total = row[0] + row[1];
            for c in row.iter_mut() {
                *c = (*c / total).ln();
            }
        }
        model.trans = counts;

        // Emissions: the MLP is trained per character with softmax
        // cross-entropy. Its gradient (y - p) is bounded by 1, so weights
        // cannot run away the way unbounded perceptron updates did.
        // Polyak averaging over the second half of training.
        let avg_start_epoch = config.epochs / 2;
        let mut avg_count = 0usize;
        let mut avg = model.params_snapshot_zeroed();

        let mut order: Vec<usize> = (0..dataset.len()).collect();
        let total_steps = (dataset.len() * config.epochs).max(1) as f32;
        let mut step = 0usize;

        let mut x_buf = vec![0.0f32; input_dim];
        let mut h_buf = vec![0.0f32; hidden_dim];
        let mut dh_buf = vec![0.0f32; hidden_dim];
        let mut dx_buf = vec![0.0f32; input_dim];

        for epoch in 0..config.epochs {
            for i in (1..order.len()).rev() {
                let j = rng.next_usize(i + 1);
                order.swap(i, j);
            }

            for &idx in &order {
                step += 1;
                let lr = (config.learning_rate * (1.0 - step as f32 / total_steps))
                    .max(config.learning_rate * 0.05);
                let (chars, gold) = match dataset.get(idx) {
                    Some(pair) => pair,
                    None => continue,
                };
                for (pos, &g) in gold.iter().enumerate() {
                    model.build_input(chars, pos, &mut x_buf);
                    let em = model.forward_pos(&x_buf, &mut h_buf);
                    let p = softmax2(em);
                    // d loss / d logit_s = y_s - p_s (ascent direction)
                    let d = [
                        f32::from(u8::from(g == 0)) - p[0],
                        f32::from(u8::from(g == 1)) - p[1],
                    ];
                    for (j, (dh, &hj)) in dh_buf.iter_mut().zip(h_buf.iter()).enumerate() {
                        let w_i = model.w2[j];
                        let w_b = model.w2[hidden_dim + j];
                        *dh = if hj > 0.0 {
                            d[0] * w_i + d[1] * w_b
                        } else {
                            0.0
                        };
                        model.w2[j] += lr * d[0] * hj;
                        model.w2[hidden_dim + j] += lr * d[1] * hj;
                    }
                    model.b2[0] += lr * d[0];
                    model.b2[1] += lr * d[1];

                    dx_buf.fill(0.0);
                    for (j, &grad_h) in dh_buf.iter().enumerate() {
                        if grad_h == 0.0 {
                            continue;
                        }
                        model.b1[j] += lr * grad_h;
                        let row = &mut model.w1[j * input_dim..(j + 1) * input_dim];
                        for ((w, dx), &xv) in
                            row.iter_mut().zip(dx_buf.iter_mut()).zip(x_buf.iter())
                        {
                            *dx += grad_h * *w;
                            *w += lr * grad_h * xv;
                        }
                    }
                    model.update_embeddings(chars, pos, &dx_buf, lr);
                }
            }

            if config.polyak_average && epoch >= avg_start_epoch {
                avg_count += 1;
                model.params_accumulate(&mut avg);
            }
        }

        if config.polyak_average && avg_count > 0 {
            model.params_set_average(&avg, avg_count);
        }

        model
    }

    /// Creates a starter Thai neural character-embedding + Viterbi segmenter.
    #[must_use]
    pub fn default_thai() -> Self {
        let corpus = built_in_seg_corpus();
        Self::train(&corpus, SegTrainConfig::default())
    }

    fn params_snapshot_zeroed(&self) -> [Vec<f32>; 5] {
        [
            vec![0.0; self.char_emb.len()],
            vec![0.0; self.bigram_emb.len()],
            vec![0.0; self.w1.len()],
            vec![0.0; self.b1.len() + 2],
            vec![0.0; self.w2.len()],
        ]
    }

    fn params_accumulate(&self, acc: &mut [Vec<f32>; 5]) {
        let add = |dst: &mut Vec<f32>, src: &[f32]| {
            for (a, &v) in dst.iter_mut().zip(src) {
                *a += v;
            }
        };
        add(&mut acc[0], &self.char_emb);
        add(&mut acc[1], &self.bigram_emb);
        add(&mut acc[2], &self.w1);
        let b1b2: Vec<f32> = self.b1.iter().copied().chain(self.b2).collect();
        add(&mut acc[3], &b1b2);
        add(&mut acc[4], &self.w2);
    }

    fn params_set_average(&mut self, acc: &[Vec<f32>; 5], count: usize) {
        let inv = 1.0 / count as f32;
        let set = |dst: &mut [f32], src: &[f32]| {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s * inv;
            }
        };
        set(&mut self.char_emb, &acc[0]);
        set(&mut self.bigram_emb, &acc[1]);
        set(&mut self.w1, &acc[2]);
        let nb1 = self.b1.len();
        set(&mut self.b1, &acc[3][..nb1]);
        self.b2 = [acc[3][nb1] * inv, acc[3][nb1 + 1] * inv];
        set(&mut self.w2, &acc[4]);
    }

    #[inline]
    fn build_input(&self, chars: &[char], pos: usize, out: &mut [f32]) {
        out.fill(0.0);
        let win_width = 2 * self.radius + 1;
        let c_mask = self.char_buckets - 1;
        let b_mask = self.bigram_buckets - 1;
        let mut cursor = 0usize;

        for offset in 0..win_width {
            let signed_idx = pos as isize + (offset as isize) - (self.radius as isize);
            if signed_idx >= 0 && (signed_idx as usize) < chars.len() {
                if let Some(&ch) = chars.get(signed_idx as usize) {
                    let b = char_bucket(ch, c_mask);
                    let src = b * self.char_dim;
                    if let (Some(s), Some(d)) = (
                        self.char_emb.get(src..src + self.char_dim),
                        out.get_mut(cursor..cursor + self.char_dim),
                    ) {
                        d.copy_from_slice(s);
                    }
                }
            }
            cursor += self.char_dim;
        }

        for offset in 0..(win_width - 1) {
            let i0 = pos as isize + (offset as isize) - (self.radius as isize);
            let i1 = i0 + 1;
            if i0 >= 0 && (i1 as usize) < chars.len() {
                if let (Some(&c0), Some(&c1)) = (chars.get(i0 as usize), chars.get(i1 as usize)) {
                    let b = bigram_bucket(c0, c1, b_mask);
                    let src = b * self.bigram_dim;
                    if let (Some(s), Some(d)) = (
                        self.bigram_emb.get(src..src + self.bigram_dim),
                        out.get_mut(cursor..cursor + self.bigram_dim),
                    ) {
                        d.copy_from_slice(s);
                    }
                }
            }
            cursor += self.bigram_dim;
        }

        if let Some(&center) = chars.get(pos) {
            let cls = char_class_id(center);
            if let Some(slot) = out.get_mut(cursor + cls) {
                *slot = 1.0;
            }
        }
    }

    fn update_embeddings(&mut self, chars: &[char], pos: usize, dx: &[f32], lr: f32) {
        let win_width = 2 * self.radius + 1;
        let c_mask = self.char_buckets - 1;
        let b_mask = self.bigram_buckets - 1;
        let mut cursor = 0usize;

        for offset in 0..win_width {
            let signed_idx = pos as isize + (offset as isize) - (self.radius as isize);
            if signed_idx >= 0 && (signed_idx as usize) < chars.len() {
                if let Some(&ch) = chars.get(signed_idx as usize) {
                    let b = char_bucket(ch, c_mask);
                    let dst = b * self.char_dim;
                    if let (Some(grad), Some(emb)) = (
                        dx.get(cursor..cursor + self.char_dim),
                        self.char_emb.get_mut(dst..dst + self.char_dim),
                    ) {
                        for (e, &g) in emb.iter_mut().zip(grad.iter()) {
                            *e += lr * g;
                        }
                    }
                }
            }
            cursor += self.char_dim;
        }

        for offset in 0..(win_width - 1) {
            let i0 = pos as isize + (offset as isize) - (self.radius as isize);
            let i1 = i0 + 1;
            if i0 >= 0 && (i1 as usize) < chars.len() {
                if let (Some(&c0), Some(&c1)) = (chars.get(i0 as usize), chars.get(i1 as usize)) {
                    let b = bigram_bucket(c0, c1, b_mask);
                    let dst = b * self.bigram_dim;
                    if let (Some(grad), Some(emb)) = (
                        dx.get(cursor..cursor + self.bigram_dim),
                        self.bigram_emb.get_mut(dst..dst + self.bigram_dim),
                    ) {
                        for (e, &g) in emb.iter_mut().zip(grad.iter()) {
                            *e += lr * g;
                        }
                    }
                }
            }
            cursor += self.bigram_dim;
        }
    }

    #[inline]
    fn forward_pos(&self, x: &[f32], h_out: &mut [f32]) -> [f32; 2] {
        for (j, (h, &b)) in h_out.iter_mut().zip(self.b1.iter()).enumerate() {
            let base = j * self.input_dim;
            let sum = b + self.w1.get(base..base + self.input_dim).map_or(0.0, |row| {
                row.iter().zip(x).map(|(w, xv)| w * xv).sum::<f32>()
            });
            *h = sum.max(0.0);
        }

        let mut emit = self.b2;
        for (state, emit_slot) in emit.iter_mut().enumerate() {
            let base = state * self.hidden_dim;
            if let Some(row) = self.w2.get(base..base + self.hidden_dim) {
                let mut acc = 0.0f32;
                for (&w, &hv) in row.iter().zip(h_out.iter()) {
                    acc += w * hv;
                }
                *emit_slot += acc;
            }
        }
        emit
    }

    fn viterbi_decode(&self, emissions: &[[f32; 2]]) -> Vec<usize> {
        let n = emissions.len();
        if n == 0 {
            return Vec::new();
        }
        let mut backptr = vec![[0usize; 2]; n];
        let mut prev_dp = [f32::NEG_INFINITY, emissions[0][STATE_B]];

        for t in 1..n {
            let em = emissions[t];
            let mut curr_dp = [0.0f32; 2];
            for curr in 0..2 {
                let s0 = prev_dp[STATE_I] + self.trans[STATE_I][curr];
                let s1 = prev_dp[STATE_B] + self.trans[STATE_B][curr];
                if s1 >= s0 {
                    curr_dp[curr] = s1 + em[curr];
                    backptr[t][curr] = STATE_B;
                } else {
                    curr_dp[curr] = s0 + em[curr];
                    backptr[t][curr] = STATE_I;
                }
            }
            prev_dp = curr_dp;
        }

        let mut path = vec![0usize; n];
        let mut best_state = if prev_dp[STATE_B] >= prev_dp[STATE_I] {
            STATE_B
        } else {
            STATE_I
        };
        for t in (0..n).rev() {
            path[t] = best_state;
            best_state = backptr[t][best_state];
        }
        path
    }

    /// Segments raw UTF-8 text into zero-copy `&str` word slices using Character Embeddings + Viterbi.
    #[must_use]
    pub fn segment<'a>(&self, text: &'a str) -> Vec<&'a str> {
        if text.is_empty() {
            return Vec::new();
        }

        let char_offsets: Vec<(usize, char)> = text.char_indices().collect();
        let chars: Vec<char> = char_offsets.iter().map(|&(_, c)| c).collect();
        let n = chars.len();

        let mut x_buf = vec![0.0f32; self.input_dim];
        let mut h_buf = vec![0.0f32; self.hidden_dim];
        let mut emissions = Vec::with_capacity(n);

        for pos in 0..n {
            self.build_input(&chars, pos, &mut x_buf);
            let p = softmax2(self.forward_pos(&x_buf, &mut h_buf));
            emissions.push([p[0].max(1e-9).ln(), p[1].max(1e-9).ln()]);
        }

        let labels = self.viterbi_decode(&emissions);
        let mut tokens = Vec::new();
        let mut start_byte = 0usize;

        for pos in 1..n {
            if labels[pos] == STATE_B {
                let cut_byte = char_offsets[pos].0;
                if let Some(tok) = text.get(start_byte..cut_byte) {
                    if !tok.is_empty() {
                        tokens.push(tok);
                    }
                }
                start_byte = cut_byte;
            }
        }

        if let Some(tail) = text.get(start_byte..) {
            if !tail.is_empty() {
                tokens.push(tail);
            }
        }
        tokens
    }

    /// Segments a batch of lines in parallel across CPU cores using `std::thread::scope` (zero dependencies).
    #[must_use]
    pub fn segment_batch<'a>(&self, texts: &[&'a str], num_threads: usize) -> Vec<Vec<&'a str>> {
        if texts.is_empty() {
            return Vec::new();
        }
        let workers = if num_threads == 0 {
            thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        } else {
            num_threads
        }
        .min(texts.len())
        .max(1);

        if workers == 1 {
            return texts.iter().map(|&t| self.segment(t)).collect();
        }

        let chunk_size = (texts.len() + workers - 1) / workers;
        let mut results: Vec<Vec<Vec<&'a str>>> = Vec::with_capacity(workers);

        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for chunk in texts.chunks(chunk_size) {
                handles.push(
                    scope.spawn(move || chunk.iter().map(|&t| self.segment(t)).collect::<Vec<_>>()),
                );
            }
            for h in handles {
                if let Ok(part) = h.join() {
                    results.push(part);
                }
            }
        });

        let mut flat = Vec::with_capacity(texts.len());
        for part in results {
            flat.extend(part);
        }
        flat
    }

    /// Evaluates micro-averaged word-level Precision, Recall, and F1 on gold-standard sentences.
    #[must_use]
    pub fn evaluate<S: AsRef<str>>(&self, gold_sentences: &[Vec<S>]) -> SegEvalMetrics {
        let mut tp = 0usize;
        let mut pred_total = 0usize;
        let mut gold_total = 0usize;

        for gold in gold_sentences {
            let mut raw = String::new();
            let mut gold_spans = HashSet::with_capacity(gold.len());
            let mut off = 0usize;
            for w in gold {
                let s = w.as_ref();
                let len = s.chars().count();
                if len == 0 {
                    continue;
                }
                raw.push_str(s);
                gold_spans.insert((off, off + len));
                off += len;
            }

            let pred = self.segment(&raw);
            let mut pred_spans = HashSet::with_capacity(pred.len());
            let mut poff = 0usize;
            for &w in &pred {
                let len = w.chars().count();
                pred_spans.insert((poff, poff + len));
                poff += len;
            }

            tp += pred_spans.intersection(&gold_spans).count();
            pred_total += pred.len();
            gold_total += gold_spans.len();
        }

        let precision = if pred_total == 0 {
            if gold_total == 0 {
                1.0
            } else {
                0.0
            }
        } else {
            tp as f64 / pred_total as f64
        };
        let recall = if gold_total == 0 {
            if pred_total == 0 {
                1.0
            } else {
                0.0
            }
        } else {
            tp as f64 / gold_total as f64
        };
        let f1 = if precision + recall == 0.0 {
            0.0
        } else {
            2.0 * precision * recall / (precision + recall)
        };

        SegEvalMetrics {
            true_positives: tp,
            predicted_count: pred_total,
            gold_count: gold_total,
            precision,
            recall,
            f1,
        }
    }

    /// Serializes the trained segmenter to compact `.tseg` binary format.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(SEG_MAGIC);
        out.push(SEG_VERSION);
        out.extend_from_slice(&(self.char_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.bigram_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.radius as u32).to_le_bytes());
        out.extend_from_slice(&(self.hidden_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.char_buckets as u32).to_le_bytes());
        out.extend_from_slice(&(self.bigram_buckets as u32).to_le_bytes());

        for &v in &self.char_emb {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.bigram_emb {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.w1 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.b1 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.w2 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.b2 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for row in &self.trans {
            for &v in row {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    /// Deserializes a `.tseg` binary segmenter model.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 29 || bytes.get(0..4) != Some(SEG_MAGIC.as_slice()) {
            return Err(Error::InvalidModel(String::from("invalid .tseg header")));
        }
        if bytes.get(4) != Some(&SEG_VERSION) {
            return Err(Error::InvalidModel(String::from(
                "unsupported .tseg version",
            )));
        }

        let char_dim = read_u32(bytes, 5)? as usize;
        let bigram_dim = read_u32(bytes, 9)? as usize;
        let radius = read_u32(bytes, 13)? as usize;
        let hidden_dim = read_u32(bytes, 17)? as usize;
        let char_buckets = read_u32(bytes, 21)? as usize;
        let bigram_buckets = read_u32(bytes, 25)? as usize;

        if char_dim == 0
            || hidden_dim == 0
            || !char_buckets.is_power_of_two()
            || !bigram_buckets.is_power_of_two()
        {
            return Err(Error::InvalidModel(String::from(
                "invalid .tseg dimensions",
            )));
        }

        let win_width = 2 * radius + 1;
        let input_dim = win_width * char_dim + (win_width - 1) * bigram_dim + NUM_CHAR_CLASSES;

        let mut cur = 29usize;
        let char_emb = read_f32_vec(bytes, &mut cur, char_buckets * char_dim)?;
        let bigram_emb = read_f32_vec(bytes, &mut cur, bigram_buckets * bigram_dim)?;
        let w1 = read_f32_vec(bytes, &mut cur, hidden_dim * input_dim)?;
        let b1 = read_f32_vec(bytes, &mut cur, hidden_dim)?;
        let w2 = read_f32_vec(bytes, &mut cur, 2 * hidden_dim)?;
        let b2_v = read_f32_vec(bytes, &mut cur, 2)?;
        let tr_v = read_f32_vec(bytes, &mut cur, 4)?;

        Ok(Self {
            char_dim,
            bigram_dim,
            radius,
            hidden_dim,
            char_buckets,
            bigram_buckets,
            input_dim,
            char_emb,
            bigram_emb,
            w1,
            b1,
            w2,
            b2: [b2_v[0], b2_v[1]],
            trans: [[tr_v[0], tr_v[1]], [tr_v[2], tr_v[3]]],
        })
    }

    /// Saves the trained `.tseg` model to disk.
    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        fs::write(path, self.to_bytes())?;
        Ok(())
    }

    /// Loads a `.tseg` model from disk.
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32> {
    let s = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| Error::InvalidModel(String::from("unexpected EOF reading u32")))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_f32_vec(bytes: &[u8], cursor: &mut usize, count: usize) -> Result<Vec<f32>> {
    let needed = count
        .checked_mul(4)
        .ok_or_else(|| Error::InvalidModel(String::from("size overflow")))?;
    let slice = bytes
        .get(*cursor..*cursor + needed)
        .ok_or_else(|| Error::InvalidModel(String::from("truncated .tseg weights")))?;
    *cursor += needed;
    let mut out = Vec::with_capacity(count);
    for chunk in slice.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn built_in_seg_corpus() -> Vec<Vec<&'static str>> {
    vec![
        vec!["ฉัน", "กิน", "ข้าว", "ที่", "บ้าน"],
        vec!["เขา", "กิน", "ข้าวผัด", "อร่อย", "มาก"],
        vec!["เรา", "พัฒนา", "ระบบ", "ภาษาไทย", "ด้วย", "Rust"],
        vec!["วิศวกร", "เขียน", "โปรแกรม", "ภาษา", "Rust", "เร็ว", "มาก"],
        vec!["การเดินทาง", "ใน", "กรุงเทพมหานคร", "สะดวก", "มาก"],
        vec!["วันนี้", "อากาศ", "ดี", "มาก", "ครับ"],
        vec!["นักเรียน", "อ่าน", "หนังสือ", "ใน", "ห้องสมุด"],
        vec!["รัฐบาล", "และ", "ภาคเอกชน", "ร่วมมือ", "กัน", "พัฒนา", "ประเทศ"],
        vec!["เธอ", "ซื้อ", "กาแฟ", "ที่", "ร้าน", "ใกล้", "บ้าน"],
        vec![
            "ระบบ",
            "ประมวลผล",
            "ภาษาไทย",
            "ทำงาน",
            "เร็ว",
            "และ",
            "แม่นยำ",
        ],
        vec!["แม่", "ทำอาหาร", "อร่อย", "แต่", "พ่อ", "ชอบ", "กิน", "ผลไม้"],
        vec![
            "นักวิจัย",
            "ทดสอบ",
            "โมเดล",
            "ตัดคำ",
            "ภาษาไทย",
            "บน",
            "ข้อมูล",
            "จริง",
        ],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trains_evaluates_and_parallel_batches_consistently() {
        let seg = CharViterbiSegmenter::default_thai();
        assert_eq!(
            seg.segment("ฉันกินข้าวที่บ้าน"),
            vec!["ฉัน", "กิน", "ข้าว", "ที่", "บ้าน"]
        );

        let batch = [
            "ฉันกินข้าวที่บ้าน",
            "เราพัฒนาระบบภาษาไทยด้วยRust",
            "วันนี้อากาศดีมากครับ",
        ];
        let single: Vec<Vec<&str>> = batch.iter().map(|&t| seg.segment(t)).collect();
        let parallel = seg.segment_batch(&batch, 2);
        assert_eq!(single, parallel);

        let metrics = seg.evaluate(&built_in_seg_corpus());
        assert!(metrics.f1 > 0.95, "expected high F1, got {}", metrics.f1);
    }

    #[test]
    fn tseg_binary_serialization_roundtrip() {
        let seg = CharViterbiSegmenter::default_thai();
        let bytes = seg.to_bytes();
        let restored = match CharViterbiSegmenter::from_bytes(&bytes) {
            Ok(m) => m,
            Err(e) => panic!("tseg load failed: {e}"),
        };
        assert_eq!(
            seg.segment("วันนี้อากาศดีมากครับ"),
            restored.segment("วันนี้อากาศดีมากครับ")
        );
        assert!(CharViterbiSegmenter::from_bytes(b"BAD!").is_err());
    }
}
