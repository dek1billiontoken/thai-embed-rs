//! Pure Rust Neural Character-Embedding + Bigram-Embedding + Viterbi Word Segmenter.
//!
//! Designed to pair dense character/bigram embeddings with a compact 1-hidden-layer MLP
//! and globally optimal Viterbi decoding (B/I tagging) — zero external dependencies (`std` only).

use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::math::Rng64;
use crate::subword::{char_bucket, fnv1a_64};

const SEG_MAGIC: &[u8; 4] = b"TSEG";
const SEG_VERSION: u8 = 1;

/// Label 0 = Inside current word (`I`), Label 1 = Begin new word (`B`).
const STATE_I: usize = 0;
const STATE_B: usize = 1;

/// Hyperparameters for training [`CharViterbiSegmenter`].
#[derive(Debug, Clone, Copy)]
pub struct SegTrainConfig {
    /// Dimension of each character embedding (default: 16).
    pub char_dim: usize,
    /// Dimension of each character bigram embedding (default: 8).
    pub bigram_dim: usize,
    /// Context window radius around the center character (default: 2 -> 5-char window).
    pub radius: usize,
    /// Hidden layer width of the MLP (default: 32).
    pub hidden_dim: usize,
    /// Power-of-two hash buckets for single characters (default: 512).
    pub char_buckets: usize,
    /// Power-of-two hash buckets for character bigrams (default: 2048).
    pub bigram_buckets: usize,
    /// Training epochs (default: 25).
    pub epochs: usize,
    /// Initial learning rate with linear decay (default: 0.03).
    pub learning_rate: f32,
    /// Margin for structured Viterbi hinge updates (default: 0.5).
    pub margin: f32,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for SegTrainConfig {
    fn default() -> Self {
        Self {
            char_dim: 16,
            bigram_dim: 8,
            radius: 2,
            hidden_dim: 32,
            char_buckets: 512,
            bigram_buckets: 2048,
            epochs: 25,
            learning_rate: 0.03,
            margin: 0.5,
            seed: 1337,
        }
    }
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
        '\u{0E01}'..='\u{0E2E}' => 0,                  // Thai consonant
        '\u{0E40}'..='\u{0E44}' => 1,                  // Thai leading vowel
        '\u{0E30}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}' => 2, // Thai vowel/tone/sign
        '0'..='9' | '\u{0E50}'..='\u{0E59}' => 3,      // Digit
        _ if c.is_ascii_alphabetic() => 4,             // Latin
        _ if c.is_whitespace() => 5,                   // Whitespace
        _ => 6,                                        // Punct / symbol / emoji
    }
}

const NUM_CHAR_CLASSES: usize = 7;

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
    /// `char_buckets * char_dim`
    char_emb: Vec<f32>,
    /// `bigram_buckets * bigram_dim`
    bigram_emb: Vec<f32>,
    /// `hidden_dim * input_dim`
    w1: Vec<f32>,
    /// `hidden_dim`
    b1: Vec<f32>,
    /// `2 * hidden_dim`
    w2: Vec<f32>,
    /// `[I, B]` output biases
    b2: [f32; 2],
    /// Transition scores `trans[prev_state][curr_state]`
    trans: [[f32; 2]; 2],
}

impl CharViterbiSegmenter {
    /// Trains a neural character-embedding + Viterbi segmenter from tokenized sentences.
    ///
    /// Each inner slice contains the gold-standard words of one sentence (e.g., `["ฉัน", "กิน", "ข้าว"]`).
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

        // Prepare (chars, gold_labels) pairs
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

        let mut order: Vec<usize> = (0..dataset.len()).collect();
        let total_steps = (dataset.len() * config.epochs).max(1) as f32;
        let mut step = 0usize;

        let mut x_buf = vec![0.0f32; input_dim];
        let mut h_buf = vec![0.0f32; hidden_dim];
        let mut dh_buf = vec![0.0f32; hidden_dim];
        let mut dx_buf = vec![0.0f32; input_dim];
        let mut emissions: Vec<[f32; 2]> = Vec::new();

        for _epoch in 0..config.epochs {
            // Shuffle sentence order deterministically
            for i in (1..order.len()).rev() {
                let j = rng.next_usize(i + 1);
                order.swap(i, j);
            }

            for &idx in &order {
                step += 1;
                let lr = (config.learning_rate * (1.0 - (step as f32 / total_steps) * 0.9))
                    .max(config.learning_rate * 0.05);

                let (chars, gold) = match dataset.get(idx) {
                    Some(pair) => pair,
                    None => continue,
                };
                let n = chars.len();

                // 1. Forward pass: compute emission scores with margin-augmented loss
                emissions.clear();
                emissions.reserve(n);
                for pos in 0..n {
                    model.build_input(chars, pos, &mut x_buf);
                    let mut em = model.forward_pos(&x_buf, &mut h_buf);
                    // Margin-augmented Viterbi (cost = margin for incorrect state)
                    let g = gold[pos];
                    em[1 - g] += config.margin;
                    emissions.push(em);
                }

                // 2. Viterbi decode loss-augmented best path
                let pred = model.viterbi_decode(&emissions);

                // 3. Structured Perceptron / Max-Margin Backprop if pred != gold
                if pred == *gold {
                    continue;
                }

                for pos in 0..n {
                    let g = gold[pos];
                    let p = pred[pos];

                    if pos > 0 {
                        let pg = gold[pos - 1];
                        let pp = pred[pos - 1];
                        if pg != pp || g != p {
                            model.trans[pg][g] += lr;
                            model.trans[pp][p] -= lr;
                        }
                    }

                    if g == p {
                        continue;
                    }

                    // Recompute forward activations for this mismatched position
                    model.build_input(chars, pos, &mut x_buf);
                    let _ = model.forward_pos(&x_buf, &mut h_buf);

                    // dL/d_emit: push gold up (+1), push pred down (-1)
                    model.b2[g] += lr;
                    model.b2[p] -= lr;

                    for j in 0..hidden_dim {
                        let hj = h_buf[j];
                        let w2_g = model.w2[g * hidden_dim + j];
                        let w2_p = model.w2[p * hidden_dim + j];
                        // Gradient into hidden activation before ReLU
                        dh_buf[j] = if hj > 0.0 { w2_g - w2_p } else { 0.0 };
                        model.w2[g * hidden_dim + j] += lr * hj;
                        model.w2[p * hidden_dim + j] -= lr * hj;
                    }

                    for d in &mut dx_buf {
                        *d = 0.0;
                    }
                    for j in 0..hidden_dim {
                        let grad_h = dh_buf[j];
                        if grad_h == 0.0 {
                            continue;
                        }
                        model.b1[j] += lr * grad_h;
                        let row_base = j * input_dim;
                        for k in 0..input_dim {
                            let w_jk = model.w1[row_base + k];
                            dx_buf[k] += grad_h * w_jk;
                            model.w1[row_base + k] += lr * grad_h * x_buf[k];
                        }
                    }

                    // Backprop into character & bigram embeddings
                    model.update_embeddings(chars, pos, &dx_buf, lr);
                }
            }
        }

        model
    }

    /// Creates a starter Thai neural character-embedding + Viterbi segmenter.
    #[must_use]
    pub fn default_thai() -> Self {
        let corpus = built_in_seg_corpus();
        Self::train(&corpus, SegTrainConfig::default())
    }

    #[inline]
    fn build_input(&self, chars: &[char], pos: usize, out: &mut [f32]) {
        for v in out.iter_mut() {
            *v = 0.0;
        }
        let win_width = 2 * self.radius + 1;
        let c_mask = self.char_buckets - 1;
        let b_mask = self.bigram_buckets - 1;
        let mut cursor = 0usize;

        // 1. Character embeddings across window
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

        // 2. Character bigram embeddings across adjacent pairs in window
        for offset in 0..(win_width - 1) {
            let i0 = pos as isize + (offset as isize) - (self.radius as isize);
            let i1 = i0 + 1;
            if i0 >= 0 && (i1 as usize) < chars.len() {
                if let (Some(&c0), Some(&c1)) =
                    (chars.get(i0 as usize), chars.get(i1 as usize))
                {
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

        // 3. One-hot center character class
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
                if let (Some(&c0), Some(&c1)) =
                    (chars.get(i0 as usize), chars.get(i1 as usize))
                {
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
        for j in 0..self.hidden_dim {
            let mut sum = self.b1[j];
            let base = j * self.input_dim;
            if let Some(row) = self.w1.get(base..base + self.input_dim) {
                for (&w, &xv) in row.iter().zip(x.iter()) {
                    sum += w * xv;
                }
            }
            h_out[j] = if sum > 0.0 { sum } else { 0.0 };
        }

        let mut emit = self.b2;
        for state in 0..2 {
            let base = state * self.hidden_dim;
            if let Some(row) = self.w2.get(base..base + self.hidden_dim) {
                let mut acc = 0.0f32;
                for (&w, &hv) in row.iter().zip(h_out.iter()) {
                    acc += w * hv;
                }
                emit[state] += acc;
            }
        }
        emit
    }

    /// Globally optimal O(n) Viterbi decoding over `[STATE_I, STATE_B]`.
    fn viterbi_decode(&self, emissions: &[[f32; 2]]) -> Vec<usize> {
        let n = emissions.len();
        if n == 0 {
            return Vec::new();
        }
        let mut backptr = vec![[0usize; 2]; n];
        // Position 0 is always STATE_B (start of first word)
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
            emissions.push(self.forward_pos(&x_buf, &mut h_buf));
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
            return Err(Error::InvalidModel(String::from("unsupported .tseg version")));
        }

        let char_dim = read_u32(bytes, 5)? as usize;
        let bigram_dim = read_u32(bytes, 9)? as usize;
        let radius = read_u32(bytes, 13)? as usize;
        let hidden_dim = read_u32(bytes, 17)? as usize;
        let char_buckets = read_u32(bytes, 21)? as usize;
        let bigram_buckets = read_u32(bytes, 25)? as usize;

        if char_dim == 0 || hidden_dim == 0 || !char_buckets.is_power_of_two() || !bigram_buckets.is_power_of_two() {
            return Err(Error::InvalidModel(String::from("invalid .tseg dimensions")));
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
        vec!["ระบบ", "ประมวลผล", "ภาษาไทย", "ทำงาน", "เร็ว", "และ", "แม่นยำ"],
        vec!["แม่", "ทำอาหาร", "อร่อย", "แต่", "พ่อ", "ชอบ", "กิน", "ผลไม้"],
        vec!["นักวิจัย", "ทดสอบ", "โมเดล", "ตัดคำ", "ภาษาไทย", "บน", "ข้อมูล", "จริง"],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trains_and_segments_thai_with_viterbi() {
        let seg = CharViterbiSegmenter::default_thai();
        assert_eq!(seg.segment("ฉันกินข้าวที่บ้าน"), vec!["ฉัน", "กิน", "ข้าว", "ที่", "บ้าน"]);
        assert_eq!(
            seg.segment("เราพัฒนาระบบภาษาไทยด้วยRust"),
            vec!["เรา", "พัฒนา", "ระบบ", "ภาษาไทย", "ด้วย", "Rust"]
        );
        assert!(seg.segment("").is_empty());
    }

    #[test]
    fn tseg_binary_serialization_roundtrip() {
        let seg = CharViterbiSegmenter::default_thai();
        let bytes = seg.to_bytes();
        let restored = match CharViterbiSegmenter::from_bytes(&bytes) {
            Ok(m) => m,
            Err(e) => panic!("tseg load failed: {e}"),
        };
        assert_eq!(seg.segment("วันนี้อากาศดีมากครับ"), restored.segment("วันนี้อากาศดีมากครับ"));
        assert!(CharViterbiSegmenter::from_bytes(b"BAD!").is_err());
    }
}
