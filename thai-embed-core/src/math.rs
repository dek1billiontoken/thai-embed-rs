//! Vector math, fast sigmoid lookup table, and deterministic PRNG (pure Rust `std` only).

/// Maximum absolute value covered by the sigmoid lookup table.
const MAX_SIGMOID: f32 = 6.0;
const SIGMOID_TABLE_SIZE: usize = 1024;

/// Precomputed sigmoid lookup table for O(1) activation during SGNS training.
#[derive(Debug, Clone)]
pub struct SigmoidTable {
    table: Vec<f32>,
}

impl Default for SigmoidTable {
    fn default() -> Self {
        Self::new()
    }
}

impl SigmoidTable {
    /// Builds the 1,024-entry sigmoid lookup table over `[-6.0, 6.0]`.
    #[must_use]
    pub fn new() -> Self {
        let mut table = Vec::with_capacity(SIGMOID_TABLE_SIZE + 1);
        for i in 0..=SIGMOID_TABLE_SIZE {
            let x = (i as f32 * 2.0 * MAX_SIGMOID) / (SIGMOID_TABLE_SIZE as f32) - MAX_SIGMOID;
            table.push(1.0 / (1.0 + (-x).exp()));
        }
        Self { table }
    }

    /// Evaluates `sigmoid(x)` in O(1) via table lookup.
    #[inline]
    #[must_use]
    pub fn eval(&self, x: f32) -> f32 {
        if x <= -MAX_SIGMOID {
            0.0
        } else if x >= MAX_SIGMOID {
            1.0
        } else {
            let idx =
                (((x + MAX_SIGMOID) * (SIGMOID_TABLE_SIZE as f32)) / (2.0 * MAX_SIGMOID)) as usize;
            self.table.get(idx).copied().unwrap_or(0.5)
        }
    }
}

/// Deterministic 64-bit xorshift PRNG (zero dependencies).
#[derive(Debug, Clone, Copy)]
pub struct Rng64 {
    state: u64,
}

impl Rng64 {
    /// Creates a new PRNG with a non-zero seed.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    /// Generates the next `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Generates a uniform `f32` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Generates a uniform `usize` in `0..bound`.
    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

/// Computes the dot product of two equal-length `f32` slices.
#[inline]
#[must_use]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Computes the L2 norm of a vector.
#[inline]
#[must_use]
pub fn l2_norm(v: &[f32]) -> f32 {
    dot(v, v).sqrt()
}

/// Normalizes `v` in-place to unit L2 length (no-op for zero vectors).
#[inline]
pub fn l2_normalize_in_place(v: &mut [f32]) {
    let norm = l2_norm(v);
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Computes the cosine similarity between two vectors in `[-1.0, 1.0]`.
#[inline]
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let denom = l2_norm(a) * l2_norm(b);
    if denom <= 1e-12 {
        0.0
    } else {
        (dot(a, b) / denom).clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmoid_and_cosine_are_accurate() {
        let sig = SigmoidTable::new();
        assert!((sig.eval(0.0) - 0.5).abs() < 0.01);
        assert!(sig.eval(10.0) == 1.0);
        assert!(sig.eval(-10.0) == 0.0);

        let a = [1.0, 2.0, 3.0];
        let b = [2.0, 4.0, 6.0];
        let c = [-1.0, -2.0, -3.0];
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 1e-6);
        assert!((cosine_similarity(&a, &c) + 1.0).abs() < 1e-6);
    }
}
