//! Spherical k-means (cosine, k-means++ seeding, deterministic) over a
//! model's vocabulary, and a `token<TAB>cluster ids` table for linear models
//! that want discrete embedding features.

use crate::math::{dot, l2_normalize_in_place, Rng64};
use crate::model::ThaiEmbedModel;

/// Clusters unit-length rows of `data` (`dim` columns) into `k` groups and
/// returns each row's cluster id. `k` is clamped to the row count.
#[must_use]
pub fn spherical_kmeans(data: &[f32], dim: usize, k: usize, iters: usize, seed: u64) -> Vec<u32> {
    let n = data.len().checked_div(dim).unwrap_or(0);
    if n == 0 || k == 0 {
        return vec![0; n];
    }
    let k = k.min(n);
    let row = |i: usize| &data[i * dim..(i + 1) * dim];
    let mut rng = Rng64::new(seed);

    let mut centers: Vec<f32> = Vec::with_capacity(k * dim);
    centers.extend_from_slice(row(rng.next_usize(n)));
    let mut best = vec![f32::MAX; n];
    while centers.len() < k * dim {
        let last = &centers[centers.len() - dim..];
        let mut total = 0.0f64;
        for (i, b) in best.iter_mut().enumerate() {
            let d = (1.0 - dot(row(i), last)).max(0.0);
            *b = b.min(d * d);
            total += f64::from(*b);
        }
        let mut r = f64::from(rng.next_f32()) * total;
        let mut pick = n - 1;
        for (i, &b) in best.iter().enumerate() {
            r -= f64::from(b);
            if r <= 0.0 {
                pick = i;
                break;
            }
        }
        centers.extend_from_slice(row(pick));
    }

    let mut assign = vec![0u32; n];
    for _ in 0..iters.max(1) {
        let mut changed = false;
        for (i, a) in assign.iter_mut().enumerate() {
            let v = row(i);
            let mut bi = 0usize;
            let mut bs = f32::MIN;
            for (c, center) in centers.chunks_exact(dim).enumerate() {
                let s = dot(v, center);
                if s > bs {
                    bs = s;
                    bi = c;
                }
            }
            if *a != bi as u32 {
                *a = bi as u32;
                changed = true;
            }
        }
        let mut sums = vec![0.0f32; k * dim];
        let mut sizes = vec![0usize; k];
        for (i, &a) in assign.iter().enumerate() {
            let a = a as usize;
            sizes[a] += 1;
            for (s, v) in sums[a * dim..(a + 1) * dim].iter_mut().zip(row(i)) {
                *s += v;
            }
        }
        for (c, size) in sizes.iter().enumerate() {
            if *size == 0 {
                continue; // empty cluster keeps its center
            }
            let s = &mut sums[c * dim..(c + 1) * dim];
            l2_normalize_in_place(s);
            centers[c * dim..(c + 1) * dim].copy_from_slice(s);
        }
        if !changed {
            break;
        }
    }
    assign
}

/// Clusters the vocabulary of `model` once per entry of `ks` and returns TSV:
/// a `#k<TAB>k0<TAB>k1...` header, then `token<TAB>id_k0<TAB>id_k1...`.
#[must_use]
pub fn cluster_table(model: &ThaiEmbedModel, ks: &[usize], iters: usize, seed: u64) -> String {
    cluster_table_top(model, ks, iters, seed, usize::MAX)
}

/// Like [`cluster_table`], but only the `top` most frequent vocabulary words
/// (the vocabulary is stored in frequency order).
pub fn cluster_table_top(
    model: &ThaiEmbedModel,
    ks: &[usize],
    iters: usize,
    seed: u64,
    top: usize,
) -> String {
    let dim = model.dim();
    let vocab = &model.vocab()[..model.vocab().len().min(top)];
    let mut data = Vec::with_capacity(vocab.len() * dim);
    for w in vocab {
        let mut v = model.embed_word(w);
        l2_normalize_in_place(&mut v);
        data.extend(v);
    }
    let ids: Vec<Vec<u32>> = ks
        .iter()
        .map(|&k| spherical_kmeans(&data, dim, k, iters, seed))
        .collect();
    let mut out = String::from("#k");
    for k in ks {
        out.push('\t');
        out.push_str(&k.to_string());
    }
    out.push('\n');
    for (i, w) in vocab.iter().enumerate() {
        if w.contains(['\t', '\n']) {
            continue;
        }
        out.push_str(w);
        for col in &ids {
            out.push('\t');
            out.push_str(&col.get(i).copied().unwrap_or(0).to_string());
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separates_two_directions() {
        let mut data = Vec::new();
        for i in 0..20 {
            let e = i as f32 * 0.01;
            if i % 2 == 0 {
                data.extend([1.0, e]);
            } else {
                data.extend([e, 1.0]);
            }
        }
        for v in data.chunks_exact_mut(2) {
            l2_normalize_in_place(v);
        }
        let a = spherical_kmeans(&data, 2, 2, 20, 7);
        for i in (0..20).step_by(2) {
            assert_eq!(a[i], a[0]);
            assert_ne!(a[i + 1], a[0]);
        }
        assert!(spherical_kmeans(&[], 2, 3, 5, 1).is_empty());
    }

    #[test]
    fn cluster_table_lists_vocab() {
        let model = ThaiEmbedModel::default_thai();
        let tsv = cluster_table(&model, &[4, 8], 10, 1);
        let mut lines = tsv.lines();
        assert_eq!(lines.next(), Some("#k\t4\t8"));
        let rows: Vec<&str> = lines.collect();
        assert_eq!(rows.len(), model.vocab().len());
        assert!(rows.iter().all(|r| r.split('\t').count() == 3));
    }
}
