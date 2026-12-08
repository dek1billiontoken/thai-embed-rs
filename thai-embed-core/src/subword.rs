//! UTF-8 safe Thai character n-gram extractor and FNV-1a 64-bit subword hashing.

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

/// Computes a 64-bit FNV-1a hash of a byte slice.
#[inline]
#[must_use]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Computes a bucket index in `0..bucket_count` (`bucket_count` must be a power of two).
#[inline]
#[must_use]
pub fn hash_to_bucket(bytes: &[u8], bucket_mask: usize) -> usize {
    (fnv1a_64(bytes) as usize) & bucket_mask
}

/// Extracts UTF-8 character n-gram bucket indices (FastText-style `<word>` with `min_n..=max_n`)
/// into `out` without allocating per-ngram `String`s.
pub fn extract_subword_buckets(
    word: &str,
    min_n: usize,
    max_n: usize,
    bucket_mask: usize,
    out: &mut Vec<usize>,
) {
    out.clear();
    if word.is_empty() {
        return;
    }

    // Wrap with boundary markers `<` and `>` like FastText so prefixes/suffixes are distinct.
    let mut padded = String::with_capacity(word.len() + 2);
    padded.push('<');
    padded.push_str(word);
    padded.push('>');

    // Collect UTF-8 char byte boundaries once: O(len)
    let mut bounds: Vec<usize> = padded.char_indices().map(|(idx, _)| idx).collect();
    bounds.push(padded.len());

    let char_len = bounds.len().saturating_sub(1);
    let min_n = min_n.max(1);
    let max_n = max_n.max(min_n);

    // Always include the full wrapped word hash
    out.push(hash_to_bucket(padded.as_bytes(), bucket_mask));

    for start in 0..char_len {
        let max_end = (start + max_n).min(char_len);
        for end in (start + min_n)..=max_end {
            if let (Some(&b_start), Some(&b_end)) = (bounds.get(start), bounds.get(end)) {
                if let Some(gram) = padded.get(b_start..b_end) {
                    if gram.len() != padded.len() {
                        out.push(hash_to_bucket(gram.as_bytes(), bucket_mask));
                    }
                }
            }
        }
    }
}

/// Computes a stable bucket index for a single Thai/Unicode character (for character embeddings).
#[inline]
#[must_use]
pub fn char_bucket(ch: char, bucket_mask: usize) -> usize {
    let mut buf = [0u8; 4];
    let encoded = ch.encode_utf8(&mut buf);
    let mut h = FNV_OFFSET ^ 0x43; // distinct namespace for single chars
    for &b in encoded.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    (h as usize) & bucket_mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_utf8_safe_thai_subwords() {
        let mask = (1 << 14) - 1;
        let mut buckets = Vec::new();
        extract_subword_buckets("ภาษาไทย", 2, 4, mask, &mut buckets);
        // <ภาษาไทย> has 9 chars: full word + 8 bigrams + 7 trigrams + 6 4-grams = 22
        assert_eq!(buckets.len(), 22);
        assert!(buckets.iter().all(|&b| b <= mask));
    }

    #[test]
    fn empty_word_yields_no_buckets() {
        let mut buckets = Vec::new();
        extract_subword_buckets("", 2, 4, 1023, &mut buckets);
        assert!(buckets.is_empty());
    }
}
