//! Zero-copy Thai sentence-aware sliding-window text chunker for long-document RAG.
//!
//! Splits arbitrarily long Thai/mixed-language documents into overlapping `&str` chunks
//! aligned to natural paragraph, punctuation, and Thai discourse boundaries (`std` only).

/// Configuration for [`chunk_text`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkConfig {
    /// Target maximum chunk length in Unicode scalar values (default: 500 chars).
    pub max_chars: usize,
    /// Number of overlapping characters preserved between consecutive chunks (default: 100 chars).
    pub overlap_chars: usize,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            max_chars: 500,
            overlap_chars: 100,
        }
    }
}

/// A zero-copy slice of the original document representing one RAG chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextChunk<'a> {
    /// 0-based sequential chunk index.
    pub index: usize,
    /// Inclusive UTF-8 byte start offset in the source document.
    pub byte_start: usize,
    /// Exclusive UTF-8 byte end offset in the source document.
    pub byte_end: usize,
    /// Borrowed zero-copy chunk text.
    pub text: &'a str,
}

const ENDING_PARTICLES: &[&str] = &[
    "ครับ",
    "ค่ะ",
    "คะ",
    "นะครับ",
    "นะคะ",
    "แล้ว",
    "ไหม",
    "เลย",
    "เถอะ",
    "ด้วย",
    "นะ",
];

/// Collects natural sentence/paragraph span byte ranges `(start, end)` in O(n) time.
fn collect_sentence_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start = 0usize;
    let mut iter = text.char_indices().peekable();

    while let Some((idx, ch)) = iter.next() {
        let next_idx = idx + ch.len_utf8();
        let is_break = match ch {
            '\n' | '!' | '?' | '！' | '？' => true,
            '.' => {
                let prev_digit = matches!(
                    text.get(..idx).and_then(|s| s.chars().next_back()),
                    Some(c) if c.is_ascii_digit()
                );
                let next_ws = match iter.peek() {
                    Some(&(_, nc)) => nc.is_whitespace(),
                    None => true,
                };
                !prev_digit && next_ws
            }
            ' ' | '\t' => {
                let mut ws_count = 1usize;
                while let Some(&(_, wc)) = iter.peek() {
                    if wc == ' ' || wc == '\t' {
                        ws_count += 1;
                        iter.next();
                    } else {
                        break;
                    }
                }
                let ends_particle = match text.get(start..idx) {
                    Some(seg) => {
                        let trimmed = seg.trim_end();
                        ENDING_PARTICLES.iter().any(|p| trimmed.ends_with(p))
                    }
                    None => false,
                };
                ws_count >= 2 || ends_particle
            }
            _ => false,
        };

        if is_break {
            if let Some(seg) = text.get(start..next_idx) {
                if !seg.trim().is_empty() {
                    spans.push((start, next_idx));
                }
            }
            start = next_idx;
        }
    }

    if start < text.len() {
        if let Some(seg) = text.get(start..) {
            if !seg.trim().is_empty() {
                spans.push((start, text.len()));
            }
        }
    }

    spans
}

/// Splits an oversized single span cleanly on UTF-8 character boundaries with overlap.
fn split_long_span<'a>(
    text: &'a str,
    span_start: usize,
    span_end: usize,
    max_chars: usize,
    overlap_chars: usize,
    out: &mut Vec<TextChunk<'a>>,
) {
    let slice = match text.get(span_start..span_end) {
        Some(s) => s,
        None => return,
    };
    let mut char_bounds: Vec<usize> = slice.char_indices().map(|(i, _)| span_start + i).collect();
    char_bounds.push(span_end);
    let total_chars = char_bounds.len().saturating_sub(1);
    if total_chars == 0 {
        return;
    }

    let step = max_chars.saturating_sub(overlap_chars).max(1);
    let mut c_start = 0usize;
    while c_start < total_chars {
        let c_end = (c_start + max_chars).min(total_chars);
        let b_start = char_bounds[c_start];
        let b_end = char_bounds[c_end];
        if let Some(chunk_str) = text.get(b_start..b_end).map(str::trim) {
            if !chunk_str.is_empty() {
                let idx = out.len();
                out.push(TextChunk {
                    index: idx,
                    byte_start: b_start,
                    byte_end: b_end,
                    text: chunk_str,
                });
            }
        }
        if c_end >= total_chars {
            break;
        }
        c_start += step;
    }
}

/// Splits a long Thai/mixed document into zero-copy overlapping chunks aligned to sentence boundaries.
///
/// Guarantees:
/// - O(n) linear time with zero hard context limits (handles 100 KB+ documents cleanly).
/// - Strict UTF-8 safety (never slices mid-character).
/// - Zero heap allocation for chunk strings (`&'a str` slices).
#[must_use]
pub fn chunk_text<'a>(text: &'a str, config: ChunkConfig) -> Vec<TextChunk<'a>> {
    if text.trim().is_empty() {
        return Vec::new();
    }

    let max_chars = config.max_chars.max(16);
    let overlap_chars = config.overlap_chars.min(max_chars / 2);

    let spans = collect_sentence_spans(text);
    if spans.is_empty() {
        return Vec::new();
    }

    let span_char_lens: Vec<usize> = spans
        .iter()
        .map(|&(s, e)| text.get(s..e).map_or(0, |seg| seg.chars().count()))
        .collect();

    let mut chunks: Vec<TextChunk<'a>> = Vec::new();
    let mut i = 0usize;

    while i < spans.len() {
        // Single oversized sentence without punctuation -> split safely by char window
        if span_char_lens[i] > max_chars {
            split_long_span(
                text,
                spans[i].0,
                spans[i].1,
                max_chars,
                overlap_chars,
                &mut chunks,
            );
            i += 1;
            continue;
        }

        let chunk_start = spans[i].0;
        let mut chunk_end = spans[i].1;
        let mut acc_chars = span_char_lens[i];
        let mut j = i + 1;

        while j < spans.len() && acc_chars + span_char_lens[j] <= max_chars {
            acc_chars += span_char_lens[j];
            chunk_end = spans[j].1;
            j += 1;
        }

        if let Some(chunk_str) = text.get(chunk_start..chunk_end).map(str::trim) {
            if !chunk_str.is_empty() {
                let idx = chunks.len();
                chunks.push(TextChunk {
                    index: idx,
                    byte_start: chunk_start,
                    byte_end: chunk_end,
                    text: chunk_str,
                });
            }
        }

        if j >= spans.len() {
            break;
        }

        // Rewind by `overlap_chars` along sentence boundaries for smooth RAG continuity
        if overlap_chars > 0 {
            let mut back_chars = 0usize;
            let mut next_i = j;
            while next_i > i + 1 {
                let candidate_len = span_char_lens[next_i - 1];
                if back_chars + candidate_len > overlap_chars {
                    break;
                }
                back_chars += candidate_len;
                next_i -= 1;
            }
            i = next_i;
        } else {
            i = j;
        }
    }

    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_text_produces_no_chunks() {
        assert!(chunk_text("", ChunkConfig::default()).is_empty());
        assert!(chunk_text("   \n\t ", ChunkConfig::default()).is_empty());
    }

    #[test]
    fn chunks_long_thai_document_with_sentence_overlap() {
        let doc = "สวัสดีครับ วันนี้อากาศดีมากที่กรุงเทพมหานคร  \
            วิศวกรพัฒนาซอฟต์แวร์ภาษาไทยด้วย Rust อย่างรวดเร็วครับ \
            ระบบรองรับการค้นหาแบบ Hybrid และ ColBERT MaxSim แล้ว \
            เอกสารยาวแค่ไหนก็สามารถแบ่งเป็นช่วงได้อย่างปลอดภัยครับ";

        let chunks = chunk_text(
            doc,
            ChunkConfig {
                max_chars: 110,
                overlap_chars: 35,
            },
        );
        assert!(chunks.len() >= 2);
        for c in &chunks {
            assert!(doc.is_char_boundary(c.byte_start));
            assert!(doc.is_char_boundary(c.byte_end));
            assert!(!c.text.is_empty());
        }
    }

    #[test]
    fn splits_unbroken_thai_run_safely_on_utf8_boundaries() {
        let unbroken = "ภาษาไทยบริสุทธิ์".repeat(20); // 320 chars, no spaces
        let chunks = chunk_text(
            &unbroken,
            ChunkConfig {
                max_chars: 80,
                overlap_chars: 20,
            },
        );
        assert!(chunks.len() >= 4);
        for c in &chunks {
            assert!(c.text.chars().count() <= 80);
        }
    }
}
