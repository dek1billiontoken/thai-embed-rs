//! Training units from raw text, for corpora without word segmentation.

/// Characters of `line`; a whitespace run becomes one `"_"` so word gaps stay visible.
#[must_use]
pub fn chars(line: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut prev_space = false;
    for c in line.chars() {
        if c.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push("_".to_string());
            }
            prev_space = true;
        } else {
            out.push(c.to_string());
            prev_space = false;
        }
    }
    if out.last().map_or(false, |s| s == "_") {
        out.pop();
    }
    out
}

/// Overlapping character `n`-grams of `line` (after [`chars`]).
#[must_use]
pub fn char_ngrams(line: &str, n: usize) -> Vec<String> {
    let cs = chars(line);
    if n <= 1 {
        return cs;
    }
    cs.windows(n).map(|w| w.concat()).collect()
}

/// Whitespace-separated tokens (text already segmented into words).
#[must_use]
pub fn words(line: &str) -> Vec<String> {
    line.split_whitespace().map(str::to_string).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units() {
        assert_eq!(
            chars("กิน  ข้าว "),
            vec!["ก", "ิ", "น", "_", "ข", "้", "า", "ว"]
        );
        assert_eq!(char_ngrams("กินข", 2), vec!["กิ", "ิน", "นข"]);
        assert_eq!(words(" ฉัน กิน  ข้าว"), vec!["ฉัน", "กิน", "ข้าว"]);
    }
}
