//! Thai Royal Vocabulary (คำราชาศัพท์) sorted lexicon, normalizer, and embedding alignment pairs
//! (zero external dependencies, O(log m) binary search).

/// A single mapping from a Thai Royal Vocabulary word to its common Central Thai equivalent.
#[derive(Debug, Clone, Copy)]
pub struct RoyalEntry {
    /// Thai royal vocabulary term (คำราชาศัพท์).
    pub royal: &'static str,
    /// Common Central Thai equivalent (คำสามัญ).
    pub common: &'static str,
}

/// Strictly UTF-8 sorted table of high-frequency Thai Royal Vocabulary terms.
pub const ROYAL_LEXICON: &[RoyalEntry] = &[
    RoyalEntry {
        royal: "กราบทูล",
        common: "บอก",
    },
    RoyalEntry {
        royal: "กราบบังคมทูล",
        common: "รายงาน",
    },
    RoyalEntry {
        royal: "กริ้ว",
        common: "โกรธ",
    },
    RoyalEntry {
        royal: "ฉลองพระบาท",
        common: "รองเท้า",
    },
    RoyalEntry {
        royal: "ฉลองพระองค์",
        common: "เสื้อผ้า",
    },
    RoyalEntry {
        royal: "ฉลองพระเนตร",
        common: "แว่นตา",
    },
    RoyalEntry {
        royal: "ตรัส",
        common: "พูด",
    },
    RoyalEntry {
        royal: "ถวายบังคม",
        common: "ไหว้",
    },
    RoyalEntry {
        royal: "ทรงพระกรุณา",
        common: "เมตตา",
    },
    RoyalEntry {
        royal: "ทรงพระกันแสง",
        common: "ร้องไห้",
    },
    RoyalEntry {
        royal: "ทรงพระประชวร",
        common: "ป่วย",
    },
    RoyalEntry {
        royal: "ทรงพระสรวล",
        common: "หัวเราะ",
    },
    RoyalEntry {
        royal: "ทรงพระอักษร",
        common: "หนังสือ",
    },
    RoyalEntry {
        royal: "ทรงสดับ",
        common: "ฟัง",
    },
    RoyalEntry {
        royal: "ทอดพระเนตร",
        common: "ดู",
    },
    RoyalEntry {
        royal: "บรรทม",
        common: "นอน",
    },
    RoyalEntry {
        royal: "ประชวร",
        common: "ป่วย",
    },
    RoyalEntry {
        royal: "ประทับ",
        common: "อยู่",
    },
    RoyalEntry {
        royal: "ประพาส",
        common: "เที่ยว",
    },
    RoyalEntry {
        royal: "ประสูติ",
        common: "เกิด",
    },
    RoyalEntry {
        royal: "พระกรรณ",
        common: "หู",
    },
    RoyalEntry {
        royal: "พระกระยาหาร",
        common: "อาหาร",
    },
    RoyalEntry {
        royal: "พระชนมายุ",
        common: "อายุ",
    },
    RoyalEntry {
        royal: "พระตำหนัก",
        common: "บ้าน",
    },
    RoyalEntry {
        royal: "พระนาม",
        common: "ชื่อ",
    },
    RoyalEntry {
        royal: "พระนาสิก",
        common: "จมูก",
    },
    RoyalEntry {
        royal: "พระบรมฉายาลักษณ์",
        common: "รูปภาพ",
    },
    RoyalEntry {
        royal: "พระบรมราชโองการ",
        common: "คำสั่ง",
    },
    RoyalEntry {
        royal: "พระบรมราโชวาท",
        common: "คำสอน",
    },
    RoyalEntry {
        royal: "พระบาท",
        common: "เท้า",
    },
    RoyalEntry {
        royal: "พระบิดา",
        common: "พ่อ",
    },
    RoyalEntry {
        royal: "พระมารดา",
        common: "แม่",
    },
    RoyalEntry {
        royal: "พระราชดำรัส",
        common: "คำพูด",
    },
    RoyalEntry {
        royal: "พระราชดำริ",
        common: "ความคิด",
    },
    RoyalEntry {
        royal: "พระราชทรัพย์",
        common: "เงิน",
    },
    RoyalEntry {
        royal: "พระราชทาน",
        common: "ให้",
    },
    RoyalEntry {
        royal: "พระราชธิดา",
        common: "ลูกสาว",
    },
    RoyalEntry {
        royal: "พระราชวัง",
        common: "วัง",
    },
    RoyalEntry {
        royal: "พระราชหัตถเลขา",
        common: "จดหมาย",
    },
    RoyalEntry {
        royal: "พระราชอาคันตุกะ",
        common: "แขก",
    },
    RoyalEntry {
        royal: "พระราชโอรส",
        common: "ลูกชาย",
    },
    RoyalEntry {
        royal: "พระสุธารส",
        common: "น้ำดื่ม",
    },
    RoyalEntry {
        royal: "พระหทัย",
        common: "หัวใจ",
    },
    RoyalEntry {
        royal: "พระหัตถ์",
        common: "มือ",
    },
    RoyalEntry {
        royal: "พระเกศา",
        common: "ผม",
    },
    RoyalEntry {
        royal: "พระเนตร",
        common: "ตา",
    },
    RoyalEntry {
        royal: "พระโอษฐ์",
        common: "ปาก",
    },
    RoyalEntry {
        royal: "พระโอสถ",
        common: "ยา",
    },
    RoyalEntry {
        royal: "รถยนต์พระที่นั่ง",
        common: "รถยนต์",
    },
    RoyalEntry {
        royal: "สรงน้ำ",
        common: "อาบน้ำ",
    },
    RoyalEntry {
        royal: "สวรรคต",
        common: "เสียชีวิต",
    },
    RoyalEntry {
        royal: "เสด็จ",
        common: "ไป",
    },
    RoyalEntry {
        royal: "เสด็จพระราชดำเนิน",
        common: "เดินทาง",
    },
    RoyalEntry {
        royal: "เสด็จสวรรคต",
        common: "เสียชีวิต",
    },
    RoyalEntry {
        royal: "เสวย",
        common: "กิน",
    },
    RoyalEntry {
        royal: "โปรดเกล้า",
        common: "อนุมัติ",
    },
];

/// Looks up the common Central Thai equivalent of a Thai royal vocabulary term (`O(log m)`).
#[must_use]
pub fn lookup_royal(word: &str) -> Option<&'static str> {
    ROYAL_LEXICON
        .binary_search_by_key(&word, |e| e.royal)
        .ok()
        .and_then(|idx| ROYAL_LEXICON.get(idx))
        .map(|e| e.common)
}

/// Returns `true` if `word` is in the built-in Thai Royal Vocabulary lexicon.
#[must_use]
pub fn is_royal_vocab(word: &str) -> bool {
    lookup_royal(word).is_some()
}

/// Converts any recognized Thai royal vocabulary tokens to their common Thai equivalents.
#[must_use]
pub fn royal_to_common<S: AsRef<str>>(tokens: &[S]) -> Vec<String> {
    tokens
        .iter()
        .map(|t| {
            let w = t.as_ref();
            lookup_royal(w).unwrap_or(w).to_owned()
        })
        .collect()
}

/// Returns `(royal, common)` pairs for contrastive embedding alignment.
#[must_use]
pub fn royal_alignment_pairs() -> Vec<(&'static str, &'static str)> {
    ROYAL_LEXICON.iter().map(|e| (e.royal, e.common)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn royal_lexicon_is_strictly_sorted() {
        assert!(
            ROYAL_LEXICON.windows(2).all(|w| w[0].royal < w[1].royal),
            "ROYAL_LEXICON must be strictly sorted in UTF-8 byte order"
        );
    }

    #[test]
    fn lookup_and_convert_royal_vocab() {
        assert_eq!(lookup_royal("เสวย"), Some("กิน"));
        assert_eq!(lookup_royal("พระกระยาหาร"), Some("อาหาร"));
        assert_eq!(lookup_royal("เสด็จพระราชดำเนิน"), Some("เดินทาง"));
        assert_eq!(lookup_royal("ทรงพระประชวร"), Some("ป่วย"));
        assert!(!is_royal_vocab("โปรแกรม"));

        let converted = royal_to_common(&["เสวย", "พระกระยาหาร", "ที่", "พระตำหนัก"]);
        assert_eq!(converted, vec!["กิน", "อาหาร", "ที่", "บ้าน"]);
    }
}
