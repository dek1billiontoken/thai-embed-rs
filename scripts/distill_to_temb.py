#!/usr/bin/env python3
"""Offline Knowledge Distillation (Model2Vec-style) exporter -> `.temb` binary format.

Distills any Sentence-Transformers / Hugging Face encoder (e.g., BAAI/bge-m3,
intfloat/multilingual-e5-small, hotchpotch/bekko-embedding-v1-a8m) into a compact,
zero-dependency Pure Rust `.temb` model (with PCA compression + per-row int8 quantization).

Usage (real Hugging Face model):
    pip install numpy sentence-transformers
    python3 scripts/distill_to_temb.py \
        --model BAAI/bge-m3 \
        --wordlist words_th.txt \
        --out bge_m3_thai_128d.temb \
        --dim 128 --buckets 8192 --int8

Usage (offline self-test without downloading a model):
    python3 scripts/distill_to_temb.py --synthetic-test /tmp/test_distilled.temb
"""

import argparse
import math
import struct
from pathlib import Path
from typing import List, Tuple

import numpy as np

MODEL_MAGIC = b"TEMB"
MODEL_VERSION = 1
DTYPE_F32 = 0
DTYPE_INT8 = 1

FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x0100000001B3
MASK64 = 0xFFFFFFFFFFFFFFFF


def fnv1a_64(data: bytes) -> int:
    h = FNV_OFFSET
    for b in data:
        h ^= b
        h = (h * FNV_PRIME) & MASK64
    return h


def extract_subword_buckets(word: str, min_n: int, max_n: int, bucket_mask: int) -> List[int]:
    if not word:
        return []
    padded = f"<{word}>"
    out = [fnv1a_64(padded.encode("utf-8")) & bucket_mask]
    n_chars = len(padded)
    for start in range(n_chars):
        max_end = min(start + max_n, n_chars)
        for end in range(start + min_n, max_end + 1):
            gram = padded[start:end]
            if len(gram) != n_chars:
                out.append(fnv1a_64(gram.encode("utf-8")) & bucket_mask)
    return out


def pca_reduce(vecs: np.ndarray, target_dim: int) -> np.ndarray:
    """Mean-centers, removes top-1 isotropic PC (All-but-the-Top), and projects to `target_dim`."""
    vecs = vecs.astype(np.float32)
    mean = vecs.mean(axis=0, keepdims=True)
    centered = vecs - mean
    # Economy SVD
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    # Skip PC0 (All-but-the-Top) if enough dimensions remain, else keep from 0
    start_pc = 1 if vt.shape[0] > target_dim else 0
    proj = centered @ vt[start_pc : start_pc + target_dim].T
    if proj.shape[1] < target_dim:
        pad = np.zeros((proj.shape[0], target_dim - proj.shape[1]), dtype=np.float32)
        proj = np.hstack([proj, pad])
    norms = np.linalg.norm(proj, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (proj / norms).astype(np.float32)


def build_subword_table(
    words: List[str],
    word_vecs: np.ndarray,
    buckets: int,
    min_n: int,
    max_n: int,
) -> np.ndarray:
    """Distills word vectors into FastText-compatible subword hash buckets for OOV support."""
    dim = word_vecs.shape[1]
    bucket_mask = buckets - 1
    sums = np.zeros((buckets, dim), dtype=np.float32)
    counts = np.zeros(buckets, dtype=np.float32)

    for idx, word in enumerate(words):
        v = word_vecs[idx]
        for b in extract_subword_buckets(word, min_n, max_n, bucket_mask):
            sums[b] += v
            counts[b] += 1.0

    nonzero = counts > 0
    sums[nonzero] /= counts[nonzero, None]
    return sums


def write_temb(
    out_path: Path,
    words: List[str],
    idfs: List[float],
    word_vecs: np.ndarray,
    subword_vecs: np.ndarray,
    min_n: int,
    max_n: int,
    quantize_int8: bool,
) -> None:
    vocab_size, dim = word_vecs.shape
    buckets = subword_vecs.shape[0]
    dtype = DTYPE_INT8 if quantize_int8 else DTYPE_F32
    all_rows = np.vstack([word_vecs, subword_vecs]).astype(np.float32)

    with out_path.open("wb") as f:
        f.write(MODEL_MAGIC)
        f.write(struct.pack("<BBIIBB I", MODEL_VERSION, dtype, dim, buckets, min_n, max_n, vocab_size))

        for w, idf in zip(words, idfs):
            wb = w.encode("utf-8")
            f.write(struct.pack("<H", len(wb)))
            f.write(wb)
            f.write(struct.pack("<f", float(idf)))

        if quantize_int8:
            for row in all_rows:
                max_abs = float(np.max(np.abs(row)))
                scale = (max_abs / 127.0) if max_abs > 1e-12 else 1.0
                q = np.clip(np.rint(row / scale), -127, 127).astype(np.int8)
                f.write(struct.pack("<f", scale))
                f.write(q.tobytes())
        else:
            f.write(all_rows.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description="Distill Hugging Face embeddings into Pure Rust .temb format")
    ap.add_argument("--model", type=str, help="Hugging Face model name (e.g., BAAI/bge-m3)")
    ap.add_argument("--wordlist", type=str, help="Path to UTF-8 wordlist (1 word per line)")
    ap.add_argument("--out", type=str, help="Output .temb file path")
    ap.add_argument("--dim", type=int, default=128, help="Target PCA dimension (default: 128)")
    ap.add_argument("--buckets", type=int, default=8192, help="Power-of-two subword buckets (default: 8192)")
    ap.add_argument("--min-n", type=int, default=2)
    ap.add_argument("--max-n", type=int, default=4)
    ap.add_argument("--int8", action="store_true", help="Enable per-row symmetric int8 quantization (~4x smaller)")
    ap.add_argument("--synthetic-test", type=str, help="Write a synthetic .temb for offline format verification")
    args = ap.parse_args()

    if args.synthetic_test:
        rng = np.random.default_rng(42)
        words = ["วิศวกร", "Rust", "ซอฟต์แวร์", "อาหาร", "อร่อย", "เสวย", "พระกระยาหาร", "แซ่บ"]
        raw = rng.standard_normal((len(words), 64)).astype(np.float32)
        reduced = pca_reduce(raw, 32)
        buckets = 512
        sub = build_subword_table(words, reduced, buckets, 2, 4)
        idfs = [math.log((len(words) + 1.0) / 2.0) + 1.0] * len(words)
        out = Path(args.synthetic_test)
        write_temb(out, words, idfs, reduced, sub, 2, 4, quantize_int8=True)
        print(f"Synthetic .temb written: {out} ({out.stat().st_size} bytes)")
        return

    if not (args.model and args.wordlist and args.out):
        ap.error("Provide --model, --wordlist, and --out (or --synthetic-test)")

    from sentence_transformers import SentenceTransformer

    words = [
        line.strip()
        for line in Path(args.wordlist).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    words = list(dict.fromkeys(words))
    print(f"Encoding {len(words)} words with {args.model}...")
    st = SentenceTransformer(args.model)
    raw_vecs = st.encode(words, batch_size=256, show_progress_bar=True, normalize_embeddings=True)

    print(f"Applying All-but-the-Top PCA -> dim={args.dim}...")
    word_vecs = pca_reduce(np.asarray(raw_vecs), args.dim)
    buckets = 1 << (max(256, args.buckets) - 1).bit_length()
    subword_vecs = build_subword_table(words, word_vecs, buckets, args.min_n, args.max_n)

    # Zipf-based smooth IDF prior from wordlist rank
    idfs = [math.log(1.0 + (i + 10.0) / 10.0) + 1.0 for i in range(len(words))]
    out = Path(args.out)
    write_temb(out, words, idfs, word_vecs, subword_vecs, args.min_n, args.max_n, args.int8)
    print(f"Saved distilled .temb -> {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
