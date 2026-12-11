# thai-embed (Pure Rust, Zero-Dependency Thai Embeddings)

A **100% Pure Rust (`std` only)** Thai Subword, Character & Sentence Embedding Engine built with **zero external crates** — ~567 KB standalone binary, FastText-style Skip-gram Negative Sampling (SGNS) trainer, `int8` symmetric quantization (3.7× smaller `.temb` models), character-window embeddings for Thai word segmenters, and a fast L2-normalized `SemanticIndex` for Thai RAG / search.

## Features

- **Strict Zero-Dependency (`std` only):** Zero external crates in `Cargo.toml`.
- **FastText-Style Subword Embeddings:** UTF-8 safe Thai character n-grams (`2..=4`) hashed via FNV-1a 64-bit, handling Thai OOV words, compounds, and regional dialects.
- **Character-Window Embeddings (`embed_char_window`):** Ready to plug directly into character-level Thai word segmenters (e.g., to boost F1 on BEST2010 / PUD) at **~2.84M windows/sec** on 1 CPU core.
- **Fast Pure Rust SGNS Trainer:** Precomputed 1,024-entry `SigmoidTable`, unigram^0.75 negative sampling, linear LR decay, and deterministic xorshift64 PRNG.
- **Compact `.temb` Binary Format (`f32` & `int8`):** Save/load trained models with per-row symmetric `int8` quantization (~3.74× smaller with >0.99 cosine fidelity).
- **ColBERT-Style Late Interaction (`ColbertIndex` — `MaxSim` + `int8` Multi-Vector Reranker):** 2-stage Retrieve-then-Rerank (`HybridIndex` -> Top-20 `int8` token-level `MaxSim`) with local contextual window & Thai/dialect negation polarity handling (~8,484 QPS over 1,000 docs).
- **Thai Royal Vocabulary (`คำราชาศัพท์` — `royal.rs`):** Built-in sorted lexicon (`O(log m)` binary search) and automatic vector-space alignment (`เสวย ↔ กิน`, `พระกระยาหาร ↔ อาหาร`, `ทรงพระประชวร ↔ ป่วย`, `เสด็จพระราชดำเนิน ↔ เดินทาง`).
- **Hybrid Retrieval (`HybridIndex` — Dense + Sparse BM25 + RRF):** BGE-M3-inspired hybrid search fusing SIF-weighted dense cosine similarity with an inverted BM25 index via Reciprocal Rank Fusion (~7,237 QPS over 1,000 docs).
- **Cross-Lingual (Thai↔English) & Cross-Dialect Alignment (`align_pairs`) + All-but-the-Top PCA (`remove_top_pc`):** Eliminates SGNS anisotropy and aligns English (`software`, `database`) and regional Thai (`แซ่บ`, `หรอย`, `ลำ`) into the same vector space.
- **In-Memory `SemanticIndex`:** Flat row-major L2-normalized Top-K cosine similarity search (~17,021 QPS over 1,000 docs on 1 CPU core).

## Installation

```bash
# Option 1: One-line installer (Linux x86_64 / macOS ARM64, no Rust required)
curl -fsSL https://raw.githubusercontent.com/dek1billiontoken/thai-embed-rs/main/install.sh | sh

# Option 2: Install via Cargo (Any OS)
# Install standalone CLI (~567 KB)
cargo install --git https://github.com/dek1billiontoken/thai-embed thai-embed-cli
```

Or add as a Rust library dependency:
```toml
[dependencies]
thai-embed-core = { git = "https://github.com/dek1billiontoken/thai-embed" }
```

## Quick Start (CLI)

```bash
# Run unit tests & built-in benchmark
cargo test --workspace
thai-embed bench

# Train a custom Thai embedding model with int8 quantization
thai-embed train corpus_tokenized.txt model.temb --dim 64 --epochs 20 --int8

# Compute sentence embedding (JSON output)
thai-embed embed --json "วิศวกร เขียน โปรแกรม ภาษา Rust"

# Cosine similarity & nearest neighbor words
thai-embed sim "เขียน โปรแกรม Rust ซอฟต์แวร์" "นักพัฒนา โค้ด ซอฟต์แวร์"
thai-embed similar Rust 5

# Train & run Pure Rust Neural Character-Embedding + Viterbi Word Segmenter (pipe-delimited corpus)
thai-embed train-seg best2010_pipe.txt best.tseg --epochs 15
thai-embed seg --model best.tseg "เราพัฒนาระบบภาษาไทยด้วยRust"
thai-embed eval-seg best.tseg best2010_test.txt

# Translate Thai Royal Vocabulary (คำราชาศัพท์) -> Common Thai
thai-embed royal "เสด็จพระราชดำเนิน ไป เสวย พระกระยาหาร ที่ พระตำหนัก"

# Split long Thai documents into sentence-aware overlapping RAG chunks (zero-copy)
thai-embed chunk --max 500 --overlap 100 "ข้อความยาวภาษาไทย..."  
```

## Released model: thai-embed-static-512

[JonusNattapong/thai-embed-static-512](https://huggingface.co/JonusNattapong/thai-embed-static-512) is a 512-dimensional static Thai embedding. Each word has one vector, and no transformer runs at inference time. It ships in two forms:

- `thai-embed-j512.temb`, for this crate;
- a sentence-transformers `StaticEmbedding`.

Scores on `MTEB(tha, v1)` (main score ×100, same task revisions for every system):

| Model | Type | Mean, 14 tasks (no MrTidy) |
|---|---|---:|
| thai-embed-j512 (`.temb`, thai-nlp segmentation) | static | **54.4** |
| thai-embed-static-512 (sentence-transformers) | static | **54.1** |
| bekko-static-embedding-v1 | static | 51.6 |
| potion-multilingual-128M | static | 45.0 (12 tasks) |
| bekko-embedding-v1-a8m | transformer | 59.0 |

The model was trained in two parts:

- **Distillation:** student vectors learn to match [F2LLM-v2-330M](https://huggingface.co/codefuse-ai/F2LLM-v2-330M) on 0.95M Thai passages from FineWeb-2 and Wikipedia.
- **Contrastive pairs:** 1.97M Thai query–document pairs.

The script is `scripts/train_static_distill_contrastive.py`.

**It is not zero-shot.** The pairs include the **train** splits of MIRACL, Mr. TyDi, MLDR and WebFAQ, and the teacher saw MTOP and XNLI. Counting both, 9 of the 15 tasks are in-domain, so the model is 40% zero-shot. Evaluation texts were filtered out of all training data.

The leaderboard submission files (model metadata and result JSONs) are in [`mteb/`](mteb/).

## Benchmark (Release Build, 1 CPU Core, `dim=64`, `buckets=4096`)

| Operation | Latency | Throughput |
| :--- | ---: | ---: |
| `embed_char_window` (`w=5`, for word segmenters) | **0.35 µs** | **~2.84M windows/s** |
| `embed_word` (FastText subword) | **0.52 µs** | **~1.94M words/s** |
| `embed_sentence` (8 tokens, IDF-weighted) | **3.81 µs** | **~262.8K sents/s** |
| `SemanticIndex::search` (1,000 docs, Top-5) | **58.75 µs** | **~17,021 QPS** |
| `HybridIndex::search` (Dense + BM25 + RRF, 1K docs) | **138.17 µs** | **~7,237 QPS** |
| `ColbertIndex::search` (Hybrid -> Top-20 `int8` MaxSim) | **118.80 µs** | **~8,417 QPS** |
| `chunk_text` (111 KB / 41,600 chars, zero-copy) | **0.17 ms** | **~634.4 MB/s** (120 chunks) |
| `CharViterbiSegmenter` (1 thread, Polyak + Viterbi) | **~1.87 µs/char** | **~534.5K chars/s** (`.tseg` = 111.3 KB) |
| `CharViterbiSegmenter` (multi-core `std::thread::scope`) | — | **~1.07M chars/s** |
| Binary `.temb` size (`f32` vs `int8`) | — | 1,052.9 KB -> **281.5 KB (3.74× smaller)** |

## Word Segmentation Accuracy (BEST-2010)

`CharViterbiSegmenter` trained with `train-seg` (default config, 5 epochs, ~11 min on 1 core,
1.2 MB model) on BEST-2010, every 10th file held out:

| Segmenter | Word F1 |
|---|---|
| thai-embed-rs `CharViterbiSegmenter` | 93.17% (P 93.81%, R 92.54%) |
| [thai-nlp](https://github.com/dek1billiontoken/thai-nlp) learned segmenter | 96.9% |

BEST is CC BY-NC-SA 3.0, so trained models are not distributed.

## Pipeline: raw text -> segmentation -> embeddings -> clusters

```bash
thai-embed train-seg best_train.pipe seg.tseg            # or use thai-nlp (below)
thai-embed train raw.txt model.temb --seg seg.tseg --unit word
thai-embed cluster model.temb clusters.tsv 50,200
```

With thai-nlp as the segmenter (more accurate):

```bash
THAI_NLP_SEG_MODEL=seg.model thai-nlp segment < raw.txt > seg.txt
thai-embed train seg.txt model.temb --unit word
```

## License

MIT

## Offline Knowledge Distillation (BGE-M3 / Bekko -> `.temb`)

Distill a large Hugging Face Transformer into a compact `int8` `.temb` file once offline, then run with zero Python/ONNX/GPU dependencies in Pure Rust:

```bash
pip install numpy sentence-transformers
python3 scripts/distill_to_temb.py \
  --model BAAI/bge-m3 \
  --wordlist words_th.txt \
  --out bge_m3_thai_128d.temb \
  --dim 128 --buckets 8192 --int8

thai-embed embed --model bge_m3_thai_128d.temb --json "วิศวกร เขียน โปรแกรม Rust"
```
