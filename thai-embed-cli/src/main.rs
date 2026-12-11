//! Standalone zero-dependency CLI (`thai-embed`) for training, embedding,
//! cosine similarity, semantic search, and `std::time::Instant` benchmarks.

use std::env;
use std::fs;
use std::process;
use std::time::Instant;

use thai_embed_core::{
    chunk_text, cluster_table_top, royal_to_common, units, CharViterbiSegmenter, ChunkConfig,
    ColbertIndex, FusionMode, HybridIndex, SegTrainConfig, SemanticIndex, ThaiEmbedModel,
    TrainConfig,
};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_usage() {
    println!("thai-embed v{VERSION} (Pure Rust, Zero-Dependency Thai Embedding Engine)");
    println!();
    println!("USAGE:");
    println!("  thai-embed <COMMAND> [OPTIONS]");
    println!();
    println!("COMMANDS:");
    println!("  train <corpus.txt> <out.temb> [--dim 64] [--epochs 20] [--int8] [--unit word|char|char2|char3] [--seg m.tseg]");
    println!("                                  Train FastText SGNS embeddings (word unit: whitespace-tokenized lines;");
    println!(
        "                                  --seg segments raw lines with a .tseg model first)"
    );
    println!("  cluster <model.temb> <out.tsv> <k[,k...]> [--top N]");
    println!("                                  Spherical k-means over the vocabulary: token<TAB>cluster id per k");
    println!("  embed [--model m.temb] [--json] <text>");
    println!("                                  Compute sentence embedding vector");
    println!("  embed-lines [--model m.temb] [--sif]");
    println!("                                  Embed each whitespace-tokenized stdin line; writes dim LE f32 per line");
    println!("  sim [--model m.temb] <text1> <text2>");
    println!("                                  Compute cosine similarity between two texts");
    println!("  similar [--model m.temb] <word> [top_k]");
    println!("                                  Find nearest neighbor words in vocabulary");
    println!("  train-seg <pipe_corpus.txt> <out.tseg> [--epochs 25] [--hidden 64] [--radius 3] [--char-dim 16] [--bigram-dim 16] [--char-buckets 1024] [--bigram-buckets 16384]");
    println!(
        "                                  Train Neural Character-Embedding + Viterbi segmenter"
    );
    println!("  seg [--model m.tseg] <text>     Segment raw Thai text using Character-Embedding + Viterbi");
    println!("  eval-seg <model.tseg> <test.txt> Evaluate word Precision/Recall/F1 on `|`-delimited test file");
    println!("  royal <tokenized_text>          Translate Thai Royal Vocabulary (คำราชาศัพท์) to common Thai");
    println!("  chunk [--max 500] [--overlap 100] <text>");
    println!(
        "                                  Split long Thai text into sentence-aware RAG chunks"
    );
    println!(
        "  bench                           Run std::time::Instant throughput & latency benchmark"
    );
    println!("  -V, --version                   Print version");
}

fn load_or_default(model_path: Option<&str>) -> ThaiEmbedModel {
    match model_path {
        Some(p) => match ThaiEmbedModel::load_from_file(p) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("error: failed to load model '{p}': {e}");
                process::exit(1);
            }
        },
        None => ThaiEmbedModel::default_thai(),
    }
}

fn split_tokens(text: &str) -> Vec<&str> {
    text.split_whitespace().collect()
}

/// Reads one whitespace-tokenized text per stdin line and writes each sentence
/// embedding to stdout as `dim` little-endian f32 values (`--sif` for SIF weights).
fn cmd_embed_lines(args: &[String]) {
    use std::io::{BufRead, Write};
    let mut model_path: Option<&str> = None;
    let mut sif = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                model_path = args.get(i + 1).map(String::as_str);
                i += 1;
            }
            "--sif" => sif = true,
            other => {
                eprintln!("error: unknown option '{other}'");
                process::exit(1);
            }
        }
        i += 1;
    }
    let model = load_or_default(model_path);
    let stdin = std::io::stdin();
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for line in stdin.lock().lines() {
        let line = line.unwrap_or_else(|e| {
            eprintln!("error: reading stdin: {e}");
            process::exit(3);
        });
        let toks = split_tokens(&line);
        let vec = if sif {
            model.embed_sentence_sif(&toks)
        } else {
            model.embed_sentence(&toks)
        };
        let mut buf = Vec::with_capacity(vec.len() * 4);
        for v in &vec {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        if out.write_all(&buf).is_err() {
            process::exit(3);
        }
    }
    if out.flush().is_err() {
        process::exit(3);
    }
}

fn cmd_train(args: &[String]) {
    let corpus_path = match args.first() {
        Some(p) => p,
        None => {
            print_usage();
            return;
        }
    };
    let out_path = match args.get(1) {
        Some(p) => p,
        None => {
            print_usage();
            return;
        }
    };

    let mut cfg = TrainConfig::default();
    let mut quantize_int8 = false;
    let mut unit = String::from("word");
    let mut seg_model: Option<String> = None;
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--dim" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                    cfg.dim = v;
                    i += 1;
                }
            }
            "--epochs" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                    cfg.epochs = v;
                    i += 1;
                }
            }
            "--buckets" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                    cfg.buckets = v;
                    i += 1;
                }
            }
            "--int8" => quantize_int8 = true,
            "--unit" => {
                if let Some(v) = args.get(i + 1) {
                    unit = v.clone();
                    i += 1;
                }
            }
            "--seg" => {
                if let Some(v) = args.get(i + 1) {
                    seg_model = Some(v.clone());
                    i += 1;
                }
            }
            _ => {}
        }
        i += 1;
    }

    let raw = match fs::read_to_string(corpus_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read corpus '{corpus_path}': {e}");
            process::exit(1);
        }
    };

    // Raw (unsegmented) text: segment each line with a `.tseg` model first.
    let segmented: Option<String> = seg_model.as_deref().map(|path| {
        let seg = CharViterbiSegmenter::load_from_file(path).unwrap_or_else(|e| {
            eprintln!("error: failed to load segmenter '{path}': {e}");
            process::exit(1);
        });
        let lines: Vec<&str> = raw.lines().collect();
        seg.segment_batch(&lines, 4)
            .iter()
            .map(|toks| toks.join(" "))
            .collect::<Vec<_>>()
            .join("\n")
    });
    let text = segmented.as_deref().unwrap_or(&raw);
    let split: fn(&str) -> Vec<String> = match unit.as_str() {
        "word" => units::words,
        "char" => units::chars,
        "char2" => |l| units::char_ngrams(l, 2),
        "char3" => |l| units::char_ngrams(l, 3),
        other => {
            eprintln!("error: unknown --unit '{other}' (word, char, char2, char3)");
            process::exit(1);
        }
    };
    let sentences: Vec<Vec<String>> = text.lines().map(split).filter(|s| s.len() >= 2).collect();

    let t0 = Instant::now();
    let model = ThaiEmbedModel::train(&sentences, cfg);
    let train_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    if let Err(e) = model.save_to_file(out_path, quantize_int8) {
        eprintln!("error: failed to save model '{out_path}': {e}");
        process::exit(1);
    }

    let file_bytes = fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
    println!(
        "Trained {} sentences | vocab={} | dim={} | buckets={} | {:.1} ms | saved {} ({} bytes, {})",
        sentences.len(),
        model.vocab_size(),
        model.dim(),
        model.buckets(),
        train_ms,
        out_path,
        file_bytes,
        if quantize_int8 { "int8" } else { "f32" }
    );
}

fn cmd_bench() {
    let t_train = Instant::now();
    let model = ThaiEmbedModel::default_thai();
    let train_ms = t_train.elapsed().as_secs_f64() * 1_000.0;

    let f32_bytes = model.to_bytes(false);
    let int8_bytes = model.to_bytes(true);

    let tokens = [
        "วิศวกร",
        "เขียน",
        "โปรแกรม",
        "ภาษา",
        "Rust",
        "เร็ว",
        "และ",
        "ปลอดภัย",
    ];
    let chars: Vec<char> = "ภาษาไทยบริสุทธิ์".chars().collect();

    let iters = 10_000;
    let t0 = Instant::now();
    let mut sink = 0.0f32;
    for _ in 0..iters {
        let v = model.embed_word("ภาษาไทย");
        sink += v[0];
    }
    let word_us = (t0.elapsed().as_secs_f64() * 1_000_000.0) / (iters as f64);

    let t1 = Instant::now();
    for _ in 0..iters {
        let v = model.embed_sentence(&tokens);
        sink += v[0];
    }
    let sent_us = (t1.elapsed().as_secs_f64() * 1_000_000.0) / (iters as f64);

    let t2 = Instant::now();
    for _ in 0..iters {
        let v = model.embed_char_window(&chars, 4, 2);
        sink += v[0];
    }
    let char_win_us = (t2.elapsed().as_secs_f64() * 1_000_000.0) / (iters as f64);

    let mut idx = SemanticIndex::new(model.dim());
    for i in 0..1_000 {
        if i % 3 == 0 {
            idx.add_document(&model, "tech", &["เขียน", "โปรแกรม", "Rust", "ซอฟต์แวร์"]);
        } else if i % 3 == 1 {
            idx.add_document(&model, "food", &["กิน", "ส้มตำ", "ข้าวผัด", "อร่อย"]);
        } else {
            idx.add_document(&model, "travel", &["ขึ้น", "รถไฟฟ้า", "ไป", "สนามบิน"]);
        }
    }
    let t3 = Instant::now();
    for _ in 0..1_000 {
        let hits = idx.search(&model, &["ซอฟต์แวร์", "Rust"], 5);
        sink += hits.first().map_or(0.0, |h| h.score);
    }
    let search_us = (t3.elapsed().as_secs_f64() * 1_000_000.0) / 1_000.0;

    println!(
        "=== thai-embed Benchmark (dim={}, vocab={}, buckets={}) ===",
        model.dim(),
        model.vocab_size(),
        model.buckets()
    );
    println!(
        "Starter train: {:.2} ms | Model size: f32={:.1} KB, int8={:.1} KB ({:.2}x smaller)",
        train_ms,
        f32_bytes.len() as f64 / 1024.0,
        int8_bytes.len() as f64 / 1024.0,
        f32_bytes.len() as f64 / int8_bytes.len().max(1) as f64
    );
    println!(
        "embed_word (subword)     : {:>6.2} µs/call ({:.0} words/s)",
        word_us,
        1_000_000.0 / word_us
    );
    println!(
        "embed_sentence (8 toks)  : {:>6.2} µs/call ({:.0} sents/s)",
        sent_us,
        1_000_000.0 / sent_us
    );
    println!(
        "embed_char_window (w=5)  : {:>6.2} µs/call ({:.0} windows/s)",
        char_win_us,
        1_000_000.0 / char_win_us
    );
    println!(
        "SemanticIndex (1,000 doc): {:>6.2} µs/query ({:.0} QPS)",
        search_us,
        1_000_000.0 / search_us
    );

    let mut hidx = HybridIndex::new(model.dim());
    for i in 0..1_000 {
        if i % 3 == 0 {
            hidx.add_document(
                &model,
                "tech",
                &["เขียน", "โปรแกรม", "Rust", "ซอฟต์แวร์", "ฐานข้อมูล"],
            );
        } else if i % 3 == 1 {
            hidx.add_document(&model, "food", &["กิน", "ส้มตำ", "ข้าวผัด", "อร่อย"]);
        } else {
            hidx.add_document(&model, "travel", &["ขึ้น", "รถไฟฟ้า", "ไป", "สนามบิน"]);
        }
    }
    let t_hyb = Instant::now();
    for _ in 0..1_000 {
        let hits = hidx.search(&model, &["software", "Rust"], 5, FusionMode::default());
        sink += hits.first().map_or(0.0, |h| h.score);
    }
    let hyb_us = (t_hyb.elapsed().as_secs_f64() * 1_000_000.0) / 1_000.0;
    println!(
        "HybridIndex RRF (1K doc) : {:>6.2} µs/query ({:.0} QPS)",
        hyb_us,
        1_000_000.0 / hyb_us
    );

    let mut cidx = ColbertIndex::new(model.dim());
    for i in 0..1_000 {
        if i % 3 == 0 {
            cidx.add_document(
                &model,
                "tech",
                &["เขียน", "โปรแกรม", "Rust", "ซอฟต์แวร์", "ฐานข้อมูล"],
            );
        } else if i % 3 == 1 {
            cidx.add_document(&model, "royal", &["เสวย", "พระกระยาหาร", "ที่", "พระตำหนัก"]);
        } else {
            cidx.add_document(&model, "travel", &["ขึ้น", "รถไฟฟ้า", "ไป", "สนามบิน"]);
        }
    }
    let t_col = Instant::now();
    for _ in 0..1_000 {
        let hits = cidx.search(&model, &["กิน", "อาหาร", "บ้าน"], 5, 20);
        sink += hits.first().map_or(0.0, |h| h.score);
    }
    let col_us = (t_col.elapsed().as_secs_f64() * 1_000_000.0) / 1_000.0;
    println!(
        "Colbert MaxSim (1K->20)  : {:>6.2} µs/query ({:.0} QPS)",
        col_us,
        1_000_000.0 / col_us
    );

    // 100 KB long-document chunking benchmark
    let long_para = "รัฐบาลและภาคเอกชนร่วมมือกันพัฒนาระบบประมวลผลภาษาไทยด้วยภาษา Rust อย่างรวดเร็วครับ          วิศวกรออกแบบโครงสร้างข้อมูลเพื่อรองรับเอกสารขนาดใหญ่และค้นหาแบบ Hybrid แล้ว         เสด็จพระราชดำเนินไปเสวยพระกระยาหารที่พระตำหนักและเยี่ยมประชาชนในจังหวัดเชียงใหม่ครับ
";
    let long_doc = long_para.repeat(160); // ~110 KB (~38,000+ chars)
    let t_ch = Instant::now();
    let chunks = chunk_text(&long_doc, ChunkConfig::default());
    let ch_ms = t_ch.elapsed().as_secs_f64() * 1_000.0;
    let ch_mb_s = (long_doc.len() as f64 / (1024.0 * 1024.0)) / (ch_ms / 1_000.0).max(1e-9);
    println!(
        "Long-doc chunk (~{:.0} KB) : {:.2} ms ({:.1} MB/s) -> {} chunks ({} chars)",
        long_doc.len() as f64 / 1024.0,
        ch_ms,
        ch_mb_s,
        chunks.len(),
        long_doc.chars().count()
    );

    let t_seg_train = Instant::now();
    let seg = CharViterbiSegmenter::default_thai();
    let seg_train_ms = t_seg_train.elapsed().as_secs_f64() * 1_000.0;
    let seg_sample =
        "รัฐบาลและภาคเอกชนร่วมมือกันพัฒนาระบบประมวลผลภาษาไทยด้วยRustที่ทำงานเร็วและแม่นยำ".repeat(4);
    let seg_chars = seg_sample.chars().count();
    let seg_iters = 500;
    let t_seg = Instant::now();
    let mut seg_sink = 0usize;
    for _ in 0..seg_iters {
        seg_sink += seg.segment(&seg_sample).len();
    }
    let seg_secs = t_seg.elapsed().as_secs_f64();
    let seg_chars_s = (seg_chars * seg_iters) as f64 / seg_secs;
    if seg_sink == usize::MAX || sink.is_nan() {
        println!("{seg_sink} {sink}");
    }
    let batch_lines: Vec<&str> = vec![seg_sample.as_str(); 500];
    let t_par = Instant::now();
    let par_res = seg.segment_batch(&batch_lines, 0);
    let par_secs = t_par.elapsed().as_secs_f64();
    let par_chars_s = (seg_chars * batch_lines.len()) as f64 / par_secs;
    if par_res.is_empty() {
        println!("empty");
    }
    println!(
        "CharViterbi (1 thread)   : {:.0} chars/s | train={:.1} ms | .tseg={:.1} KB",
        seg_chars_s,
        seg_train_ms,
        seg.to_bytes().len() as f64 / 1024.0
    );
    println!(
        "CharViterbi (multi-core) : {:.0} chars/s (std::thread::scope)",
        par_chars_s
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("-V" | "--version") => println!("thai-embed {VERSION}"),
        Some("-h" | "--help") | None => print_usage(),
        Some("train") => cmd_train(args.get(2..).unwrap_or(&[])),
        Some("embed") => {
            let mut model_path: Option<&str> = None;
            let mut as_json = false;
            let mut parts: Vec<&str> = Vec::new();
            let rest = args.get(2..).unwrap_or(&[]);
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--model" => {
                        model_path = rest.get(i + 1).map(String::as_str);
                        i += 1;
                    }
                    "--json" => as_json = true,
                    s => parts.push(s),
                }
                i += 1;
            }
            let model = load_or_default(model_path);
            let joined = parts.join(" ");
            let toks = split_tokens(&joined);
            let vec = model.embed_sentence(&toks);
            if as_json {
                let nums: Vec<String> = vec.iter().map(|v| format!("{v:.6}")).collect();
                println!("{{\"dim\":{},\"vector\":[{}]}}", vec.len(), nums.join(","));
            } else {
                let preview: Vec<String> = vec.iter().take(8).map(|v| format!("{v:.4}")).collect();
                println!("dim={} | preview=[{}, ...]", vec.len(), preview.join(", "));
            }
        }
        Some("embed-lines") => cmd_embed_lines(args.get(2..).unwrap_or(&[])),
        Some("sim") => {
            let mut model_path: Option<&str> = None;
            let mut texts: Vec<&str> = Vec::new();
            let rest = args.get(2..).unwrap_or(&[]);
            let mut i = 0;
            while i < rest.len() {
                if rest[i] == "--model" {
                    model_path = rest.get(i + 1).map(String::as_str);
                    i += 1;
                } else {
                    texts.push(rest[i].as_str());
                }
                i += 1;
            }
            if texts.len() < 2 {
                print_usage();
                return;
            }
            let model = load_or_default(model_path);
            let sim = model.similarity(&split_tokens(texts[0]), &split_tokens(texts[1]));
            println!("{sim:.4}");
        }
        Some("similar") => {
            let mut model_path: Option<&str> = None;
            let mut pos_args: Vec<&str> = Vec::new();
            let rest = args.get(2..).unwrap_or(&[]);
            let mut i = 0;
            while i < rest.len() {
                if rest[i] == "--model" {
                    model_path = rest.get(i + 1).map(String::as_str);
                    i += 1;
                } else {
                    pos_args.push(rest[i].as_str());
                }
                i += 1;
            }
            let word = match pos_args.first() {
                Some(&w) => w,
                None => {
                    print_usage();
                    return;
                }
            };
            let top_k = pos_args.get(1).and_then(|s| s.parse().ok()).unwrap_or(5);
            let model = load_or_default(model_path);
            for (w, score) in model.most_similar(word, top_k) {
                println!("{w:<18} {score:.4}");
            }
        }
        Some("train-seg") => {
            let rest = args.get(2..).unwrap_or(&[]);
            if let (Some(corpus_path), Some(out_path)) = (rest.first(), rest.get(1)) {
                let mut cfg = SegTrainConfig::default();
                let mut i = 2;
                while i < rest.len() {
                    let v: Option<usize> = rest.get(i + 1).and_then(|x| x.parse().ok());
                    let slot = match rest[i].as_str() {
                        "--epochs" => Some(&mut cfg.epochs),
                        "--hidden" => Some(&mut cfg.hidden_dim),
                        "--radius" => Some(&mut cfg.radius),
                        "--char-dim" => Some(&mut cfg.char_dim),
                        "--bigram-dim" => Some(&mut cfg.bigram_dim),
                        "--char-buckets" => Some(&mut cfg.char_buckets),
                        "--bigram-buckets" => Some(&mut cfg.bigram_buckets),
                        _ => None,
                    };
                    if let (Some(slot), Some(v)) = (slot, v) {
                        *slot = v;
                        i += 1;
                    }
                    i += 1;
                }
                let raw = match fs::read_to_string(corpus_path) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("error: {e}");
                        process::exit(1);
                    }
                };
                let sents: Vec<Vec<&str>> = raw
                    .lines()
                    .map(|l| l.split('|').filter(|w| !w.is_empty()).collect::<Vec<_>>())
                    .filter(|v| !v.is_empty())
                    .collect();
                let t0 = Instant::now();
                let model = CharViterbiSegmenter::train(&sents, cfg);
                let ms = t0.elapsed().as_secs_f64() * 1_000.0;
                if let Err(e) = model.save_to_file(out_path) {
                    eprintln!("error: {e}");
                    process::exit(1);
                }
                println!(
                    "Trained {} sentences in {:.1} ms -> {}",
                    sents.len(),
                    ms,
                    out_path
                );
            } else {
                print_usage();
            }
        }
        Some("seg") => {
            let rest = args.get(2..).unwrap_or(&[]);
            let mut model_path: Option<&str> = None;
            let mut parts: Vec<&str> = Vec::new();
            let mut i = 0;
            while i < rest.len() {
                if rest[i] == "--model" {
                    model_path = rest.get(i + 1).map(String::as_str);
                    i += 1;
                } else {
                    parts.push(rest[i].as_str());
                }
                i += 1;
            }
            let text = parts.join(" ");
            if text.is_empty() {
                print_usage();
                return;
            }
            let model = match model_path {
                Some(mp) => match CharViterbiSegmenter::load_from_file(mp) {
                    Ok(m) => m,
                    Err(e) => {
                        eprintln!("error: {e}");
                        process::exit(1);
                    }
                },
                None => CharViterbiSegmenter::default_thai(),
            };
            println!("{}", model.segment(&text).join(" | "));
        }
        Some("eval-seg") => {
            let rest = args.get(2..).unwrap_or(&[]);
            if let (Some(model_path), Some(test_path)) = (rest.first(), rest.get(1)) {
                let model = match CharViterbiSegmenter::load_from_file(model_path) {
                    Ok(m) => m,
                    Err(e) => {
                        eprintln!("error: {e}");
                        process::exit(1);
                    }
                };
                let raw = match fs::read_to_string(test_path) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("error: {e}");
                        process::exit(1);
                    }
                };
                let gold: Vec<Vec<&str>> = raw
                    .lines()
                    .map(|l| l.split('|').filter(|w| !w.is_empty()).collect::<Vec<_>>())
                    .filter(|v| !v.is_empty())
                    .collect();
                let m = model.evaluate(&gold);
                println!(
                    "Precision: {:.2}% | Recall: {:.2}% | Word F1: {:.2}% (TP={}/{}, Gold={})",
                    m.precision * 100.0,
                    m.recall * 100.0,
                    m.f1 * 100.0,
                    m.true_positives,
                    m.predicted_count,
                    m.gold_count
                );
            } else {
                print_usage();
            }
        }
        Some("royal") => {
            let text = args.get(2..).map(|s| s.join(" ")).unwrap_or_default();
            if text.is_empty() {
                print_usage();
            } else {
                let toks = split_tokens(&text);
                println!("{}", royal_to_common(&toks).join(" "));
            }
        }
        Some("chunk") => {
            let rest = args.get(2..).unwrap_or(&[]);
            let mut cfg = ChunkConfig::default();
            let mut parts: Vec<&str> = Vec::new();
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--max" => {
                        if let Some(v) = rest.get(i + 1).and_then(|x| x.parse().ok()) {
                            cfg.max_chars = v;
                            i += 1;
                        }
                    }
                    "--overlap" => {
                        if let Some(v) = rest.get(i + 1).and_then(|x| x.parse().ok()) {
                            cfg.overlap_chars = v;
                            i += 1;
                        }
                    }
                    s => parts.push(s),
                }
                i += 1;
            }
            let text = parts.join(" ");
            if text.is_empty() {
                print_usage();
            } else {
                for ch in chunk_text(&text, cfg) {
                    println!(
                        "[chunk {} | {}..{}] {}",
                        ch.index, ch.byte_start, ch.byte_end, ch.text
                    );
                }
            }
        }
        Some("cluster") => {
            let rest = args.get(2..).unwrap_or(&[]);
            if let (Some(m), Some(out), Some(ks)) = (rest.first(), rest.get(1), rest.get(2)) {
                let ks: Vec<usize> = ks.split(',').filter_map(|k| k.parse().ok()).collect();
                if ks.is_empty() {
                    eprintln!("error: give cluster counts like 64,512");
                    process::exit(1);
                }
                let top = rest
                    .iter()
                    .position(|a| a == "--top")
                    .and_then(|i| rest.get(i + 1))
                    .and_then(|n| n.parse().ok())
                    .unwrap_or(usize::MAX);
                let model = ThaiEmbedModel::load_from_file(m).unwrap_or_else(|e| {
                    eprintln!("error: failed to load model '{m}': {e}");
                    process::exit(1);
                });
                let t0 = Instant::now();
                if let Err(e) = fs::write(out, cluster_table_top(&model, &ks, 25, 1, top)) {
                    eprintln!("error: failed to write '{out}': {e}");
                    process::exit(1);
                }
                println!(
                    "clustered {} words into {:?} in {:.1} ms -> {out}",
                    model.vocab_size().min(top),
                    ks,
                    t0.elapsed().as_secs_f64() * 1_000.0
                );
            } else {
                print_usage();
            }
        }
        Some("bench") => cmd_bench(),
        Some(other) => {
            eprintln!("error: unknown command '{other}'");
            print_usage();
            process::exit(1);
        }
    }
}
