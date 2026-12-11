# Convert a thai-embed .temb model into a sentence-transformers StaticEmbedding model.
# Each vocab word gets its final weighted vector  w_i = idf_i * normalize(E_i + sum of its char n-gram buckets);
# text vector = mean of token vectors (same direction as the weighted sum thai-embed computes).
# Words are found with a Hugging Face Unigram tokenizer over the same vocabulary (scores = log frequency),
# single characters are a low-score fallback whose vectors come from their n-gram buckets (OOV weight 1.5).
import sys, struct, math, numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers
TEMB, COUNTS, CHARS, OUT = sys.argv[1:5]
CHAR_MIN = 5
f = open(TEMB, "rb"); assert f.read(4) == b"TEMB"
ver, dt, D, NB, mn, mx, V = struct.unpack("<BBIIBBI", f.read(16)); assert dt == 0
vocab, idf = [], []
for _ in range(V):
    L = struct.unpack("<H", f.read(2))[0]; vocab.append(f.read(L).decode()); idf.append(struct.unpack("<f", f.read(4))[0])
off = f.tell(); f.close()
rows = np.memmap(TEMB, dtype=np.float32, mode="r", offset=off, shape=(V + NB, D))
FNV_OFF, FNV_PRIME, M64 = 0xCBF29CE484222325, 0x100000001B3, (1 << 64) - 1
def fnv(b):
    h = FNV_OFF
    for x in b: h ^= x; h = (h * FNV_PRIME) & M64
    return h
def buckets(w):
    p = "<" + w + ">"; n = len(p); out = [fnv(p.encode()) % NB]
    for s in range(n):
        for e in range(s + mn, min(s + mx, n) + 1):
            g = p[s:e]
            if len(g) != n: out.append(fnv(g.encode()) % NB)
    return out
def vec(w, i=None):
    v = np.array(rows[V + np.array(buckets(w))].sum(0), dtype=np.float64)
    if i is not None: v += rows[i]
    v /= max(np.linalg.norm(v), 1e-12)
    return (v * (idf[i] if i is not None else 1.5)).astype(np.float32)
cnt = {}
for l in open(COUNTS, encoding="utf-8"):
    w, k = l.rstrip("\n").split("\t"); cnt[w] = int(k)
wid = {w: i for i, w in enumerate(vocab)}
chars = [l.rstrip("\n").split("\t") for l in open(CHARS, encoding="utf-8")]
chars = [c for c, k in chars if int(k) >= CHAR_MIN and c.strip() and c not in wid]
total = sum(cnt.get(w, 1) for w in vocab)
toks = [("[UNK]", -100.0)]
toks += [(w, math.log(cnt.get(w, 1) / total)) for w in vocab]
cmin = min(s for _, s in toks[1:])
toks += [(c, cmin - 10.0) for c in chars]
print("vocab", V, "fallback chars", len(chars), "dim", D, flush=True)
E = np.zeros((len(toks), D), dtype=np.float32)
for i in range(V):
    E[1 + i] = vec(vocab[i], i)
    if i % 100000 == 0: print("vec", i, flush=True)
for j, c in enumerate(chars): E[1 + V + j] = vec(c)
tok = Tokenizer(models.Unigram(toks, unk_id=0, byte_fallback=False))
tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
from sentence_transformers import SentenceTransformer
from sentence_transformers.models import StaticEmbedding, Normalize
st = StaticEmbedding(tok, embedding_weights=E)
model = SentenceTransformer(modules=[st, Normalize()])
model.save(OUT)
print("saved", OUT)
print(tok.encode("ผมชอบกินข้าวผัดกะเพราที่ร้านข้างบ้าน 2024 Bangkok").tokens)
