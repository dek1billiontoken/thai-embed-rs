# Static Thai embedding in the exact form thai-embed-rs computes:
#   word = normalize(E[word] + sum of FNV char 2-4-gram buckets of "<word>")
#   text = normalize(sum softplus(a_w) * word), OOV weight 1.5
# Trained jointly on (1) distillation to teacher vectors of corpus texts (cosine + in-batch InfoNCE)
# and (2) contrastive query->document pairs with in-batch and hard negatives (MNRL).
import os, sys, math, time, collections, struct, numpy as np, torch, torch.nn.functional as F
TOK, TEA, PTOK, PIDX, OUT = sys.argv[1:6]
E_ = os.environ.get
DIM = int(E_("DIM", "512")); V = int(E_("VOCAB", "500000")); MINF = int(E_("MINF", "3")); MINT = int(E_("MINT", "2"))
LOGB = int(E_("LOGB", "17")); MIN_N, MAX_N = 2, 4; STEPS = int(E_("STEPS", "6000")); MAXTOK = int(E_("MAXTOK", "512"))
BS = int(E_("BS", "2048")); PB = int(E_("PB", "1024")); LR = float(E_("LR", "0.02")); TAU = float(E_("TAU", "0.05"))
PTAU = float(E_("PTAU", "0.03")); NCE = float(E_("NCE", "1.0")); PW = float(E_("PW", "1.0")); DW = float(E_("DW", "1.0"))
OOV_W = 1.5; dev = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time()
FNV_OFF, FNV_PRIME, M64 = 0xCBF29CE484222325, 0x100000001B3, (1 << 64) - 1
def fnv(b):
    h = FNV_OFF
    for x in b: h ^= x; h = (h * FNV_PRIME) & M64
    return h
mask = (1 << LOGB) - 1
def buckets(w):
    p = "<" + w + ">"; n = len(p); out = [fnv(p.encode()) & mask]
    for s in range(n):
        for e in range(s + MIN_N, min(s + MAX_N, n) + 1):
            g = p[s:e]
            if len(g) != n: out.append(fnv(g.encode()) & mask)
    return out
def log(*a): print(f"[{time.time()-t0:.0f}s]", *a, flush=True)
# pass 1: counts over both token files (streaming)
cnt = collections.Counter()
for fn in (TOK, PTOK):
    for l in open(fn, encoding="utf-8"): cnt.update(l.split()[:MAXTOK])
types = [w for w, c in cnt.items() if c >= MINT]; tid = {w: i for i, w in enumerate(types)}
vocab_set = [w for w, c in cnt.most_common(V) if c >= MINF]
wid = {w: i for i, w in enumerate(vocab_set)}
log("types", len(cnt), "kept", len(types), "vocab", len(vocab_set)); del cnt
# pass 2: flat int32 token ids + offsets
def load(fn):
    ids, off = [], [0]
    for l in open(fn, encoding="utf-8"):
        x = [tid[w] for w in l.split()[:MAXTOK] if w in tid]
        ids.append(np.asarray(x, dtype=np.int32)); off.append(off[-1] + len(x))
    return torch.from_numpy(np.concatenate(ids)), torch.tensor(off, dtype=torch.long)
cflat, coff = load(TOK); pflat, poff = load(PTOK)
log("corpus tokens", len(cflat), "pair-text tokens", len(pflat))
type_w = torch.tensor([wid.get(w, -1) for w in types], dtype=torch.long)
bl = [buckets(w) for w in types]
b_len = torch.tensor([len(x) for x in bl], dtype=torch.long)
b_off = torch.cumsum(b_len, 0) - b_len
b_flat = torch.tensor([b for x in bl for b in x], dtype=torch.long); del bl
log("buckets", len(b_flat))
T = np.load(TEA, mmap_mode="r"); assert T.shape[0] == len(coff) - 1, (T.shape, len(coff))
NC = T.shape[0]
pairs = [list(map(int, l.split())) for l in open(PIDX)]
NP = len(pairs); log("corpus", NC, "pairs", NP)
E = torch.nn.Embedding(len(vocab_set), DIM).to(dev); B = torch.nn.EmbeddingBag(1 << LOGB, DIM, mode="sum").to(dev)
torch.nn.init.normal_(E.weight, std=0.1); torch.nn.init.zeros_(B.weight)
a = torch.nn.Parameter(torch.full((len(vocab_set),), math.log(math.e ** 1.5 - 1), device=dev))
type_w_d, b_flat_d, b_off_d, b_len_d = type_w.to(dev), b_flat.to(dev), b_off.to(dev), b_len.to(dev)
opt = torch.optim.Adam([E.weight, B.weight, a], lr=LR)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS, pct_start=0.05)
def gather(flat, off, idx):
    toks = [flat[off[i]:off[i + 1]] for i in idx]
    lens = torch.tensor([len(x) for x in toks]); return torch.cat(toks).long(), lens
def encode(flat, off, idx):
    f, lens = gather(flat, off, idx); f = f.to(dev)
    if len(f) == 0: return torch.zeros(len(idx), DIM, device=dev)
    uniq, inv = torch.unique(f, return_inverse=True)
    w = type_w_d[uniq]; m = w >= 0
    u = torch.zeros(len(uniq), DIM, device=dev); u[m] = E(w[m])
    offs = b_off_d[uniq]; ln = b_len_d[uniq]
    ar = torch.repeat_interleave(torch.arange(len(uniq), device=dev), ln)
    pos = torch.arange(int(ln.sum()), device=dev) - torch.repeat_interleave(torch.cumsum(ln, 0) - ln, ln)
    u = u + B(b_flat_d[offs[ar] + pos], torch.cumsum(ln, 0) - ln)
    v = F.normalize(u, dim=-1)
    wt = torch.full((len(uniq),), OOV_W, device=dev); wt[m] = F.softplus(a[w[m]])
    ti = torch.repeat_interleave(torch.arange(len(idx), device=dev), lens.to(dev))
    s = torch.zeros(len(idx), DIM, device=dev).index_add_(0, ti, (v * wt[:, None])[inv])
    return F.normalize(s, dim=-1)
g = torch.Generator().manual_seed(0)
HOLD = int(E_("HOLD", "5000"))
cperm = torch.randperm(NC, generator=g); chold, ctrain = cperm[:HOLD], cperm[HOLD:]
pperm = torch.randperm(NP, generator=g); phold, ptrain = pperm[:HOLD], pperm[HOLD:]
def tea(idx): return F.normalize(torch.from_numpy(T[np.sort(idx)][np.argsort(np.argsort(idx))][:, :DIM].astype(np.float32)), dim=-1).to(dev)
def evaluate():
    with torch.no_grad():
        ix = chold.numpy(); s = encode(cflat, coff, ix.tolist()); t = tea(ix)
        cos = (s * t).sum(-1).mean().item(); r1 = ((s @ t.T).argmax(1) == torch.arange(len(ix), device=dev)).float().mean().item()
        P = [pairs[i] for i in phold.tolist()]
        q = encode(pflat, poff, [p[0] for p in P]); d = encode(pflat, poff, [p[1] for p in P])
        pr1 = ((q @ d.T).argmax(1) == torch.arange(len(P), device=dev)).float().mean().item()
    return f"distill cos {cos:.4f} r1 {r1:.4f} | pairs r1 {pr1:.4f}"
log("init", evaluate())
ci = cj = 0
for step in range(1, STEPS + 1):
    loss = torch.zeros((), device=dev)
    if DW > 0:
        if ci + BS > len(ctrain): ctrain = ctrain[torch.randperm(len(ctrain))]; ci = 0
        ix = ctrain[ci:ci + BS].numpy(); ci += BS
        s = encode(cflat, coff, ix.tolist()); t = tea(ix)
        l = (1 - (s * t).sum(-1)).mean()
        if NCE > 0:
            lg = s @ t.T / TAU; lab = torch.arange(len(ix), device=dev)
            l = l + NCE * 0.5 * (F.cross_entropy(lg, lab) + F.cross_entropy(lg.T, lab))
        loss = loss + DW * l
    if PW > 0:
        if cj + PB > len(ptrain): ptrain = ptrain[torch.randperm(len(ptrain))]; cj = 0
        P = [pairs[i] for i in ptrain[cj:cj + PB].tolist()]; cj += PB
        negs = [n for p in P for n in p[2:]]
        q = encode(pflat, poff, [p[0] for p in P]); d = encode(pflat, poff, [p[1] for p in P] + negs)
        lab = torch.arange(len(P), device=dev)
        lg = q @ d.T / PTAU
        l = F.cross_entropy(lg, lab) + 0.5 * F.cross_entropy(lg[:, :len(P)].T, lab)
        loss = loss + PW * l
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    if step % 200 == 0: log(f"step {step}/{STEPS} loss {loss.item():.4f}")
    if step % 1500 == 0 or step == STEPS: log("eval", evaluate())
idf = F.softplus(a).detach().cpu().numpy()
rows = np.vstack([E.weight.detach().cpu().numpy(), B.weight.detach().cpu().numpy()]).astype(np.float32)
with open(OUT, "wb") as f:
    f.write(b"TEMB"); f.write(struct.pack("<BBIIBBI", 1, 0, DIM, 1 << LOGB, MIN_N, MAX_N, len(vocab_set)))
    for w, x in zip(vocab_set, idf):
        wb = w.encode(); f.write(struct.pack("<H", len(wb))); f.write(wb); f.write(struct.pack("<f", float(x)))
    f.write(rows.tobytes())
log("saved", OUT, os.path.getsize(OUT))
