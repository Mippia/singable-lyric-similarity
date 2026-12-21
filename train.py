"""Train SingEnc on aligned singable translation pairs.

Data: JSON-lines files, one aligned pair per line: {"src": "<Korean line>", "tgt": "<English line>"}.
Phonemes: g2pk (Korean) and g2p_en (English), mapped to IPA.

    python train.py --train train.jsonl --dev dev.jsonl --out checkpoints/singenc.pt

Recipe: frozen E5 semantic vectors, trainable phoneme encoder, symmetric
InfoNCE (src->tgt and tgt->src) with in-batch negatives plus mined hard negatives (3 semantically
closest lines, 3 semantically close lines whose syllable count differs by >= 3), tau = 0.05,
batch 128, AdamW (5e-4 head / 1e-4 phoneme encoder), up to 20 epochs, selection by dev MRR.
"""
import argparse
import json
import os
import re
import unicodedata

import numpy as np
import torch
import torch.nn.functional as F

from singability.singenc import SingEnc, embed_e5, load_vocab, pack, to_ipa


def read_pairs(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return [r["src"] for r in rows], [r["tgt"] for r in rows]


def norm_text(t):
    t = unicodedata.normalize("NFKC", t).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", t)).strip()


def featurize(src, tgt, stoi, dev):
    ips, ipt = to_ipa(src, "ko"), to_ipa(tgt, "en")          # source side is Korean, target side English
    keep = [i for i in range(len(src)) if ips[i] and ipt[i]]          # drop lines with no phonemes (e.g. "...")
    src, tgt = [src[i] for i in keep], [tgt[i] for i in keep]
    ips, ipt = [ips[i] for i in keep], [ipt[i] for i in keep]
    return dict(sq=embed_e5(src, "query: ", dev), tg=embed_e5(tgt, "passage: ", dev),     # src -> tgt
                tq=embed_e5(tgt, "query: ", dev), sg=embed_e5(src, "passage: ", dev),     # tgt -> src
                ps=pack(ips, stoi), pt=pack(ipt, stoi),
                ks=np.array([hash(norm_text(t)) for t in src]), kt=np.array([hash(norm_text(t)) for t in tgt]))


def mine(Q, G, kq, kg, syl_q, syl_g, n_sem=32, n_pros=16, min_dsyl=3):
    """Hard negatives from the frozen semantic space: semantically closest wrong lines (HS) and
    semantically close wrong lines with a syllable mismatch (HP)."""
    n = len(Q); HS = np.zeros((n, n_sem), np.int64); HP = np.zeros((n, n_pros), np.int64)
    for i0 in range(0, n, 1024):
        s = Q[i0:i0 + 1024] @ G.T
        for r in range(s.shape[0]):
            i = i0 + r
            s[r, (kq == kq[i]) | (kg == kg[i])] = -9
        top = s.topk(64, 1).indices.numpy()
        for r in range(top.shape[0]):
            i = i0 + r
            HS[i] = top[r, :n_sem]
            pros = [j for j in top[r] if abs(int(syl_q[i]) - int(syl_g[j])) >= min_dsyl] or list(top[r, :n_pros])
            HP[i] = (pros * n_pros)[:n_pros]
    return HS, HP


@torch.no_grad()
def dev_mrr(model, d):
    """src -> tgt retrieval over all dev lines; lines with identical text count as correct."""
    S = (model.encode(d["sq"], d["ps"], "query") @ model.encode(d["tg"], d["pt"], "gallery").T).numpy()
    rr = []
    for i in range(len(S)):
        ok = d["kt"] == d["kt"][i]
        rr.append(1.0 / (1 + (S[i, ~ok] > S[i, ok].max()).sum()))
    model.train()
    return float(np.mean(rr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--dev", required=True)
    ap.add_argument("--out", default="checkpoints/singenc.pt")
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--lr_phon", type=float, default=1e-4)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--n_sem", type=int, default=3); ap.add_argument("--n_pros", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    vocab, stoi = load_vocab()
    tr = featurize(*read_pairs(a.train), stoi, dev); va = featurize(*read_pairs(a.dev), stoi, dev)
    n = len(tr["sq"])
    HS_A, HP_A = mine(tr["sq"], tr["tg"], tr["ks"], tr["kt"], tr["ps"][2], tr["pt"][2])
    HS_B, HP_B = mine(tr["tq"], tr["sg"], tr["kt"], tr["ks"], tr["pt"][2], tr["ps"][2])

    model = SingEnc(len(vocab), tr["sq"].shape[1])
    fu = model.fuse
    # ---- calibration: block weights proportional to target / std of each block's similarities
    with torch.no_grad():
        RQ = torch.cat([model.phon(tr["ps"][0][i:i + 2048], tr["ps"][1][i:i + 2048]) for i in range(0, n, 2048)])
        RG = torch.cat([model.phon(tr["pt"][0][i:i + 2048], tr["pt"][1][i:i + 2048]) for i in range(0, n, 2048)])
        i = torch.arange(min(2048, n))
        a_, b_, c_ = fu.blocks(tr["sq"][i], RQ[i], tr["ps"][2][i]); ag, bg, cg = fu.blocks(tr["tg"][i], RG[i], tr["pt"][2][i])
        stds = torch.tensor([(a_ @ ag.T).std(), (b_ @ bg.T).std(), (c_ @ cg.T).std()]).clamp(min=1e-6)
        w = torch.tensor([1.0, 0.5, 0.5]) / stds
        fu.logit_w.copy_(torch.log(w / w.sum()))
    model = model.to(dev)
    # ---- gate pre-training towards per-query inverse spread of each block's similarities
    with torch.no_grad():
        sub = torch.from_numpy(rng.choice(n, min(8192, n), replace=False))
        smp = torch.from_numpy(rng.choice(n, min(4096, n), replace=False))
        a_, b_, c_ = fu.blocks(tr["sq"][sub].to(dev), RQ[sub].to(dev), tr["ps"][2][sub].to(dev))
        ag, bg, cg = fu.blocks(tr["tg"][smp].to(dev), RG[smp].to(dev), tr["pt"][2][smp].to(dev))
        sd = torch.stack([(a_ @ ag.T).std(1), (b_ @ bg.T).std(1), (c_ @ cg.T).std(1)], 1).clamp(min=1e-6)
        tgt = (torch.tensor([1.0, 0.5, 0.5], device=dev) / sd) ** 2
        tgt = torch.log(tgt / tgt.sum(1, keepdim=True)); feat = torch.cat([a_, b_, c_], -1)
    gopt = torch.optim.AdamW(fu.gate.parameters(), lr=3e-4)
    for _ in range(400):
        gl = F.mse_loss(torch.log_softmax(fu.logit_w.unsqueeze(0) + fu.gate(feat), -1), tgt)
        gopt.zero_grad(); gl.backward(); gopt.step()
    fu.logit_w.grad = None

    G = lambda t: t.to(dev)  # noqa: E731
    SQ, TG, TQ, SG = G(tr["sq"]), G(tr["tg"]), G(tr["tq"]), G(tr["sg"])
    PS, PT = tuple(G(x) for x in tr["ps"]), tuple(G(x) for x in tr["pt"])
    KS, KT = torch.from_numpy(tr["ks"]).to(dev), torch.from_numpy(tr["kt"]).to(dev)
    phon_ids = {id(p) for p in model.phon.parameters()}
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in phon_ids], "lr": a.lr},
                             {"params": model.phon.parameters(), "lr": a.lr_phon}], weight_decay=0.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr, a.lr_phon], total_steps=a.epochs * max(1, n // a.batch), pct_start=0.1)

    def direction(idx, Q, Gs, PQ, PG, HS, HP, kq, kg):
        hard = np.concatenate([rng.choice(HS[i], a.n_sem, replace=False) for i in idx] +
                              [rng.choice(HP[i], a.n_pros, replace=False) for i in idx])
        gidx = np.concatenate([idx, np.setdiff1d(np.unique(hard), idx)])
        qi, gj = torch.from_numpy(idx).to(dev), torch.from_numpy(gidx).to(dev)
        q = model(Q[qi], tuple(x[qi] for x in PQ), "query")
        g = model(Gs[gj], tuple(x[gj] for x in PG), "gallery")
        logits = q @ g.T / a.temp
        fn = (kq[qi].unsqueeze(1) == kq[gj].unsqueeze(0)) | (kg[qi].unsqueeze(1) == kg[gj].unsqueeze(0))
        fn[torch.arange(len(idx)), torch.arange(len(idx))] = False     # same text in another row is not a negative
        return F.cross_entropy(logits.masked_fill(fn, float("-inf")), torch.arange(len(idx), device=dev))

    best = (dev_mrr(model, va), {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0)
    print(f"ep 0 dev MRR {best[0]:.4f}", flush=True)
    for ep in range(1, a.epochs + 1):
        perm = rng.permutation(n)
        for s in range(0, n - a.batch + 1, a.batch):
            idx = perm[s:s + a.batch]
            loss = 0.5 * (direction(idx, SQ, TG, PS, PT, HS_A, HP_A, KS, KT) +
                          direction(idx, TQ, SG, PT, PS, HS_B, HP_B, KT, KS))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()
        m = dev_mrr(model, va); print(f"ep {ep} loss {loss.item():.4f} dev MRR {m:.4f}", flush=True)
        if m > best[0]:
            best = (m, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(dict(model=best[1], dim=256, sem_dim=tr["sq"].shape[1], dev_mrr=best[0], epoch=best[2]), a.out)
    print(f"saved {a.out} (epoch {best[2]}, dev MRR {best[0]:.4f})")


if __name__ == "__main__":
    main()
