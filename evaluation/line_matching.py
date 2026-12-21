"""Cross-lingual line matching (mAP, R@1/5/10).

Input: JSON-lines test file of aligned pairs {"src": Korean line, "tgt": English line}.
Each Korean line retrieves among all English lines; lines with identical text count as correct.

    python -m evaluation.line_matching --test test.jsonl
"""
import argparse
import json
import re
import unicodedata

import numpy as np
import torch

from singability.singenc import encode_lines, load_model


def key(t):
    t = unicodedata.normalize("NFKC", t).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", t)).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/singenc.pt"); ap.add_argument("--test", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [json.loads(l) for l in open(a.test, encoding="utf-8") if l.strip()]
    # unique query / gallery lines with multi-answer relevance
    q_keys, g_keys = sorted({key(r["src"]) for r in rows}), sorted({key(r["tgt"]) for r in rows})
    q_txt = {key(r["src"]): r["src"] for r in rows}; g_txt = {key(r["tgt"]): r["tgt"] for r in rows}
    qi, gi = {k: i for i, k in enumerate(q_keys)}, {k: i for i, k in enumerate(g_keys)}
    R = np.zeros((len(q_keys), len(g_keys)), bool)
    for r in rows:
        R[qi[key(r["src"])], gi[key(r["tgt"])]] = True
    model, stoi = load_model(a.ckpt, dev)
    S = (encode_lines(model, stoi, [q_txt[k] for k in q_keys], dev) @
         encode_lines(model, stoi, [g_txt[k] for k in g_keys], dev).T).numpy()
    ap_, r1, r5, r10 = [], [], [], []
    for i in range(len(S)):
        rel = np.flatnonzero(R[i]); s = S[i]
        ranks = np.sort([(s > s[r]).sum() + 1 + 0.5 * ((s == s[r]) & ~R[i]).sum() for r in rel])
        ap_.append(np.mean([(k + 1) / ranks[k] for k in range(len(ranks))]))
        r1.append(ranks[0] <= 1); r5.append(ranks[0] <= 5); r10.append(ranks[0] <= 10)
    print(f"mAP {np.mean(ap_):.4f}  R@1 {np.mean(r1):.4f}  R@5 {np.mean(r5):.4f}  R@10 {np.mean(r10):.4f}")


if __name__ == "__main__":
    main()
