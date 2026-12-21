"""Lyric-based cover song identification (mAP, MR1) with line-level Chamfer aggregation.

Input: a JSON file with a list of songs {"id": ..., "work": ..., "lines": [...]}; songs with the
same "work" are covers of each other. Optional "query" / "gallery" flags (true/false) select the
query and gallery songs (e.g. K-pop: English songs query the Korean songs; Covers80: list 1 queries
list 2); by default every song is both (the query itself is excluded). Songs with no lyric lines (e.g. instrumental tracks) stay in the gallery with score 0.

    python -m evaluation.cover_song --songs songs.json
"""
import argparse
import json

import numpy as np
import torch

from singability.singenc import chamfer, encode_lines, load_model


def evaluate(songs, model, stoi, dev):
    """-> (number of queries, mAP, MR1)"""
    lines = [l for s in songs for l in s["lines"]]
    E = encode_lines(model, stoi, lines, dev) if lines else torch.zeros(0, 1)
    emb, k = [], 0
    for s in songs:
        emb.append(E[k:k + len(s["lines"])]); k += len(s["lines"])
    queries = [i for i, s in enumerate(songs) if s["lines"] and s.get("query", True)]
    works = [s["work"] for s in songs]
    gallery = [j for j, s in enumerate(songs) if s.get("gallery", True)]
    aps, mr1 = [], []
    for i in queries:
        cand = [j for j in gallery if j != i]
        sc = np.array([float(chamfer(emb[i], emb[j])) if len(emb[j]) else 0.0 for j in cand])
        rel = np.array([works[cand[t]] == works[i] for t in np.argsort(-sc, kind="stable")])
        hits = np.flatnonzero(rel)
        if len(hits):
            aps.append(np.mean((np.arange(len(hits)) + 1) / (hits + 1))); mr1.append(hits[0] + 1)
    return len(aps), np.mean(aps), np.mean(mr1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/singenc.pt"); ap.add_argument("--songs", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, stoi = load_model(a.ckpt, dev)
    n, m, r = evaluate(json.load(open(a.songs, encoding="utf-8")), model, stoi, dev)
    print(f"queries {n}  mAP {m:.4f}  MR1 {r:.2f}")


if __name__ == "__main__":
    main()
