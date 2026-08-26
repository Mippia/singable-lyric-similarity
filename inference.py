#!/usr/bin/env python3
"""가사 한 줄을 주면, 같은 멜로디에 얹을 수 있는 가사를 찾아온다.

    python inference.py --query "상상한 널 안았지만" --gallery examples/en_lines.txt

점수는 하나다.
    --score singability   의미·라임·음절을 한 값으로 합친 것 (기본)
    --score semantic      의미만
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from singability import (Backbone, RhymeEncoder, count_syllables, semantic_vectors,
                         semantic_scores, singability_scores, to_ipa)


def read_gallery(path: str) -> list[str]:
    files = []
    if os.path.isdir(path):
        for root, _, names in os.walk(path):
            files += [os.path.join(root, n) for n in sorted(names) if n.endswith(".txt")]
    else:
        files = [path]
    seen, out = set(), []
    for f in files:
        for line in open(f, encoding="utf-8"):
            t = line.strip()
            if t and t not in seen:
                seen.add(t)
                out.append(t)
    return out


def main():
    ap = argparse.ArgumentParser(description="singable lyric retrieval")
    ap.add_argument("--query", required=True)
    ap.add_argument("--gallery", required=True,
                    help="a .txt file (one lyric line per row) or a directory of them")
    ap.add_argument("--score", choices=["singability", "semantic"], default="singability")
    ap.add_argument("--query-lang", default="ko")
    ap.add_argument("--gallery-lang", default="en")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    gallery = read_gallery(a.gallery)
    if not gallery:
        sys.exit("gallery is empty")
    rhyme_ckpt = os.path.join(a.ckpt_dir, "rhyme_encoder.pt")
    if a.score == "singability" and not os.path.exists(rhyme_ckpt):
        sys.exit(f"checkpoint not found: {rhyme_ckpt}\n"
                 f"-> run scripts/download_checkpoints.sh")

    bb = Backbone(a.device)
    q_sem = semantic_vectors([a.query], bb, "query: ")
    g_sem = semantic_vectors(gallery, bb, "passage: ")

    q_ph = [to_ipa(a.query, a.query_lang)]
    g_ph = [to_ipa(t, a.gallery_lang) for t in gallery]

    if a.score == "semantic":
        score = semantic_scores(q_sem, g_sem)[0]
    else:
        rh = RhymeEncoder(rhyme_ckpt, device=a.device)
        q_rh, g_rh = rh.encode(q_ph), rh.encode(g_ph)
        q_syl = np.array([count_syllables(p) for p in q_ph])
        g_syl = np.array([count_syllables(p) for p in g_ph])
        score = singability_scores(q_sem, g_sem, q_rh, g_rh, q_syl, g_syl)[0]

    order = np.argsort(-score)[:a.topk]
    print(f'\nQuery: "{a.query}"  ({count_syllables(q_ph[0])} syllables)')
    print(f"Gallery: {len(gallery)} lines · {a.score}\n")
    print(f"{'rank':>6} {'score':>7} {'#syl':>5}  lyric")
    for r, j in enumerate(order, 1):
        print(f"{r:>6} {score[j]:7.3f} {count_syllables(g_ph[j]):>5}  {gallery[j]}")


if __name__ == "__main__":
    main()
