#!/usr/bin/env python3
"""가사 한 줄을 주면, 같은 멜로디에 얹을 수 있는 가사를 찾아온다.

    python inference.py --query "상상한 널 안았지만" --gallery examples/en_lines.txt

점수는 하나다.
    --score singability   같은 멜로디에 얹을 수 있는가 (기본)
    --score semantic      의미만

모델은 둘이다.
    --model singenc       단일 인코더, 점수 = 코사인 (기본)
    --model v1            첫 공개판. 의미·라임·음절을 z 정규화해 합친다
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from singability import (Backbone, RhymeEncoder, count_syllables, semantic_vectors,
                         semantic_scores, singability_scores, to_ipa)
from singability import singenc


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


def need(path: str) -> str:
    if not os.path.exists(path):
        sys.exit(f"checkpoint not found: {path}\n-> run scripts/download_checkpoints.sh")
    return path


def score_singenc(a, gallery):
    """-> (점수, 음절수). 음소 언어는 줄의 문자로 정한다(한글이면 한국어, 아니면 영어)."""
    lines = [a.query] + gallery
    ckpt = need(os.path.join(a.ckpt_dir, "singenc.pt")) if a.score == "singability" else None
    ipa = singenc.to_ipa(lines)
    z = singenc.embed_e5(lines, "query: ", a.device)
    if ckpt:
        model, stoi = singenc.load_model(ckpt, a.device)
        z = model.encode(z, singenc.pack(ipa, stoi))
    return (z[1:] @ z[0]).numpy(), [singenc.count_syllables(t, p) for t, p in zip(lines, ipa)]


def score_v1(a, gallery):
    if a.score == "singability":
        rhyme_ckpt = need(os.path.join(a.ckpt_dir, "rhyme_encoder.pt"))
    bb = Backbone(a.device)
    q_sem = semantic_vectors([a.query], bb, "query: ")
    g_sem = semantic_vectors(gallery, bb, "passage: ")
    q_ph = [to_ipa(a.query, a.query_lang)]
    g_ph = [to_ipa(t, a.gallery_lang) for t in gallery]
    q_syl = np.array([count_syllables(p) for p in q_ph])
    g_syl = np.array([count_syllables(p) for p in g_ph])
    if a.score == "semantic":
        score = semantic_scores(q_sem, g_sem)[0]
    else:
        rh = RhymeEncoder(rhyme_ckpt, device=a.device)
        score = singability_scores(q_sem, g_sem, rh.encode(q_ph), rh.encode(g_ph), q_syl, g_syl)[0]
    return score, q_syl.tolist() + g_syl.tolist()


def main():
    ap = argparse.ArgumentParser(description="singable lyric retrieval")
    ap.add_argument("--query", required=True)
    ap.add_argument("--gallery", required=True,
                    help="a .txt file (one lyric line per row) or a directory of them")
    ap.add_argument("--score", choices=["singability", "semantic"], default="singability")
    ap.add_argument("--model", choices=["singenc", "v1"], default="singenc")
    ap.add_argument("--query-lang", default="ko", help="v1 only")
    ap.add_argument("--gallery-lang", default="en", help="v1 only")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    gallery = read_gallery(a.gallery)
    if not gallery:
        sys.exit("gallery is empty")
    score, syl = (score_v1 if a.model == "v1" else score_singenc)(a, gallery)

    order = np.argsort(-score)[:a.topk]
    print(f'\nQuery: "{a.query}"  ({syl[0]} syllables)')
    print(f"Gallery: {len(gallery)} lines · {a.score}\n")
    print(f"{'rank':>6} {'score':>7} {'#syl':>5}  lyric")
    for r, j in enumerate(order, 1):
        print(f"{r:>6} {score[j]:7.3f} {syl[j + 1]:>5}  {gallery[j]}")


if __name__ == "__main__":
    main()
