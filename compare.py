"""Singable similarity of two given lines, or of two given songs.

Line similarity:   python compare.py --a "<line>" --b "<line>"
Song similarity:   python compare.py --song_a song_ko.txt --song_b song_en.txt   (one lyric line per row)
"""
import argparse

import torch

from singability.singenc import chamfer, encode_lines, load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/singenc.pt")
    ap.add_argument("--a"); ap.add_argument("--b")
    ap.add_argument("--song_a"); ap.add_argument("--song_b")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, stoi = load_model(a.ckpt, dev)
    if a.a is not None and a.b is not None:
        E = encode_lines(model, stoi, [a.a, a.b], dev)
        print(f"singable similarity: {float(E[0] @ E[1]):.4f}")
    if a.song_a and a.song_b:
        read = lambda p: [l.strip() for l in open(p, encoding="utf-8") if l.strip()]  # noqa: E731
        A, B = read(a.song_a), read(a.song_b)
        EA, EB = encode_lines(model, stoi, A, dev), encode_lines(model, stoi, B, dev)
        print(f"song-level (Chamfer) similarity: {float(chamfer(EA, EB)):.4f}")
        S = EA @ EB.T
        for i, line in enumerate(A):
            j = int(S[i].argmax())
            print(f"{S[i, j]:.4f}\t{line}\t->\t{B[j]}")


if __name__ == "__main__":
    main()
