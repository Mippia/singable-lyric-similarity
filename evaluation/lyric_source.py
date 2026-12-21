"""How much transcription and line segmentation cost in cover song identification.

Runs evaluation/cover_song.py on three versions of the same songs, which differ only in the lyric
source: ground-truth lines, ground-truth text re-segmented by a line segmentation model, and ASR
transcripts segmented by the same model. Each input is a songs JSON as in evaluation/cover_song.py.

    python -m evaluation.lyric_source --gt gt.json --gt_seg gt_seg.json --asr_seg asr_seg.json
"""
import argparse
import json

import torch

from evaluation.cover_song import evaluate
from singability.singenc import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/singenc.pt")
    ap.add_argument("--gt", required=True); ap.add_argument("--gt_seg", required=True); ap.add_argument("--asr_seg", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, stoi = load_model(a.ckpt, dev)
    for name, path in (("GT lines", a.gt), ("GT text + segmentation", a.gt_seg), ("ASR + segmentation", a.asr_seg)):
        n, m, r = evaluate(json.load(open(path, encoding="utf-8")), model, stoi, dev)
        print(f"{name:24s} queries {n}  mAP {m:.4f}  MR1 {r:.2f}")


if __name__ == "__main__":
    main()
