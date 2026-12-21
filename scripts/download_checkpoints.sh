#!/usr/bin/env bash
# 체크포인트를 받는다. 의미 성분의 e5 백본은 동결이라 따로 받을 것이 없다
# (Hugging Face 에서 첫 실행 때 자동으로 내려온다).
#   singenc.pt         현재 모델 (릴리스 v2)
#   rhyme_encoder.pt   첫 공개판, --model v1 용 (릴리스 v1)
set -euo pipefail
BASE="https://github.com/Mippia/singable-lyric-similarity/releases/download"
mkdir -p checkpoints
missing=0
for f in v2/singenc.pt v1/rhyme_encoder.pt; do
  out="checkpoints/${f#*/}"
  if [ -f "$out" ]; then echo "have $out"; continue; fi
  if curl -fsSL -o "$out.part" "$BASE/$f"; then
    mv "$out.part" "$out"; echo "got $out"
  else
    rm -f "$out.part"; echo "not available: $BASE/$f" >&2; missing=1
  fi
done
exit $missing
