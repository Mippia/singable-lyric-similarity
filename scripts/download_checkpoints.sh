#!/usr/bin/env bash
# 라임 인코더를 받는다. 의미 성분은 동결된 e5 백본이라 따로 받을 것이 없다
# (Hugging Face 에서 첫 실행 때 자동으로 내려온다).
set -euo pipefail
REPO="Mippia/singable-lyric-similarity"
mkdir -p checkpoints
if [ -f checkpoints/rhyme_encoder.pt ]; then
  echo "have checkpoints/rhyme_encoder.pt"
  exit 0
fi
command -v gh >/dev/null || { echo "gh CLI 가 필요하다: https://cli.github.com/  이후 gh auth login" >&2; exit 1; }
gh release download v1 -R "$REPO" -p rhyme_encoder.pt -D checkpoints --clobber
echo "got checkpoints/rhyme_encoder.pt"
