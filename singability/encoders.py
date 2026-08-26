"""인코더 둘. 각각 가사 한 줄을 벡터 하나로 만든다.

    SemanticEncoder     가사 → 벡터                      의미만 본다
    SingabilityEncoder  가사 + 음성정보 → 벡터            음절·라임을 문장 표현에 녹인다

둘 다 같은 동결 백본(multilingual-e5-large-instruct) 위에 올라가고, 출력은 512차원
단위벡터 하나다. 유사도는 그 코사인 하나뿐이라 다른 점수는 나올 수 없다.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

BACKBONE = "intfloat/multilingual-e5-large-instruct"
MAXP, PAD = 64, 0
_VOWELS = "aeiouæɑɐɒɔəɘɛɜɞɨɪɯɵøœʉʊʌʏyː"


def is_vowel(p: str) -> bool:
    return bool(p) and (p[0] in _VOWELS or p[-1] in "ːaeiou")


def to_ipa(text: str, lang: str = "ko") -> list[str]:
    """가사 한 줄 → IPA 음소열. espeak-ng 가 필요하다."""
    from phonemizer import phonemize
    from phonemizer.separator import Separator
    code = {"ko": "ko", "en": "en-us", "ja": "ja"}.get(lang, lang)
    s = phonemize(text, language=code, backend="espeak", strip=True,
                  separator=Separator(phone=" ", word=" | "), njobs=1)
    return [p for p in s.split() if p and p != "|"]


def count_syllables(phonemes: list[str]) -> int:
    return sum(1 for p in phonemes if is_vowel(p))


def count_syllables_text(text: str, lang: str = "en") -> int:
    return count_syllables(to_ipa(text, lang))


class Backbone(nn.Module):
    """동결 e5. 두 인코더가 같은 것을 공유한다."""

    def __init__(self, device: str = "cpu"):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(BACKBONE)
        self.m = AutoModel.from_pretrained(BACKBONE).to(device).eval()
        for p in self.m.parameters():
            p.requires_grad = False
        self.dim = self.m.config.hidden_size
        self.device = device

    def encode_text(self, texts: list[str], prefix: str = ""):
        """가중치는 두 쪽이 공유한다. prefix 는 체크포인트가 학습된 조건(e5 관례)에 맞춘다."""
        e = self.tok([prefix + t for t in texts], padding=True, truncation=True,
                     max_length=64, return_tensors="pt")
        return e["input_ids"].to(self.device), e["attention_mask"].to(self.device)

    @torch.no_grad()
    def forward(self, ids, mask):
        return self.m(input_ids=ids, attention_mask=mask).last_hidden_state


def pack_phonemes(phonemes: list[list[str]], stoi: dict, device: str = "cpu"):
    n = len(phonemes)
    ids = torch.full((n, MAXP), PAD, dtype=torch.long)
    lens = torch.ones(n, dtype=torch.long)
    syl = torch.zeros(n, dtype=torch.long)
    for i, ph in enumerate(phonemes):
        t = [stoi.get(p, PAD) for p in ph][:MAXP]
        if t:
            ids[i, :len(t)] = torch.tensor(t, dtype=torch.long)
        lens[i] = max(1, len(t))
        syl[i] = min(63, count_syllables(ph))
    return ids.to(device), lens.to(device), syl.to(device)


class RhymeEncoder:
    """IPA 음소열을 읽는 경량 인코더. 라임은 줄 끝에 살기 때문에 어말로부터의 거리를
    임베딩으로 주고, 전역 음형과 각운을 각각의 어텐션 풀링 헤드로 뽑는다."""

    def __init__(self, ckpt_path: str, device: str = "cpu"):
        from .rhyme_model import PhoneticRhymeEncoder
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.stoi = {s: i for i, s in enumerate(ck["vocab"])}
        self.m = PhoneticRhymeEncoder(len(ck["vocab"])).to(device).eval()
        self.m.load_state_dict(ck["model"])
        self.device = device

    def encode(self, phonemes: list[list[str]]):
        ids, lens, syl = pack_phonemes(phonemes, self.stoi, self.device)
        beat = torch.tensor([min(15, sum(1 for p in x if p == "<BEAT>")) for x in phonemes],
                            device=self.device)
        with torch.no_grad():
            return self.m(ids, lens, syl, beat).cpu().numpy()


def semantic_vectors(texts: list[str], backbone: Backbone, prefix: str = "",
                     bs: int = 32):
    """동결 백본의 문장 벡터. 학습된 파라미터가 하나도 없다 — 의미 성분의 정직한 기준선이다.

    이 쌍 데이터에는 의미의 그라운드 트루스가 없다(한/영 공식 가사는 번역이 아니라 같은
    멜로디 자리에 새로 쓴 가사다). 그 쌍으로 의미 인코더를 학습시키면 나오는 것은 의미
    모델이 아니라 짝 맞추기 모델이므로, 여기서는 사전학습 백본을 그대로 쓴다.
    """
    import numpy as np
    out = []
    for i in range(0, len(texts), bs):
        ids, mask = backbone.encode_text(texts[i:i + bs], prefix)
        with torch.no_grad():
            h = backbone(ids, mask)
            m = mask.unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            out.append(F.normalize(v, p=2, dim=1).cpu().numpy())
    return np.concatenate(out)
