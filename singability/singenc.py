"""SingEnc: singability-aware lyric line encoder.

A lyric line is mapped to a single unit vector; singable similarity between two lines is the
cosine of their vectors.

    e(L) = norm([ sqrt(w1(L)) * h_sem(L) ; sqrt(w2(L)) * h_ph(L) ])

h_sem : linear head on a frozen multilingual-e5-large-instruct sentence embedding
h_ph  : trainable phoneme encoder (BiGRU + attention pooling) over the IPA phoneme sequence (g2pk / g2p_en)
w(L)  : query-dependent gate (softmax over blocks)
"""
import json
import os
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BACKBONE = "intfloat/multilingual-e5-large-instruct"
MAXP, PAD = 64, 0
_VOWELS = "aeiouæɑɐɒɔəɘɛɜɞɨɪɯɵøœʉʊʌʏy"
_HANGUL = re.compile("[가-힣]")
HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------- features
def load_vocab(path=os.path.join(HERE, "vocab.json")):
    vocab = json.load(open(path, encoding="utf-8"))
    return vocab, {s: i for i, s in enumerate(vocab)}


def line_lang(text):
    """Language of a line from its script (Hangul -> Korean, else English)."""
    return "ko" if _HANGUL.search(text) else "en"


IPA_KR = {'ㄱ': 'k', 'ㄴ': 'n', 'ㄷ': 't', 'ㄹ': 'l', 'ㅁ': 'm', 'ㅂ': 'p', 'ㅅ': 's', 'ㅇ': '', 'ㅈ': 'tɕ',
          'ㅊ': 'tɕʰ', 'ㅋ': 'kʰ', 'ㅌ': 'tʰ', 'ㅍ': 'pʰ', 'ㅎ': 'h', 'ㅏ': 'a', 'ㅓ': 'ʌ', 'ㅗ': 'o', 'ㅜ': 'u',
          'ㅣ': 'i', 'ㅐ': 'ɛ', 'ㅔ': 'e', 'ㅑ': 'ja', 'ㅕ': 'jʌ', 'ㅛ': 'jo', 'ㅠ': 'ju', 'ㅡ': 'ɯ', 'ㅢ': 'ɰi',
          'ㄲ': 'k͈', 'ㄸ': 't͈', 'ㅃ': 'p͈', 'ㅆ': 's͈', 'ㅉ': 't͈ɕ'}
ARPA_IPA = {'AA': 'ɑ', 'AE': 'æ', 'AH': 'ʌ', 'AO': 'ɔ', 'AW': 'aʊ', 'AY': 'aɪ', 'EH': 'ɛ', 'ER': 'ɝ', 'EY': 'eɪ',
            'IH': 'ɪ', 'IY': 'i', 'OW': 'oʊ', 'OY': 'ɔɪ', 'UH': 'ʊ', 'UW': 'u', 'B': 'b', 'CH': 'tʃ', 'D': 'd',
            'DH': 'ð', 'F': 'f', 'G': 'ɡ', 'HH': 'h', 'JH': 'dʒ', 'K': 'k', 'L': 'l', 'M': 'm', 'N': 'n', 'NG': 'ŋ',
            'P': 'p', 'R': 'ɹ', 'S': 's', 'SH': 'ʃ', 'T': 't', 'TH': 'θ', 'V': 'v', 'W': 'w', 'Y': 'j', 'Z': 'z',
            'ZH': 'ʒ'}
_G2P = {}


def text_to_ipa(text, lang):
    """One line -> IPA phoneme list. Korean: g2pk + jamo -> IPA; English: g2p_en ARPAbet -> IPA."""
    if lang == "ko":
        if "ko" not in _G2P:
            from g2pk import G2p
            _G2P["ko"] = G2p()
        from jamo import h2j, j2hcj
        return [IPA_KR.get(c, c) for c in j2hcj(h2j(_G2P["ko"](text))) if IPA_KR.get(c, "") != ""]
    if "en" not in _G2P:
        from g2p_en import G2p
        _G2P["en"] = G2p()
    arpa = [re.sub(r"\d", "", p) for p in _G2P["en"](text) if re.match(r"[A-Z0-9]+", p)]
    return [ARPA_IPA.get(p, p) for p in arpa]


def to_ipa(texts, lang=None):
    """List of lines -> list of IPA phoneme lists. lang=None picks the language per line by script."""
    return [text_to_ipa(t, lang or line_lang(t)) for t in texts]


def _is_vowel(p):
    return bool(p) and (p[0] in _VOWELS or p[-1] in "ːaeiou")


def count_syllables(text, phonemes):
    """Syllables of a line, for display: Hangul blocks in Korean, vowels and diphthongs in English."""
    if line_lang(text) == "ko":
        return len(_HANGUL.findall(text))
    return sum(1 for p in phonemes if any(c in _VOWELS + "ɝ" for c in p))


def pack(phoneme_lists, stoi):
    """Phoneme lists -> (ids, lens, syl, beat) tensors. syl is used only for hard-negative mining.
    It misses jʌ, ɝ and Korean compound vowels; it is kept as it was when the checkpoint was
    trained. Use count_syllables for a correct count."""
    n = len(phoneme_lists)
    ids = torch.full((n, MAXP), PAD, dtype=torch.long)
    lens = torch.ones(n, dtype=torch.long)
    syl = torch.zeros(n, dtype=torch.long)
    beat = torch.zeros(n, dtype=torch.long)
    for i, ph in enumerate(phoneme_lists):
        t = [stoi.get(p, PAD) for p in ph][:MAXP]
        if t:
            ids[i, :len(t)] = torch.tensor(t)
        lens[i] = max(1, len(t))
        syl[i] = min(63, sum(1 for p in ph if _is_vowel(p)))
    return ids, lens, syl, beat


@torch.no_grad()
def embed_e5(texts, prefix="query: ", device="cuda", bs=64):
    """Frozen semantic embeddings (mean pooling, L2-normalized)."""
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BACKBONE)
    model = AutoModel.from_pretrained(BACKBONE).to(device).eval()
    out = []
    for i in range(0, len(texts), bs):
        e = tok([prefix + t for t in texts[i:i + bs]], padding=True, truncation=True,
                max_length=128, return_tensors="pt").to(device)
        h = model(**e).last_hidden_state
        m = e["attention_mask"].unsqueeze(-1).float()
        out.append(F.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu())
    return torch.cat(out)


# ----------------------------------------------------------------------------- model
class AttnPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, h, mask, bias=None):
        s = self.score(h).squeeze(-1)
        if bias is not None:
            s = s + bias
        w = torch.softmax(s.masked_fill(~mask, float("-inf")), dim=1).unsqueeze(-1)
        return (h * w).sum(1)


class PhonemeEncoder(nn.Module):
    """IPA phoneme sequence -> 256-d vector. Reverse-position embedding (distance from the line
    end), 2-layer BiGRU, and two attention-pooling heads (whole line / line-final phonemes).
    Syllable and beat embeddings exist for checkpoint compatibility but receive zeros."""

    def __init__(self, vocab_size, emb=128, hidden=192, out_dim=256, max_rev=32, rhyme_tau=4.0):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.rev_pos = nn.Embedding(max_rev + 1, emb)
        self.max_rev, self.rhyme_tau = max_rev, rhyme_tau
        self.rnn = nn.GRU(emb, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        d = hidden * 2
        self.pool_g, self.pool_r = AttnPool(d), AttnPool(d)
        self.syl_emb = nn.Embedding(64, 32)
        self.beat_emb = nn.Embedding(16, 16)
        self.proj = nn.Sequential(nn.Linear(d * 2 + 48, 512), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(512, out_dim))

    def forward(self, ids, lens):
        B, L = ids.shape
        mask = ids != PAD
        pos = torch.arange(L, device=ids.device).unsqueeze(0).expand(B, L)
        rev = (lens.unsqueeze(1) - 1 - pos).clamp(0, self.max_rev)
        h, _ = self.rnn(self.tok_emb(ids) + self.rev_pos(rev))
        g = self.pool_g(h, mask)
        r = self.pool_r(h, mask, bias=-rev.float() / self.rhyme_tau)
        zero = torch.zeros(B, dtype=torch.long, device=ids.device)
        z = torch.cat([g, r, self.syl_emb(zero), self.beat_emb(zero)], -1)
        # lines without any phoneme (e.g. "...") give an all-masked pooling -> zero vector
        return torch.nan_to_num(F.normalize(self.proj(z), dim=1), nan=0.0)


def _orthonormal(out_dim, in_dim):
    q, _ = torch.linalg.qr(torch.randn(max(out_dim, in_dim), min(out_dim, in_dim)))
    q = q[:out_dim, :in_dim]
    if q.shape != (out_dim, in_dim):
        q = torch.randn(out_dim, in_dim) / np.sqrt(in_dim)
    return q * np.sqrt(in_dim / out_dim)


class Fusion(nn.Module):
    """Semantic head, phoneme head, and the query-dependent gate. The third block (an explicit
    syllable-count kernel) is disabled in the released model and kept only for compatibility."""

    def __init__(self, sem_dim=1024, ph_dim=256, d=256, n_freq=32):
        super().__init__()
        self.sem = nn.Linear(sem_dim, d)
        self.rhy = nn.Linear(ph_dim, d)
        with torch.no_grad():
            self.sem.weight.copy_(_orthonormal(d, sem_dim)); self.sem.bias.zero_()
            self.rhy.weight.copy_(_orthonormal(d, ph_dim)); self.rhy.bias.zero_()
        self.freq = nn.Parameter(torch.linspace(0.05, 0.55, n_freq))
        self.logit_w = nn.Parameter(torch.log(torch.tensor([0.5, 0.25, 0.25])))
        self.gate = nn.Sequential(nn.Linear(2 * d + 2 * n_freq, 128), nn.GELU(), nn.Linear(128, 3))
        nn.init.zeros_(self.gate[-1].weight); nn.init.zeros_(self.gate[-1].bias)

    def blocks(self, sem, ph, syl):
        a = F.normalize(self.sem(sem), dim=-1)
        b = F.normalize(self.rhy(ph), dim=-1)
        f = syl.float().unsqueeze(-1) * self.freq.unsqueeze(0)
        c = F.normalize(torch.cat([torch.cos(f), torch.sin(f)], -1), dim=-1)
        return a, b, c


class SingEnc(nn.Module):
    def __init__(self, vocab_size, sem_dim=1024, d=256):
        super().__init__()
        self.phon = PhonemeEncoder(vocab_size)
        self.fuse = Fusion(sem_dim, 256, d)
        self.register_buffer("bmask", torch.tensor([1.0, 1.0, 0.0]))   # blocks: semantic, phoneme

    def forward(self, sem, p, side="query"):
        """side='query' applies the gate (used for both lines in symmetric similarity);
        side='gallery' concatenates the blocks without gating (used in training)."""
        ids, lens, syl, _ = p
        a, b, c = self.fuse.blocks(sem, self.phon(ids, lens), syl)
        m = self.bmask
        if side == "gallery":
            z = torch.cat([a * m[0], b * m[1], c * m[2]], -1)
        else:
            logit = self.fuse.logit_w.unsqueeze(0) + self.fuse.gate(torch.cat([a, b, c], -1))
            logit = logit.masked_fill(m.unsqueeze(0) == 0, float("-inf"))
            w = torch.softmax(logit, -1).clamp(min=1e-8).sqrt() * m.unsqueeze(0)
            z = torch.cat([w[:, :1] * a, w[:, 1:2] * b, w[:, 2:3] * c], -1)
        return F.normalize(z, dim=-1)

    @torch.no_grad()
    def encode(self, sem, p, side="query", bs=1024):
        self.eval()
        dev = next(self.parameters()).device
        return torch.cat([self(sem[i:i + bs].to(dev), tuple(x[i:i + bs].to(dev) for x in p), side).cpu()
                          for i in range(0, len(sem), bs)])


def load_model(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    vocab, stoi = load_vocab()
    model = SingEnc(len(vocab), ck.get("sem_dim", 1024), ck.get("dim", 256))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), stoi


def encode_lines(model, stoi, lines, device="cuda"):
    """Lines -> embeddings. Both sides of a comparison are encoded identically, so identical
    lines have similarity 1."""
    sem = embed_e5(lines, "query: ", device)
    return model.encode(sem, pack(to_ipa(lines), stoi), "query")


def chamfer(E_q, E_d):
    """Song-level similarity: symmetric Chamfer over line cosines."""
    S = E_q @ E_d.T
    return 0.5 * (S.max(1).values.mean() + S.max(0).values.mean())
