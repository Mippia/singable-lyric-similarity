"""Phonetic Rhyme Encoder — IPA 음소열을 읽는 경량 인코더.

설계 의도:
  * 라임은 **줄 끝**에 산다 → 절대위치 말고 **역방향 위치(어말로부터의 거리)** 임베딩을 준다.
  * 전역 음형(음절수/리듬)과 라임(어말 음소)은 다른 정보 → 풀링 헤드를 둘로 나눈다.
      - global head : 전체 어텐션 풀링 (음형·길이·리듬)
      - rhyme  head : 어말 가중 어텐션 풀링 (각운)
  * <BEAT>/<SILENCE>/<DOWNBEAT> 는 멜로디 구조 마커 → 일반 토큰으로 함께 인코딩.
  * 언어 표시는 주지 않는다 (KR/EN 공통 음운 공간을 배우게).

파라미터 ~4M. 6GB 예산에서 넉넉하다.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD = 0


class AttnPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, h, mask, bias=None):
        # h:(B,L,D) mask:(B,L) bias:(B,L) 추가 로짓(라임 헤드에서 어말 강조)
        s = self.score(h).squeeze(-1)
        if bias is not None:
            s = s + bias
        s = s.masked_fill(~mask, float("-inf"))
        w = torch.softmax(s, dim=1).unsqueeze(-1)
        return (h * w).sum(1)


class PhoneticRhymeEncoder(nn.Module):
    def __init__(self, vocab_size, emb=128, hidden=192, out_dim=256,
                 max_rev=32, rhyme_tau=4.0, n_syl_bins=64):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        # 역방향 위치: 어말에서 0,1,2,... (라임 정렬의 기준)
        self.rev_pos = nn.Embedding(max_rev + 1, emb)
        self.max_rev = max_rev
        self.rnn = nn.GRU(emb, hidden, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=0.1)
        d = hidden * 2
        self.pool_g = AttnPool(d)
        self.pool_r = AttnPool(d)
        self.rhyme_tau = rhyme_tau
        # 음절수/beat수는 스칼라지만 보조 신호로 임베딩해 준다
        self.syl_emb = nn.Embedding(n_syl_bins, 32)
        self.beat_emb = nn.Embedding(16, 16)
        self.proj = nn.Sequential(
            nn.Linear(d * 2 + 32 + 16, 512), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(512, out_dim))

    def forward(self, ids, lens, syl, beat):
        B, L = ids.shape
        mask = ids != PAD
        pos = torch.arange(L, device=ids.device).unsqueeze(0).expand(B, L)
        rev = (lens.unsqueeze(1) - 1 - pos).clamp(0, self.max_rev)  # 어말=0
        x = self.tok_emb(ids) + self.rev_pos(rev)
        h, _ = self.rnn(x)
        g = self.pool_g(h, mask)
        # 라임 헤드: 어말에 가까울수록 큰 bias → 각운에 집중
        rbias = -rev.float() / self.rhyme_tau
        r = self.pool_r(h, mask, bias=rbias)
        z = torch.cat([g, r,
                       self.syl_emb(syl.clamp(0, 63)),
                       self.beat_emb(beat.clamp(0, 15))], dim=-1)
        return F.normalize(self.proj(z), p=2, dim=1)


def info_nce(q, g, temp=0.05):
    """대칭 InfoNCE (배치 내 음성)."""
    logits = q @ g.T / temp
    tgt = torch.arange(q.size(0), device=q.device)
    return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))
