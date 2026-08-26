"""singability 점수 — 값 하나.

    singability = z(의미) + mean( z(라임), z(-|Δ음절|) )

의미·라임·음절은 이 값의 **성분**이지 각각의 점수가 아니다. 밖으로 나가는 것은
질의 × 후보 행렬 하나뿐이다.

가중치는 없다. 라임과 음절은 같은 계열이라 그냥 더하면 의미 대비 두 배로 반영된다 —
계열 안에서 평균내면 튜닝 없이 1:1 이 유지된다.
z 정규화는 **순위를 매기는 후보 집합 안에서** 한다(전역 정규화 후 잘라내면 척도가 어긋난다).
"""
from __future__ import annotations

import numpy as np


def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=-1, keepdims=True)) / (x.std(axis=-1, keepdims=True) + 1e-8)


def semantic_scores(q_sem: np.ndarray, g_sem: np.ndarray) -> np.ndarray:
    """의미만 본 유사도."""
    return _z(np.asarray(q_sem) @ np.asarray(g_sem).T)


def singability_scores(q_sem, g_sem, q_rhyme, g_rhyme, q_syl, g_syl) -> np.ndarray:
    """의미·라임·음절을 한 값으로 합친 singability."""
    sem = semantic_scores(q_sem, g_sem)
    rhyme = _z(np.asarray(q_rhyme) @ np.asarray(g_rhyme).T)
    syl = _z(-np.abs(np.asarray(q_syl)[:, None]
                     - np.asarray(g_syl)[None, :]).astype(np.float32))
    return sem + 0.5 * (rhyme + syl)
