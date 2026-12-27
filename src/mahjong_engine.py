"""
mahjong_engine.py
Shanten calculation (regular, seven pairs, thirteen orphans), Numba-accelerated.

Reference: standard shanten algorithm (recursive block counting).
"""
from __future__ import annotations
import numpy as np

try:
    from numba import njit
    NUMBA_OK = True
except ImportError:
    # Fallback: plain Python
    def njit(*args, **kwargs):
        def decorator(fn): return fn
        return decorator if args and callable(args[0]) else decorator
    NUMBA_OK = False


# ─────────────────────────────────────────────────────────────────────────────
# Shanten calculation (Numba-accelerated)
# ─────────────────────────────────────────────────────────────────────────────

@njit(cache=True)
def _dfs(hand: np.ndarray, pos: int, mentsu: int, taatsu: int, jantai: int) -> int:
    """
    DFS over tiles to find maximum useful block count.
    Returns 2*mentsu + taatsu + jantai (capped for overflow).
    """
    while pos < 34 and hand[pos] == 0:
        pos += 1
    if pos >= 34:
        eff_taatsu = min(taatsu, 4 - mentsu)
        return 2 * mentsu + eff_taatsu + jantai

    best = _dfs(hand, pos + 1, mentsu, taatsu, jantai)  # ignore tile at pos

    # ── Triplet ───────────────────────────────────────────────────────────────
    if hand[pos] >= 3:
        hand[pos] -= 3
        v = _dfs(hand, pos, mentsu + 1, taatsu, jantai)
        best = max(best, v)
        hand[pos] += 3

    # ── Sequence (suited only) ────────────────────────────────────────────────
    suit = pos // 9
    if suit < 3:
        r = pos % 9
        if r <= 6 and hand[pos + 1] >= 1 and hand[pos + 2] >= 1:
            hand[pos] -= 1; hand[pos + 1] -= 1; hand[pos + 2] -= 1
            v = _dfs(hand, pos, mentsu + 1, taatsu, jantai)
            best = max(best, v)
            hand[pos] += 1; hand[pos + 1] += 1; hand[pos + 2] += 1

    # ── Pair as head (jantai) ─────────────────────────────────────────────────
    if jantai == 0 and hand[pos] >= 2:
        hand[pos] -= 2
        v = _dfs(hand, pos, mentsu, taatsu, 1)
        best = max(best, v)
        hand[pos] += 2

    # ── Pair as taatsu ────────────────────────────────────────────────────────
    if hand[pos] >= 2:
        hand[pos] -= 2
        v = _dfs(hand, pos, mentsu, taatsu + 1, jantai)
        best = max(best, v)
        hand[pos] += 2

    # ── Sequential taatsu (ryanmen / kanchan) ────────────────────────────────
    if suit < 3:
        r = pos % 9
        if r <= 7 and hand[pos + 1] >= 1:
            hand[pos] -= 1; hand[pos + 1] -= 1
            v = _dfs(hand, pos, mentsu, taatsu + 1, jantai)
            best = max(best, v)
            hand[pos] += 1; hand[pos + 1] += 1
        if r <= 6 and hand[pos + 2] >= 1:
            hand[pos] -= 1; hand[pos + 2] -= 1
            v = _dfs(hand, pos, mentsu, taatsu + 1, jantai)
            best = max(best, v)
            hand[pos] += 1; hand[pos + 2] += 1

    return best


@njit(cache=True)
def shanten_regular(hand34: np.ndarray) -> int:
    """Shanten for regular 4-mentsu+1-jantai hand. -1 = complete."""
    h = hand34.copy()
    score = _dfs(h, 0, 0, 0, 0)
    return 8 - score


@njit(cache=True)
def shanten_chiitoitsu(hand34: np.ndarray) -> int:
    """Shanten for 7-pairs hand."""
    pairs = 0
    unique = 0
    for i in range(34):
        if hand34[i] >= 2:
            pairs += 1
        if hand34[i] >= 1:
            unique += 1
    return 6 - pairs


@njit(cache=True)
def shanten_kokushi(hand34: np.ndarray) -> int:
    """Shanten for kokushi (13 orphans)."""
    terminals = np.array([0,8,9,17,18,26,27,28,29,30,31,32,33], dtype=np.int64)
    unique = 0
    has_pair = 0
    for t in terminals:
        if hand34[t] >= 1:
            unique += 1
        if hand34[t] >= 2:
            has_pair = 1
    return 13 - unique - has_pair


@njit(cache=True)
def shanten(hand34: np.ndarray) -> int:
    """Minimum shanten across all hand types."""
    s = shanten_regular(hand34)
    c = shanten_chiitoitsu(hand34)
    k = shanten_kokushi(hand34)
    if c < s: s = c
    if k < s: s = k
    return s


# ─────────────────────────────────────────────────────────────────────────────
# Effective tiles (有效牌) and improvement tiles (改良牌)
# ─────────────────────────────────────────────────────────────────────────────
