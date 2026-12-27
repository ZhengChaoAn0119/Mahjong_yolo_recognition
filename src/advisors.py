"""
advisors.py
Advice data types shared by every advisor, and the DiscardNet advisor.

Every advisor implements:
    name: str
    available: bool                         # False -> shown greyed out with `status`
    advise(state, ctx) -> Optional[Advice]  # None when there is nothing to advise

  MortalAdvisor      - src/mortal_advisor.py: discards, riichi, calls and wins (public Mortal-S42 model)
  DiscardNetAdvisor  - below: discards only, the model trained in this repo (training/discard_net).
                       encode_discardnet mirrors build_dataset.encode_state exactly.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .mahjong_engine import shanten
from .table_parser import counts34
from .table_tracker import TableState
from .tile_codec import N_TILES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DISCARDNET_WEIGHTS = PROJECT_ROOT / "models/discard_net/best.pt"

N_CHAN, N_SCALAR = 10, 26
WALL_LIVE_DRAWS = 70


@dataclass
class GameContext:
    """Information not (yet) read from the screen. Seats are relative (0 = me)."""
    n_players: int = 4
    round_wind: int = 0                 # 0 E, 1 S, 2 W, 3 N
    dealer_seat: int = 0                # relative seat of the dealer -> my seat wind = (-dealer) % 4
    kyoku: int = 0
    honba: int = 0
    kyotaku: int = 0
    scores: List[int] = field(default_factory=lambda: [25000] * 4)

    @property
    def seat_wind(self) -> int:
        return (-self.dealer_seat) % 4


@dataclass
class Suggestion:
    tid: int
    score: float                        # advisor-specific; higher = better
    label: str                          # short text shown under the tile, e.g. "12枚" / "38%"
    detail: str = ""
    aka: bool = False                   # the red five of this kind (Mortal tells red and plain apart)


@dataclass
class Advice:
    source: str
    suggestions: List[Suggestion]
    summary: str = ""
    ms: float = 0.0
    state_version: int = -1
    # answer to an opponent's discard / added kan instead of a discard:
    # {"seat", "tile", "best", "options": [(text, tiles, q - best_q)]}
    call: Optional[dict] = None


# ─────────────────────────────────────────────────────────────────────────────

def encode_discardnet(state: TableState, ctx: GameContext) -> Tuple[np.ndarray, np.ndarray]:
    """TableState -> (channels (10,34) uint8, scalars (26,) float32), same layout as
    build_dataset.encode_state (actor = me, opponents in seat order 1, 2, 3)."""
    ch = np.zeros((N_CHAN, N_TILES), dtype=np.uint8)
    hand = counts34(state.hand_tids())
    meld_c = [counts34([t.tid for g in state.melds[s] for t in g]) for s in range(4)]
    pond_c = [counts34([t.tid for t in state.ponds[s]]) for s in range(4)]
    ch[0] = np.clip(hand, 0, 4)
    ch[1] = np.clip(meld_c[0], 0, 4)
    ch[2] = np.clip(pond_c[0], 0, 4)
    for i, s in enumerate((1, 2, 3)):
        ch[3 + 2 * i] = np.clip(meld_c[s], 0, 4)
        ch[3 + 2 * i + 1] = np.clip(pond_c[s], 0, 4)
    ch[9] = np.clip(counts34([t.tid for t in state.dora]), 0, 4)

    sc = np.zeros(N_SCALAR, dtype=np.float32)
    i = 0
    sc[i + ctx.round_wind] = 1; i += 4
    sc[i + ctx.seat_wind] = 1; i += 4
    sc[i] = min(ctx.kyoku, 8) / 8; i += 1
    sc[i] = min(ctx.honba, 8) / 8; i += 1
    sc[i] = min(ctx.kyotaku, 4) / 4; i += 1
    sc[i] = 1.0 if ctx.dealer_seat == 0 else 0.0; i += 1
    for s in range(4):
        sc[i] = ctx.scores[s] / 25000; i += 1
    for s in range(4):
        sc[i] = 1.0 if state.riichi[s] else 0.0; i += 1
    # draws so far ~ total discards + calls (each call skips a draw but adds a discard)
    draws = sum(len(p) for p in state.ponds) + sum(len(m) for m in state.melds)
    sc[i] = min(draws, WALL_LIVE_DRAWS) / WALL_LIVE_DRAWS; i += 1
    sc[i] = max(0, WALL_LIVE_DRAWS - draws) / WALL_LIVE_DRAWS; i += 1
    sc[i] = min(max(shanten(hand), -1), 6) / 6; i += 1
    # aka (red fives) in my concealed hand, decided from colour (table_parser.mark_aka)
    mine = list(state.hand) + ([state.drawn] if state.drawn is not None else [])
    for base in (4, 13, 22):                    # 5m 5p 5s
        sc[i] = 1.0 if any(t.tid == base and getattr(t, "aka", False) for t in mine) else 0.0; i += 1
    return ch, sc


class DiscardNetAdvisor:
    name = "DiscardNet"

    def __init__(self, ckpt=DISCARDNET_WEIGHTS):
        self.available = False
        self.status = "未載入"
        self.model = None
        try:
            import torch
            from .discard_model import DiscardNet
            ck = torch.load(ckpt, map_location="cpu", weights_only=True)
            m = DiscardNet(channels=ck.get("channels", 128), n_blocks=ck.get("blocks", 8))
            m.load_state_dict(ck["model_state"])
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = m.to(self.device).eval()
            self.torch = torch
            self.available = True
            self.status = "DiscardNet（只建議捨牌）"
        except Exception as e:                          # keep the app running without it
            self.status = f"載入失敗：{e}"

    def advise(self, state: TableState, ctx: GameContext) -> Optional[Advice]:
        if not (self.available and state.my_turn):
            return None
        torch = self.torch
        t0 = time.perf_counter()
        ch, sc = encode_discardnet(state, ctx)
        with torch.inference_mode():
            c = torch.from_numpy(ch).float().div_(4).unsqueeze(0).to(self.device)
            s = torch.from_numpy(sc).float().unsqueeze(0).to(self.device)
            logits, value = self.model(c, s)
            logits = logits[0].cpu().numpy()
            value = float(value[0].cpu())
        hand = counts34(state.hand_tids())
        logits[hand == 0] = -1e9                         # only tiles actually in hand
        p = np.exp(logits - logits.max())
        p /= p.sum()
        out = [Suggestion(int(t), float(p[t]), f"{p[t] * 100:.0f}%") for t in np.argsort(-p) if hand[t] > 0]
        return Advice(self.name, out, f"預估本局收支 {value * 8000:+.0f} 點",
                      (time.perf_counter() - t0) * 1000, state.version)
