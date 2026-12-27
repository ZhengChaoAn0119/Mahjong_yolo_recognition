"""
mjai_codec.py
Tile string <-> standard tile_id (0-33) conversion for the MJAI log format
(used by Tenhou-log-derived datasets, Mortal, akochan, etc).

MJAI tile strings:
  Suited : '1m'..'9m', '1p'..'9p', '1s'..'9s'  (aka/red five suffixed 'r', e.g. '5mr')
  Honours: 'E' 'S' 'W' 'N'  (winds)  'P' 'F' 'C'  (haku/hatsu/chun dragons)
  Special: '?' (unknown/hidden tile, appears in other players' hands in some logs)

Standard tile_id layout matches src/tile_codec.py (0-33):
  Man 0-8, Pin 9-17, Sou 18-26, then east south west north white green red (27-33)
"""
from typing import Optional, Tuple

SUIT_BASE = {"m": 0, "p": 9, "s": 18}
HONOUR_TO_ID = {"E": 27, "S": 28, "W": 29, "N": 30, "P": 31, "F": 32, "C": 33}
ID_TO_HONOUR = {v: k for k, v in HONOUR_TO_ID.items()}


def mjai_to_tile(pai: str) -> Optional[Tuple[int, bool]]:
    """Return (tile_id, is_aka) for an MJAI tile string, or None for '?'/unknown."""
    if pai is None or pai == "?":
        return None
    if pai in HONOUR_TO_ID:
        return HONOUR_TO_ID[pai], False
    aka = pai.endswith("r")
    core = pai[:-1] if aka else pai
    num = int(core[0])
    suit = core[1]
    return SUIT_BASE[suit] + (num - 1), aka


def tile_to_mjai(tile_id: int, aka: bool = False) -> str:
    if tile_id in ID_TO_HONOUR:
        return ID_TO_HONOUR[tile_id]
    for suit, base in SUIT_BASE.items():
        if base <= tile_id < base + 9:
            num = tile_id - base + 1
            return f"{num}{suit}" + ("r" if aka else "")
    raise ValueError(f"bad tile_id {tile_id}")
