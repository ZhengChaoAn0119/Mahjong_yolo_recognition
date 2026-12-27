"""Which on-screen tile a discard suggestion refers to (used by the in-game overlay)."""


def find_hand_tile(snap, tid: int, aka: bool):
    """The tile on screen to cut: the drawn one when it is that tile (摸切), else the hand copy with the same
    red / plain face."""
    if snap is None:
        return None
    d = snap.drawn
    if d is not None and d.tid == tid and bool(getattr(d, "aka", False)) == aka:
        return d
    same = [t for t in snap.hand if t.tid == tid]
    for t in same:
        if bool(getattr(t, "aka", False)) == aka:
            return t
    if d is not None and d.tid == tid:
        return d
    return same[-1] if same else None
