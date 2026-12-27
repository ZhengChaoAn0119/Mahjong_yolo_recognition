"""
build_dataset.py
Parse Tenhou phoenix-room MJAI logs (from NikkeTryHard/tenhou-to-mjai) into a
training-ready dataset for DiscardNet. Put the logs in dataset/tenhou/raw/<year>/.

For every `dahai` (discard) event, emits one training example from the acting
player's perspective:
  - channels : (10, 34) uint8  — own hand / own melds / own discards /
               each opponent's melds+discards / dora indicators, all as
               per-tile-type counts (0-4)
  - scalars  : (26,) float16   — round wind, seat wind, kyoku/honba/kyotaku,
               relative scores, riichi flags, turn progress, shanten, aka-in-hand
  - policy   : uint8  — tile_id (0-33) of the tile actually discarded
  - tsumogiri: uint8  — whether the discard was the just-drawn tile (unchanged hand)
  - value    : float32 — that player's score delta for the kyoku this decision
               belongs to (Monte Carlo return, backfilled once the kyoku ends)

Usage:
    python training/discard_net/build_dataset.py --years 2025 --limit 200        # smoke test
    python training/discard_net/build_dataset.py --years 2025                    # full year
    python training/discard_net/build_dataset.py --years 2025 2024                # multiple years
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.mjai_codec import mjai_to_tile
from src.mahjong_engine import shanten

RAW_DIR   = PROJECT_ROOT / "dataset" / "tenhou" / "raw"
OUT_DIR   = PROJECT_ROOT / "dataset" / "tenhou" / "processed"

N_TILES  = 34
N_CHAN   = 10
N_SCALAR = 26
WALL_LIVE_DRAWS = 70   # 136 - 14 dead wall - 13*4 starting hands (approx, ignores kan draws)

WIND_ORDER = ["E", "S", "W", "N"]


class KyokuState:
    """Mutable running state for one kyoku (hand), rebuilt at each start_kyoku."""

    def __init__(self, ev):
        self.bakaze   = ev["bakaze"]
        self.kyoku    = ev["kyoku"]
        self.honba    = ev["honba"]
        self.kyotaku  = ev["kyotaku"]
        self.oya      = ev["oya"]
        self.scores0  = list(ev["scores"])   # scores at kyoku start

        self.hands    = [np.zeros(N_TILES, dtype=np.int16) for _ in range(4)]
        self.aka      = [set() for _ in range(4)]   # which base tile_ids currently held as aka
        self.melds    = [np.zeros(N_TILES, dtype=np.int16) for _ in range(4)]
        self.discards = [np.zeros(N_TILES, dtype=np.int16) for _ in range(4)]
        self.discard_seq = [[] for _ in range(4)]   # ordered tile_id lists (for chi/pon pop)
        self.riichi   = [False, False, False, False]
        self.dora_ind = np.zeros(N_TILES, dtype=np.int16)

        for p, tehai in enumerate(ev["tehais"]):
            for pai in tehai:
                tid, aka = mjai_to_tile(pai)
                self.hands[p][tid] += 1
                if aka:
                    self.aka[p].add(tid)

        dm, aka_dm = mjai_to_tile(ev["dora_marker"])
        self.dora_ind[dm] += 1

        self.draws_this_kyoku = 0
        self.decisions = []   # list of dicts, value filled in once kyoku ends
        self.kyoku_deltas = [0, 0, 0, 0]


def encode_state(actor: int, ks: KyokuState) -> tuple:
    hand34 = ks.hands[actor]
    channels = np.zeros((N_CHAN, N_TILES), dtype=np.uint8)
    channels[0] = np.clip(hand34, 0, 4)
    channels[1] = np.clip(ks.melds[actor], 0, 4)
    channels[2] = np.clip(ks.discards[actor], 0, 4)
    others = [(actor + 1) % 4, (actor + 2) % 4, (actor + 3) % 4]
    for i, opp in enumerate(others):
        channels[3 + 2 * i]     = np.clip(ks.melds[opp], 0, 4)
        channels[3 + 2 * i + 1] = np.clip(ks.discards[opp], 0, 4)
    channels[9] = np.clip(ks.dora_ind, 0, 4)

    scalars = np.zeros(N_SCALAR, dtype=np.float16)
    idx = 0
    bakaze_id = WIND_ORDER.index(ks.bakaze) if ks.bakaze in WIND_ORDER else 0
    scalars[idx + bakaze_id] = 1.0; idx += 4
    seat_wind = (actor - ks.oya) % 4
    scalars[idx + seat_wind] = 1.0; idx += 4
    scalars[idx] = min(ks.kyoku, 8) / 8.0; idx += 1
    scalars[idx] = min(ks.honba, 8) / 8.0; idx += 1
    scalars[idx] = min(ks.kyotaku, 4) / 4.0; idx += 1
    scalars[idx] = 1.0 if actor == ks.oya else 0.0; idx += 1
    seating = [actor] + others
    for p in seating:
        scalars[idx] = ks.scores0[p] / 25000.0; idx += 1
    for p in seating:
        scalars[idx] = 1.0 if ks.riichi[p] else 0.0; idx += 1
    scalars[idx] = min(ks.draws_this_kyoku, WALL_LIVE_DRAWS) / WALL_LIVE_DRAWS; idx += 1
    remaining = max(0, WALL_LIVE_DRAWS - ks.draws_this_kyoku)
    scalars[idx] = remaining / WALL_LIVE_DRAWS; idx += 1
    sh = shanten(hand34.astype(np.int32))
    scalars[idx] = min(max(sh, -1), 6) / 6.0; idx += 1
    for base in (4, 13, 22):    # 5m, 5p, 5s
        scalars[idx] = 1.0 if base in ks.aka[actor] else 0.0
        idx += 1

    return channels, scalars


def parse_game(path: Path):
    """Yield finalized decision-point dicts for one .mjson game file."""
    ks = None
    pending = []   # decisions collected during the current kyoku

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            t = ev["type"]

            if t == "start_kyoku":
                ks = KyokuState(ev)
                pending = []

            elif ks is None:
                continue

            elif t == "tsumo":
                actor, pai = ev["actor"], ev["pai"]
                tid, aka = mjai_to_tile(pai)
                if tid is not None:
                    ks.hands[actor][tid] += 1
                    if aka:
                        ks.aka[actor].add(tid)
                ks.draws_this_kyoku += 1

            elif t == "dahai":
                actor, pai = ev["actor"], ev["pai"]
                tid, aka = mjai_to_tile(pai)
                channels, scalars = encode_state(actor, ks)
                pending.append({
                    "actor": actor,
                    "channels": channels,
                    "scalars": scalars,
                    "policy": tid,
                    "tsumogiri": 1 if ev.get("tsumogiri") else 0,
                })
                ks.hands[actor][tid] -= 1
                if aka and tid in ks.aka[actor]:
                    ks.aka[actor].discard(tid)
                ks.discards[actor][tid] += 1
                ks.discard_seq[actor].append(tid)

            elif t in ("chi", "pon", "kan", "ankan", "kakan", "daiminkan"):
                actor  = ev["actor"]
                target = ev.get("target")
                pai    = ev.get("pai")
                consumed = ev.get("consumed", [])
                if pai is not None and target is not None and target != actor:
                    tid, _ = mjai_to_tile(pai)
                    if tid is not None:
                        if ks.discard_seq[target] and ks.discard_seq[target][-1] == tid:
                            ks.discard_seq[target].pop()
                            ks.discards[target][tid] -= 1
                        ks.melds[actor][tid] += 1
                for c in consumed:
                    tid, aka = mjai_to_tile(c)
                    if tid is None:
                        continue
                    if ks.hands[actor][tid] > 0:
                        ks.hands[actor][tid] -= 1
                        if aka:
                            ks.aka[actor].discard(tid)
                    ks.melds[actor][tid] += 1

            elif t == "reach_accepted":
                ks.riichi[ev["actor"]] = True

            elif t == "dora":
                tid, _ = mjai_to_tile(ev.get("dora_marker", ev.get("pai")))
                if tid is not None:
                    ks.dora_ind[tid] += 1

            elif t in ("hora", "ryukyoku"):
                deltas = ev.get("deltas")
                if deltas:
                    for i in range(4):
                        ks.kyoku_deltas[i] += deltas[i]

            elif t == "end_kyoku":
                for d in pending:
                    d["value"] = float(ks.kyoku_deltas[d["actor"]])
                    yield d
                pending = []
                ks = None


def iter_files(years):
    for y in years:
        d = RAW_DIR / y
        if not d.exists():
            print(f"[warn] {d} not found, skipping year {y}")
            continue
        yield from sorted(d.glob("*.mjson"))


class ShardWriter:
    def __init__(self, out_dir: Path, shard_size: int, prefix: str = "shard"):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        self.prefix = prefix
        self.shard_idx = 0
        self._reset_buffers()

    def _reset_buffers(self):
        self.channels  = []
        self.scalars   = []
        self.policy    = []
        self.tsumogiri = []
        self.value     = []

    def add(self, d):
        self.channels.append(d["channels"])
        self.scalars.append(d["scalars"])
        self.policy.append(d["policy"])
        self.tsumogiri.append(d["tsumogiri"])
        self.value.append(d["value"])
        if len(self.policy) >= self.shard_size:
            self.flush()

    def flush(self):
        if not self.policy:
            return
        path = self.out_dir / f"{self.prefix}_{self.shard_idx:05d}.npz"
        np.savez_compressed(
            path,
            channels=np.stack(self.channels),
            scalars=np.stack(self.scalars),
            policy=np.array(self.policy, dtype=np.uint8),
            tsumogiri=np.array(self.tsumogiri, dtype=np.uint8),
            value=np.array(self.value, dtype=np.float32),
        )
        print(f"  wrote {path.name}  ({len(self.policy)} samples)")
        self.shard_idx += 1
        self._reset_buffers()


def _process_chunk(worker_id: int, files, out_dir: str, shard_size: int):
    """Runs in a worker process: parse an independent slice of game files and
    write its own shard files (prefixed by worker_id, so workers never collide)."""
    writer = ShardWriter(Path(out_dir), shard_size, prefix=f"shard_w{worker_id}")
    n_games, n_decisions, n_errors = 0, 0, 0
    t0 = time.time()

    for i, path in enumerate(files):
        try:
            for d in parse_game(path):
                writer.add(d)
                n_decisions += 1
            n_games += 1
        except Exception as e:
            n_errors += 1
            if n_errors <= 10:
                print(f"[w{worker_id}] [error] {path.name}: {e}")

        if (i + 1) % 2000 == 0:
            dt = time.time() - t0
            print(f"[w{worker_id}] [{i+1}/{len(files)}] games={n_games} decisions={n_decisions} "
                  f"errors={n_errors}  ({dt:.0f}s, {n_decisions/max(dt,1e-9):.0f} samples/s)")

    writer.flush()
    return n_games, n_decisions, n_errors


def main():
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", default=["2025"])
    ap.add_argument("--limit", type=int, default=None, help="max number of game files (smoke test)")
    ap.add_argument("--shard-size", type=int, default=200_000)
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    args = ap.parse_args()

    files = list(iter_files(args.years))
    if args.limit:
        files = files[:args.limit]
    print(f"Found {len(files)} game files across years {args.years}, using {args.workers} worker process(es)")

    t0 = time.time()
    if args.workers <= 1 or len(files) < args.workers:
        results = [_process_chunk(0, files, args.out, args.shard_size)]
    else:
        chunks = [files[i::args.workers] for i in range(args.workers)]
        with mp.Pool(processes=args.workers) as pool:
            results = pool.starmap(
                _process_chunk,
                [(w, chunk, args.out, args.shard_size) for w, chunk in enumerate(chunks)],
            )

    n_games   = sum(r[0] for r in results)
    n_decisions = sum(r[1] for r in results)
    n_errors  = sum(r[2] for r in results)
    dt = time.time() - t0
    print(f"\nDone. games={n_games} decisions={n_decisions} errors={n_errors}  "
          f"({dt:.0f}s total, {n_decisions/max(dt,1e-9):.0f} samples/s)")


if __name__ == "__main__":
    main()
