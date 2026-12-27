"""
train.py
Supervised training of DiscardNet on the Tenhou MJAI dataset built by
build_dataset.py: behavior-cloning policy (predict the tile a real
player discarded) + value regression (predict that kyoku's score delta).

Usage:
    python training/discard_net/train.py
    python training/discard_net/train.py --channels 128 --blocks 8 --epochs 10 --batch-size 1024
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.discard_model import DiscardNet

DATA_DIR = PROJECT_ROOT / "dataset" / "tenhou" / "processed"
OUT_DIR  = PROJECT_ROOT / "runs" / "discard_net"
VALUE_SCALE = 8000.0   # normalize score-delta labels to roughly unit scale


def load_shards(data_dir: Path, val_frac: float = 0.1, seed: int = 0):
    files = sorted(data_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No shard files found in {data_dir}")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(files))
    n_val = max(1, int(len(files) * val_frac))
    val_files   = [files[i] for i in idx[:n_val]]
    train_files = [files[i] for i in idx[n_val:]]

    def _load(flist):
        chs, scs, pols, vals = [], [], [], []
        for f in flist:
            d = np.load(f)
            chs.append(d["channels"])
            scs.append(d["scalars"])
            pols.append(d["policy"])
            vals.append(d["value"])
        return (np.concatenate(chs), np.concatenate(scs),
                np.concatenate(pols), np.concatenate(vals))

    print(f"Loading {len(train_files)} train shards, {len(val_files)} val shards...")
    train = _load(train_files)
    val   = _load(val_files)
    print(f"train samples={len(train[2])}  val samples={len(val[2])}")
    return train, val


def make_loader(arrs, batch_size, shuffle):
    channels, scalars, policy, value = arrs
    # Keep CPU-resident tensors in their compact dtypes (uint8 / float16) -- upcasting the
    # whole dataset to float32 here would balloon channels from ~3.1GB to ~12.4GB, which is
    # enough to exhaust RAM on memory-constrained environments (e.g. Colab free tier's 12.7GB).
    # The float32 conversion happens per-batch instead, in run_epoch after .to(device).
    ds = TensorDataset(
        torch.from_numpy(channels),          # uint8
        torch.from_numpy(scalars),           # float16
        torch.from_numpy(policy).long(),
        torch.from_numpy(value).float() / VALUE_SCALE,
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                       num_workers=0, pin_memory=True, drop_last=shuffle)


def run_epoch(model, loader, device, optimizer=None, value_weight=0.5, use_amp=False, scaler=None):
    train = optimizer is not None
    model.train(train)
    ce = nn.CrossEntropyLoss()
    mse = nn.MSELoss()
    use_amp = use_amp and device.type == "cuda"
    is_cuda = device.type == "cuda"

    total_loss = total_pcorrect = total_n = 0
    total_vabs = 0.0
    data_time = compute_time = 0.0

    t_prev = time.time()
    for channels, scalars, policy, value in loader:
        if is_cuda:
            torch.cuda.synchronize()
        t_batch_start = time.time()
        data_time += t_batch_start - t_prev

        # Per-batch dtype upcast (cheap at batch scale) -- keeps the full dataset compact in CPU RAM.
        channels = channels.to(device, non_blocking=True).float() / 4.0
        scalars  = scalars.to(device, non_blocking=True).float()
        policy, value = policy.to(device, non_blocking=True), value.to(device, non_blocking=True)

        with torch.set_grad_enabled(train):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits, vpred = model(channels, scalars)
                ploss = ce(logits, policy)
                vloss = mse(vpred, value)
                loss = ploss + value_weight * vloss

        if train:
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        bs = policy.size(0)
        total_loss += loss.item() * bs
        total_pcorrect += (logits.argmax(dim=1) == policy).sum().item()
        total_vabs += (vpred - value).abs().sum().item() * VALUE_SCALE
        total_n += bs

        if is_cuda:
            torch.cuda.synchronize()
        t_prev = time.time()
        compute_time += t_prev - t_batch_start

    return {
        "loss": total_loss / total_n,
        "policy_acc": total_pcorrect / total_n,
        "value_mae_pts": total_vabs / total_n,
        "data_time": data_time,
        "compute_time": compute_time,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--resume", default=None, help="path to a checkpoint (.pt) to resume from")
    ap.add_argument("--amp", action="store_true", help="enable mixed-precision training (cuda only)")
    ap.add_argument("--max-hours", type=float, default=None,
                     help="stop once this wall-clock budget is used up (checked after each epoch, "
                          "based on the observed average epoch time so far)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    train_arrs, val_arrs = load_shards(Path(args.data_dir), args.val_frac)
    train_loader = make_loader(train_arrs, args.batch_size, shuffle=True)
    val_loader   = make_loader(val_arrs, args.batch_size, shuffle=False)

    model = DiscardNet(channels=args.channels, n_blocks=args.blocks, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params/1e6:.2f}M  (dropout={args.dropout}, weight_decay={args.weight_decay})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if use_amp else None
    print(f"amp: {use_amp}")

    start_epoch = 1
    best_val_loss = float("inf")
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        if ck.get("channels", args.channels) != args.channels or ck.get("blocks", args.blocks) != args.blocks:
            raise ValueError(
                f"checkpoint architecture (channels={ck.get('channels')}, blocks={ck.get('blocks')}) "
                f"doesn't match --channels {args.channels} --blocks {args.blocks}")
        model.load_state_dict(ck["model_state"])
        if "optimizer_state" in ck:
            optimizer.load_state_dict(ck["optimizer_state"])
        else:                                   # released weights: no optimizer state
            for g in optimizer.param_groups:
                g["initial_lr"] = args.lr
        start_epoch = ck["epoch"] + 1
        best_val_loss = ck.get("best_val_loss", ck.get("val_loss", float("inf")))
        print(f"Resumed from {args.resume} at epoch {ck['epoch']} "
              f"(val_loss={ck.get('val_loss'):.4f}), continuing from epoch {start_epoch}")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, last_epoch=start_epoch - 2)

    run_start = time.time()
    epochs_done_this_run = 0
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, device, optimizer, args.value_weight, use_amp, scaler)
        va = run_epoch(model, val_loader, device, None, args.value_weight, use_amp)
        scheduler.step()
        dt = time.time() - t0
        epochs_done_this_run += 1

        total_dt = tr["data_time"] + tr["compute_time"] + va["data_time"] + va["compute_time"]
        data_pct = 100 * (tr["data_time"] + va["data_time"]) / total_dt if total_dt > 0 else 0.0
        compute_pct = 100 - data_pct
        print(f"[epoch {epoch}/{args.epochs}] "
              f"train loss={tr['loss']:.4f} acc={tr['policy_acc']:.3f} mae={tr['value_mae_pts']:.0f} | "
              f"val loss={va['loss']:.4f} acc={va['policy_acc']:.3f} mae={va['value_mae_pts']:.0f} "
              f"({dt:.0f}s)")
        print(f"  timing: data={data_pct:.1f}%  compute={compute_pct:.1f}%  "
              f"(train {tr['data_time']:.0f}s data / {tr['compute_time']:.0f}s compute, "
              f"val {va['data_time']:.0f}s data / {va['compute_time']:.0f}s compute)")

        ckpt = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "channels": args.channels,
            "blocks": args.blocks,
            "dropout": args.dropout,
            "epoch": epoch,
            "val_loss": va["loss"],
            "best_val_loss": best_val_loss,
        }
        torch.save(ckpt, out_dir / "last.pt")
        if va["loss"] < best_val_loss:
            best_val_loss = va["loss"]
            ckpt["best_val_loss"] = best_val_loss
            torch.save(ckpt, out_dir / "best.pt")
            print(f"  -> new best (val loss {best_val_loss:.4f}), saved best.pt")

        if args.max_hours is not None:
            elapsed = time.time() - run_start
            avg_epoch_time = elapsed / epochs_done_this_run
            budget = args.max_hours * 3600
            if elapsed + avg_epoch_time > budget:
                print(f"\nTime budget ({args.max_hours}h) reached: {elapsed/3600:.2f}h used, "
                      f"avg {avg_epoch_time/60:.1f} min/epoch -- next epoch likely won't fit. Stopping at epoch {epoch}.")
                break

    print(f"\nDone. Best val loss: {best_val_loss:.4f}. Checkpoints in {out_dir}")


if __name__ == "__main__":
    main()
