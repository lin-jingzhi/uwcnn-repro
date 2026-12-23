# -*- coding: utf-8 -*-
"""评估多个权重快照在验证集上的 PSNR / SSIM（诊断用）。

用法：
    python eval_snapshots.py --type 7 --data-root D:/DevEnv/Datasets/synthetic_v2 \
        --ckpts D:/DevEnv/Runs/checkpoints/type_7_v2_ep/ep01.pth ... 
    也可 --glob "D:/DevEnv/Runs/checkpoints/type_7_v2_ep/ep*.pth"
"""
import argparse
import glob
import os

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from models import build_model
from losses.ssim import ssim
from data import UnderwaterDataset


def evaluate(model, loader, device):
    ps, ss = [], []
    with torch.no_grad():
        for under, clear in loader:
            under, clear = under.to(device), clear.to(device)
            out = model(under).clamp(0, 1)
            mse = ((out - clear) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-12)
            ps.append((10 * torch.log10(1 / mse)).cpu().numpy())
            ss.append(ssim(out, clear, c1=0.01, c2=0.03, size_average=False).cpu().numpy())
    return float(np.concatenate(ps).mean()), float(np.concatenate(ss).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--type", required=True)
    p.add_argument("--data-root", default=r"D:\DevEnv\Datasets\synthetic_v2")
    p.add_argument("--ckpts", nargs="*", default=None)
    p.add_argument("--glob", default=None)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    ckpts = args.ckpts or []
    if args.glob:
        ckpts += sorted(glob.glob(args.glob))
    if not ckpts:
        raise SystemExit("给 --ckpts 或 --glob")
    ckpts = [c for c in dict.fromkeys(ckpts) if os.path.isfile(c)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = UnderwaterDataset(args.data_root, args.type, "val", preload=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    print(f"验证集 {len(ds)} 张；{len(ckpts)} 个快照；device={device}")
    print(f"{'权重':<14}{'PSNR':>8}{'SSIM':>9}")
    model = build_model().to(device)
    for c in ckpts:
        model.load_state_dict(torch.load(c, map_location=device))
        model.eval()
        ps, ss = evaluate(model, loader, device)
        print(f"{os.path.basename(c):<14}{ps:8.3f}{ss:9.4f}")


if __name__ == "__main__":
    main()
