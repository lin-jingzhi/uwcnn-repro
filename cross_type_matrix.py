# -*- coding: utf-8 -*-
"""
跨水体泛化矩阵 —— N 个按水体类型训练的模型 × N 类测试集。

回答的问题：模型只在自己训练的水体上有效，还是换一种水体也能用？
v2 数据只有 8 类（I II III 1 3 5 7 9，IA/IB 与 I 相似、未做 v2），所以是 8×8。

做法：
- 对每个「测试水体」只加载一次验证集（preload），循环所有模型前向，
  避免每个模型重复读 2495 对图片。
- 指标口径与 eval.py 完全一致：PSNR L=1 整图三通道；SSIM K1=0.01 K2=0.03。
- 同时记录原始水下图的基线（psnr_in / ssim_in）。

输出：
- D:/DevEnv/Runs/results/cross_matrix_v2_val.csv   （长表：每行 一个目标水体×一个模型）
- D:/DevEnv/Runs/figures/fig_cross_matrix_v2.png   （PSNR / SSIM 两张热力图）

用法：
    python cross_type_matrix.py
    python cross_type_matrix.py --split val
"""

import argparse
import csv
import os

import torch
from torch.utils.data import DataLoader

from data import UnderwaterDataset
from losses.ssim import ssim
from models import build_model
from eval import psnr_per_image

DATA_ROOT = r"D:\DevEnv\Datasets\synthetic_v2"
CKPT_ROOT = r"D:\DevEnv\Runs\checkpoints"
RESULT_ROOT = r"D:\DevEnv\Runs\results"
FIG_DIR = r"D:\DevEnv\Runs\figures"
TYPES8 = ["I", "II", "III", "1", "3", "5", "7", "9"]


def load_models(types, device):
    models = {}
    for t in types:
        ckpt = os.path.join(CKPT_ROOT, f"type_{t}_v2", "best.pth")
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"缺少 v2 权重: {ckpt}")
        m = build_model().to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device))
        m.eval()
        models[t] = m
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DATA_ROOT)
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--types", default=",".join(TYPES8))
    args = ap.parse_args()
    types = [t for t in args.types.split(",") if t]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  types={types}  data={args.data_root}/{args.split}")
    models = load_models(types, device)

    rows = []
    psnr_mat = {mt: {} for mt in types}
    ssim_mat = {mt: {} for mt in types}
    base = {}

    for tt in types:
        ds = UnderwaterDataset(args.data_root, tt, args.split, preload=True)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        n = len(ds)
        acc = {mt: [0.0, 0.0] for mt in types}
        acc_in = [0.0, 0.0]
        seen = 0
        with torch.no_grad():
            for under, clear in loader:
                under_d, clear_d = under.to(device), clear.to(device)
                b = under_d.size(0)
                pin = psnr_per_image(under_d, clear_d)
                sin = ssim(under_d, clear_d, c1=0.01, c2=0.03, size_average=False)
                acc_in[0] += float(pin.sum())
                acc_in[1] += float(sin.sum())
                for mt in types:
                    out = models[mt](under_d).clamp(0, 1)
                    po = psnr_per_image(out, clear_d)
                    so = ssim(out, clear_d, c1=0.01, c2=0.03, size_average=False)
                    acc[mt][0] += float(po.sum())
                    acc[mt][1] += float(so.sum())
                seen += b
        assert seen == n, (seen, n)
        base[tt] = (acc_in[0] / n, acc_in[1] / n)
        for mt in types:
            p, s = acc[mt][0] / n, acc[mt][1] / n
            psnr_mat[mt][tt] = p
            ssim_mat[mt][tt] = s
            rows.append({
                "target_type": tt, "model_type": mt,
                "psnr_in": base[tt][0], "ssim_in": base[tt][1],
                "psnr_out": p, "ssim_out": s,
                "psnr_gain": p - base[tt][0], "ssim_gain": s - base[tt][1],
                "same_type": int(tt == mt),
            })
        print(f"  [{tt}] n={n}  raw PSNR={base[tt][0]:.3f}  " +
              " ".join(f"{mt}:{psnr_mat[mt][tt]:.2f}" for mt in types), flush=True)

    os.makedirs(RESULT_ROOT, exist_ok=True)
    out_csv = os.path.join(RESULT_ROOT, "cross_matrix_v2_val.csv")
    fields = ["target_type", "model_type", "psnr_in", "ssim_in", "psnr_out",
              "ssim_out", "psnr_gain", "ssim_gain", "same_type"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})

    # 矩阵打印 + 统计
    print("\nPSNR 矩阵 (行=测试水体, 列=模型水体):")
    print("test\\model " + " ".join(f"{t:>7s}" for t in types))
    for tt in types:
        print(f"{tt:>10s} " + " ".join(f"{psnr_mat[mt][tt]:7.3f}" for mt in types))
    diag_p = [psnr_mat[t][t] for t in types]
    off_p = [psnr_mat[mt][tt] for tt in types for mt in types if tt != mt]
    diag_s = [ssim_mat[t][t] for t in types]
    off_s = [ssim_mat[mt][tt] for tt in types for mt in types if tt != mt]
    best_is_match = sum(
        1 for tt in types if max(types, key=lambda mt: psnr_mat[mt][tt]) == tt
    )
    print(f"\n对角(同类模型) PSNR 均值 {sum(diag_p)/len(diag_p):.3f}；非对角 {sum(off_p)/len(off_p):.3f}；"
          f"差 {sum(diag_p)/len(diag_p) - sum(off_p)/len(off_p):+.3f} dB")
    print(f"对角 SSIM 均值 {sum(diag_s)/len(diag_s):.4f}；非对角 {sum(off_s)/len(off_s):.4f}；"
          f"差 {sum(diag_s)/len(diag_s) - sum(off_s)/len(off_s):+.4f}")
    print(f"每类测试集中 PSNR 最高的模型正好是同类模型的类数: {best_is_match}/{len(types)}")
    # 每个模型在自己类 vs 其他类上的平均表现
    print("\n每个模型: 本类 PSNR / 对其余 7 类的平均 PSNR / 差值")
    for mt in types:
        own = psnr_mat[mt][mt]
        other = sum(psnr_mat[mt][tt] for tt in types if tt != mt) / (len(types) - 1)
        print(f"  Type-{mt:<3s} own={own:7.3f}  other={other:7.3f}  gap={own-other:+6.3f}")
    print(f"\n逐对结果已写入: {out_csv}")

    # 热力图
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=200)
        for ax, mat, title, fmt in [
            (axes[0], psnr_mat, "(a) 增强 PSNR (dB)", "{:.2f}"),
            (axes[1], ssim_mat, "(b) 增强 SSIM", "{:.3f}"),
        ]:
            arr = np.array([[mat[mt][tt] for mt in types] for tt in types], dtype=float)
            im = ax.imshow(arr, cmap="YlGnBu", aspect="equal")
            ax.set_xticks(range(len(types))); ax.set_xticklabels(types, fontsize=8)
            ax.set_yticks(range(len(types))); ax.set_yticklabels(types, fontsize=8)
            ax.set_xlabel("模型训练水体", fontsize=9)
            ax.set_ylabel("测试集水体", fontsize=9)
            ax.set_title(title, fontsize=10)
            lo, hi = arr.min(), arr.max()
            for i in range(len(types)):
                for j in range(len(types)):
                    v = arr[i, j]
                    ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6.6,
                            color="white" if v > lo + 0.6 * (hi - lo) else "#1b1b1b")
            # 对角框
            for k in range(len(types)):
                ax.add_patch(plt.Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False,
                                           edgecolor="#e11d48", linewidth=1.6))
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        fig.tight_layout()
        os.makedirs(FIG_DIR, exist_ok=True)
        out_fig = os.path.join(FIG_DIR, "fig_cross_matrix_v2.png")
        fig.savefig(out_fig)
        plt.close(fig)
        print(f"热力图已写入: {out_fig}")
    except Exception as e:
        print(f"[warn] 画图失败（数据 CSV 已保存）: {e}")


if __name__ == "__main__":
    main()
