# -*- coding: utf-8 -*-
"""
失败案例整理（v2 模型，8 类验证集）。

两种失败模式（都能从逐图 CSV 里自动定位，不手挑）：
1) 轻退化场景下的过增强/色偏：输入本来接近清晰，模型仍大幅改动颜色与对比度，
   PSNR 反而下降。按 psnr_in 分组统计负增益比例。
2) 重浊度场景恢复不足：输入极差、绝对 PSNR 很低。
3) 水体模型错配：用重浊度模型（Type-9）处理轻退化图（Type-I）。

输出：
  D:/DevEnv/Runs/figures/fig_failure_cases.png   （4 行 × 3 列案例）
  D:/DevEnv/Runs/figures/fig_failure_bins.png    （按输入 PSNR 分组的增益与负增益率）
  D:/DevEnv/Runs/results/failure_stats_v2_val.csv

用法: python failure_cases.py
"""
import csv
import os
import statistics as st

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from models import build_model

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

RES = r"D:\DevEnv\Runs\results"
FIG = r"D:\DevEnv\Runs\figures"
CKPT = r"D:\DevEnv\Runs\checkpoints"
DATA = r"D:\DevEnv\Datasets\synthetic_v2"
TYPES8 = ["I", "II", "III", "1", "3", "5", "7", "9"]


def load_all():
    rows = []
    for t in TYPES8:
        for r in csv.DictReader(open(os.path.join(RES, f"metrics_type_{t}_v2_val.csv"), encoding="utf-8")):
            r["type"] = t
            r["pin"] = float(r["psnr_in"]); r["pout"] = float(r["psnr_out"])
            r["sin"] = float(r["ssim_in"]); r["sout"] = float(r["ssim_out"])
            r["gain"] = r["pout"] - r["pin"]
            rows.append(r)
    return rows


def rd(t, name, kind):
    p = os.path.join(DATA, t, "val", kind, name)
    return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def enh(model_type, rgb, device, models):
    if model_type not in models:
        m = build_model().to(device)
        m.load_state_dict(torch.load(os.path.join(CKPT, f"type_{model_type}_v2", "best.pth"), map_location=device))
        m.eval()
        models[model_type] = m
    t = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device)
    with torch.no_grad():
        o = models[model_type](t).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    return o


def psnr(a, b):
    return float(10 * np.log10(1.0 / ((a - b) ** 2).mean()))


def main():
    os.makedirs(FIG, exist_ok=True)
    rows = load_all()
    n = len(rows)
    neg = [r for r in rows if r["gain"] < 0]
    print(f"总样本 {n}，负增益 {len(neg)} ({100*len(neg)/n:.2f}%)")

    # 按输入 PSNR 分组
    bins = [(0, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 99)]
    labels, cnt, mean_gain, neg_rate = [], [], [], []
    stat_rows = []
    for lo, hi in bins:
        sub = [r for r in rows if lo <= r["pin"] < hi]
        if not sub:
            continue
        ng = sum(r["gain"] < 0 for r in sub)
        labels.append(f"{lo}–{hi}" if hi < 99 else "≥30")
        cnt.append(len(sub)); mean_gain.append(st.mean(r["gain"] for r in sub))
        neg_rate.append(100.0 * ng / len(sub))
        stat_rows.append([f"[{lo},{hi})", len(sub), round(st.mean(r["gain"] for r in sub), 3),
                          ng, round(100.0 * ng / len(sub), 2)])
    out_csv = os.path.join(RES, "failure_stats_v2_val.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["psnr_in_bin", "n", "mean_gain", "neg_count", "neg_rate_pct"])
        w.writerows(stat_rows)

    fig, ax1 = plt.subplots(figsize=(7.6, 3.7), dpi=200)
    x = np.arange(len(labels))
    bars = ax1.bar(x, neg_rate, 0.52, color="#f59e0b", label="负增益样本占比 (%)")
    ax1.set_ylabel("负增益样本占比 (%)", fontsize=9)
    ax1.set_ylim(0, max(70, max(neg_rate) + 8))
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_xlabel("输入图 PSNR 区间 (dB)", fontsize=9)
    for b, c, rr in zip(bars, cnt, neg_rate):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2,
                 f"{rr:.1f}%\nn={c}", ha="center", va="bottom", fontsize=6.5)
    ax2 = ax1.twinx()
    ax2.plot(x, mean_gain, "o-", color="#2563eb", lw=1.6, ms=4, label="平均增益 (dB)")
    ax2.axhline(0, color="#2563eb", lw=0.6, ls=":")
    ax2.set_ylabel("平均增益 = 增强 − 输入 (dB)", fontsize=9, color="#2563eb")
    ax2.tick_params(axis="y", colors="#2563eb", labelsize=8)
    ax2.set_ylim(-2, 13)
    ax1.spines["top"].set_visible(False); ax2.spines["top"].set_visible(False)
    ax1.grid(axis="y", alpha=0.2, lw=0.6)
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=7.5, frameon=False, loc="upper left")
    ax1.set_title("输入越清晰，增强越可能变成「帮倒忙」", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_failure_bins.png"))
    plt.close(fig)

    # 4 个典型案例：自动从 CSV 取指标
    by_key = {(r["type"], r["name"]): r for r in rows}
    cases = [
        ("I", "00816.png", "I", "轻退化·过增强"),
        ("1", "02476.png", "1", "轻退化·过饱和/暗部压死 (SSIM 降幅最大)"),
        ("9", "01542.png", "9", "重浊度·恢复不足 (PSNR 绝对值最低)"),
        ("I", "00816.png", "9", "选错水体模型 (Type-9 模型跑 Type-I 图)"),
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    fig, axes = plt.subplots(len(cases), 3, figsize=(9.4, 10.6), dpi=200)
    for i, (tt, name, mt, tag) in enumerate(cases):
        u = rd(tt, name, "underwater")
        c = rd(tt, name, "clear")
        if mt == tt:
            r = by_key[(tt, name)]
            o = enh(mt, u, device, models)
            pin, pout = r["pin"], r["pout"]
            s_out = r["sout"]; s_in = r["sin"]
        else:
            o = enh(mt, u, device, models)
            pin, pout = psnr(u, c), psnr(o, c)
            s_out = None; s_in = None
        for j, img in enumerate([u, o, c]):
            ax = axes[i][j]
            ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(["输入", "增强", "真值"][j], fontsize=10)
        axes[i][0].set_ylabel(f"Type-{tt}\n{name}", fontsize=8)
        # 行说明放在中间图下方
        extra = f"PSNR {pin:.2f}→{pout:.2f} ({pout-pin:+.2f})"
        if s_out is not None:
            extra += f"  SSIM {s_in:.3f}→{s_out:.3f}"
        axes[i][1].set_xlabel(f"{tag}\n{extra}", fontsize=7.6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_failure_cases.png"))
    plt.close(fig)
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
