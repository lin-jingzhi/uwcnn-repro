# -*- coding: utf-8 -*-
"""v1 / v2 / 论文 三组对照图（存到 Runs/figures/）。

v1 = 原合成（B 常数、深度×U(0.5,3)），v2 = 修正合成（B~U(0.8,1)、深度×U(0.4,0.6)）。
数值全部直接读 Runs/results 下的逐图 CSV，不手抄，避免写出过期数字。

用法: python make_figures_v2.py
"""
import csv
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from models.uwcnn import build_model

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

FIG_DIR = r"D:\DevEnv\Runs\figures"
RES = r"D:\DevEnv\Runs\results"
CKPT = r"D:\DevEnv\Runs\checkpoints"
DATA_V1 = r"D:\DevEnv\Datasets\synthetic"
DATA_V2 = r"D:\DevEnv\Datasets\synthetic_v2"

TYPES8 = ["I", "II", "III", "1", "3", "5", "7", "9"]
PAPER = {  # 论文 Table 2, Ours(UWCNN)
    "I": (25.927, 0.9376), "II": (24.817, 0.9236), "III": (22.633, 0.8795),
    "1": (21.790, 0.8558), "3": (20.251, 0.7951), "5": (17.517, 0.7266),
    "7": (14.219, 0.6070), "9": (13.232, 0.4920),
}
PAPER_RAW = {
    "I": 17.356, "II": 20.595, "III": 16.556, "1": 15.535,
    "3": 14.688, "5": 12.142, "7": 10.171, "9": 9.502,
}


def csv_path(t, v2):
    if not v2:
        return os.path.join(RES, "metrics_I_val.csv" if t == "I" else f"metrics_type_{t}_val.csv")
    return os.path.join(RES, f"metrics_type_{t}_v2_val.csv")


def means(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    n = len(rows)
    m = lambda c: sum(float(r[c]) for r in rows) / n
    return m("psnr_in"), m("psnr_out"), m("ssim_out")


def main():
    v1 = {t: means(csv_path(t, False)) for t in TYPES8}
    v2 = {t: means(csv_path(t, True)) for t in TYPES8}

    x = np.arange(len(TYPES8))
    w = 0.26
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0), dpi=200)

    ax = axes[0]
    p = [PAPER[t][0] for t in TYPES8]
    a = [v1[t][1] for t in TYPES8]
    b = [v2[t][1] for t in TYPES8]
    ax.bar(x - w, p, w, label="论文 Table 2", color="#9aa1ab")
    ax.bar(x, a, w, label="v1 原合成", color="#93b4f5")
    ax.bar(x + w, b, w, label="v2 修正合成", color="#2563eb")
    ax.set_xticks(x); ax.set_xticklabels(TYPES8, fontsize=9)
    ax.set_ylabel("PSNR (dB)", fontsize=9)
    ax.set_title("(a) 合成方案修正前后的增强 PSNR", fontsize=10)
    ax.set_ylim(10, 30)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    for bars in ax.containers:
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.18,
                    f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=5.8)

    ax = axes[1]
    pg = [PAPER[t][0] - PAPER_RAW[t] for t in TYPES8]
    g1 = [v1[t][1] - v1[t][0] for t in TYPES8]
    g2 = [v2[t][1] - v2[t][0] for t in TYPES8]
    ax.bar(x - w, pg, w, label="论文", color="#9aa1ab")
    ax.bar(x, g1, w, label="v1 原合成", color="#93b4f5")
    ax.bar(x + w, g2, w, label="v2 修正合成", color="#2563eb")
    ax.set_xticks(x); ax.set_xticklabels(TYPES8, fontsize=9)
    ax.set_ylabel("模型增益 = 增强 − 原始 (dB)", fontsize=9)
    ax.set_title("(b) 模型增益：我们系统性更高", fontsize=10)
    ax.set_ylim(0, 13)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    for bars in ax.containers:
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.12,
                    f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=5.8)

    for ax in axes:
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_v2_compare.png"))
    plt.close(fig)

    # 定性：同一张 Type-7 输入，v1 与 v2 模型输出对比
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m1 = build_model().to(device); m1.load_state_dict(torch.load(os.path.join(CKPT, "type_7", "best.pth"), map_location=device)); m1.eval()
    m2 = build_model().to(device); m2.load_state_dict(torch.load(os.path.join(CKPT, "type_7_v2", "best.pth"), map_location=device)); m2.eval()

    def rd(p):
        return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    def enh(m, rgb):
        h0, w0 = rgb.shape[:2]
        s = cv2.resize(rgb, (310, 230), interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(s).permute(2, 0, 1)[None].to(device)
        with torch.no_grad():
            o = m(t).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        return cv2.resize(o, (w0, h0), interpolation=cv2.INTER_CUBIC)

    u1 = rd(os.path.join(DATA_V1, "7", "val", "underwater", "00007.png"))
    c1 = rd(os.path.join(DATA_V1, "7", "val", "clear", "00007.png"))
    u2 = rd(os.path.join(DATA_V2, "7", "val", "underwater", "00007.png"))
    e1, e2 = enh(m1, u1), enh(m2, u2)

    cols = [(u1, "v1 输入"), (e1, "v1 增强"), (u2, "v2 输入"), (e2, "v2 增强"), (c1, "真值")]
    fig, axes = plt.subplots(1, 5, figsize=(12.5, 2.9), dpi=200)
    for ax, (img, name) in zip(axes, cols):
        ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(name, fontsize=9)
    ps = lambda a, b: 10 * np.log10(1 / ((a - b) ** 2).mean())
    axes[0].set_xlabel(f"PSNR {ps(u1, c1):.2f}", fontsize=8)
    axes[1].set_xlabel(f"PSNR {ps(e1, c1):.2f}", fontsize=8)
    axes[2].set_xlabel(f"PSNR {ps(u2, c1):.2f}", fontsize=8)
    axes[3].set_xlabel(f"PSNR {ps(e2, c1):.2f}", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_v2_qualitative.png"))
    plt.close(fig)
    print("figures ->", FIG_DIR)


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    main()
