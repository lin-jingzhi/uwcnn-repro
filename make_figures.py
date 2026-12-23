# -*- coding: utf-8 -*-
"""生成复现报告用的三张图（存到 Runs/figures/）。

用法: python make_figures.py
依赖: matplotlib / numpy / opencv-python（uw-light 环境已装）
"""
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
CKPT = r"D:\DevEnv\Runs\checkpoints"
DATA = r"D:\DevEnv\Datasets\synthetic"

TYPES8 = ["I", "II", "III", "1", "3", "5", "7", "9"]
OURS_P = [27.372, 24.680, 22.152, 22.077, 20.502, 19.982, 19.392, 18.175]
PAPER_P = [25.927, 24.817, 22.633, 21.790, 20.251, 17.517, 14.219, 13.232]
OURS_S = [0.9623, 0.9339, 0.8966, 0.8994, 0.8491, 0.8071, 0.7707, 0.7075]
PAPER_S = [0.9376, 0.9236, 0.8795, 0.8558, 0.7951, 0.7266, 0.6070, 0.4920]


def fig_table2():
    x = np.arange(len(TYPES8))
    w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=200)

    ax = axes[0]
    b1 = ax.bar(x - w / 2, OURS_P, w, label="本复现", color="#2563eb")
    b2 = ax.bar(x + w / 2, PAPER_P, w, label="论文 Table 2", color="#9aa1ab")
    ax.set_xticks(x); ax.set_xticklabels(TYPES8, fontsize=9)
    ax.set_ylabel("PSNR (dB)", fontsize=9)
    ax.set_title("(a) PSNR 对照", fontsize=10)
    ax.set_ylim(10, 30)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.18,
                    f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=6)

    ax = axes[1]
    ax.bar(x - w / 2, OURS_S, w, label="本复现", color="#2563eb")
    ax.bar(x + w / 2, PAPER_S, w, label="论文 Table 2", color="#9aa1ab")
    ax.set_xticks(x); ax.set_xticklabels(TYPES8, fontsize=9)
    ax.set_ylabel("SSIM", fontsize=9)
    ax.set_title("(b) SSIM 对照", fontsize=10)
    ax.set_ylim(0.4, 1.0)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    for i, (o, p) in enumerate(zip(OURS_S, PAPER_S)):
        ax.text(i - w / 2, o + 0.008, f"{o:.2f}", ha="center", va="bottom", fontsize=6)
        ax.text(i + w / 2, p + 0.008, f"{p:.2f}", ha="center", va="bottom", fontsize=6)

    for ax in axes:
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_table2.png"))
    plt.close(fig)


def enhance_one(model, rgb, device):
    """与 infer.py 的 train 模式一致：缩到 310x230 -> 前向 -> 缩回原尺寸。"""
    h0, w0 = rgb.shape[:2]
    small = cv2.resize(rgb, (310, 230), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(small).permute(2, 0, 1)[None].to(device)
    with torch.no_grad():
        out = model(t).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    out = cv2.resize(out, (w0, h0), interpolation=cv2.INTER_CUBIC)
    return np.clip(out, 0, 1)


def read_rgb(path):
    bgr = cv2.imread(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def fig_qualitative():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = ["I", "9"]
    model_I = build_model().to(device); model_I.load_state_dict(
        torch.load(os.path.join(CKPT, "type_I", "best.pth"), map_location=device)); model_I.eval()
    model_9 = build_model().to(device); model_9.load_state_dict(
        torch.load(os.path.join(CKPT, "type_9", "best.pth"), map_location=device)); model_9.eval()
    models = {"I": model_I, "9": model_9}

    fig, axes = plt.subplots(len(rows), 3, figsize=(9.5, 6.2), dpi=200)
    for r, t in enumerate(rows):
        under = read_rgb(os.path.join(DATA, t, "val", "underwater", "00007.png"))
        clear = read_rgb(os.path.join(DATA, t, "val", "clear", "00007.png"))
        enh = enhance_one(models[t], under, device)
        for c, (img, name) in enumerate([(under, "输入：合成水下图"), (enh, "UWCNN 增强"), (clear, "真值（清晰图）")]):
            axes[r, c].imshow(img)
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(name, fontsize=9)
            if c == 0:
                axes[r, c].set_ylabel(f"Type-{t}", fontsize=10)
        psnr_in = 10 * np.log10(1 / ((under - clear) ** 2).mean())
        psnr_out = 10 * np.log10(1 / ((enh - clear) ** 2).mean())
        axes[r, 1].set_xlabel(f"PSNR {psnr_in:.2f} → {psnr_out:.2f} dB", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_qualitative.png"))
    plt.close(fig)


def fig_ablation():
    labels = ["完整模型", "去残差", "去稠密拼接", "去 SSIM 损失"]
    ours = [22.152, 22.027, 21.572, 22.620]
    paper = [22.633, 21.556, 20.289, 23.026]
    x = np.arange(len(labels)); w = 0.38
    fig, ax = plt.subplots(figsize=(6.6, 3.2), dpi=200)
    b1 = ax.bar(x - w / 2, ours, w, label="本复现", color="#2563eb")
    b2 = ax.bar(x + w / 2, paper, w, label="论文 Table 5", color="#9aa1ab")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("PSNR (dB)", fontsize=9)
    ax.set_ylim(18, 25.2)
    ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.45, 1.02))
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08,
                    f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_ablation_III.png"))
    plt.close(fig)


def fig_loss_curve():
    """Type-I 完整模型的 train/val 曲线，数值直接读 type_I_progress.json。"""
    import json
    j = json.load(open(r"D:\DevEnv\Runs\logs\type_I_progress.json", encoding="utf-8"))
    h = j["history"]
    train = [x["train"] for x in h]
    val = [x["val"] for x in h]
    ep = [x["epoch"] for x in h]
    fig, ax = plt.subplots(figsize=(6.6, 3.0), dpi=200)
    ax.plot(ep, train, marker="o", ms=3, lw=1.4, color="#2563eb", label="train loss")
    ax.plot(ep, val, marker="s", ms=3, lw=1.4, color="#c2410c", label="val loss")
    best = int(np.argmin(val)) + 1
    ax.axvline(best, ls="--", lw=0.9, color="#9aa1ab")
    ax.annotate(f"best ep{best}  {min(val):.5f}", xy=(best, min(val)), xytext=(best - 6.2, 0.064),
                fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8, color="#555"))
    ax.set_xlabel("epoch", fontsize=9); ax.set_ylabel("训练损失（MSE + SSIM）", fontsize=9)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25, lw=0.6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_loss_I.png"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    fig_table2()
    fig_qualitative()
    fig_ablation()
    fig_loss_curve()
    print("figures ->", FIG_DIR)
