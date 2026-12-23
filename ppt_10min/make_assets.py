# -*- coding: utf-8 -*-
"""生成 10 分钟汇报用的极简图表与裁图（素材统一放 assets/）。

用法：python make_assets.py
输入：D:/DevEnv/Runs/figures/*.png（原报告图）
输出：./assets/s2_case.png s4_table2_psnr.png s5_gain.png s6_matrix.png
      s7_uieb.png s8_bins.png s8_case.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "assets")
FIG = r"D:/DevEnv/Runs/figures"
os.makedirs(OUT, exist_ok=True)

# ---- 统一视觉 ----
TEAL = "#1F6F7E"
TEAL_DEEP = "#134D59"
ORANGE = "#C25A2B"
PAPER = "#D3DADD"
GRAY_LINE = "#96A4AA"
MUTED = "#5F7076"
INK = "#1F2A2E"
AXIS = "#34474D"
GRID = "#EBF0F1"
BORDER = "#C9D4D6"

plt.rcParams.update({
    "font.family": "Microsoft YaHei",
    "font.size": 12,
    "text.color": INK,
    "axes.labelcolor": AXIS,
    "axes.edgecolor": BORDER,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "axes.linewidth": 1.0,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

TYPES = ["I", "II", "III", "1", "3", "5", "7", "9"]
PAPER_PSNR = np.array([25.927, 24.817, 22.633, 21.790, 20.251, 17.517, 14.219, 13.232])
OURS_PSNR = np.array([27.372, 24.680, 22.152, 22.077, 20.502, 19.982, 19.392, 18.175])
PAPER_GAIN = np.array([8.57, 4.22, 6.08, 6.25, 5.56, 5.38, 4.05, 3.73])
V2_GAIN = np.array([9.79, 9.59, 10.08, 10.24, 9.61, 9.24, 9.64, 9.83])

F_REG = r"C:/Windows/Fonts/msyh.ttc"
F_BOLD = r"C:/Windows/Fonts/msyhbd.ttc"


def clean(ax, keep_left=False):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if not keep_left:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=11.5)
    else:
        ax.tick_params(axis="y", length=3, labelsize=11.5)
    ax.tick_params(axis="x", length=0, labelsize=12)
    ax.spines["bottom"].set_color(BORDER)


# ---- 1. s4_table2_psnr：八类 PSNR 对照 ----
def make_s4():
    fig, ax = plt.subplots(figsize=(12, 4.3))
    x = np.arange(len(TYPES))
    w = 0.36
    ax.bar(x - w / 2, PAPER_PSNR, w, color=PAPER, label="论文 Table 2", zorder=3)
    ax.bar(x + w / 2, OURS_PSNR, w, color=TEAL, label="本复现", zorder=3)
    for i in range(len(TYPES)):
        ax.text(x[i] + w / 2, OURS_PSNR[i] + 0.5, f"{OURS_PSNR[i]:.1f}",
                ha="center", va="bottom", fontsize=10.5, color=INK, fontweight="bold", zorder=4)
        from decimal import Decimal, ROUND_HALF_UP
        d = Decimal(str(round(OURS_PSNR[i] - PAPER_PSNR[i], 3))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        s = f"{d:+.2f}".replace("-", "\u2212")
        big = abs(d) >= 4
        ax.text(x[i], 32.4, s, ha="center", va="bottom", fontsize=11.5,
                color=ORANGE if big else MUTED, fontweight="bold" if big else "normal")
    ax.text(-0.68, 32.4, "\u0394", ha="right", va="bottom", fontsize=12, color=MUTED)
    ax.set_xlim(-0.55, 7.6)
    ax.set_ylim(0, 36.5)
    ax.set_yticks([0, 10, 20, 30])
    ax.yaxis.grid(True, color=GRID, lw=0.9, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(TYPES)
    ax.set_xlabel("水体类型（由清到浑）", fontsize=12, color=MUTED, labelpad=8)
    ax.set_ylabel("增强 PSNR（dB）", fontsize=12, color=MUTED, labelpad=8)
    clean(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False,
              fontsize=11.5, handlelength=1.1, columnspacing=1.4, handletextpad=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "s4_table2_psnr.png"), dpi=200, pad_inches=0.06, bbox_inches="tight")
    plt.close(fig)


# ---- 2. s5_gain：模型增益 ----
def make_s5():
    fig, ax = plt.subplots(figsize=(12, 4.3))
    x = np.arange(len(TYPES))
    ax.axhspan(V2_GAIN.min(), V2_GAIN.max(), color=TEAL, alpha=0.08, lw=0, zorder=0)
    ax.plot(x, PAPER_GAIN, color=GRAY_LINE, lw=1.8, marker="o", ms=6,
            mfc="white", mec=GRAY_LINE, mew=1.8, zorder=3)
    ax.plot(x, V2_GAIN, color=TEAL, lw=2.6, marker="o", ms=6.5,
            mfc="white", mec=TEAL, mew=2.2, zorder=4)
    # 端点数值
    ax.text(0, PAPER_GAIN[0] - 1.15, f"{PAPER_GAIN[0]:.1f}", ha="center", va="top", fontsize=11, color=MUTED)
    ax.text(7, PAPER_GAIN[7] - 1.15, f"{PAPER_GAIN[7]:.1f}", ha="center", va="top", fontsize=11, color=MUTED)
    ax.text(0, V2_GAIN[0] + 0.55, f"{V2_GAIN[0]:.1f}", ha="center", va="bottom", fontsize=11,
            color=TEAL, fontweight="bold")
    ax.text(7, V2_GAIN[7] + 0.55, f"{V2_GAIN[7]:.1f}", ha="center", va="bottom", fontsize=11,
            color=TEAL, fontweight="bold")
    # 线尾直接标注
    ax.text(7.16, V2_GAIN[7], "本复现 v2", ha="left", va="center", fontsize=12, color=TEAL, fontweight="bold")
    ax.text(7.16, PAPER_GAIN[7], "论文 Table 2", ha="left", va="center", fontsize=12, color=MUTED)
    ax.text(7.16, 6.4, "均值高约 4.3 dB", ha="left", va="center", fontsize=11, color=ORANGE)
    ax.set_xlim(-0.5, 9.05)
    ax.set_ylim(0, 12.5)
    ax.set_yticks([0, 2, 4, 6, 8, 10, 12])
    ax.yaxis.grid(True, color=GRID, lw=0.9, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(TYPES)
    ax.set_xlabel("水体类型（由清到浑）", fontsize=12, color=MUTED, labelpad=8)
    ax.set_ylabel("模型增益 = 增强 \u2212 原始（dB）", fontsize=12, color=MUTED, labelpad=8)
    clean(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "s5_gain.png"), dpi=200, pad_inches=0.06, bbox_inches="tight")
    plt.close(fig)


# ---- 3. s6_matrix：8x8 跨水体 PSNR 热力图 ----
def make_s6():
    mat = np.array([
        [31.663, 26.579, 24.286, 23.659, 21.054, 18.394, 16.689, 15.154],
        [27.109, 30.264, 27.965, 26.940, 23.208, 19.466, 17.515, 15.798],
        [22.565, 25.959, 28.169, 27.885, 24.528, 20.008, 17.883, 16.057],
        [22.085, 25.267, 27.903, 28.112, 25.095, 20.232, 17.982, 16.139],
        [17.782, 19.595, 21.622, 22.374, 25.059, 21.786, 19.038, 16.900],
        [13.921, 14.830, 15.609, 16.014, 18.384, 22.037, 20.406, 18.037],
        [10.881, 11.356, 11.585, 11.818, 12.713, 17.032, 19.991, 18.756],
        [8.485, 8.756, 8.731, 8.888, 9.118, 11.615, 16.778, 18.077],
    ])
    cmap = LinearSegmentedColormap.from_list(
        "teal_seq", ["#F2F8F8", "#CBE2E6", "#86BAC3", "#348696", "#134D59"])
    fig, ax = plt.subplots(figsize=(7.0, 5.45))
    im = ax.imshow(mat, cmap=cmap, vmin=8, vmax=32)
    for i in range(8):
        for j in range(8):
            v = mat[i, j]
            diag = i == j
            color = "#FFFFFF" if (v > 21 or diag) else "#1F3D44"
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=10.5,
                    color=color, fontweight="bold" if diag else "normal")
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=ORANGE, lw=2.2, zorder=5))
    ax.set_xticks(range(8))
    ax.set_yticks(range(8))
    ax.set_xticklabels(TYPES)
    ax.set_yticklabels(TYPES)
    ax.tick_params(length=0, labelsize=11.5, colors=AXIS, pad=6)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("模型训练水体", fontsize=12, color=MUTED, labelpad=10)
    ax.set_ylabel("测试水体", fontsize=12, color=MUTED, labelpad=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03, ticks=[10, 15, 20, 25, 30])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=10, colors=AXIS)
    cb.set_label("PSNR（dB）", fontsize=11, color=MUTED, labelpad=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "s6_matrix.png"), dpi=200, pad_inches=0.06, bbox_inches="tight")
    plt.close(fig)


# ---- 4. s8_bins：按输入 PSNR 分组的负增益占比 ----
def make_s8_bins():
    labels = ["0\u201310", "10\u201315", "15\u201320", "20\u201325", "25\u201330", "\u226530"]
    n = [3414, 5237, 6894, 4011, 393, 11]
    neg = [0.0, 0.0, 0.1, 1.9, 19.1, 63.6]
    fig, ax = plt.subplots(figsize=(7.6, 4.35))
    colors = [PAPER] * 4 + [ORANGE] * 2
    bars = ax.bar(range(6), neg, width=0.6, color=colors, zorder=3)
    for i, b in enumerate(bars):
        v = neg[i]
        txt = "0" if v == 0 else f"{v:.1f}%"
        ax.text(b.get_x() + b.get_width() / 2, v + 1.4, txt, ha="center", va="bottom",
                fontsize=12, fontweight="bold", color=ORANGE if i >= 4 else MUTED)
    ax.set_ylim(0, 74)
    ax.set_yticks([0, 20, 40, 60])
    ax.yaxis.grid(True, color=GRID, lw=0.9, zorder=0)
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"{l}\nn={c}" for l, c in zip(labels, n)], fontsize=11, linespacing=1.5)
    ax.set_xlabel("输入图 PSNR 区间（dB）", fontsize=12, color=MUTED, labelpad=8)
    ax.set_ylabel("负增益样本占比（%）", fontsize=12, color=MUTED, labelpad=8)
    clean(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "s8_bins.png"), dpi=200, pad_inches=0.06, bbox_inches="tight")
    plt.close(fig)


# ---- 5. 裁图与拼图 ----
def font(size, bold=False):
    return ImageFont.truetype(F_BOLD if bold else F_REG, size)


def text_size(draw, txt, f):
    box = draw.textbbox((0, 0), txt, font=f)
    return box[2] - box[0], box[3] - box[1]


def paste_centered_text(draw, cx, y, txt, f, fill):
    w, h = text_size(draw, txt, f)
    draw.text((cx - w / 2, y), txt, font=f, fill=fill)
    return h


def make_s2_case():
    """Type-9 一行三图（水下图 / 增强 / 真值），来自 fig_qualitative 第 2 行。"""
    src = Image.open(os.path.join(FIG, "fig_qualitative.png")).convert("RGB")
    cols = [(69, 651), (678, 1261), (1288, 1871)]
    y0, y1 = 686, 1119
    tiles = [src.crop((a, y0, b, y1)) for a, b in cols]  # 582 x 433
    scale = 0.82
    tw, th = int(tiles[0].width * scale), int(tiles[0].height * scale)
    gap, cap_h, margin = 30, 52, 4
    W = margin * 2 + tw * 3 + gap * 2
    H = margin * 2 + th + cap_h
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    caps = ["水下图（Type-9 输入）", "UWCNN 增强结果", "清晰真值"]
    f = font(27)
    for i, t in enumerate(tiles):
        x = margin + i * (tw + gap)
        canvas.paste(t.resize((tw, th), Image.LANCZOS), (x, margin))
        cx = x + tw / 2
        paste_centered_text(draw, cx, margin + th + 14, caps[i], f, "#44575D")
    canvas.save(os.path.join(OUT, "s2_case.png"))


def make_s7_uieb():
    """UIEB keep 定性图裁成 3 行（原图 / 增强 / 参考图），每行图块宽度不同，按实际边界裁。"""
    src = Image.open(os.path.join(FIG, "fig_real_uieb_qualitative_keep.png")).convert("RGB")
    rows = [
        ((68, 459), [(118, 640), (776, 1299), (1435, 1957)]),
        ((540, 932), [(113, 645), (772, 1303), (1430, 1962)]),
        ((1030, 1387), [(63, 695), (721, 1354), (1380, 2012)]),
    ]
    tile_h = 252
    col_centers = [200, 620, 1040]
    gap, cap_h, margin = 20, 46, 2
    W = margin * 2 + 1240
    H = margin * 2 + cap_h + tile_h * 3 + gap * 2
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    caps = ["原图", "增强结果", "参考图"]
    f = font(25)
    for j, cx in enumerate(col_centers):
        paste_centered_text(draw, margin + cx, margin + 6, caps[j], f, "#44575D")
    for i, ((y0, y1), cols) in enumerate(rows):
        y = margin + cap_h + i * (tile_h + gap)
        for j, (a, b) in enumerate(cols):
            tile = src.crop((a, y0, b, y1))
            w = int(round(tile.width * tile_h / tile.height))
            tile = tile.resize((w, tile_h), Image.LANCZOS)
            x = margin + col_centers[j] - w // 2
            canvas.paste(tile, (x, y))
    canvas.save(os.path.join(OUT, "s7_uieb.png"))


def make_s8_case():
    """失败案例 Type-I 00816：输入 / 增强两图。"""
    src = Image.open(os.path.join(FIG, "fig_failure_cases.png")).convert("RGB")
    y0, y1 = 70, 494
    a1 = src.crop((87, y0, 657, y1))
    a2 = src.crop((684, y0, 1254, y1))  # 570 x 424
    tw = 330
    th = int(round(a1.height * tw / a1.width))
    gap, cap_h, margin = 24, 48, 2
    W = margin * 2 + tw * 2 + gap
    H = margin * 2 + th + cap_h
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    f = font(25)
    for i, (tile, cap) in enumerate([(a1, "输入　33.06 dB"), (a2, "增强后　28.56 dB")]):
        x = margin + i * (tw + gap)
        canvas.paste(tile.resize((tw, th), Image.LANCZOS), (x, margin))
        paste_centered_text(draw, x + tw / 2, margin + th + 12, cap, f, "#44575D")
    canvas.save(os.path.join(OUT, "s8_case.png"))


if __name__ == "__main__":
    make_s4()
    make_s5()
    make_s6()
    make_s8_bins()
    make_s2_case()
    make_s7_uieb()
    make_s8_case()
    for n in sorted(os.listdir(OUT)):
        im = Image.open(os.path.join(OUT, n))
        print(n, im.size, round(os.path.getsize(os.path.join(OUT, n)) / 1024), "KB")
