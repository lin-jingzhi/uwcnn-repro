# -*- coding: utf-8 -*-
"""生成第 8 页（真实图明细）右侧样本拼图 assets/s8_cases.png。

- 3 张 UIEB 真实图 × 4 列：原图 / Type-II / Type-9 / 参考图（全部 keep 原分辨率前向）
- 用 v2 权重重跑推理（与 eval_real.py --resize-mode keep 同一套预处理），
  并与 Runs/results/real_uieb_per_image_keep.csv 逐项核对，防止手抄出错。
用法：/d/DevEnv/conda-envs/uw-light/python.exe ppt_10min/make_uieb_cases.py
"""
import csv, os, sys
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
from models import build_model
from eval_real import read_rgb, enhance, ref_metrics
from nr_metrics import uiqm, uciqe

ROOT = r"D:/DevEnv/Datasets/real/UIEB"
CKPT = r"D:/DevEnv/Runs/checkpoints"
CSV = r"D:/DevEnv/Runs/results/real_uieb_per_image_keep.csv"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "s8_cases.png")

INK, GRAY, TEAL, ORANGE, LINE = "#1F2A2E", "#5F7076", "#1F6F7E", "#C25A2B", "#DCE6E8"

CASES = [
    ("UIEB_654.png", "UIEB 654 ｜ UIQM 选优选了 Type-9：整片过曝发白"),
    ("UIEB_875.png", "UIEB 875 ｜ UIQM 还是选 Type-9：发暗偏色，PSNR 16.54"),
    ("UIEB_815.png", "UIEB 815 ｜ 这次选对 Type-II：PSNR 26.44，8 个模型里最高"),
]
COLS = ["原图（raw）", "Type-II（最强）", "Type-9（最差）", "参考图（reference）"]

S = 2                    # 2 倍分辨率出图，幻灯片里缩到 600 宽
DISP_W = 600
CELL_W, CELL_H = 138, 104
GAP = 8
MARGIN = (DISP_W - (4 * CELL_W + 3 * GAP)) // 2  # 12

F_REG = r"C:/Windows/Fonts/msyh.ttc"
F_BOLD = r"C:/Windows/Fonts/msyhbd.ttc"


def cover(arr, tw, th):
    h, w = arr.shape[:2]
    sc = max(tw / w, th / h)
    nw, nh = int(round(w * sc)), int(round(h * sc))
    r = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
    x0, y0 = (nw - tw) // 2, (nh - th) // 2
    return r[y0:y0 + th, x0:x0 + tw]


def fit_font(draw, text, font_path, size, max_w):
    while size > 16:
        f = ImageFont.truetype(font_path, size)
        if draw.textlength(text, font=f) <= max_w:
            return f
        size -= 1
    return ImageFont.truetype(font_path, size)


def main():
    dev = torch.device("cuda")
    csv_rows = {}
    for r in csv.DictReader(open(CSV, encoding="utf-8-sig")):
        csv_rows[(r["name"], r["model"])] = (float(r["psnr"]), float(r["ssim"]), float(r["uiqm"]), float(r["uciqe"]))
    models = {}
    for mt in ["II", "9"]:
        m = build_model().to(dev)
        m.load_state_dict(torch.load(os.path.join(CKPT, f"type_{mt}_v2", "best.pth"), map_location=dev))
        m.eval()
        models[mt] = m

    blocks = []
    for name, title in CASES:
        raw = read_rgb(os.path.join(ROOT, "raw", name))
        ref = read_rgb(os.path.join(ROOT, "reference", name))
        if raw.shape[:2] != ref.shape[:2]:
            ref = cv2.resize(ref, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_AREA)
        p_raw, s_raw = ref_metrics(raw.astype(np.float32) / 255.0, ref, dev)
        cells = [("raw", raw, p_raw, uiqm(raw))]
        for mt, tag in [("II", "II"), ("9", "9")]:
            out = enhance(models[mt], raw, dev, "keep")
            u8 = (out * 255).round().clip(0, 255).astype(np.uint8)
            p, s = ref_metrics(out, ref, dev)
            cp, cs, cu, cc = csv_rows[(name, mt)]
            assert abs(p - cp) < 0.01 and abs(uiqm(u8) - cu) < 0.01, (name, mt, p, cp, uiqm(u8), cu)
            cells.append((tag, u8, p, cu))
        cells.append(("ref", ref, None, uiqm(ref)))
        # 逐项对照 CSV 以外的 raw 值也打出来，方便人工核对
        print(f"{name}: raw PSNR {p_raw:.2f} UIQM {cells[0][3]:.3f} | II {cells[1][2]:.2f}/{cells[1][3]:.3f} | 9 {cells[2][2]:.2f}/{cells[2][3]:.3f} | ref UIQM {cells[3][3]:.3f}")
        blocks.append((title, cells))

    W = DISP_W * S
    HEAD_H, TITLE_H, CAP_H, BLK_GAP = 24, 22, 17, 6
    H = HEAD_H + len(blocks) * (TITLE_H + CELL_H + CAP_H + BLK_GAP)
    img = Image.new("RGB", (W, H * S), "#FFFFFF")
    d = ImageDraw.Draw(img)
    px = lambda v: int(round(v * S))

    # 列标题
    f_head = ImageFont.truetype(F_REG, px(13))
    for i, lab in enumerate(COLS):
        x = px(MARGIN + i * (CELL_W + GAP))
        d.text((x + 2, px(2)), lab, font=f_head, fill=GRAY)
    d.line([(px(MARGIN), px(HEAD_H - 3)), (px(DISP_W - MARGIN), px(HEAD_H - 3))], fill=LINE, width=S)

    y = HEAD_H
    for title, cells in blocks:
        f_title = fit_font(d, title, F_BOLD, px(14), px(DISP_W - 2 * MARGIN))
        d.text((px(MARGIN), px(y + 2)), title, font=f_title, fill=INK)
        y += TITLE_H
        for i, (tag, arr, psnr, uq) in enumerate(cells):
            x = MARGIN + i * (CELL_W + GAP)
            tile = cover(arr, px(CELL_W), px(CELL_H))
            img.paste(Image.fromarray(tile), (px(x), px(y)))
            txt = ("PSNR %.2f · UIQM %.3f" % (psnr, uq)) if psnr is not None else ("UIQM %.3f" % uq)
            col = ORANGE if tag == "9" else GRAY
            f_cap = fit_font(d, txt, F_REG, px(12), px(CELL_W - 2))
            d.text((px(x) + 2, px(y + CELL_H + 3)), txt, font=f_cap, fill=col)
        y += CELL_H + CAP_H + BLK_GAP

    img.save(OUT)
    print("saved", OUT, img.size, "-> display", img.size[0] / S, "x", img.size[1] / S)


if __name__ == "__main__":
    main()
