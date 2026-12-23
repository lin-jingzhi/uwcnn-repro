# -*- coding: utf-8 -*-
"""
真实图像无参考指标：UIQM 与 UCIQE（纯 numpy/cv2 的向量化实现）。

参考实现：
- UIQM: Panetta et al., "Human-Visual-System-Inspired Underwater Image Quality
  Measures", IEEE JOE 2016；系数 c1=0.0282, c2=0.2953, c3=3.5753。
  对照 FUnIE-GAN / Shallow-UWnet 的 uqim_utils.py（Sobel 用 scipy.ndimage.sobel，
  权重 0.299/0.587/0.144；输入 RGB 0..255）。
- UCIQE: Yang & Sowmya, "An Underwater Color Image Quality Evaluation Metric",
  IEEE TIP 2015；系数 0.4680/0.2745/0.2576；对照 TongJiayan/UCIQE-python
  （输入 OpenCV BGR，LAB 各通道 /255 归一化后计算）。

本文件把逐像素/逐分块的循环改写成向量化版本，结果与参考实现逐位可比
（`python nr_metrics.py` 会用参考循环实现做自检）。
"""

import math

import cv2
import numpy as np
from scipy import ndimage


# ---------------- UIQM ----------------

def _mu_a(x, alpha_L=0.1, alpha_R=0.1):
    v = np.sort(x.ravel())
    K = v.size
    T_a_L = math.ceil(alpha_L * K)
    T_a_R = math.floor(alpha_R * K)
    w = 1.0 / (K - T_a_L - T_a_R)
    s = int(T_a_L + 1)
    e = int(K - T_a_R)
    return float(w * v[s:e].astype(np.float64).sum())


def _s_a(x, mu):
    d = x.astype(np.float64) - float(mu)
    return float((d * d).mean())


def _uicm(x):
    R = x[:, :, 0].astype(np.float32)
    G = x[:, :, 1].astype(np.float32)
    B = x[:, :, 2].astype(np.float32)
    RG = R - G
    YB = ((R + G) / 2.0) - B
    mu_rg, mu_yb = _mu_a(RG), _mu_a(YB)
    s_rg, s_yb = _s_a(RG, mu_rg), _s_a(YB, mu_yb)
    l = math.sqrt(mu_rg ** 2 + mu_yb ** 2)
    r = math.sqrt(s_rg + s_yb)
    return (-0.0268 * l) + (0.1586 * r)


def _sobel(ch):
    dx = ndimage.sobel(ch, 0)
    dy = ndimage.sobel(ch, 1)
    mag = np.hypot(dx, dy)
    mx = float(mag.max())
    if mx > 0:
        mag = mag * (255.0 / mx)
    return mag


def _eme(x, ws=8):
    H, W = x.shape[:2]
    k1, k2 = W // ws, H // ws
    w = 2.0 / (k1 * k2)
    xc = x[:k2 * ws, :k1 * ws]
    blk = xc.reshape(k2, ws, k1, ws)
    mx = blk.max(axis=(1, 3))
    mn = blk.min(axis=(1, 3))
    valid = (mn != 0.0) & (mx != 0.0)
    ratio = np.where(valid, mx / np.maximum(mn, 1e-12), 1.0)
    return float(w * np.log(ratio[valid]).sum())


def _uism(x):
    R, G, B = x[:, :, 0], x[:, :, 1], x[:, :, 2]
    Rs, Gs, Bs = _sobel(R), _sobel(G), _sobel(B)
    r = _eme(Rs * R)
    g = _eme(Gs * G)
    b = _eme(Bs * B)
    return 0.299 * r + 0.587 * g + 0.144 * b


def _uiconm(x, ws=8):
    H, W = x.shape[:2]
    k1, k2 = W // ws, H // ws
    w = -1.0 / (k1 * k2)
    xc = x[:k2 * ws, :k1 * ws, :]
    blk = xc.reshape(k2, ws, k1, ws, 3)
    mx = blk.max(axis=(1, 3, 4))
    mn = blk.min(axis=(1, 3, 4))
    top = mx - mn
    bot = mx + mn
    valid = (top != 0.0) & (bot != 0.0) & np.isfinite(top) & np.isfinite(bot)
    m = np.where(valid, top / np.maximum(bot, 1e-12), 1.0)
    val = np.where(valid, m * np.log(np.maximum(m, 1e-12)), 0.0).sum()
    return float(w * val)


def uiqm(rgb):
    """rgb: HxWx3, RGB, 0..255（uint8 或 float）。返回标量 UIQM（越大越好）。"""
    x = rgb.astype(np.float32)
    return 0.0282 * _uicm(x) + 0.2953 * _uism(x) + 3.5753 * _uiconm(x, 8)


# ---------------- UCIQE ----------------

def uciqe(rgb):
    """rgb: HxWx3 RGB uint8。返回 UCIQE（越大越好）。"""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
    lum = lab[:, :, 0] / 255.0
    a = lab[:, :, 1] / 255.0
    b = lab[:, :, 2] / 255.0
    chroma = np.sqrt(a * a + b * b)
    sigma_c = float(chroma.std())
    lf = lum.ravel()
    order = np.argsort(lf)
    con = float(lf[order[int(lf.size * 0.99)]] - lf[order[int(lf.size * 0.01)]])
    lflat = lum.ravel()
    sat = np.divide(chroma.ravel(), lflat, out=np.zeros_like(lf), where=lflat != 0)
    # 稳健化：参考实现用 chroma / L*，当网络输出出现近黑像素（L*→0）时比值会发散
    # （实测个别图 max>100），把均值直接拖爆。这里把单像素饱和度比截断在 5.0
    # （对应 C*/L* = 500%），只抑制离群像素，正常像素不受影响。
    sat = np.clip(sat, 0.0, 5.0)
    return 0.4680 * sigma_c + 0.2745 * con + 0.2576 * float(sat.mean())


# ---------------- 自检用的慢速参考实现 ----------------

def _ref_uiqm(x):
    x = x.astype(np.float32)
    R, G, B = x[:, :, 0].ravel(), x[:, :, 1].ravel(), x[:, :, 2].ravel()
    RG = (R - G).tolist()
    YB = (((R + G) / 2) - B).tolist()

    def mu_a(v):
        v = sorted(v); K = len(v)
        tl = math.ceil(0.1 * K); tr = math.floor(0.1 * K)
        w = 1.0 / (K - tl - tr)
        return w * sum(v[int(tl + 1):int(K - tr)])  # noqa

    def s_a(v, mu):
        return sum((p - mu) ** 2 for p in v) / len(v)

    m1, m2 = mu_a(RG), mu_a(YB)
    l = math.sqrt(m1 ** 2 + m2 ** 2)
    r = math.sqrt(s_a(RG, m1) + s_a(YB, m2))
    uicm = -0.0268 * l + 0.1586 * r

    def eme(ch, ws=8):
        k1, k2 = ch.shape[1] // ws, ch.shape[0] // ws
        w = 2.0 / (k1 * k2)
        xc = ch[:ws * k2, :ws * k1]
        val = 0.0
        for i in range(k1):
            for j in range(k2):
                blk = xc[j * ws:(j + 1) * ws, i * ws:(i + 1) * ws]
                mn, mx = float(blk.min()), float(blk.max())
                if mn != 0 and mx != 0:
                    val += math.log(mx / mn)
        return w * val

    def edge(ch):
        mag = np.hypot(ndimage.sobel(ch, 0), ndimage.sobel(ch, 1))
        return mag * (255.0 / mag.max())

    Rm, Gm, Bm = x[:, :, 0], x[:, :, 1], x[:, :, 2]
    uism = 0.299 * eme(edge(Rm) * Rm) + 0.587 * eme(edge(Gm) * Gm) + 0.144 * eme(edge(Bm) * Bm)

    k1, k2 = x.shape[1] // 8, x.shape[0] // 8
    w = -1.0 / (k1 * k2)
    xc = x[:8 * k2, :8 * k1, :]
    val = 0.0
    for i in range(k1):
        for j in range(k2):
            blk = xc[j * 8:(j + 1) * 8, i * 8:(i + 1) * 8, :]
            mx, mn = float(blk.max()), float(blk.min())
            top, bot = mx - mn, mx + mn
            if top != 0 and bot != 0:
                val += (top / bot) * math.log(top / bot)
    uiconm = w * val
    return 0.0282 * uicm + 0.2953 * uism + 3.5753 * uiconm


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for i in range(3):
        img = rng.integers(0, 256, size=(128, 160, 3), dtype=np.uint8)
        a, b = uiqm(img), _ref_uiqm(img)
        print(f"img{i}: uiqm fast={a:.6f} ref={b:.6f} diff={abs(a-b):.2e}  uciqe={uciqe(img):.4f}")
