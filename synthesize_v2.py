"""
修正版合成脚本 (v2) —— 把两处和论文不一致的合成参数改掉。

v1 (synthesize.py) 的偏差：
    1. 背景光 B 用了常数 N_λ（论文：每张图、每个通道随机 0.8 < B_λ < 1）
    2. 深度只乘了 U(0.5, 3.0) 的随机缩放（数据整体退化偏重，但又和论文对不上）

v2 做法（标定依据见 calibrate_synth.py 与 docs/合成方案标定.md）：
    B ~ U(0.8, 1.0)^3                 每张图每个通道独立随机（论文原文）
    s ~ U(0.4, 0.6), d = clip(depth*s, 0.5, 15)
                                      逐图随机深度倍率，均值 0.5；用论文 Table 2
                                      的 RAW 列反推：这组参数下 8 类原始水下图
                                      PSNR 与论文的 RMSE 约 1.9 dB（v1 为 3.6 dB）

其余（NYU 读取、裁剪、源图划分、5000+2495、文件命名、seed）与 v1 完全一致，
所以同一编号的图对应同一张源图，v1/v2 结果可以直接对比。

用法：
    python synthesize_v2.py --type 7 --n-train 5000 --n-val 2495
    python synthesize_v2.py --types 7,9
"""

import argparse
import os
import time

import numpy as np
import cv2

from synthesize import load_nyu, crop_and_resize, N_SAMPLES_PER_IMAGE
from data.jerlov import N_LAMBDA, WATER_TYPES

OUT_ROOT = r"D:\DevEnv\Datasets\synthetic_v2"

# 标定后的固定参数（改之前先看 docs/合成方案标定.md）
B_RANGE = (0.8, 1.0)             # 均匀全局背景光，每图每通道独立
DEPTH_SCALE_RANGE = (0.4, 0.6)   # 逐图深度倍率（均值 0.5）
DEPTH_MIN, DEPTH_MAX = 0.5, 15.0 # 单位：米


def synthesize_one_v2(img01, depth, n_lambda, rng, depth_jitter=0.0):
    """img01: (H,W,3) float32 [0,1]；depth: (H,W) 米。返回同尺寸 float32。

    depth_jitter>0 时给逐像素深度加高斯噪声（米），用于诊断实验，正式 v2 为 0。
    """
    B = rng.uniform(B_RANGE[0], B_RANGE[1], size=3).astype(np.float32)
    s = rng.uniform(DEPTH_SCALE_RANGE[0], DEPTH_SCALE_RANGE[1])
    d = np.clip(depth * s, DEPTH_MIN, DEPTH_MAX)
    if depth_jitter > 0:
        d = np.clip(d + rng.normal(0.0, depth_jitter, depth.shape).astype(np.float32),
                    DEPTH_MIN, DEPTH_MAX)

    T = np.power(n_lambda[None, None, :], d[:, :, None])
    out = img01 * T + B[None, None, :] * (1.0 - T)
    return np.clip(out, 0.0, 1.0)


def _fill_split(out_dir, split, pool, need, n_lambda, rng, depth_jitter=0.0):
    count = 0
    while count < need:
        for img, depth in pool:
            for _ in range(N_SAMPLES_PER_IMAGE):
                if count >= need:
                    break
                img_f = img.astype(np.float32) / 255.0
                under = synthesize_one_v2(img_f, depth, n_lambda, rng, depth_jitter)
                clear_bgr = cv2.cvtColor((img_f * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                under_bgr = cv2.cvtColor((under * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                name = f"{count:05d}.png"
                cv2.imwrite(os.path.join(out_dir, split, "clear", name), clear_bgr)
                cv2.imwrite(os.path.join(out_dir, split, "underwater", name), under_bgr)
                count += 1
            if count >= need:
                break
    return count


def generate(water_type, n_train=5000, n_val=2495, seed=42, root=OUT_ROOT, depth_jitter=0.0):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    n_lambda = N_LAMBDA[water_type]

    imgs, depths = load_nyu()
    processed = [crop_and_resize(im, d) for im, d in zip(imgs, depths)]

    out_dir = os.path.join(root, water_type)
    for split in ("train", "val"):
        os.makedirs(os.path.join(out_dir, split, "clear"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, split, "underwater"), exist_ok=True)

    # 与 v1 完全相同的源图切分：前 1000 张源图 → 训练，后 449 张 → 验证（互不重叠）
    n_img_train = min(len(processed), -(-n_train // N_SAMPLES_PER_IMAGE))
    train_pool = processed[:n_img_train]
    val_pool = processed[n_img_train:]

    c_tr = _fill_split(out_dir, "train", train_pool, n_train, n_lambda, rng, depth_jitter)
    c_va = _fill_split(out_dir, "val", val_pool, n_val, n_lambda, rng, depth_jitter)
    print(f"[v2 {water_type}] train={c_tr} val={c_va} 用时 {time.time()-t0:.0f}s -> {out_dir}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--type", default=None, help=f"水体类型，可选 {WATER_TYPES}")
    p.add_argument("--types", default=None, help="逗号分隔的多个类型，如 7,9")
    p.add_argument("--n-train", type=int, default=5000)
    p.add_argument("--n-val", type=int, default=2495)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--root", default=OUT_ROOT)
    p.add_argument("--depth-jitter", type=float, default=0.0,
                   help="逐像素深度高斯噪声标准差（米），诊断用；正式 v2 保持 0")
    args = p.parse_args()

    if args.types:
        ts = [t.strip() for t in args.types.split(",") if t.strip()]
    elif args.type:
        ts = [args.type]
    else:
        raise SystemExit("要么 --type，要么 --types")
    for t in ts:
        if t not in WATER_TYPES:
            raise ValueError(f"未知水体类型 {t}，可选 {WATER_TYPES}")
    for t in ts:
        generate(t, args.n_train, args.n_val, args.seed, args.root, args.depth_jitter)


if __name__ == "__main__":
    main()
