"""
合成参数标定脚本 —— 用论文 Table 2 的 RAW 列反推合成方案。

背景：第一版 copy 的合成（B=常数 N_λ、d=depth*U(0.5,3)）产出的原始水下图
基线和论文对不上——清晰类比论文更糊，浑浊类反而比论文更清楚。
论文原文（4.2 节 Data synthesis）只写了两句：
    "we first generate a random homogeneous global atmospheric light 0.8 < Bλ < 1.
     Then, we modify the depth d(x) from 0.5 m to 15 m"
具体采样公式没给，所以这里把几种合理解读都实现出来，用 RAW 基线（不依赖模型）
和论文逐类比 PSNR / SSIM，挑最接近论文数据难度的那种。

用法：
    python calibrate_synth.py            # 跑全部方案，打印对照表
    python calibrate_synth.py -n 449     # 每个方案每类用多少张（默认 449 = 整个验证源图池）
"""

import argparse
import time

import numpy as np
import torch

from synthesize import load_nyu, crop_and_resize
from data.jerlov import N_LAMBDA
from losses.ssim import ssim

# 论文 Table 2 的 RAW 列（逐位抄自 papers/uwcnn2020.pdf）
PAPER_RAW = {
    "I":   (17.356, 0.8621),
    "II":  (20.595, 0.8716),
    "III": (16.556, 0.7526),
    "1":   (15.535, 0.7065),
    "3":   (14.688, 0.5788),
    "5":   (12.142, 0.4219),
    "7":   (10.171, 0.2797),
    "9":   (9.502, 0.1794),
}
TYPES = list(PAPER_RAW.keys())


def synth_one(img01, depth, n_lambda, rng, b_mode, depth_mode):
    """img01: (H,W,3) float32 [0,1]; depth: (H,W) 米。返回 [(H,W,3)] float32。"""
    if b_mode == "const":
        B = n_lambda
    elif b_mode == "random":
        B = rng.uniform(0.8, 1.0, size=3).astype(np.float32)
    else:
        raise ValueError(b_mode)

    if depth_mode == "old":
        # 第一版：整张深度图乘一个随机缩放，再截到 15m
        d = np.clip(depth * rng.uniform(0.5, 3.0), 0.5, 15.0)
    elif depth_mode == "raw":
        d = np.clip(depth, 0.5, 15.0)
    elif depth_mode == "rescale":
        # 逐图线性拉伸到 [0.5, 15]，每张都铺满整个量程
        dmin, dmax = float(depth.min()), float(depth.max())
        d = 0.5 + (depth - dmin) / max(dmax - dmin, 1e-6) * (15.0 - 0.5)
    elif depth_mode == "rescale_rand":
        # 逐图线性拉伸到 [0.5, s]，s ~ U(5, 15)（最大深度随机）
        dmin, dmax = float(depth.min()), float(depth.max())
        smax = rng.uniform(5.0, 15.0)
        d = 0.5 + (depth - dmin) / max(dmax - dmin, 1e-6) * (smax - 0.5)
    elif depth_mode == "mean_uniform":
        # 逐图把"平均深度"拉到 U(0.5, 15)（对应随机可视距离）
        target_mean = rng.uniform(0.5, 15.0)
        d = np.clip(depth * (target_mean / max(float(depth.mean()), 1e-6)), 0.5, 15.0)
    elif depth_mode == "scale_05_1.5":
        # 小倍率缩放，靠 15m 截断兜底
        d = np.clip(depth * rng.uniform(0.5, 1.5), 0.5, 15.0)
    elif depth_mode.startswith("fix_"):
        # 固定倍率缩放（用来扫参：看多深的衰减能对上论文 RAW）
        d = np.clip(depth * float(depth_mode.split("_")[1]), 0.5, 15.0)
    elif depth_mode.startswith("u_"):
        # 逐图随机倍率 s ~ U(a, b)，如 u_0.25_0.75
        _, a, b2 = depth_mode.split("_")
        d = np.clip(depth * rng.uniform(float(a), float(b2)), 0.5, 15.0)
    else:
        raise ValueError(depth_mode)

    T = np.power(n_lambda[None, None, :], d[:, :, None])
    out = img01 * T + B[None, None, :] * (1.0 - T)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def metrics(under_list, clear_list, device):
    """under/clear: 长度相同的 (H,W,3) float32 列表，返回 (PSNR均值, SSIM均值)。"""
    n = len(under_list)
    psnrs, ssims = [], []
    bs = 32
    for i in range(0, n, bs):
        u = torch.from_numpy(np.stack(under_list[i:i + bs]).transpose(0, 3, 1, 2)).to(device)
        c = torch.from_numpy(np.stack(clear_list[i:i + bs]).transpose(0, 3, 1, 2)).to(device)
        mse = ((u - c) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-12)
        psnrs.append((10.0 * torch.log10(1.0 / mse)).cpu().numpy())
        ssims.append(ssim(u, c, c1=0.01, c2=0.03, size_average=False).cpu().numpy())
    return float(np.concatenate(psnrs).mean()), float(np.concatenate(ssims).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-n", type=int, default=449, help="每个方案每类取多少张源图（从验证池）")
    p.add_argument("--schemes", default=None, help="逗号分隔，默认跑全部")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_schemes = [
        ("old",           "const",  "old"),          # 现状基线
        ("Bonly",         "random", "old"),          # 只改 B
        ("rescale",       "random", "rescale"),      # B 随机 + 深度拉满 [0.5,15]
        ("rescale_rand",  "random", "rescale_rand"), # B 随机 + 最大深度随机 [5,15]
        ("raw_depth",     "random", "raw"),          # B 随机 + 深度原样
        ("mean_unif",     "random", "mean_uniform"), # B 随机 + 平均深度随机 [0.5,15]
        ("scale_0.5_1.5", "random", "scale_05_1.5"), # B 随机 + 小倍率缩放
        ("fix_0.1",       "random", "fix_0.1"),
        ("fix_0.2",       "random", "fix_0.2"),
        ("fix_0.3",       "random", "fix_0.3"),
        ("fix_0.5",       "random", "fix_0.5"),
        ("fix_0.75",      "random", "fix_0.75"),
        ("fix_1.0",       "random", "fix_1.0"),
        ("fix_1.5",       "random", "fix_1.5"),
        ("u_0.25_0.75",   "random", "u_0.25_0.75"),
        ("u_0.2_0.8",     "random", "u_0.2_0.8"),
        ("u_0.3_0.7",     "random", "u_0.3_0.7"),
        ("u_0.35_0.65",   "random", "u_0.35_0.65"),
        ("u_0.4_0.6",     "random", "u_0.4_0.6"),
    ]
    if args.schemes:
        want = set(args.schemes.split(","))
        all_schemes = [s for s in all_schemes if s[0] in want]

    t0 = time.time()
    imgs, depths = load_nyu()
    processed = [crop_and_resize(im, d) for im, d in zip(imgs, depths)]
    # 与 synthesize.py 一致：前 1000 张源图归训练，后 449 张归验证；标定取验证池
    val_pool = processed[1000:]
    # 等间隔取 n 张，避免只取到某个连续片段
    pick = np.linspace(0, len(val_pool) - 1, min(args.n, len(val_pool))).round().astype(int)
    picked = [val_pool[i] for i in pick]
    print(f"NYU 载入 + 预处理 {time.time()-t0:.1f}s；标定用 {len(picked)} 张验证源图，每类每图 1 样本\n")

    hdr = f"{'方案':<15}" + "".join(f"{t:>16}" for t in TYPES) + "   | " + f"{'RMSE_PSNR':>9} {'meanΔ':>7}"
    print(hdr)
    print("-" * len(hdr))

    results = {}
    for name, b_mode, d_mode in all_schemes:
        rng = np.random.default_rng(42)
        cells, dsum = [], []
        for t in TYPES:
            nl = N_LAMBDA[t]
            unders, clears = [], []
            for img, dep in picked:
                img01 = img.astype(np.float32) / 255.0
                unders.append(synth_one(img01, dep, nl, rng, b_mode, d_mode))
                clears.append(img01)
            ps, ss = metrics(unders, clears, device)
            pp, sp = PAPER_RAW[t]
            cells.append(f"{ps:6.2f}/{ss:.3f}")
            dsum.append(ps - pp)
        dsum = np.array(dsum)
        # 不带上标 I/II/III：那几类的原始基线本身受随机 B 影响最重，单独看也一致
        rmse = float(np.sqrt((dsum ** 2).mean()))
        results[name] = (cells, rmse, float(dsum.mean()))
        print(f"{name:<15}" + "".join(f"{c:>16}" for c in cells) + f"   | {rmse:9.3f} {dsum.mean():+7.3f}")

    print("\n论文 RAW 基线        " + "".join(f"{PAPER_RAW[t][0]:6.2f}/{PAPER_RAW[t][1]:.3f}" for t in TYPES))
    print("\n每列格式 = PSNR/SSIM；RMSE_PSNR = 8 类 (我们RAW − 论文RAW) 的均方根")


if __name__ == "__main__":
    main()
