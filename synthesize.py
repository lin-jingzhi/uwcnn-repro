"""
水下图像合成脚本 —— 复现的核心工作之一，官方仓库不提供，需自己写。

物理模型（论文 Eq.1-2）：
    U_lambda(x) = I_lambda(x) * T_lambda(x) + B_lambda * (1 - T_lambda(x))
    T_lambda(x) = N_lambda ** d(x)

其中：
    I_lambda : 清晰图（NYU-v2 RGB）
    d(x)     : 深度图（米）
    N_lambda : 归一化残余能量比（论文 Table I，见 data/jerlov.py）
    B_lambda : 均匀全局背景光常数向量（用户决定：严格按论文，用常数）

每张清晰图采 5 组随机 (B_lambda, 距离缩放) 增广样本。

流程：
    NYU-v2 1449 张 -> 裁 460x620 -> 缩 310x230
    每类水体 5000 训练 + 2495 验证
    共 10 类，输出到 D:/DevEnv/Datasets/synthetic/<type>/

用法：
    python synthesize.py --type I --n-train 5000 --n-val 2495
    python synthesize.py --all          # 批量生成 10 类
"""

import argparse
import os
import numpy as np
import cv2
import h5py

from data.jerlov import N_LAMBDA, WATER_TYPES

RAW_MAT = r"D:\DevEnv\Datasets\NYUv2\nyu_depth_v2_labeled.mat"
OUT_ROOT = r"D:\DevEnv\Datasets\synthetic"
PATCH_H, PATCH_W = 230, 310          # 论文训练尺寸（H=230, W=310）
CROP_H, CROP_W = 620, 460            # 从 480x640 裁... 注：见下方 crop_nyu 说明
N_SAMPLES_PER_IMAGE = 5              # 每张清晰图采 5 组随机参数


def load_nyu(mat_path=RAW_MAT):
    """
    用 h5py 读取 NYU-v2 labeled mat，返回 RGB 列表和深度列表。

    【实测维度】images (1449,3,640,480), depths (1449,640,480)。
    h5py 把 MATLAB 的 HxWx3xN 反转存储成 (N,3,W,H)，其中 W=640,H=480
    （NYU-v2 原图是 640宽 x 480高的横版）。
    所以要还原成标准的 (H,W,C)=(480,640,3) 需 transpose(2,1,0)；
    深度 (640,480)->(480,640) 需 transpose(1,0)。
    """
    imgs, depths = [], []
    with h5py.File(mat_path, "r") as f:
        images = f["images"]     # (1449, 3, 640, 480) uint8
        dep = f["depths"]        # (1449, 640, 480) float32, 单位米
        n = images.shape[0]
        print(f"NYU-v2: {n} 张, images={images.shape}, depths={dep.shape}")
        for i in range(n):
            img = np.transpose(images[i], (2, 1, 0))          # (480,640,3) uint8
            d = np.transpose(np.array(dep[i]), (1, 0)).astype(np.float32)  # (480,640) 米
            imgs.append(img)
            depths.append(d)
    return imgs, depths


def crop_and_resize(img, depth):
    """
    NYU-v2 原图 480(H)x640(W)。
    论文说裁成 460x620 —— 即高 480->460、宽 640->620，各边裁 10 像素。
    注意论文写的是"460x620"(HxW)，这里按 H=460, W=620 裁，再缩到 230x310。
    """
    h, w = img.shape[:2]
    top = (h - 460) // 2
    left = (w - 620) // 2
    img_c = img[top:top + 460, left:left + 620]
    d_c = depth[top:top + 460, left:left + 620]
    img_r = cv2.resize(img_c, (PATCH_W, PATCH_H), interpolation=cv2.INTER_LINEAR)
    d_r = cv2.resize(d_c, (PATCH_W, PATCH_H), interpolation=cv2.INTER_LINEAR)
    return img_r, d_r


def synthesize_one(img, depth, n_lambda, rng):
    """
    按论文公式合成一张水下图。
    img: (H,W,3) float32 in [0,1]
    depth: (H,W) float32, 单位米
    n_lambda: [R,G,B] 残余能量比
    """
    # 距离缩放因子：论文在合成时对深度做了随机尺度变化（0.5m~15m 范围）
    # 这里用一个随机缩放模拟不同的可视距离
    dist_scale = rng.uniform(0.5, 3.0)
    d = np.clip(depth * dist_scale, 0.5, 15.0)

    # B_lambda：均匀全局背景光常数向量。
    # 论文说是常数但没给具体数值；这里用 N_lambda 派生一个固定的常数背景光
    # （每个水体类型固定，不随像素/图片变化），符合"均匀全局"的定义。
    B = n_lambda  # [R,G,B] 常数

    # T = N^d  (N 是每通道底数，d 是每像素深度)
    T = np.power(n_lambda[None, None, :], d[:, :, None])
    out = img * T + B[None, None, :] * (1 - T)
    return np.clip(out, 0, 1)


def _fill_split(out_dir, split, pool, need, n_lambda, rng, start_index=0):
    """从给定的源图池里取样填满一个 split。

    重要：pool 必须只含属于该 split 的源图。
    早先版本用 idx % len(processed) 循环取图，导致验证集绕回开头、
    复用了训练集的 50 张源图（val 的 10%），分数会虚高。现已改为按池取。
    """
    count = 0
    while count < need:
        for img, depth in pool:
            for _ in range(N_SAMPLES_PER_IMAGE):
                if count >= need:
                    break
                img_f = img.astype(np.float32) / 255.0
                under = synthesize_one(img_f, depth, n_lambda, rng)
                clear_bgr = cv2.cvtColor((img_f * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                under_bgr = cv2.cvtColor((under * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                name = f"{count:05d}.png"
                cv2.imwrite(os.path.join(out_dir, split, "clear", name), clear_bgr)
                cv2.imwrite(os.path.join(out_dir, split, "underwater", name), under_bgr)
                count += 1
            if count >= need:
                break
    return count


def generate(water_type, n_train=5000, n_val=2495, seed=42):
    rng = np.random.default_rng(seed)
    n_lambda = N_LAMBDA[water_type]

    imgs, depths = load_nyu()
    processed = [crop_and_resize(im, d) for im, d in zip(imgs, depths)]

    out_dir = os.path.join(OUT_ROOT, water_type)
    for split in ("train", "val"):
        os.makedirs(os.path.join(out_dir, split, "clear"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, split, "underwater"), exist_ok=True)

    # 按源图切分：训练集用前 n_img_train 张，验证集只用剩下的，两者不重叠。
    n_img_train = min(len(processed), -(-n_train // N_SAMPLES_PER_IMAGE))  # 向上取整
    train_pool = processed[:n_img_train]
    val_pool = processed[n_img_train:]
    if not val_pool:
        raise RuntimeError("源图不够划分：请减少 n_train 或增加每图采样数")

    c_tr = _fill_split(out_dir, "train", train_pool, n_train, n_lambda, rng)
    c_va = _fill_split(out_dir, "val", val_pool, n_val, n_lambda, rng, n_img_train)
    print(f"[{water_type}] 生成完成: train={c_tr} (源图 {n_img_train} 张), "
          f"val={c_va} (源图 {len(val_pool)} 张, 与训练集不重叠) -> {out_dir}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--type", default="I", help=f"水体类型，可选 {WATER_TYPES}")
    p.add_argument("--all", action="store_true", help="生成全部 10 类")
    p.add_argument("--n-train", type=int, default=5000)
    p.add_argument("--n-val", type=int, default=2495)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.all:
        for t in WATER_TYPES:
            generate(t, args.n_train, args.n_val, args.seed)
    else:
        if args.type not in WATER_TYPES:
            raise ValueError(f"未知水体类型 {args.type}，可选 {WATER_TYPES}")
        generate(args.type, args.n_train, args.n_val, args.seed)


if __name__ == "__main__":
    main()
