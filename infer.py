"""
UWCNN 推理脚本 —— 训练好的权重拿来增强真实的/任意的水下图。

用法（在 underwater-enhance 目录下）：
    # 单张图，默认用 Type-I（最清水体）模型
    python infer.py --input path\\to\\img.jpg

    # 指定水体类型（10 个模型选一个：I IA IB II III 1 3 5 7 9）
    python infer.py --input path\\to\\img.jpg --type III

    # 整个文件夹，然后把 10 个体水模型全跑一遍（论文测真实图就是这么做的：
    # 每个模型都跑，挑肉眼最舒服的那张）
    python infer.py --input path\\to\\folder --all-types

输出默认在 Runs\\results\\infer\\ 下：
    infer\\<类型>\\<原文件名>_<类型>.png

三个尺寸相关的模式（--resize-mode）：
    auto  : 默认。比训练尺寸 310×230 大的图走 train 模式，小图走 keep
    keep  : 按原图分辨率直接前向（UWCNN 全卷积、无池化，尺寸不敏感）
    train : 先缩放到训练尺寸 310×230，前向，再缩回原图尺寸
            （输入分布和训练时完全一致，更稳，但会丢一点原图细节）
    实测（把一张验证图放大到 640×480 再还原）：train 22.70 dB / keep 21.87 dB，
    train 高 0.83 dB，所以大图默认用 train。

模型结构/参数量/加载方式与 train.py、eval.py 完全同源，不会出现"训练一套结构、
推理另一套结构"的错位。
"""

import argparse
import os
import time

import cv2
import numpy as np
import torch

from models.uwcnn import build_model

CKPT_ROOT = r"D:\DevEnv\Runs\checkpoints"
OUT_ROOT = r"D:\DevEnv\Runs\results\infer"

TYPES = ["I", "IA", "IB", "II", "III", "1", "3", "5", "7", "9"]
ABLATIONS = ("none", "no_residual", "no_dense", "no_ssim")
EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

TRAIN_H, TRAIN_W = 230, 310


def run_tag(water_type, ablation):
    return f"type_{water_type}" if ablation == "none" else f"type_{water_type}_{ablation}"


def load_model(water_type, ablation, device, ckpt=None):
    tag = run_tag(water_type, ablation)
    path = ckpt or os.path.join(CKPT_ROOT, tag, "best.pth")
    if not os.path.exists(path):
        raise FileNotFoundError(f"权重不存在: {path}")
    model = build_model(ablation).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model, path


def read_image(path):
    """BGR->RGB, uint8->float32 [0,1]，去掉 alpha 通道，灰度图转 3 通道。"""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"读不出图片: {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb


@torch.no_grad()
def enhance(model, rgb, device, resize_mode="auto", pad=8):
    """输入 (H,W,3) float32 [0,1]，返回同尺寸的增强图。

    resize_mode: auto -> 比训练尺寸(310x230)大就用 train 模式
    """
    h0, w0 = rgb.shape[:2]
    if resize_mode == "auto":
        resize_mode = "train" if (h0 > TRAIN_H or w0 > TRAIN_W) else "keep"
    if resize_mode == "train":
        small = cv2.resize(rgb, (TRAIN_W, TRAIN_H), interpolation=cv2.INTER_AREA)
    else:
        small = rgb

    h, w = small.shape[:2]
    # 反射填充到 8 的倍数，避免边缘在卷积里被截断（UWCNN 用 padding=1 的 3x3 卷积，
    # 理论上任意尺寸都行，但多个 layer 叠加后边缘会漂，pad 再裁回更干净）
    ph, pw = (-h) % pad, (-w) % pad
    x = np.pad(small, ((0, ph), (0, pw), (0, 0)), mode="reflect") if (ph or pw) else small
    t = torch.from_numpy(x).permute(2, 0, 1)[None].to(device)

    out = model(t).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    out = out[:h, :w]

    if resize_mode == "train":
        out = cv2.resize(out, (w0, h0), interpolation=cv2.INTER_CUBIC)
    return np.clip(out, 0, 1)


def save_png(rgb, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bgr = cv2.cvtColor((rgb * 255.0).round().clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, bgr)


def collect_images(input_path):
    if os.path.isfile(input_path):
        return [input_path]
    files = []
    for root, _, names in os.walk(input_path):
        for n in sorted(names):
            if n.lower().endswith(EXTS):
                files.append(os.path.join(root, n))
    return sorted(files)


def main():
    p = argparse.ArgumentParser(description="UWCNN 推理：增强单张或一批水下图像")
    p.add_argument("--input", required=True, help="图片路径或文件夹")
    p.add_argument("--type", default="I", choices=TYPES, help="用水体类型的模型（默认 I，最清）")
    p.add_argument("--all-types", action="store_true", help="10 个水体模型全跑一遍（论文测真实图的做法）")
    p.add_argument("--ablation", default="none", choices=ABLATIONS, help="一般不用改，默认完整模型")
    p.add_argument("--resize-mode", default="auto", choices=["auto", "keep", "train"],
                   help="auto(默认)=大于训练尺寸就按 train 处理；keep=原图分辨率前向；train=先缩到 310x230 再缩回")
    p.add_argument("--ckpt", default=None, help="自定义权重路径（只在 --type 单一类型时有效）")
    p.add_argument("--output", default=OUT_ROOT, help="输出根目录")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = collect_images(args.input)
    if not files:
        raise SystemExit(f"没找到图片（支持 {', '.join(EXTS)}）: {args.input}")

    types = TYPES if args.all_types else [args.type]
    if args.all_types and args.ablation != "none":
        raise SystemExit("--all-types 只配完整模型（ablation=none）用，消融模型请单独指定 --type")

    print(f"device={device}  待处理 {len(files)} 张  模式={args.resize_mode}  水体={','.join(types)}")

    # 逐类型加载一次模型，循环处理所有图（省得每张图都重新 load 权重）
    for wt in types:
        model, ckpt = load_model(wt, args.ablation, device, args.ckpt if len(types) == 1 else None)
        print(f"\n[Type-{wt}] 权重={ckpt}")
        t_all = time.time()
        n = 0
        for f in files:
            rgb = read_image(f)
            out = enhance(model, rgb, device, args.resize_mode)
            h0, w0 = rgb.shape[:2]
            stem = os.path.splitext(os.path.basename(f))[0]
            dst = os.path.join(args.output, wt, f"{stem}_{wt}.png")
            save_png(out, dst)
            # 顺手统计个"平均亮度变化"，肉眼看着不对劲时有个数可查
            dim_in, dim_out = rgb.mean(), out.mean()
            print(f"  {n + 1:3d}/{len(files)}  {os.path.basename(f)}  {w0}x{h0}  "
                  f"平均亮度 {dim_in:.3f}→{dim_out:.3f}  -> {dst}")
            n += 1
        print(f"[Type-{wt}] 完成 {n} 张，用时 {time.time() - t_all:.1f}s")

    if len(types) > 1:
        print(f"\n全部类型输出在: {args.output}（每类一个子目录，自己挑最好看的）")


if __name__ == "__main__":
    main()
