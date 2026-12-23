"""
UWCNN 评估脚本 —— 在合成数据集上算 PSNR / SSIM，并和论文 Table II 对照。

评估口径（写死，别随手改，否则和论文数字对不上）：
- 图像值域 [0,1]，PSNR 按 L=1 计算：PSNR = 10*log10(1/MSE)，MSE 取 3 通道整体
- SSIM 用标准评估常数 K1=0.01, K2=0.03，11x11 高斯窗 sigma=1.5，逐通道算再平均
  （注意：训练损失里 c1=0.02 是论文给的损失设定，和评估口径不是一回事，
    两处混用会让 SSIM 偏高或偏低）
- 同时算「原始水下图 vs 清晰图」的基线指标，用来看增强到底提升了多少

用法：
    python eval.py --type I --split val
    python eval.py --type I --split val --save-images
"""

import argparse
import csv
import math
import os

import torch
from torch.utils.data import DataLoader

from models import build_model
from losses.ssim import ssim
from data import UnderwaterDataset

DATA_ROOT = r"D:\DevEnv\Datasets\synthetic"
CKPT_ROOT = r"D:\DevEnv\Runs\checkpoints"
RESULT_ROOT = r"D:\DevEnv\Runs\results"

ABLATIONS = ("none", "no_residual", "no_dense", "no_ssim")


def run_tag(water_type, ablation):
    """和 train.py 保持一致的命名规则。"""
    return f"type_{water_type}" if ablation == "none" else f"type_{water_type}_{ablation}"

# 论文 Table II 的 Ours(UWCNN) 列，数值逐位抄自 papers/uwcnn2020.pdf 第 7 页 Table 2。
# 注意：原文只报了 8 类——「Type-I、IA、IB 外观相似，故从 10 类中挑 8 个模型展示结果」，
# 所以 Table 2 里没有 IA / IB 两行，别把它们的分数硬凑进来对照。
PAPER_TABLE_II = {
    "1":  (21.790, 0.8558),
    "3":  (20.251, 0.7951),
    "5":  (17.517, 0.7266),
    "7":  (14.219, 0.6070),
    "9":  (13.232, 0.4920),
    "I":  (25.927, 0.9376),
    "II": (24.817, 0.9236),
    "III": (22.633, 0.8795),
}

# 论文 Table 5（消融，同样只做 Type-1 和 Type-III）。键: (type, ablation) -> (PSNR, SSIM)
PAPER_TABLE_V = {
    ("1", "no_residual"): (20.290, 0.8450),
    ("1", "no_dense"):    (20.805, 0.8449),
    ("1", "no_ssim"):     (22.902, 0.8214),
    ("1", "none"):        (21.790, 0.8558),
    ("III", "no_residual"): (21.556, 0.8579),
    ("III", "no_dense"):    (20.289, 0.8359),
    ("III", "no_ssim"):     (23.026, 0.8151),
    ("III", "none"):        (22.633, 0.8795),
}


def psnr_per_image(a, b):
    """a, b: (B,3,H,W) in [0,1]。返回 (B,) 的 PSNR，L=1。"""
    mse = ((a - b) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-12)
    return 10.0 * torch.log10(1.0 / mse)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--type", default="I")
    p.add_argument("--split", default="val", choices=["train", "val"])
    p.add_argument("--ablation", default="none", choices=ABLATIONS,
                   help="评估哪个消融模型（和训练时的 --ablation 对应）")
    p.add_argument("--ckpt", default=None, help="默认用 Runs/checkpoints/<tag>/best.pth")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--preload", action="store_true", default=True)
    p.add_argument("--save-images", action="store_true", help="把增强结果存到 Runs/results")
    p.add_argument("--data-root", default=None, help="数据集根目录，默认 D:////DevEnv////Datasets////synthetic")
    p.add_argument("--tag", default=None, help="自定义运行名（默认 type_<类型>[_消融]）")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = args.tag or run_tag(args.type, args.ablation)
    ckpt = args.ckpt or os.path.join(CKPT_ROOT, tag, "best.pth")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"权重不存在: {ckpt}（先训练）")

    model = build_model(args.ablation).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    print(f"device={device}  ckpt={ckpt}  type={args.type}  ablation={args.ablation}  split={args.split}")

    data_root = args.data_root or DATA_ROOT
    ds = UnderwaterDataset(data_root, args.type, args.split, preload=args.preload)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    print(f"{args.split} 集: {len(ds)} 张")

    save_dir = os.path.join(RESULT_ROOT, tag, args.split)
    if args.save_images:
        os.makedirs(save_dir, exist_ok=True)

    rows = []
    import cv2
    import numpy as np

    with torch.no_grad():
        idx = 0
        for under, clear in loader:
            under_d, clear_d = under.to(device), clear.to(device)
            out = model(under_d).clamp(0, 1)

            ps_out = psnr_per_image(out, clear_d).cpu()
            ps_in = psnr_per_image(under_d, clear_d).cpu()
            ss_out = ssim(out, clear_d, c1=0.01, c2=0.03, size_average=False).cpu()
            ss_in = ssim(under_d, clear_d, c1=0.01, c2=0.03, size_average=False).cpu()

            for i in range(out.size(0)):
                name = ds.names[idx + i]
                rows.append({
                    "name": name,
                    "psnr_in": float(ps_in[i]), "psnr_out": float(ps_out[i]),
                    "ssim_in": float(ss_in[i]), "ssim_out": float(ss_out[i]),
                })
                if args.save_images:
                    img = (out[i].permute(1, 2, 0).cpu().numpy() * 255.0).round()
                    img = np.clip(img, 0, 255).astype(np.uint8)
                    cv2.imwrite(os.path.join(save_dir, name),
                                cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            idx += out.size(0)

    n = len(rows)
    def mean(key):
        return sum(r[key] for r in rows) / n
    def std(key):
        m = mean(key)
        return math.sqrt(sum((r[key] - m) ** 2 for r in rows) / n)

    out_csv = os.path.join(RESULT_ROOT, f"metrics_{tag}_{args.split}.csv")
    os.makedirs(RESULT_ROOT, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["name", "psnr_in", "psnr_out", "ssim_in", "ssim_out"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})

    print("=" * 62)
    print(f"{'':10s}{'PSNR(dB)':>18s}{'SSIM':>20s}")
    print(f"{'原始水下图':10s}{mean('psnr_in'):>12.3f} ± {std('psnr_in'):<4.2f}{mean('ssim_in'):>13.4f} ± {std('ssim_in'):<6.4f}")
    print(f"{'UWCNN增强':10s}{mean('psnr_out'):>12.3f} ± {std('psnr_out'):<4.2f}{mean('ssim_out'):>13.4f} ± {std('ssim_out'):<6.4f}")
    d_psnr = mean("psnr_out") - mean("psnr_in")
    d_ssim = mean("ssim_out") - mean("ssim_in")
    print(f"{'提升':10s}{d_psnr:>+12.3f}{'':6s}{d_ssim:>+13.4f}")
    if args.type in PAPER_TABLE_II:
        pp, ps = PAPER_TABLE_II[args.type]
        print("-" * 62)
        print(f"论文 Table II (Type-{args.type}): PSNR={pp:.3f}  SSIM={ps:.4f}")
        print(f"差值: ΔPSNR={mean('psnr_out') - pp:+.3f}  ΔSSIM={mean('ssim_out') - ps:+.4f}")
    ref = PAPER_TABLE_V.get((args.type, args.ablation))
    if ref:
        pp, ps = ref
        print("-" * 62)
        print(f"论文 Table 5 (Type-{args.type} / {args.ablation}): PSNR={pp:.3f}  SSIM={ps:.4f}")
        print(f"差值: ΔPSNR={mean('psnr_out') - pp:+.3f}  ΔSSIM={mean('ssim_out') - ps:+.4f}")
    print("=" * 62)
    print(f"逐图指标已写入: {out_csv}")


if __name__ == "__main__":
    main()
