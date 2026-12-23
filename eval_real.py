# -*- coding: utf-8 -*-
"""
真实水下图像零样本评估 —— UIEB（890 对 raw / reference）。

背景：合成数据上的结论再对齐，也只说明模型在「合成退化」上有效；这里不改任何
权重，直接把 8 个 v2 模型（I II III 1 3 5 7 9）搬到真实 UIEB 图像上：

1) 有参考指标：增强结果 vs UIEB reference 的 PSNR / SSIM（沿用 eval.py 口径：
   PSNR L=1；SSIM K1=0.01 K2=0.03，11x11 高斯窗）。同时算 raw 的基线。
2) 无参考指标：UIQM / UCIQE（见 nr_metrics.py）。
3) 「选优」策略：真实场景不知道水体类型，就把 8 个模型都跑一遍，选 UIQM 最高
   的那张（论文测真实图也是「每个模型都跑、挑最好看」）。统计每个模型被选中的
   次数，以及选优结果的指标。

预处理与 infer.py --resize-mode auto 一致：UIEB 图都大于 310x230，先 INTER_AREA
缩到 310x230，反射 padding 到 8 的倍数，前向，crop，clamp，再 INTER_CUBIC 缩回
原尺寸。

输出（Runs/results/；keep 模式文件名带 _keep 后缀）：
  real_uieb_per_image.csv   每一行：模型 × 图片 的四项指标
  real_uieb_summary.csv     每个模型（含 input / oracle_uiqm）的均值
  real_uieb_wins.csv        各模型被 UIQM 选优选中的次数
图（Runs/figures/）：
  fig_real_uieb_qualitative.png  （keep 模式为 ..._keep.png）

用法：
  python eval_real.py
  python eval_real.py --resize-mode keep       # 原分辨率前向（UIEB 真实图主口径）
  python eval_real.py --models I,III,9 --limit 50   # 快速试跑
"""

import argparse
import csv
import os
import statistics as st
import time

import cv2
import numpy as np
import torch

from eval import psnr_per_image
from losses.ssim import ssim
from models import build_model
from nr_metrics import uiqm, uciqe

ROOT = r"D:\DevEnv\Datasets\real\UIEB"
CKPT = r"D:\DevEnv\Runs\checkpoints"
RES = r"D:\DevEnv\Runs\results"
FIG = r"D:\DevEnv\Runs\figures"
TYPES8 = ["I", "II", "III", "1", "3", "5", "7", "9"]
TRAIN_H, TRAIN_W = 230, 310


def read_rgb(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"读不出图片: {path}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


@torch.no_grad()
def enhance(model, rgb_u8, device, resize_mode="auto"):
    """rgb_u8 (H,W,3) uint8 -> (H,W,3) float32 [0,1]。

    auto: 与 infer.py 默认一致，先缩到 310x230 前向再缩回；
    keep: 原分辨率直接前向（反射 pad 到 8 的倍数），UWCNN 全卷积无池化，尺寸不敏感。
    """
    h0, w0 = rgb_u8.shape[:2]
    rgb = rgb_u8.astype(np.float32) / 255.0
    if resize_mode == "auto":
        small = cv2.resize(rgb, (TRAIN_W, TRAIN_H), interpolation=cv2.INTER_AREA)
        h, w = TRAIN_H, TRAIN_W
    else:
        small = rgb
        h, w = h0, w0
    ph, pw = (-h) % 8, (-w) % 8
    x = np.pad(small, ((0, ph), (0, pw), (0, 0)), mode="reflect") if (ph or pw) else small
    t = torch.from_numpy(x).permute(2, 0, 1)[None].to(device)
    o = model(t).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()[:h, :w]
    if resize_mode == "auto":
        o = cv2.resize(o, (w0, h0), interpolation=cv2.INTER_CUBIC)
    return np.clip(o, 0, 1)


@torch.no_grad()
def ref_metrics(out01, ref_u8, device):
    """out01: (H,W,3) float [0,1]；ref_u8: (H,W,3) uint8。PSNR/SSIM 同 eval.py。"""
    ref01 = ref_u8.astype(np.float32) / 255.0
    if out01.shape[:2] != ref01.shape[:2]:
        out01 = cv2.resize(out01, (ref01.shape[1], ref01.shape[0]), interpolation=cv2.INTER_CUBIC)[..., :3]
    a = torch.from_numpy(out01.transpose(2, 0, 1).copy())[None].to(device)
    b = torch.from_numpy(ref01.transpose(2, 0, 1).copy())[None].to(device)
    p = float(psnr_per_image(a, b)[0])
    s = float(ssim(a, b, c1=0.01, c2=0.03, size_average=False)[0])
    return p, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--models", default=",".join(TYPES8))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resize-mode", default="auto", choices=["auto", "keep"],
                    help="auto=缩到310x230再缩回（infer.py默认）；keep=原分辨率前向")
    args = ap.parse_args()
    models = [m for m in args.models.split(",") if m]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_dir = os.path.join(args.root, "raw")
    ref_dir = os.path.join(args.root, "reference")
    names = sorted(n for n in os.listdir(raw_dir) if n.lower().endswith(".png"))
    if args.limit:
        names = names[:args.limit]
    print(f"device={device}  图片={len(names)}  模型={models}")

    # ---------- 基线：raw 与 reference 的无参考指标 + raw 的有参考指标 ----------
    base = {}
    t0 = time.time()
    for i, n in enumerate(names):
        raw = read_rgb(os.path.join(raw_dir, n))
        ref = read_rgb(os.path.join(ref_dir, n))
        if raw.shape[:2] != ref.shape[:2]:
            ref = cv2.resize(ref, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_AREA)
        # 保证 ref 原尺寸与 raw 一致后计算
        p_in, s_in = ref_metrics(raw.astype(np.float32) / 255.0, ref, device)
        base[n] = {
            "psnr_in": p_in, "ssim_in": s_in,
            "uiqm_in": float(uiqm(raw)), "uciqe_in": float(uciqe(raw)),
            "uiqm_ref": float(uiqm(ref)), "uciqe_ref": float(uciqe(ref)),
        }
        if (i + 1) % 100 == 0:
            print(f"  baseline {i+1}/{len(names)}  {time.time()-t0:.1f}s", flush=True)
    print(f"baseline 完成 {time.time()-t0:.1f}s")

    # ---------- 8 个模型逐张推理 ----------
    per_image = []  # (model, name, psnr, ssim, uiqm, uciqe)
    for mt in models:
        ckpt = os.path.join(CKPT, f"type_{mt}_v2", "best.pth")
        model = build_model().to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()
        tm = time.time()
        for i, n in enumerate(names):
            raw = read_rgb(os.path.join(raw_dir, n))
            ref = read_rgb(os.path.join(ref_dir, n))
            if raw.shape[:2] != ref.shape[:2]:
                ref = cv2.resize(ref, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_AREA)
            out = enhance(model, raw, device, args.resize_mode)
            p, s = ref_metrics(out, ref, device)
            out_u8 = (out * 255.0).round().clip(0, 255).astype(np.uint8)
            per_image.append({
                "model": mt, "name": n, "psnr": p, "ssim": s,
                "uiqm": float(uiqm(out_u8)), "uciqe": float(uciqe(out_u8)),
            })
            if (i + 1) % 200 == 0:
                print(f"  [{mt}] {i+1}/{len(names)}  {time.time()-tm:.1f}s", flush=True)
        print(f"[{mt}] 完成 {len(names)} 张，用时 {time.time()-tm:.1f}s", flush=True)
        del model
        torch.cuda.empty_cache()

    os.makedirs(RES, exist_ok=True)
    tag = "" if args.resize_mode == "auto" else f"_{args.resize_mode}"
    per_csv = os.path.join(RES, f"real_uieb_per_image{tag}.csv")
    with open(per_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "name", "psnr", "ssim", "uiqm", "uciqe"])
        w.writeheader()
        for r in per_image:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})

    # ---------- 汇总 ----------
    n = len(names)
    by_model = {mt: [r for r in per_image if r["model"] == mt] for mt in models}
    summary = []
    def emit(method, rows_src):
        if rows_src == "base":
            psnr = st.mean(base[nm]["psnr_in"] for nm in names)
            ssim_m = st.mean(base[nm]["ssim_in"] for nm in names)
            uq = st.mean(base[nm]["uiqm_in"] for nm in names)
            uc = st.mean(base[nm]["uciqe_in"] for nm in names)
        else:
            psnr = st.mean(r["psnr"] for r in rows_src)
            ssim_m = st.mean(r["ssim"] for r in rows_src)
            uq = st.mean(r["uiqm"] for r in rows_src)
            uc = st.mean(r["uciqe"] for r in rows_src)
        summary.append({"method": method, "psnr": psnr, "ssim": ssim_m, "uiqm": uq, "uciqe": uc})
    emit("input(raw)", "base")
    for mt in models:
        emit(f"Type-{mt}", by_model[mt])
    summary.append({
        "method": "reference(GT)", "psnr": None, "ssim": None,
        "uiqm": st.mean(base[nm]["uiqm_ref"] for nm in names),
        "uciqe": st.mean(base[nm]["uciqe_ref"] for nm in names),
    })

    # 选优：每张图取 UIQM 最高的模型
    by_name = {nm: {} for nm in names}
    for r in per_image:
        by_name[r["name"]][r["model"]] = r
    wins = {mt: 0 for mt in models}
    oracle_rows = []
    for nm in names:
        best = max(models, key=lambda mt: by_name[nm][mt]["uiqm"])
        wins[best] += 1
        oracle_rows.append(by_name[nm][best])
    summary.append({
        "method": "oracle(UIQM选优)", "psnr": st.mean(r["psnr"] for r in oracle_rows),
        "ssim": st.mean(r["ssim"] for r in oracle_rows),
        "uiqm": st.mean(r["uiqm"] for r in oracle_rows),
        "uciqe": st.mean(r["uciqe"] for r in oracle_rows),
    })
    # 结论里还要看「选优后多少张不如 raw」
    worse_psnr = sum(1 for r, nm in zip(oracle_rows, names) if r["psnr"] < base[nm]["psnr_in"])
    better_all = sum(1 for nm in names
                     if all(by_name[nm][mt]["psnr"] > base[nm]["psnr_in"] for mt in models))

    sum_csv = os.path.join(RES, f"real_uieb_summary{tag}.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "psnr", "ssim", "uiqm", "uciqe"])
        w.writeheader()
        for r in summary:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else ("" if v is None else v))
                        for k, v in r.items()})
    win_csv = os.path.join(RES, f"real_uieb_wins{tag}.csv")
    with open(win_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "wins", "win_rate_pct"])
        for mt in models:
            w.writerow([mt, wins[mt], f"{100.0*wins[mt]/n:.2f}"])

    print("\n" + "=" * 78)
    print(f"{'method':<18s}{'PSNR':>9s}{'SSIM':>9s}{'UIQM':>9s}{'UCIQE':>9s}")
    for r in summary:
        def fmt(v, d=3):
            return "    -   " if v is None else f"{v:.{d}f}"
        print(f"{r['method']:<18s}{fmt(r['psnr']):>9s}{fmt(r['ssim'],4):>9s}"
              f"{fmt(r['uiqm']):>9s}{fmt(r['uciqe'],4):>9s}")
    print("-" * 78)
    print("UIQM 选优胜出次数:", {mt: wins[mt] for mt in models})
    print(f"选优后 PSNR 低于 raw 的图片: {worse_psnr}/{n}；8 个模型全部优于 raw 的图片: {better_all}/{n}")
    print(f"逐图: {per_csv}\n汇总: {sum_csv}\n选优: {win_csv}")
    print("=" * 78)

    # ---------- 定性对比图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False

        # 按 raw 的 UIQM 四分位选 4 张，覆盖差→好
        order = sorted(names, key=lambda nm: base[nm]["uiqm_in"])
        picks = [order[int(len(order) * q)] for q in (0.05, 0.35, 0.65, 0.95)]
        fig, axes = plt.subplots(len(picks), 3, figsize=(10.2, 9.8), dpi=200)
        for i, nm in enumerate(picks):
            raw = read_rgb(os.path.join(raw_dir, nm))
            ref = read_rgb(os.path.join(ref_dir, nm))
            best_mt = max(models, key=lambda mt: by_name[nm][mt]["uiqm"])
            # 用最优模型重算输出（CPU/GPU 前向，单张）
            ckpt = os.path.join(CKPT, f"type_{best_mt}_v2", "best.pth")
            m = build_model().to(device)
            m.load_state_dict(torch.load(ckpt, map_location=device)); m.eval()
            out = enhance(m, raw, device, args.resize_mode)
            out_u8 = (out * 255.0).round().clip(0, 255).astype(np.uint8)
            b = base[nm]; rr = by_name[nm][best_mt]
            for j, img in enumerate([raw, out_u8, ref]):
                ax = axes[i][j]
                ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
                if i == 0:
                    ax.set_title(["输入 (raw)", "增强 (UIQM 选优)", "参考图 (reference)"][j], fontsize=10)
            axes[i][0].set_ylabel(f"UIEB_{nm.split('_')[1].split('.')[0]}", fontsize=8)
            axes[i][0].set_xlabel(f"UIQM {b['uiqm_in']:.2f}  UCIQE {b['uciqe_in']:.3f}", fontsize=7.5)
            axes[i][1].set_xlabel(
                f"Type-{best_mt}  UIQM {rr['uiqm']:.2f}  UCIQE {rr['uciqe']:.3f}\n"
                f"PSNR {rr['psnr']:.2f} (raw {b['psnr_in']:.2f})  SSIM {rr['ssim']:.3f} (raw {b['ssim_in']:.3f})",
                fontsize=7.2)
            axes[i][2].set_xlabel(f"UIQM {b['uiqm_ref']:.2f}  UCIQE {b['uciqe_ref']:.3f}", fontsize=7.5)
        fig.tight_layout()
        os.makedirs(FIG, exist_ok=True)
        fig.savefig(os.path.join(FIG, f"fig_real_uieb_qualitative{tag}.png"))
        plt.close(fig)
        print("定性图 ->", os.path.join(FIG, f"fig_real_uieb_qualitative{tag}.png"))
    except Exception as e:
        print("[warn] 画定性图失败（表格已保存）:", e)


if __name__ == "__main__":
    main()
