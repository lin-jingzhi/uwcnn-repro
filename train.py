"""
UWCNN 训练脚本 —— 论文设定 + 最小闭环(smoke test)。

论文原设定：
- 损失 L = L_MSE + L_SSIM (c1=0.02, c2=0.03)
- Adam, lr=2e-4, beta1=0.9, beta2=0.999
- batch size 16, epochs 20
- 无数据增广、无预处理
- 每类水体训一个模型

用法：
    # 最小闭环：只跑几步，验证 加载->前向->loss->反向 通了
    python train.py --type I --smoke-test

    # 正式训练 Type-I
    python train.py --type I --epochs 20 --preload
"""

import argparse
import json
import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models import build_model, count_parameters
from losses import UWCNNLoss
from data import UnderwaterDataset

DATA_ROOT = r"D:\DevEnv\Datasets\synthetic"
CKPT_ROOT = r"D:\DevEnv\Runs\checkpoints"
PROG_ROOT = r"D:\DevEnv\Runs\logs"

# 消融项（论文 Table IV）：none = 完整模型；其余三个各去掉一个设计
ABLATIONS = ("none", "no_residual", "no_dense", "no_ssim")


def run_tag(water_type, ablation):
    """输出用的标记名。完整模型沿用旧名 type_I，保证已有权重仍能直接读。"""
    return f"type_{water_type}" if ablation == "none" else f"type_{water_type}_{ablation}"


def write_progress(path, payload):
    """把当前训练进度写成 JSON（每轮覆盖一次），供实时看板读取。

    必须 flush：否则看板读到的永远是空文件或旧数据。
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)   # 原子替换，避免看板读到写了一半的文件


def smoke_test(args, device):
    """最小闭环：构造小批量数据，跑通前向/损失/反向，不依赖合成数据是否生成完。"""
    print("=" * 50)
    print("SMOKE TEST: 加载 -> 前向 -> 算 loss -> 反向")
    print("=" * 50)
    model = build_model(args.ablation).to(device)
    print(f"消融项: {args.ablation}  参数量: {count_parameters(model)}")

    criterion = nn.MSELoss() if args.ablation == "no_ssim" else UWCNNLoss(c1=0.02, c2=0.03)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4, betas=(0.9, 0.999))

    # 用随机张量模拟一个 batch（310x230）
    B = 2
    under = torch.rand(B, 3, 230, 310, device=device)
    clear = torch.rand(B, 3, 230, 310, device=device)

    model.train()
    losses = []
    for step in range(5):
        optimizer.zero_grad()
        out = model(under)
        loss = criterion(out, clear)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        print(f"  step {step+1}/5  loss={loss.item():.6f}")

    assert all(l > 0 for l in losses), "loss 必须为正"
    assert losses[-1] < losses[0] * 1.5, "loss 没有下降趋势（仅作粗检）"
    print("SMOKE TEST 通过：前向/反向/CUDA 均正常")
    if device.type == "cuda":
        print("峰值显存: %.3f GB" % (torch.cuda.max_memory_allocated() / 1024**3))


def train(args, device):
    # 日志自己写（UTF-8, 行缓冲）。不用 PowerShell 的 Tee-Object：
    # 它在 Windows PowerShell 5.1 下写成 UTF-16LE，浏览器按 UTF-8 读会全乱码。
    tag = getattr(args, "tag", None) or run_tag(args.type, args.ablation)
    data_root = getattr(args, "data_root", None) or DATA_ROOT
    log_path = os.path.join(PROG_ROOT, f"{tag}_train.log")
    os.makedirs(PROG_ROOT, exist_ok=True)
    log_f = open(log_path, "w", encoding="utf-8", buffering=1)

    def log(msg):
        print(msg, flush=True)
        log_f.write(str(msg) + "\n")

    model = build_model(args.ablation).to(device)
    log(f"device: {device}  {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    log(f"消融项: {args.ablation}  参数量: {count_parameters(model)}")
    # no_ssim = 只用 MSE 的损失消融；其余用论文的 MSE+SSIM
    criterion = nn.MSELoss() if args.ablation == "no_ssim" else UWCNNLoss(c1=0.02, c2=0.03)
    log(f"损失: {'MSE only' if args.ablation == 'no_ssim' else 'MSE + SSIM (c1=0.02, c2=0.03)'}")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))

    save_dir = os.path.join(CKPT_ROOT, tag)
    os.makedirs(save_dir, exist_ok=True)
    prog_path = os.path.join(PROG_ROOT, f"{tag}_progress.json")

    best_val = float("inf")
    history = []
    t_start = time.time()
    n_train = n_val = 0

    def push_progress(status, epoch_done):
        elapsed = time.time() - t_start
        per_epoch = elapsed / epoch_done if epoch_done > 0 else None
        payload = {
            "water_type": args.type,
            "ablation": args.ablation,
            "tag": tag,
            "status": status,
            "total_epochs": args.epochs,
            "epoch_done": epoch_done,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "n_train": n_train,
            "n_val": n_val,
            "best_val": best_val if history else None,
            "elapsed_s": round(elapsed, 1),
            "sec_per_epoch": round(per_epoch, 1) if per_epoch else None,
            "eta_s": round(per_epoch * (args.epochs - epoch_done), 1) if per_epoch else None,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_start)),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "history": history,
            "log_file": log_path,
        }
        write_progress(prog_path, payload)

    push_progress("loading", 0)

    log(f"加载数据: {data_root}\\{args.type}  (preload={args.preload})")
    train_ds = UnderwaterDataset(data_root, args.type, "train", preload=args.preload)
    val_ds = UnderwaterDataset(data_root, args.type, "val", preload=args.preload)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    n_train, n_val = len(train_ds), len(val_ds)
    log(f"训练 {n_train} 张, 验证 {n_val} 张, bs={args.batch_size}, lr={args.lr}, epochs={args.epochs}")
    log("-" * 62)

    push_progress("running", 0)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        run = 0.0
        for under, clear in train_loader:
            under, clear = under.to(device), clear.to(device)
            optimizer.zero_grad()
            out = model(under)
            loss = criterion(out, clear)
            loss.backward()
            optimizer.step()
            run += loss.item() * under.size(0)
        train_loss = run / len(train_ds)

        model.eval()
        vrun = 0.0
        with torch.no_grad():
            for under, clear in val_loader:
                under, clear = under.to(device), clear.to(device)
                out = model(under)
                vrun += criterion(out, clear).item() * under.size(0)
        val_loss = vrun / len(val_ds)

        improved = val_loss < best_val
        if improved:
            best_val = val_loss
            torch.save(model.state_dict(), os.path.join(save_dir, "best.pth"))
        # 诊断用：按轮存快照（默认关）。用来观察"训练到第几轮时达到论文分数"
        if getattr(args, "save_every", 0) and epoch % args.save_every == 0:
            torch.save(model.state_dict(), os.path.join(save_dir, f"ep{epoch:02d}.pth"))

        sec = time.time() - t0
        history.append({
            "epoch": epoch,
            "train": round(train_loss, 5),
            "val": round(val_loss, 5),
            "sec": round(sec, 1),
            "best": bool(improved),
        })
        log(f"epoch {epoch:03d}/{args.epochs}  train={train_loss:.5f}  "
            f"val={val_loss:.5f}  {'*' if improved else ' '}  {sec:.1f}s")
        push_progress("running", epoch)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    log(f"训练结束，最佳验证 loss: {best_val:.6f}")
    log(f"权重: {os.path.join(save_dir, 'best.pth')}")
    push_progress("done", args.epochs)
    log_f.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--type", default="I", help="水体类型")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--preload", action="store_true", help="把数据预加载进内存（推荐）")
    p.add_argument("--ablation", default="none", choices=ABLATIONS,
                   help="消融项：none=完整模型(论文 Table II)，no_residual/no_dense/no_ssim=Table IV")
    p.add_argument("--smoke-test", action="store_true", help="只跑最小闭环")
    p.add_argument("--data-root", default=None, help="数据集根目录，默认 D:////DevEnv////Datasets////synthetic")
    p.add_argument("--tag", default=None, help="自定义运行名（默认 type_<类型>[_消融]），用于不覆盖已有权重")
    p.add_argument("--save-every", type=int, default=0, help="每 N 个 epoch 另存 ep<N>.pth（诊断用，0=不存）")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    if args.smoke_test:
        smoke_test(args, device)
    else:
        train(args, device)


if __name__ == "__main__":
    main()
