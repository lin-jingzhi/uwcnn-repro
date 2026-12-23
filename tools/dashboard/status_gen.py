"""
实验总览面板 · 状态采集器

每 2 秒扫描一次真实状态，汇总成 status.json 供 overview.html 读取：
- Datasets\\synthetic 下 10 类水体的数据生成进度（15 秒缓存，避免反复扫盘）
- Runs\\logs 下每个 *_progress.json 的训练进度（含消融项、是否还活着）
- Runs\\checkpoints 下已保存的权重
- Runs\\results 下已产出的指标 CSV
- GPU 利用率 / 显存 / 温度（nvidia-smi）、D 盘剩余空间

只读，不碰任何实验数据；输出走临时文件 + 原子替换，
避免面板读到写了一半的 JSON。

配套：http.server 8777 的服务根目录就是 Runs\\logs，
浏览器打开 http://127.0.0.1:8777/overview.html 即可。
"""

import glob
import json
import os
import shutil
import subprocess
import time

LOGS = r"D:\DevEnv\Runs\logs"
DATASETS = r"D:\DevEnv\Datasets\synthetic"
CKPT = r"D:\DevEnv\Runs\checkpoints"
RESULTS = r"D:\DevEnv\Runs\results"
OUT = os.path.join(LOGS, "status.json")

TYPES = ["I", "IA", "IB", "II", "III", "1", "3", "5", "7", "9"]
TARGET = {"train": 5000, "val": 2495}
DATASET_TTL = 15          # 秒：目录计数缓存时长
ALIVE_TTL = 90            # 秒：进度文件多久没更新算"已停止"
INTERVAL = 2              # 秒：刷新间隔

_counts = {"ts": 0.0, "data": {}}


def count_files(path):
    try:
        return sum(1 for e in os.scandir(path) if e.is_file())
    except (FileNotFoundError, NotADirectoryError):
        return 0


def dataset_counts():
    """10 类水体的 train/val 图片数（带缓存）。"""
    now = time.time()
    if now - _counts["ts"] < DATASET_TTL:
        return _counts["data"]

    data = {}
    for t in TYPES:
        base = os.path.join(DATASETS, t)
        tr = count_files(os.path.join(base, "train", "underwater"))
        va = count_files(os.path.join(base, "val", "underwater"))
        data[t] = {
            "train": tr,
            "val": va,
            "target_train": TARGET["train"],
            "target_val": TARGET["val"],
            "done": tr >= TARGET["train"] and va >= TARGET["val"],
        }
    _counts["ts"], _counts["data"] = now, data
    return data


def read_runs():
    """所有进度文件（含已结束的）。age_s 用来判断是否还在跑。"""
    runs = []
    for path in sorted(glob.glob(os.path.join(LOGS, "*_progress.json"))):
        try:
            with open(path, encoding="utf-8") as f:
                j = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        age = time.time() - os.path.getmtime(path)
        # 兼容旧版进度文件：加 tag/ablation 字段之前写的没有这两项
        j.setdefault("tag", os.path.basename(path).replace("_progress.json", ""))
        j.setdefault("ablation", "none")
        j["age_s"] = round(age, 1)
        j["alive"] = age < ALIVE_TTL
        runs.append(j)
    return runs


def read_ckpts():
    out = []
    if not os.path.isdir(CKPT):
        return out
    for name in sorted(os.listdir(CKPT)):
        f = os.path.join(CKPT, name, "best.pth")
        if os.path.isfile(f):
            st = os.stat(f)
            out.append({
                "tag": name,
                "kb": round(st.st_size / 1024, 1),
                "mtime": time.strftime("%H:%M:%S", time.localtime(st.st_mtime)),
            })
    return out


def read_results():
    out = []
    if not os.path.isdir(RESULTS):
        return out
    for f in sorted(glob.glob(os.path.join(RESULTS, "metrics_*.csv"))):
        out.append({"file": os.path.basename(f), "kb": round(os.path.getsize(f) / 1024, 1)})
    return out


def read_gpu():
    try:
        raw = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            timeout=4, stderr=subprocess.DEVNULL,
        ).decode("utf-8", "replace").strip().splitlines()[0]
        util, used, total, temp = [p.strip() for p in raw.split(",")]
        return {"util": float(util), "mem_used": float(used),
                "mem_total": float(total), "temp": float(temp)}
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return None


def snapshot():
    du = shutil.disk_usage("D:\\")
    return {
        "updated_at": time.strftime("%H:%M:%S"),
        "ts": time.time(),
        "gpu": read_gpu(),
        "disk_free_gb": round(du.free / 1024 ** 3, 1),
        "disk_total_gb": round(du.total / 1024 ** 3, 1),
        "datasets": dataset_counts(),
        "runs": read_runs(),
        "ckpts": read_ckpts(),
        "results": read_results(),
    }


def main():
    os.makedirs(LOGS, exist_ok=True)
    print(f"状态采集器启动，每 {INTERVAL}s 写一次 {OUT}", flush=True)
    while True:
        try:
            payload = snapshot()
            tmp = OUT + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, OUT)
        except OSError as e:
            print("写入失败:", e, flush=True)
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
