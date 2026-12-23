# UWCNN 复现：水下图像增强（PyTorch）

对论文 **Chongyi Li, Saeed Anwar, Fatih Porikli. *Underwater scene prior inspired deep underwater image and video enhancement*. Pattern Recognition, 98 (2020) 107038** 的端到端复现：用 NYU-v2 RGB-D 合成 10 类水体数据，训练论文所述的轻量 UWCNN（39,972 参数），在合成测试集上逐类对照论文 Table 2，补做消融，并额外做了三组「越界测试」（跨水体 8×8 矩阵、UIEB 真实图零样本、失败案例统计）。

> 完整实验记录见 [`docs/复现报告.md`](docs/复现报告.md)（Word 版：[`docs/UWCNN复现报告.docx`](docs/UWCNN复现报告.docx)；通俗版：[`docs/复现报告_新手版.md`](docs/复现报告_新手版.md)）。

## 一句话结论

- **排序对上了**：论文 Table 2 的八类水体 PSNR 排序 **8/8** 与原文一致；
- **绝对数值偏高**：v1 合成下 6 类高于原文（+0.25 ~ +5.17 dB）、2 类略低（−0.14、−0.48 dB）；按论文 RAW 基线重标定数据（v2）后偏差仍在，模型增益比论文系统性高约 **4.3 dB**（8 类稳定在 9.2–10.2 dB，论文为 3.7–8.6 dB）；
- **换水体**：同类模型在 8/8 个测试集上都是最优（对角均值 25.42 dB / 非对角 18.50 dB）；错配代价不对称，浑水模型修清水最多掉 **16.5 dB**，清水模型修浑水几乎不增强；
- **换真实图**：UIEB 890 对真实照片零样本（keep 口径），8 个模型的 PSNR / SSIM / UIQM 均值**全部低于原图**（最好 Type-II 16.59 dB vs 原图 17.36 dB）；890 张里 8 个模型全赢的只有 10 张；
- **换清晰图**：19,960 张验证图中负增益 168 张（**0.84%**），但集中在轻退化图：输入 PSNR ≥ 25 dB 的 404 张里占 **20.3%**，< 20 dB 的 15,545 张里只有 8 张。

## 主要结果（Table 2 对照，PSNR / dB）

| 水体类型 | 论文 | 本复现 v1 | 差值 |
|---|---:|---:|---:|
| I | 25.93 | 27.37 | +1.45 |
| II | 24.82 | 24.68 | −0.14 |
| III | 22.63 | 22.15 | −0.48 |
| 1 | 21.79 | 22.08 | +0.29 |
| 3 | 20.25 | 20.50 | +0.25 |
| 5 | 17.52 | 19.98 | +2.47 |
| 7 | 14.22 | 19.39 | +5.17 |
| 9 | 13.23 | 18.18 | +4.94 |

完整表格、SSIM 口径说明、消融与 v1/v2 对照见 `docs/复现报告.md`。

## 目录结构

```
underwater-enhance/
├── models/            # UWCNN 网络（10 层 3×3 卷积，每层 16 核，39,972 参数）
├── losses/            # MSE + SSIM 联合损失（评估口径与损失口径分开）
├── data/              # Jerlov 水体参数、合成数据 Dataset
├── train.py           # 训练（--type / --epochs / --ablation / --smoke-test）
├── eval.py            # 合成测试集评估，输出逐图 CSV 并与论文 Table 2 对照
├── infer.py           # 任意图推理（单图 / 文件夹 / --all-types）
├── synthesize.py      # v1 合成（10 类水体）
├── synthesize_v2.py   # v2 修正合成（背景光随机、深度倍率标定）
├── calibrate_synth.py # 用论文 RAW 列反推深度倍率
├── eval_snapshots.py  # 训练中间轮次快照评估
├── eval_real.py       # UIEB 真实图零样本评估（keep / auto）
├── nr_metrics.py      # UIQM / UCIQE 无参考指标
├── cross_type_matrix.py # 跨水体 8×8 交叉矩阵
├── failure_cases.py   # 失败案例与分档统计
├── make_figures*.py   # 报告图表
├── check_env.py       # 环境自检
├── results/           # 逐图指标 CSV、跨水体矩阵、真实图与失败统计
├── figures/           # 报告用图（Table 2 对照、损失曲线、定性对比等）
├── logs/              # 训练日志与进度 JSON
├── tools/dashboard/   # 实时进度看板（status_gen.py + overview.html）
├── docs/              # 复现方案、报告、日志、对照表、汇报材料
└── ppt_10min/         # 10 分钟汇报的幻灯片源工程（slides/ + 素材脚本）
```

## 环境

- 硬件：RTX 4070 12 GB（单个模型训练约 17 分钟）
- 软件：Python 3.11.18，PyTorch 2.14.1+cu126（见 `environment.yml` / `requirements.txt`）
- 依赖：numpy、opencv-python、scipy、torch、matplotlib 等；运行 `python check_env.py` 自检

```bash
conda env create -f environment.yml
python check_env.py
```

> 代码里的默认路径按本机习惯固定在 `D:\DevEnv\...`（数据、权重、输出分三处），换机器时用各脚本的 `--data-root`、`--root` 等参数或改文件顶部的常量。

## 数据

原始数据 **不在仓库内**（体积与版权原因）：

- NYU-v2 RGB-D 数据集：获取方式见 `docs/NYU-v2数据集获取指南.md`；
- 合成数据（v1 约 16 GB、v2 约 14 GB）：按 `synthesize.py` / `synthesize_v2.py` 重新生成，10 类水体 ×（5000 训练 + 2495 验证），划分按源图不重叠；
- UIEB 真实图数据集：见 `eval_real.py` 的说明，评估用 `keep`（原分辨率前向）口径。

合成示例见 [`figures/sample_pairs_typeI.png`](figures/sample_pairs_typeI.png)。

## 快速开始

```bash
# 1. 合成 v2 数据（按类型或逗号分隔多类）
python synthesize_v2.py --types 7,9 --n-train 5000 --n-val 2495

# 2. 训练（--ablation: none / no_residual / no_dense / no_ssim）
python train.py --type II --epochs 20 --preload
python train.py --type III --ablation no_ssim --preload

# 3. 合成测试集评估（输出 CSV 到 results/）
python eval.py --type II --split val

# 4. 单图 / 批量推理
python infer.py --input path/to/image.jpg --type III --resize-mode keep
python infer.py --input path/to/folder --all-types

# 5. 越界测试
python cross_type_matrix.py            # 8×8 跨水体矩阵
python eval_real.py --resize-mode keep # UIEB 零样本
python failure_cases.py                # 负增益统计
```

## 结果文件索引

| 文件 | 内容 |
|---|---|
| `results/metrics_type_{I,II,III,1,3,5,7,9}_val.csv` | v1 各类逐图指标 |
| `results/metrics_type_*_v2_val.csv` | v2 各类逐图指标 |
| `results/metrics_type_III_{no_residual,no_dense,no_ssim}_val.csv` | 消融配置逐图指标 |
| `results/cross_matrix_v2_val.csv` | v2 跨水体 8×8 矩阵 |
| `results/real_uieb_per_image_keep.csv` / `real_uieb_summary_keep.csv` | UIEB 890 对逐图 / 汇总（keep 口径） |
| `results/real_uieb_*`（无后缀） | UIEB auto 口径 |
| `results/failure_stats_v2_val.csv` | 负增益分档统计 |

## 未做与边界

- 论文的 **UWCNN+**（真实图增强变体）与视频增强未复现；主表只覆盖合成数据路线的 Table 2 与 Table 5（Type-III 四组消融）。
- 评估集同时用于选最优权重与报告指标，结果可能略偏乐观（报告已注明）。
- 真实图零样本结果说明「合成训练 → 真实图」存在域差，不代表模型在目标真值上不可用。

## 引用

```bibtex
@article{li2020underwater,
  title={Underwater scene prior inspired deep underwater image and video enhancement},
  author={Li, Chongyi and Anwar, Saeed and Porikli, Fatih},
  journal={Pattern Recognition},
  volume={98},
  pages={107038},
  year={2020}
}
```
