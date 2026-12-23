# NYU-v2 数据集获取指南

> 用途：UWCNN 合成数据的源头（1449 张清晰室内图 + 对应深度图）。
>
> 核实日期：2026-12-13。以下链接和结论均来自联网核实。

---

## 先说三句最重要的

1. **不用申请、不用填表、不用注册**——官网直接点链接下载。（我先前说"申请要等审核"是错的，已更正。）
2. **只下 Labeled 版（约 2.8 GB）就够**，Raw 版 428 GB 完全不要用，那是另一个数据集。
3. 下载得到的是**一个 `nyu_depth_v2_labeled.mat` 文件**，里面同时装着 1449 张 RGB 图和它们的深度图，已经对齐好了。

---

## 一、下载

### 官方（首选）

地址：https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html
（旧地址 `~silberman` 也指向同一页）

在 Downloads 一栏点 **Labeled dataset (~2.8 GB)**，直接开始下载 `nyu_depth_v2_labeled.mat`。

- 下完放到：`D:\DevEnv\Datasets\NYUv2\nyu_depth_v2_labeled.mat`
- 引用要求：用这个数据集要在论文里引用 Silberman et al., *Indoor Segmentation and Support Inference from RGBD Images*, ECCV 2012。

> 官网是境外教育网老服务器，国内直连常常只有几十 KB/s 还容易断。两个办法：
> - 用 aria2 多线程：`aria2c -x 16 -s 16 <下载链接>`，支持断点续传；
> - 或走下面的国内镜像。

### 国内镜像（备选，速度快）

| 内容 | 链接 | 提取码 |
|---|---|---|
| 原始 .mat（推荐） | https://pan.baidu.com/s/1rIUbsEUjkZJheEZ5wTb5aA | `bfi4` |
| 已转成 PNG 图片版（RGB 和 depth 分文件夹，省得自己拆 mat） | https://pan.baidu.com/s/1Ut4wk4wwIubB9ZERfbg5Vw | `f1n8` |

**校验**：下完确认文件大小约 2.8 GB，并且能被 `h5py` 打开（下面有读取代码）。网盘文件无法验证 md5，用于正式实验建议以官网 .mat 为准，网盘版只作应急。

---

## 二、文件里有什么（关键，容易踩坑）

这个 `.mat` 是 **MATLAB v7.3 / HDF5 格式**，普通的 `scipy.io.loadmat` **读不了**，必须用 `h5py`。

主要字段（`images` / `depths` 是合成要用的，其余先不管）：

| 字段 | 内容 | 合成时怎么用 |
|---|---|---|
| `images` | 1449 张 RGB 图 | 当作"清晰图 J" |
| `depths` | 1449 张深度图，**已填补空洞**，单位是米 | 当作深度 d(x)，合成时用这个 |
| `rawDepths` | 未填补空洞版，0 表示缺失 | 备用，一般不用 |
| `labels` / `instances` | 语义标签、实例标签 | 本轮用不到 |

> 为什么用 `depths` 不用 `rawDepths`：合成公式里透射率 `T = N_λ^d`，`rawDepths` 里缺失值是 0，`N^0=1` 会让那些像素完全不退化，不合理；`depths` 已经填好了，直接用省事。

**实测维度（2026-12-14）**：h5py 读到 `images` 是 `(1449, 3, 640, 480)`，`depths` 是 `(1449, 640, 480)`。h5py 把 MATLAB 的 HxWx3xN 反转存成 (N,3,W,H)，其中 640 是宽、480 是高（NYU-v2 原图 640宽×480高横版）。还原成标准 (H,W,C)=(480,640,3) 要用 `transpose(2,1,0)`；深度 (640,480)→(480,640) 用 `transpose(1,0)`。论文说裁成 460×620 就是各边裁 10 像素，再缩到 310×230。

---

## 三、最小读取代码

```python
import h5py
import numpy as np

with h5py.File('D:/DevEnv/Datasets/NYUv2/nyu_depth_v2_labeled.mat', 'r') as f:
    print(list(f.keys()))          # 确认字段在不在
    img = f['images'][0]           # 实测 (3, 640, 480)
    img = np.transpose(img, (2, 1, 0))   # 转成 (480, 640, 3) 才能存成图
    d   = f['depths'][0]           # 实测 (640, 480)，float32，单位米
    d   = np.transpose(d, (1, 0))        # 转成 (480, 640)
```

> **维度顺序坑**：h5py 读出来的通道维度在最前面（3, 480, 640），和平时用的 (480, 640, 3) 不一样。存 PNG 前要 `np.transpose(img, (1, 2, 0))`。不同来源的版本维度写法略有出入，实际以 `f['images'].shape` 打印出来的为准。

> **深度单位坑**：`depths` 的单位是**米**（范围大约 0.5–10 m）。合成时 Jerlov 的 β 系数是按 `m⁻¹` 给的，直接代入即可。**不要**把深度先归一化到 [0,1] 再代入，否则合成出来的色偏会严重不足。

---

## 四、给 UWCNN 合成的用法

1. 从 `images` 取清晰图 J，从 `depths` 取深度 d(x)，得到 1449 组配对。
2. 裁 460×620，缩到 310×230。
3. 按论文的 Jerlov 10 类水体 β_λ 和随机采样的背景光 B_λ，代入成像模型生成退化图：
   `I_λ = J_λ · t_λ + B_λ · (1 − t_λ)`，其中 `t_λ = 10^(−β_λ · d)`
4. 每张清晰图采 5 组随机 (B, d)，凑够每套 5000 训练 + 2495 验证。
5. 划分 train/val 时**按场景分组**（`scenes` 字段），别让同一场景的图片同时出现在训练和验证里，否则验证数字虚高。

---

## 五、待办

- [ ] 下载 `nyu_depth_v2_labeled.mat`（官网或网盘），放 `D:/DevEnv/Datasets/NYUv2/`
- [ ] 用上面代码读一张图，确认字段和尺寸
- [ ] 在 `requirements.txt` 加 `h5py`（合成脚本要读 mat）
