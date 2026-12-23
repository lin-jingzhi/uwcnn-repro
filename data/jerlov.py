"""
水下合成参数 —— 论文 Table I 的归一化残余能量比 N_lambda。

【重要纠正】论文 Table I 给的不是"衰减系数 beta"，而是
归一化残余能量比 N_lambda（每单位传播距离的残余能量/初始能量，无单位）。

合成公式（论文 Eq.1 / Eq.2）：
    U_lambda(x) = I_lambda(x) * T_lambda(x) + B_lambda * (1 - T_lambda(x))
    T_lambda(x) = N_lambda ** d(x)          <-- 底数是 N_lambda，指数是深度(米)

数值来源：arXiv:1807.03528v1 Table I（已联网核对）。
注意通道顺序：论文表列顺序是 blue, green, red；这里统一存成 [R, G, B] 方便
和 PyTorch 张量通道对应，转换时已按通道重排。

来源与不确定性说明：
- N_lambda 数值来自论文 Table I，已核实。
- 论文原文 B_lambda 是"均匀全局背景光"常数向量，本复现按常数处理（用户决定）。
- 第三方复现代码把 B 写成随深度随机 (1.5*N^deep)，那是变体，本复现不采用。
"""

import numpy as np

# 每个水体类型的 N_lambda，顺序 [R, G, B]（由论文表 blue/green/red 重排而来）
N_LAMBDA = {
    # 开阔大洋
    "I":   np.array([0.805, 0.961, 0.982], dtype=np.float32),
    "IA":  np.array([0.804, 0.955, 0.975], dtype=np.float32),
    "IB":  np.array([0.830, 0.950, 0.968], dtype=np.float32),
    "II":  np.array([0.800, 0.925, 0.940], dtype=np.float32),
    "III": np.array([0.750, 0.885, 0.890], dtype=np.float32),
    # 近岸
    "1":   np.array([0.750, 0.885, 0.875], dtype=np.float32),
    "3":   np.array([0.710, 0.820, 0.800], dtype=np.float32),
    "5":   np.array([0.670, 0.730, 0.670], dtype=np.float32),
    "7":   np.array([0.620, 0.610, 0.500], dtype=np.float32),
    "9":   np.array([0.550, 0.460, 0.290], dtype=np.float32),
}

WATER_TYPES = list(N_LAMBDA.keys())


def get_n_lambda(water_type):
    """取某类水体的 N_lambda [R,G,B]。"""
    return N_LAMBDA[water_type].copy()
