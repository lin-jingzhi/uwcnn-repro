"""
UWCNN 网络结构 —— 对齐 Li et al., PR 2020 原文 + 官方 PyTorch 参考实现。

结构要点（照此实现，不要自己改）：
- 10 层卷积，全部 3x3，padding=1，stride=1
- 3 个 block，每个 block 3 层 Conv+ReLU，共 9 层；第 10 层输出残差
- 稠密拼接是【累积】的：每个 block 把上一个 block 的 concat 结果
  再拼上本 block 的 3 层输出，通道数依次 51 -> 99 -> 147
- 无池化、无全连接、无 BatchNorm
- 残差输出 I = U + delta(U)

通道数推演（来自参考实现，已核对）：
    conv1:  3  -> 16
    conv2: 16 -> 16
    conv3: 16 -> 16
    concat1 = [conv1, conv2, conv3, U]        = 16*3 + 3  = 51
    conv4: 51 -> 16
    conv5: 16 -> 16
    conv6: 16 -> 16
    concat2 = [concat1, conv4, conv5, conv6]  = 51 + 48   = 99
    conv7: 99 -> 16
    conv8: 16 -> 16
    conv9: 16 -> 16
    concat3 = [concat2, conv7, conv8, conv9]  = 99 + 48   = 147
    conv10: 147 -> 3   (输出残差)

消融开关（复现论文 Table IV，默认全开 = 论文完整模型）：
- use_residual=False : 去掉残差，模型直接输出增强图 I = delta(U)
                       （论文 Table IV 的 "without residual"）
- use_dense=False    : 去掉稠密拼接，退化成普通 10 层串联 CNN
                       （论文 Table IV 的 "without dense connections"）
两个开关互不干扰，参数名保持 c1..c10，默认设置的 state_dict 与
先前训好的 best.pth 完全兼容。
"""

import torch
import torch.nn as nn


class UWCNN(nn.Module):
    def __init__(self, use_residual=True, use_dense=True):
        super().__init__()
        self.use_residual = use_residual
        self.use_dense = use_dense

        def conv(in_c, out_c):
            return nn.Conv2d(in_c, out_c, kernel_size=3, stride=1, padding=1)

        # 输入通道数取决于是否做稠密拼接
        in4 = 51 if use_dense else 16
        in7 = 99 if use_dense else 16
        in10 = 147 if use_dense else 16

        # block 1
        self.c1 = conv(3, 16)
        self.c2 = conv(16, 16)
        self.c3 = conv(16, 16)
        # block 2  (完整模型输入 51 通道：拼接了 block1 各层输出 + 原始输入)
        self.c4 = conv(in4, 16)
        self.c5 = conv(16, 16)
        self.c6 = conv(16, 16)
        # block 3  (完整模型输入 99 通道)
        self.c7 = conv(in7, 16)
        self.c8 = conv(16, 16)
        self.c9 = conv(16, 16)
        # 输出层 (完整模型输入 147 通道，输出 3 通道残差)
        self.c10 = conv(in10, 3)

        self.relu = nn.ReLU(inplace=True)
        self._init_weights()

    def _init_weights(self):
        # 参考实现用 xavier 初始化卷积核
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # block 1
        z1 = self.relu(self.c1(x))
        z2 = self.relu(self.c2(z1))
        z3 = self.relu(self.c3(z2))
        cat1 = torch.cat([z1, z2, z3, x], dim=1) if self.use_dense else z3   # 51

        # block 2
        z4 = self.relu(self.c4(cat1))
        z5 = self.relu(self.c5(z4))
        z6 = self.relu(self.c6(z5))
        cat2 = torch.cat([cat1, z4, z5, z6], dim=1) if self.use_dense else z6   # 99

        # block 3
        z7 = self.relu(self.c7(cat2))
        z8 = self.relu(self.c8(z7))
        z9 = self.relu(self.c9(z8))
        cat3 = torch.cat([cat2, z7, z8, z9], dim=1) if self.use_dense else z9   # 147

        # 残差输出
        delta = self.c10(cat3)
        return x + delta if self.use_residual else delta


def build_model(ablation="none"):
    """按消融名构建模型。none = 论文完整模型。

    注意 no_ssim 只改损失，不改结构，所以模型仍是完整模型。
    """
    if ablation in ("none", "no_ssim"):
        return UWCNN(use_residual=True, use_dense=True)
    if ablation == "no_residual":
        return UWCNN(use_residual=False, use_dense=True)
    if ablation == "no_dense":
        return UWCNN(use_residual=True, use_dense=False)
    raise ValueError(f"未知消融项: {ablation}")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    dummy = torch.randn(1, 3, 230, 310)  # 论文 H=230, W=310
    for name in ("none", "no_residual", "no_dense"):
        net = build_model(name)
        out = net(dummy)
        print(f"{name:14s} 参数量={count_parameters(net):7d}  输出={tuple(out.shape)}")
