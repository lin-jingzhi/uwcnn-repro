"""
SSIM 损失 —— 纯 PyTorch 实现，可在 GPU 上算。

关键点（论文原值，别改）：
- c1 = 0.02, c2 = 0.03   <-- 论文 Table/公式里的值，和 skimage 默认(0.01^2, 0.03^2)不同
- L_SSIM = 1 - mean(SSIM(x, y))
- 用 11x11 高斯窗口，sigma=1.5（参照标准 SSIM 实现）

如果训练时把数据搬回 CPU 用 skimage 算 SSIM 再搬回 GPU，会非常慢。
这里全程在 GPU 上算，避免这个坑。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_window(window_size=11, sigma=1.5, channel=3):
    """生成 1D 高斯核，外积成 2D，形状 (C, 1, ws, ws)。"""
    coords = torch.arange(window_size, dtype=torch.float32)
    g = torch.exp(-((coords - window_size // 2) ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    g2d = g.unsqueeze(1) @ g.unsqueeze(0)          # (ws, ws)
    g2d = g2d.unsqueeze(0).unsqueeze(0)             # (1, 1, ws, ws)
    return g2d.repeat(channel, 1, 1, 1)             # (C, 1, ws, ws)


def ssim(pred, target, c1=0.02, c2=0.03, window_size=11, size_average=True):
    """
    计算 SSIM。pred/target 形状 (B, C, H, W)，值域 [0,1]。

    注意 c1/c2 的语义：论文给的 c1=0.02, c2=0.03 是稳定系数 K，
    公式里的常数项是它们的平方：C1 = c1^2 = 0.0004, C2 = c2^2 = 0.0009。
    （标准 SSIM 定义 C1=(K1*L)^2, C2=(K2*L)^2，这里 L=1 故 C1=K1^2；
     skimage 默认 K1=0.01, K2=0.03 对应 0.0001 / 0.0009。）
    若直接把 0.02/0.03 当 C1/C2 用，SSIM 会爆到远大于 1，loss 变负。
    """
    channel = pred.size(1)
    C1 = c1 ** 2
    C2 = c2 ** 2
    window = _gaussian_window(window_size, 1.5, channel).to(pred.device)

    def _filter(x):
        # 逐通道卷积（groups=channel）
        return F.conv2d(x, window, padding=window_size // 2, groups=channel)

    mu_x = _filter(pred)
    mu_y = _filter(target)

    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    sigma_x_sq = _filter(pred * pred) - mu_x_sq
    sigma_y_sq = _filter(target * target) - mu_y_sq
    sigma_xy = _filter(pred * target) - mu_xy

    # 标准 SSIM 公式：
    #   SSIM = (2*mu_x*mu_y + C1)(2*sigma_xy + C2)
    #          / ((mu_x^2 + mu_y^2 + C1)(sigma_x^2 + sigma_y^2 + C2))
    luminance = 2 * mu_xy + C1
    contrast = 2 * sigma_xy + C2
    luminance_den = mu_x_sq + mu_y_sq + C1
    contrast_den = sigma_x_sq + sigma_y_sq + C2
    ssim_map = (luminance * contrast) / (luminance_den * contrast_den)

    if size_average:
        return ssim_map.mean()
    return ssim_map.mean(dim=(1, 2, 3))


def ssim_loss(pred, target, c1=0.02, c2=0.03):
    return 1.0 - ssim(pred, target, c1=c1, c2=c2)


class UWCNNLoss(nn.Module):
    """论文损失：L = L_MSE + L_SSIM（等权相加，无额外系数）。"""

    def __init__(self, c1=0.02, c2=0.03):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        self.mse = nn.MSELoss()

    def forward(self, pred, target):
        return self.mse(pred, target) + ssim_loss(pred, target, self.c1, self.c2)


if __name__ == "__main__":
    a = torch.rand(2, 3, 64, 64)
    b = torch.rand(2, 3, 64, 64)
    print("SSIM(a,a) =", ssim(a, a).item(), "(应接近 1)")
    print("SSIM(a,b) =", ssim(a, b).item())
    print("loss(a,a) =", UWCNNLoss()(a, a).item())
