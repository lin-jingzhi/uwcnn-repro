"""
合成数据加载器。

目录结构（synthesize.py 生成）：
    D:/DevEnv/Datasets/synthetic/<type>/train/clear/*.png
    D:/DevEnv/Datasets/synthetic/<type>/train/underwater/*.png
    (val 同理)

clear = 清晰图 (GT)，underwater = 合成退化图 (输入)。
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class UnderwaterDataset(Dataset):
    def __init__(self, root, water_type, split="train", preload=False):
        base = os.path.join(root, water_type, split)
        self.clear_dir = os.path.join(base, "clear")
        self.under_dir = os.path.join(base, "underwater")
        self.names = sorted(n for n in os.listdir(self.clear_dir) if n.endswith(".png"))
        self.preload = preload
        self._cache = None

        if preload:
            print(f"[Dataset] 预加载 {split} 到内存: {len(self.names)} 对 ...")
            self._cache = []
            for n in self.names:
                c = cv2.imread(os.path.join(self.clear_dir, n))
                u = cv2.imread(os.path.join(self.under_dir, n))
                c = cv2.cvtColor(c, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                u = cv2.cvtColor(u, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                self._cache.append((c, u))

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        if self.preload:
            c, u = self._cache[i]
        else:
            n = self.names[i]
            c = cv2.imread(os.path.join(self.clear_dir, n))
            u = cv2.imread(os.path.join(self.under_dir, n))
            c = cv2.cvtColor(c, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            u = cv2.cvtColor(u, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # (H,W,3) -> (3,H,W)
        c = torch.from_numpy(c.transpose(2, 0, 1).copy())
        u = torch.from_numpy(u.transpose(2, 0, 1).copy())
        return u, c   # (输入=水下图, 标签=清晰图)
