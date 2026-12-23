"""
环境自检脚本 —— 确认 uw-light 环境是否正常
用法：
    1) VS Code 里按 F5（或右上角三角）直接运行
    2) 终端里：python check_env.py

全部 OK 说明环境可用；有任何一项 FAIL 就把输出发出来。
"""

import sys
import platform


def line(title):
    print("\n" + "=" * 56)
    print(title)
    print("=" * 56)


def main():
    ok = True

    line("1. Python 解释器")
    print(f"  可执行文件 : {sys.executable}")
    print(f"  版本       : {sys.version.split()[0]}")
    print(f"  架构       : {platform.machine()} / {platform.system()} {platform.release()}")
    if "uw-light" not in sys.executable:
        print("  [!] 注意：当前解释器不在 uw-light 环境里，检查 VS Code 右下角是否选错")
        ok = False

    line("2. PyTorch 与 CUDA")
    try:
        import torch
        print(f"  torch      : {torch.__version__}")
        print(f"  CUDA 编译版: {torch.version.cuda}")
        avail = torch.cuda.is_available()
        print(f"  GPU 可用   : {avail}")
        if avail:
            print(f"  显卡       : {torch.cuda.get_device_name(0)}")
            free, total = torch.cuda.mem_get_info()
            print(f"  显存       : {total / 1024**3:.1f} GB（空闲 {free / 1024**3:.1f} GB）")
            x = torch.randn(64, 64, device="cuda")
            y = x @ x.T
            print(f"  矩阵乘法   : OK {tuple(y.shape)}")
        else:
            print("  [X] CUDA 不可用 —— 可能装成了 CPU 版")
            ok = False
    except Exception as e:
        print(f"  [X] 导入 torch 失败: {e}")
        ok = False

    line("3. 常用依赖")
    mods = [
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("cv2", "opencv"),
        ("PIL", "pillow"),
        ("skimage", "scikit-image"),
        ("matplotlib", "matplotlib"),
        ("timm", "timm"),
        ("albumentations", "albumentations"),
        ("torchvision", "torchvision"),
    ]
    for mod, name in mods:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "?")
            print(f"  {name:<16} {ver}")
        except Exception as e:
            print(f"  {name:<16} [X] {e}")
            ok = False

    line("结论")
    if ok:
        print("  全部通过，环境可以正常用于训练/推理。")
    else:
        print("  有项目未通过，见上面标 [X] 的行。")
    print()


if __name__ == "__main__":
    main()
