# ========================
# BEV 特征可视化
# 将提取完成的四通道 BEV 数组转换为人能够直接观察的彩色图像
# ========================
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(r"E:\BEV_SFCNet")

folder = ROOT / "features" / "mini_train"
files = sorted(folder.glob("*.npz"))

if len(files) == 0:
    raise RuntimeError("No BEV files found!")

# 读取训练集中的第一个BEV特征文件
data = np.load(files[0])
bev = data["feat"]
# 四个特征通道的名称
titles = [
    "Point Density",
    "Maximum Height",
    "Mean Height",
    "Mean Intensity"
]
# 创建2行2列的绘图窗口
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
# 分别绘制四个特征通道
for i, ax in enumerate(axes.flat):

    im = ax.imshow(
        bev[i],
        # 图像原点位于左下角
        origin="lower",
        # 使用颜色表示特征数值
        cmap="viridis"
    )

    ax.set_title(titles[i])
    ax.set_xlabel("BEV X Grid")
    ax.set_ylabel("BEV Y Grid")
    # 为每个子图添加颜色数值标尺
    plt.colorbar(im, ax=ax, fraction=0.046)

plt.tight_layout()

save_path = ROOT / "results" / "bev_visualization.png"

save_path.parent.mkdir(exist_ok=True)

plt.savefig(save_path, dpi=200)

plt.show()

print("Saved:", save_path)
