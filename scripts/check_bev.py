# ==============================
# BEV 数据质量检查
# 确认特征提取程序是否正确生成了数据。
# ==============================

from pathlib import Path
import numpy as np

ROOT = Path(r"E:\BEV_SFCNet")
# 分别检查训练集和验证集
for split in ["mini_train", "mini_val"]:

    folder = ROOT / "features" / split
    files = sorted(folder.glob("*.npz"))

    print("\n" + "=" * 50)
    print("Dataset:", split)
    print("Number of files:", len(files))

    # 检查是否生成了特征文件
    if len(files) == 0:
        print("ERROR: No BEV files found!")
        continue

    all_density = []
    all_occupancy = []

    # 每个数据子集检查前20个样本
    # 当前只检查每个数据子集的前20个文件，并没有检查全部数据；也没有断言所有特征都位于0～1之间
    for file in files[:20]:

        data = np.load(file)
        feat = data["feat"]
        # 检查BEV特征尺寸是否正确
        assert feat.shape == (4, 200, 200), (
            f"Unexpected shape: {file.name}, {feat.shape}"
        )
        # 检查是否存在NaN或无穷大
        assert np.isfinite(feat).all(), (
            f"NaN or Inf found: {file.name}"
        )
        # 根据密度通道判断网格是否存在点云
        density = feat[0]
        occupancy = density > 0

        all_density.append(density.mean())
        all_occupancy.append(occupancy.mean())
    # 以下最小值、最大值、均值仅来自首个样本。
    sample = np.load(files[0])["feat"]

    print("Feature shape:", sample.shape)
    print("Feature min:", sample.min())
    print("Feature max:", sample.max())
    print("Feature mean:", sample.mean())
    print("Density mean:", np.mean(all_density))
    print("Occupied grid ratio:", np.mean(all_occupancy))
    print("All checks passed for inspected files.")
