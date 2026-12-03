# ==============================
# 激光雷达 BEV 特征提取
# 点云栅格化与多通道统计特征编码
# ==============================

import os
import numpy as np
from pathlib import Path
from tqdm import tqdm

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes
from nuscenes.utils.data_classes import LidarPointCloud


# ==============================
# 1. 路径配置
# ==============================

DATAROOT = r"E:\BEV_SFCNet\data\nuscenes"
OUTROOT = r"E:\BEV_SFCNet\features"

VERSION = "v1.0-mini"

# 激光雷达点云的水平空间范围，单位为米
# BEV范围
X_MIN, X_MAX = -50.0, 50.0
Y_MIN, Y_MAX = -50.0, 50.0
# 保留指定高度范围内的点云
Z_MIN, Z_MAX = -5.0, 3.0
# 每个BEV网格对应0.5米×0.5米
RESOLUTION = 0.5
# 计算BEV特征图的尺寸
H = int((X_MAX - X_MIN) / RESOLUTION)
W = int((Y_MAX - Y_MIN) / RESOLUTION)


# ==============================
# 2. 点云转换为BEV
# ==============================

def pointcloud_to_bev(points):
    # 提取点云的四个原始属性
    x = points[0]
    y = points[1]
    z = points[2]
    intensity = points[3]

    valid = (
        (x >= X_MIN) & (x < X_MAX) &
        (y >= Y_MIN) & (y < Y_MAX) &
        (z >= Z_MIN) & (z < Z_MAX) &
        np.isfinite(x) &
        np.isfinite(y) &
        np.isfinite(z) &
        np.isfinite(intensity)
    )

    x = x[valid]
    y = y[valid]
    z = z[valid]
    intensity = intensity[valid]

    # 将实际物理坐标转换为BEV网格索引
    # 确定每个三维激光雷达点在 BEV 特征图中的位置
    ix = ((x - X_MIN) / RESOLUTION).astype(np.int32)
    iy = ((y - Y_MIN) / RESOLUTION).astype(np.int32)

    count = np.zeros((H, W), dtype=np.float32)
    sum_z = np.zeros((H, W), dtype=np.float32)
    sum_i = np.zeros((H, W), dtype=np.float32)

    max_z = np.full((H, W), -np.inf, dtype=np.float32)
    # 按网格累加点数、高度和反射强度，并统计最大高度。
    np.add.at(count, (ix, iy), 1)
    np.add.at(sum_z, (ix, iy), z)
    np.add.at(sum_i, (ix, iy), intensity)

    np.maximum.at(max_z, (ix, iy), z)
    # 占用仅表示有点云返回，不等同于真实物体占用。
    occupied = count > 0

    mean_z = np.zeros_like(count)
    mean_i = np.zeros_like(count)
    # 仅在非空网格计算均值，避免除零。
    mean_z[occupied] = (
        sum_z[occupied] / count[occupied]
    )

    mean_i[occupied] = (
        sum_i[occupied] / count[occupied]
    )

    max_z[~occupied] = 0

    # 通道1：点云密度
    # 使用对数变换压缩点云数量的动态范围
    density = np.log1p(count) / np.log1p(32)
    # 将密度特征限制在0到1之间
    density = np.clip(density, 0, 1)

    # 通道2：最大高度
    max_height = (
        (max_z - Z_MIN) / (Z_MAX - Z_MIN)
    )
    max_height = np.clip(max_height, 0, 1)
    max_height[~occupied] = 0

    # 通道3：平均高度
    mean_height = (
        (mean_z - Z_MIN) / (Z_MAX - Z_MIN)
    )
    mean_height = np.clip(mean_height, 0, 1)
    mean_height[~occupied] = 0
    # 确认实际范围后再确定归一化方法
    # 注意：直接截断强度而非缩放，原始强度大于1时会饱和。
    print("Intensity min:", intensity.min())
    print("Intensity max:", intensity.max())
    print("Intensity mean:", intensity.mean())
    # 通道4：平均反射强度
    mean_intensity = np.clip(mean_i, 0, 1)
    # 将四张二维特征图沿通道维度拼接
    bev = np.stack([
        density,
        max_height,
        mean_height,
        mean_intensity
    ], axis=0)
    # 输出形状为(4, 200, 200)
    return bev.astype(np.float32)


# ==============================
# 3. 读取nuScenes-mini
# ==============================

def main():

    assert os.path.exists(
        os.path.join(DATAROOT, "v1.0-mini")
    ), "没有找到 v1.0-mini，请检查数据路径"

    nusc = NuScenes(
        version=VERSION,
        dataroot=DATAROOT,
        verbose=True
    )
    # 按官方场景划分训练与验证，避免同场景帧混入两组。
    split_scenes = create_splits_scenes()

    train_scenes = set(split_scenes["mini_train"])
    val_scenes = set(split_scenes["mini_val"])

    scene_lookup = {
        scene["token"]: scene["name"]
        for scene in nusc.scene
    }

    for split in ["mini_train", "mini_val"]:

        output_dir = Path(OUTROOT) / split
        output_dir.mkdir(parents=True, exist_ok=True)
    # 遍历关键帧，每个样本读取一次 LIDAR_TOP。
    for sample in tqdm(nusc.sample):

        scene_name = scene_lookup[sample["scene_token"]]

        if scene_name in train_scenes:
            split = "mini_train"

        elif scene_name in val_scenes:
            split = "mini_val"

        else:
            continue

        lidar_token = sample["data"]["LIDAR_TOP"]

        lidar_path = nusc.get_sample_data_path(
            lidar_token
        )

        pc = LidarPointCloud.from_file(lidar_path)

        bev = pointcloud_to_bev(pc.points)

        save_path = (
            Path(OUTROOT) /
            split /
            f"{sample['token']}.npz"
        )
        # 保存特征及样本标识，供训练和检查使用。
        np.savez_compressed(
            save_path,
            feat=bev,
            scene=scene_name,
            sample_token=sample["token"]
        )

    print("\nBEV特征提取完成！")
    print("Train:", len(list(
        (Path(OUTROOT) / "mini_train").glob("*.npz")
    )))
    print("Val:", len(list(
        (Path(OUTROOT) / "mini_val").glob("*.npz")
    )))


if __name__ == "__main__":
    main()
