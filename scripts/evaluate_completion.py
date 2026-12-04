# ==============================
# 网络性能评价
# 生成论文中的实验数据、对比表格及补全效果图片
# 加载训练好的模型，在验证集上进行推理。
# ==============================
'''
训练完成后，不能只看训练 loss。我们要在同一批验证样本、同一套缺失掩码上，比较三个结果：
1. 原始受损特征；
2. Baseline CNN 补全；
3. MSSE 补全。

'''

from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from train_completion import (
    BEVDataset,
    BEVCompletionNet
)


ROOT = Path(r"E:\BEV_SFCNet")

VAL_DIR = ROOT / "features" / "mini_val"
SAVE_DIR = ROOT / "results"

SAVE_DIR.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def evaluate(model_type):

    dataset = BEVDataset(
        VAL_DIR,
        training=False
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )
    # 创建指定类型的网络
    model = BEVCompletionNet(
        model_type=model_type
    ).to(DEVICE)

    checkpoint = (
        ROOT / "checkpoints" /
        f"{model_type}_best.pth"
    )

    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    # 加载训练好的最佳权重
    state = torch.load(
        checkpoint,
        map_location=DEVICE
    )

    model.load_state_dict(state)
    # 切换为评价模式
    model.eval()

    total_abs = 0.0
    total_sq = 0.0
    total_count = 0.0

    base_abs = 0.0
    base_sq = 0.0

    # 负样本误差的累计变量
    negative_abs = 0.0
    negative_sq = 0.0
    negative_count = 0.0

    channel_abs = np.zeros(4)
    channel_count = np.zeros(4)

    full_abs = 0.0
    full_count = 0.0

    first_result = None

    with torch.no_grad():

        for idx, (inputs, targets, positive_masks, negative_masks) in enumerate(loader):

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)
            positive_masks = positive_masks.to(DEVICE)
            negative_masks = negative_masks.to(DEVICE)
            # 网络预测四通道特征
            pred = model(inputs)
            # 获取第6通道的空间保留掩码
            keep = inputs[:, 5:6]
            # 获取前4通道的受损BEV特征
            damaged = inputs[:, :4]

            # 只在缺失区域使用网络预测
            # 仅在人工缺失区域使用预测结果
            completed = (
                damaged +
                pred * (1.0 - keep)
            )
            #缺失区（需要补全）
            eval_mask = positive_masks.expand_as(targets)
            #完好=负样本掩码
            negative_mask = (
                    negative_masks * (1.0 - keep)
            ).expand_as(targets)

            error = completed - targets
            baseline_error = damaged - targets

            # 缺失区指标
            total_abs += (torch.abs(error) * eval_mask).sum().item()
            total_sq += (error.square() * eval_mask).sum().item()
            # 缺失区baseline
            base_abs += (torch.abs(baseline_error) * eval_mask).sum().item()
            base_sq += (baseline_error.square() * eval_mask).sum().item()
            # 完好区指标
            # ==========================================
            # 负样本误差统计
            # 评价网络是否在空网格产生虚假特征
            # ==========================================

            # 累计绝对误差
            negative_abs += (
                    error.abs() * negative_mask
            ).sum().item()

            # 累计平方误差
            negative_sq += (
                    error.square() * negative_mask
            ).sum().item()

            # 累计参与评价的特征元素数量
            negative_count += negative_mask.sum().item()

            total_count += eval_mask.sum().item()
            # 每个通道单独统计
            for c in range(4):

                channel_mask = eval_mask[:, c]

                channel_abs[c] += (
                    torch.abs(error[:, c]) *
                    channel_mask
                ).sum().item()

                channel_count[c] += (
                    channel_mask.sum().item()
                )

            full_abs += torch.abs(
                completed - targets
            ).sum().item()

            full_count += targets.numel()

            if idx == 0:

                first_result = {
                    "target": targets[0].cpu().numpy(),
                    "damaged": damaged[0].cpu().numpy(),
                    "completed": completed[0].cpu().numpy(),
                    "keep": keep[0, 0].cpu().numpy(),
                    "mask": positive_masks[0, 0].cpu().numpy()
                }
    print("正样本掩码占比：",positive_masks.float().mean().item())
    print("负样本占比：",negative_masks.float().mean().item())

    masked_mae = total_abs / max(total_count, 1)
    masked_rmse = np.sqrt(
        total_sq / max(total_count, 1)
    )
    mask_missing = positive_masks.expand_as(targets)  # 缺失区（待补全）
    mask_intact = negative_masks.expand_as(targets)  # 完好区（已观测）
    err_ours = completed - targets  # 补全后误差
    err_base = damaged - targets  # 不补全误差
    # 缺失区：补全 vs 不补全（同一块地，换做法）
    total_abs += (err_ours.abs() * mask_missing).sum().item()
    total_sq += (err_ours.square() * mask_missing).sum().item()
    total_count += mask_missing.sum().item()

    base_abs += (err_base.abs() * mask_missing).sum().item()
    base_sq += (err_base.square() * mask_missing).sum().item()
    # 注意：base 不再累加 count，直接复用 total_count



    #
    # baseline_mae = base_abs / max(total_count, 1)
    # baseline_rmse = np.sqrt(
    #     base_sq / max(total_count, 1)
    # )

    # ==========================================
    # 计算整个验证集的最终评价指标
    # 注意：这里已经退出 for 循环
    # ==========================================

    # 未补全有效缺失区域误差
    baseline_mae = base_abs / max(total_count, 1)

    baseline_rmse = np.sqrt(
        base_sq / max(total_count, 1)
    )

    # 补全后有效缺失区域误差
    masked_mae = total_abs / max(total_count, 1)

    masked_rmse = np.sqrt(
        total_sq / max(total_count, 1)
    )

    gain = (baseline_mae - masked_mae) / baseline_mae  # 补全相对基线提升
    # 负样本误差
    if negative_count > 0:

        negative_mae = negative_abs / negative_count

        negative_rmse = np.sqrt(
            negative_sq / negative_count
        )

    else:
        # 没有负样本时，该指标无定义
        negative_mae = float("nan")
        negative_rmse = float("nan")

    # 全局特征误差
    full_mae = full_abs / max(full_count, 1)
    print("\nModel:", model_type)
    print("No-completion masked MAE:", baseline_mae)
    print("No-completion masked RMSE:", baseline_rmse)
    print("Completion masked MAE:", masked_mae)
    print("Completion masked RMSE:", masked_rmse)
    # 输出负样本评价指标
    print("Negative MAE:", negative_mae)
    print("Negative RMSE:", negative_rmse)

    # 输出负样本网格数量
    print("Negative grid count:", int(negative_count / 4))

    print("Per-channel masked MAE:")

    for c, name in enumerate([
        "Density",
        "Max Height",
        "Mean Height",
        "Intensity"
    ]):

        value = (
            channel_abs[c] /
            max(channel_count[c], 1)
        )

        print(name, ":", value)

    # 保存第一个验证样本
    if first_result is not None:

        np.savez_compressed(
            SAVE_DIR / f"{model_type}_example.npz",
            **first_result
        )
        # 创建3行4列的对比图
        fig, axes = plt.subplots(
            3, 4, figsize=(16, 10)
        )

        titles = [
            "Density",
            "Max Height",
            "Mean Height",
            "Intensity"
        ]

        for c in range(4):
            # 第一行：原始BEV特征
            axes[0, c].imshow(
                first_result["target"][c],
                origin="lower",
                cmap="viridis"
            )
            axes[0, c].set_title(
                "Ground Truth: " + titles[c]
            )

            # 第二行：人工受损特征
            axes[1, c].imshow(
                first_result["damaged"][c],
                origin="lower",
                cmap="viridis"
            )

            axes[1, c].set_title(
                "Damaged: " + titles[c]
            )
            # 第三行：网络补全特征
            axes[2, c].imshow(
                first_result["completed"][c],
                origin="lower",
                cmap="viridis"
            )

            axes[2, c].set_title(
                "Completed: " + titles[c]
            )

        plt.tight_layout()

        plt.savefig(
            SAVE_DIR / f"{model_type}_comparison.png",
            dpi=200
        )

        plt.close()

    return {
        "model": model_type,

        # 未补全误差
        "baseline_mae": baseline_mae,
        "baseline_rmse": baseline_rmse,

        # 有效缺失区域补全误差
        "completion_mae": masked_mae,
        "completion_rmse": masked_rmse,

        # 负样本误差
        "negative_mae": float(negative_mae),
        "negative_rmse": float(negative_rmse),

        # 全局误差
        "full_mae": full_mae
    }


if __name__ == "__main__":

    results = []

    for name in ["baseline", "msse", "mamsse", "mr_mamsse"]:

        results.append(evaluate(name))

    print("\n========== FINAL COMPARISON ==========")

    for result in results:
        print(result)
