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

    model = BEVCompletionNet(
        model_type=model_type
    ).to(DEVICE)

    checkpoint = (
        ROOT / "checkpoints" /
        f"{model_type}_best.pth"
    )

    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    state = torch.load(
        checkpoint,
        map_location=DEVICE
    )

    model.load_state_dict(state)
    model.eval()

    total_abs = 0.0
    total_sq = 0.0
    total_count = 0.0

    base_abs = 0.0
    base_sq = 0.0

    channel_abs = np.zeros(4)
    channel_count = np.zeros(4)

    full_abs = 0.0
    full_count = 0.0

    first_result = None

    with torch.no_grad():

        for idx, (inputs, targets, masks) in enumerate(loader):

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)
            masks = masks.to(DEVICE)

            pred = model(inputs)

            keep = inputs[:, 5:6]
            damaged = inputs[:, :4]

            # 只在缺失区域使用网络预测
            completed = (
                damaged +
                pred * (1.0 - keep)
            )

            eval_mask = masks.expand_as(targets)

            error = completed - targets

            baseline_error = damaged - targets

            total_abs += (
                torch.abs(error) * eval_mask
            ).sum().item()

            total_sq += (
                error.square() * eval_mask
            ).sum().item()

            base_abs += (
                torch.abs(baseline_error) * eval_mask
            ).sum().item()

            base_sq += (
                baseline_error.square() * eval_mask
            ).sum().item()

            total_count += eval_mask.sum().item()

            # 每个通道单独统计
            for c in range(4):

                channel_mask = masks[:, 0]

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
                    "mask": masks[0, 0].cpu().numpy()
                }

    masked_mae = total_abs / max(total_count, 1)
    masked_rmse = np.sqrt(
        total_sq / max(total_count, 1)
    )

    baseline_mae = base_abs / max(total_count, 1)
    baseline_rmse = np.sqrt(
        base_sq / max(total_count, 1)
    )

    full_mae = full_abs / max(full_count, 1)

    print("\nModel:", model_type)
    print("No-completion masked MAE:", baseline_mae)
    print("No-completion masked RMSE:", baseline_rmse)
    print("Completion masked MAE:", masked_mae)
    print("Completion masked RMSE:", masked_rmse)
    print("Completed full-grid MAE:", full_mae)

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

            axes[0, c].imshow(
                first_result["target"][c],
                origin="lower",
                cmap="viridis"
            )

            axes[0, c].set_title(
                "Ground Truth: " + titles[c]
            )

            axes[1, c].imshow(
                first_result["damaged"][c],
                origin="lower",
                cmap="viridis"
            )

            axes[1, c].set_title(
                "Damaged: " + titles[c]
            )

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
        "baseline_mae": baseline_mae,
        "baseline_rmse": baseline_rmse,
        "completion_mae": masked_mae,
        "completion_rmse": masked_rmse,
        "full_mae": full_mae
    }


if __name__ == "__main__":

    results = []

    for name in ["baseline", "msse"]:

        results.append(evaluate(name))

    print("\n========== FINAL COMPARISON ==========")

    for result in results:
        print(result)
