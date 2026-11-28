import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ==============================
# 1. 配置
# ==============================

ROOT = Path(r"E:\BEV_SFCNet")

TRAIN_DIR = ROOT / "features" / "mini_train"
VAL_DIR = ROOT / "features" / "mini_val"

SAVE_DIR = ROOT / "checkpoints"
SAVE_DIR.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 4
EPOCHS = 30
LR = 1e-3


# ==============================
# 2. 数据集
# ==============================

class BEVDataset(Dataset):

    def __init__(self, folder, training=True):

        self.files = sorted(folder.glob("*.npz"))
        self.training = training

        if len(self.files) == 0:
            raise RuntimeError(
                f"No feature files found: {folder}"
            )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):

        data = np.load(self.files[idx])
        target = data["feat"].astype(np.float32)
        '''
        # 这样训练集中的每个样本每次读取都会生成同一张缺失掩码。
        # 训练时网络看到的缺失模式过于固定，不利于学习泛化能力。
        rng = np.random.default_rng(
            seed=idx + (0 if self.training else 100000)
        )
        '''
        if self.training:
            rng = np.random.default_rng()
        else:
            rng = np.random.default_rng(seed=idx + 100000)

        _, H, W = target.shape

        # 生成保留掩码
        keep = np.ones((H, W), dtype=np.float32)

        # 随机矩形区域缺失
        num_blocks = int(rng.integers(1, 5))

        for _ in range(num_blocks):

            bh = int(rng.integers(15, 45))
            bw = int(rng.integers(15, 45))

            y0 = int(rng.integers(0, H - bh + 1))
            x0 = int(rng.integers(0, W - bw + 1))

            keep[y0:y0 + bh, x0:x0 + bw] = 0

        # 随机网格缺失
        random_mask = rng.random((H, W)) < 0.03
        keep[random_mask] = 0

        occupancy = (
            target[0] > 0
        ).astype(np.float32)

        # 只监督原来有点云的受损网格
        loss_mask = occupancy * (1.0 - keep)

        # 避免某个样本没有受损有效网格
        if loss_mask.sum() == 0:

            occupied_indices = np.argwhere(
                occupancy > 0
            )

            if len(occupied_indices) > 0:

                selected = rng.choice(
                    len(occupied_indices),
                    size=max(1, len(occupied_indices) // 10),
                    replace=False
                )

                for k in selected:
                    y, x = occupied_indices[k]
                    keep[y, x] = 0

                loss_mask = occupancy * (1.0 - keep)

        damaged = target * keep[None, :, :]

        observed_occupancy = occupancy * keep

        # 4个特征通道 + 观测占用图 + 保留掩码
        input_data = np.concatenate([
            damaged,
            observed_occupancy[None],
            keep[None]
        ], axis=0)

        return (
            torch.from_numpy(input_data),
            torch.from_numpy(target),
            torch.from_numpy(loss_mask[None])
        )


# ==============================
# 3. 基础补全网络
# ==============================

class ResidualBlock(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(
                channels, channels, 3, padding=1
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                channels, channels, 3, padding=1
            ),
            nn.BatchNorm2d(channels)
        )

    def forward(self, x):

        return F.relu(x + self.net(x))


class BEVCompletionNet(nn.Module):

    def __init__(self):

        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(6, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            ResidualBlock(32),
            ResidualBlock(32),
            ResidualBlock(32)
        )

        self.decoder = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 4, 1)
        )

    def forward(self, x):

        return self.decoder(self.encoder(x))


# ==============================
# 4. 训练
# ==============================

def masked_l1_loss(pred, target, mask):

    mask = mask.expand_as(target)

    loss = torch.abs(pred - target) * mask

    return loss.sum() / (mask.sum() + 1e-6)


def main():

    print("Device:", DEVICE)

    train_dataset = BEVDataset(
        TRAIN_DIR, training=True
    )

    val_dataset = BEVDataset(
        VAL_DIR, training=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE == "cuda")
    )

    model = BEVCompletionNet().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    best_val = float("inf")

    for epoch in range(EPOCHS):

        model.train()

        train_loss = 0.0

        for inputs, targets, masks in train_loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)
            masks = masks.to(DEVICE)

            optimizer.zero_grad()

            pred = model(inputs)

            loss = masked_l1_loss(
                pred, targets, masks
            )

            loss.backward()

            optimizer.step()

            train_loss += loss.item()

        train_loss /= max(len(train_loader), 1)

        # 验证
        model.eval()

        val_loss = 0.0

        with torch.no_grad():

            for inputs, targets, masks in val_loader:

                inputs = inputs.to(DEVICE)
                targets = targets.to(DEVICE)
                masks = masks.to(DEVICE)

                pred = model(inputs)

                loss = masked_l1_loss(
                    pred, targets, masks
                )

                val_loss += loss.item()

        val_loss /= max(len(val_loader), 1)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.6f} "
            f"Val Loss: {val_loss:.6f}"
        )

        if val_loss < best_val:

            best_val = val_loss

            torch.save(
                model.state_dict(),
                SAVE_DIR / "best_completion.pth"
            )

    print("\nTraining completed!")
    print("Best validation loss:", best_val)


if __name__ == "__main__":
    main()
