# =======================
# Author: sun_s
# Date: 2026/12/9 下午10:15
# Desprite/TODO: 六种网络结构、联合损失函数、训练与验证
# =======================
# ==============================
# 激光雷达 BEV 特征提取
# 点云栅格化与多通道统计特征编码
# 随机种子：seed_everything——提高实验可复现性
# 数据集构建：BEVDataset——生成受损特征和监督标签
# 残差模块：ResidualBlock——提取局部空间特征
# 多尺度模块：MSSEBlock——提取不同尺度空间信息
# 补全网络：BEVCompletionNet——预测 BEV 特征
# 损失函数：masked_l1_loss——计算特征重建误差
# 网络训练：main——参数优化、验证及模型保存
# ==============================

import csv
import json
import random
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader


ROOT = Path(r"E:\BEV_SFCNet")

TRAIN_DIR = ROOT / "features" / "mini_train"
VAL_DIR = ROOT / "features" / "mini_val"
SAVE_DIR = ROOT / "checkpoints"

SAVE_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 4
EPOCHS = 30
LR = 1e-3
SEED = 42


# =================================
# 1. 固定随机种子
# =================================

def seed_everything(seed=42):
    # 固定Python随机数
    random.seed(seed)
    # 固定NumPy随机数
    np.random.seed(seed)
    # 固定PyTorch随机数
    torch.manual_seed(seed)
    # 固定GPU随机数
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # 提高实验的可复现性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =================================
# 2. 数据集
# =================================

class BEVDataset(Dataset):

    def __init__(self, folder, training=True):

        self.files = sorted(
            Path(folder).glob("*.npz")
        )

        self.training = training
        self.epoch = 0

        if len(self.files) == 0:
            raise RuntimeError(
                f"No BEV files found: {folder}"
            )

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):

        data = np.load(self.files[idx])
        target = data["feat"].astype(np.float32)

        _, H, W = target.shape

        # 训练掩码随 epoch 变化
        if self.training:
            seed = SEED + self.epoch * len(self.files) + idx
        else:
            seed = 100000 + idx

        rng = np.random.default_rng(seed)
        # =========
        # 方式一：随机矩形区域缺失
        # =========
        # 初始化保留掩码，1表示保留，0表示删除
        keep = np.ones((H, W), dtype=np.float32)

        # 随机生成1～4个矩形缺失区域
        num_blocks = int(rng.integers(1, 5))

        for _ in range(num_blocks):
            # 矩形的长宽为15～44个网格
            bh = int(rng.integers(15, 45))
            bw = int(rng.integers(15, 45))
            # 随机确定矩形位置
            y0 = int(rng.integers(0, H - bh + 1))
            x0 = int(rng.integers(0, W - bw + 1))

            # 删除矩形区域中的特征
            keep[
                y0:y0 + bh,
                x0:x0 + bw
            ] = 0
        # =========
        # 方式二：随机离散网格缺失。
        # =========
        # 随机删除约3%的全图网格
        random_mask = rng.random((H, W)) < 0.03
        keep[random_mask] = 0

        # 原始占用区域
        occupancy = (
            target[0] > 0
        ).astype(np.float32)

        # 保证至少存在一些有效缺失区域
        loss_mask = occupancy * (1.0 - keep)




        if loss_mask.sum() == 0:

            occupied = np.argwhere(occupancy > 0)

            if len(occupied) > 0:

                count = max(1, len(occupied) // 10)

                selected = rng.choice(
                    len(occupied),
                    size=count,
                    replace=False
                )

                for k in selected:
                    y, x = occupied[k]
                    keep[y, x] = 0

                loss_mask = occupancy * (1.0 - keep)

        # 生成受损的四通道BEV特征
        damaged = target * keep[None]
        # 生成受损后的观测占用图
        observed_occupancy = occupancy * keep

        # 输入通道：
        # 拼接形成六通道网络输入
        # 4个BEV特征 + 1个观测占用图 + 1个保留掩码
        inputs = np.concatenate(
            [
                damaged,
                observed_occupancy[None],
                keep[None]
            ],
            axis=0
        )

        # 增加空网格约束损失
        # 人工删除区域
        corrupt_mask = 1.0 - keep
        # 正样本：原本有点云，但被人工删除
        positive_mask = occupancy * corrupt_mask
        # 负样本：原本没有点云，但被掩码覆盖
        negative_mask = (1.0 - occupancy) * corrupt_mask

        return (
            torch.from_numpy(inputs),
            torch.from_numpy(target),
            torch.from_numpy(positive_mask[None]),
            torch.from_numpy(negative_mask[None])
        )



# =================================
# 3. 普通残差模块
# =================================

class ResidualBlock(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.net = nn.Sequential(
            # 第一次卷积：提取局部空间特征
            nn.Conv2d(
                channels, channels, 3, padding=1
            ),
            # 批归一化
            nn.BatchNorm2d(channels),
            # 非线性激活
            nn.ReLU(inplace=True),
            # 第二次卷积：进一步提取特征
            nn.Conv2d(
                channels, channels, 3, padding=1
            ),

            nn.BatchNorm2d(channels)
        )

    def forward(self, x):
        # 将原始输入与卷积结果相加
        # 实现残差连接
        return F.relu(x + self.net(x))


# =================================
# 4. MSSE多尺度结构编码模块
# =================================

class MSSEBlock(nn.Module):

    def __init__(self, channels=32):

        super().__init__()

        branch_channels = 16

        self.branch3 = nn.Sequential(

            nn.Conv2d(
                channels,
                branch_channels,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )

        self.branch5 = nn.Sequential(

            nn.Conv2d(
                channels,
                branch_channels,
                kernel_size=5,
                padding=2
            ),

            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )

        self.branch_d = nn.Sequential(

            nn.Conv2d(
                channels,
                branch_channels,
                kernel_size=3,
                padding=2,
                dilation=2
            ),

            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )

        self.fusion = nn.Sequential(

            nn.Conv2d(
                branch_channels * 3,
                channels,
                kernel_size=1
            ),

            nn.BatchNorm2d(channels)
        )

    def forward(self, x):
        # 3×3卷积分支：提取局部特征
        f3 = self.branch3(x)
        # 5×5卷积分支：提取较大范围特征
        f5 = self.branch5(x)
        # 空洞卷积分支：扩大感受野
        fd = self.branch_d(x)
        # 三个16通道特征拼接为48通道
        fused = torch.cat(
            [f3, f5, fd],
            dim=1
        )
        # 通过1×1卷积融合为32通道
        out = self.fusion(fused)
        # 残差连接及激活
        return F.relu(x + out)





# ==========================================
# 改进模块：缺失感知多尺度结构编码器
# Mask-Aware Multi-Scale Structural Encoder
# ==========================================

class MAMSSEBlock(nn.Module):

    def __init__(self, channels=32):
        super().__init__()

        branch_channels = 16

        # 分支1：局部空间特征提取
        # 理论感受野：3×3
        self.branch_local = nn.Sequential(
            nn.Conv2d(
                channels, branch_channels,
                kernel_size=3,
                padding=1,
                dilation=1
            ),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )

        # 分支2：中尺度空间特征提取
        # 理论感受野：7×7
        self.branch_middle = nn.Sequential(
            nn.Conv2d(
                channels, branch_channels,
                kernel_size=3,
                padding=3,
                dilation=3
            ),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )

        # 分支3：大尺度空间特征提取
        # 理论感受野：13×13
        self.branch_large = nn.Sequential(
            nn.Conv2d(
                channels, branch_channels,
                kernel_size=3,
                padding=6,
                dilation=6
            ),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )

        # 缺失感知空间注意力
        # 输入：32通道特征 + 4通道空间状态
        # 输出：三个尺度对应的空间权重
        self.attention = nn.Sequential(
            nn.Conv2d(channels + 4, 16, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3, 1)
        )

        # 初始时三个尺度权重相同
        nn.init.zeros_(self.attention[-1].weight)
        nn.init.zeros_(self.attention[-1].bias)

        # 将融合后的16通道恢复到32通道
        self.fusion = nn.Sequential(
            nn.Conv2d(
                branch_channels,
                channels,
                kernel_size=1
            ),
            nn.BatchNorm2d(channels)
        )

    def forward(self, x, keep, observed):

        # x: [B, 32, H, W]
        # keep: [B, 1, H, W]
        # observed: [B, 1, H, W]

        # 1. 提取不同尺度的空间特征
        f1 = self.branch_local(x)
        f2 = self.branch_middle(x)
        f3 = self.branch_large(x)

        # 2. 计算人工缺失掩码
        missing = 1.0 - keep

        # 3. 计算局部区域的缺失程度
        missing_small = F.avg_pool2d(
            missing,
            kernel_size=7,
            stride=1,
            padding=3,
            count_include_pad=False
        )

        missing_large = F.avg_pool2d(
            missing,
            kernel_size=21,
            stride=1,
            padding=10,
            count_include_pad=False
        )

        # 4. 拼接特征与空间观测状态
        attention_input = torch.cat(
            [
                x,
                keep,
                observed,
                missing_small,
                missing_large
            ],
            dim=1
        )

        # 5. 计算三个尺度的空间权重
        weights = self.attention(attention_input)

        # 保证每个位置的三个权重之和为1
        weights = torch.softmax(weights, dim=1)

        # 6. 自适应多尺度特征融合
        fused = (
            weights[:, 0:1] * f1 +
            weights[:, 1:2] * f2 +
            weights[:, 2:3] * f3
        )

        # 7. 通道融合
        out = self.fusion(fused)

        # 8. 残差连接
        return F.relu(x + out)


# ==========================================
# 改进2.0：多分辨率缺失感知多尺度结构编码器。
# MA-MSSE＋低分辨率上下文
# ==========================================

class MRContextBlock(nn.Module):
    """
    多分辨率空间上下文编码模块

    输入: [B, 32, 200, 200]
    输出: [B, 32, 200, 200]

    作用:
    1. 扩大网络空间感受野
    2. 提取大范围上下文信息
    3. 辅助连续缺失区域的特征恢复
    """

    def __init__(self, channels=32):
        super().__init__()

        # 第一次下采样：200 -> 100
        self.down1 = nn.Sequential(
            nn.Conv2d(
                channels, channels,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

        # 第二次下采样：100 -> 50
        self.down2 = nn.Sequential(
            nn.Conv2d(
                channels, channels,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

        # 在低分辨率空间提取大范围特征
        self.context = nn.Sequential(
            ResidualBlock(channels),

            nn.Conv2d(
                channels, channels,
                kernel_size=3,
                dilation=3,
                padding=3
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),

            ResidualBlock(channels)
        )

        # 根据空间特征和缺失掩码生成融合权重
        self.gate = nn.Sequential(
            nn.Conv2d(
                channels * 2 + 1,
                channels,
                kernel_size=1
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 1, 1),
            nn.Sigmoid()
        )

        # 特征融合
        self.fusion = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.BatchNorm2d(channels)
        )

    def forward(self, x, keep):

        # 保留原始高分辨率特征
        local = x

        # 两次下采样
        low = self.down1(x)
        low = self.down2(low)

        # 大范围空间上下文编码
        low = self.context(low)

        # 恢复到原始空间尺寸
        context = F.interpolate(
            low,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        # 人工缺失区域掩码
        missing = 1.0 - keep

        # 计算空间自适应融合权重
        gate_input = torch.cat(
            [local, context, missing],
            dim=1
        )

        weight = self.gate(gate_input)

        # 在缺失区域引入上下文特征
        enhanced = (
            local
            + missing * weight * self.fusion(context)
        )

        return F.relu(enhanced)



# =================================
# 5. BEV补全网络
# =================================

OA_MODELS = ("mr_mamsse_occ", "oa_mr_mamsse")

class BEVCompletionNet(nn.Module):

    def __init__(self, model_type="baseline"):

        super().__init__()
        # 保存当前选择的模型类型
        self.model_type = model_type
        # 初始特征编码：6通道转32通道
        self.stem = nn.Sequential(

            nn.Conv2d(6, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        # 模型1：基础CNN
        if model_type == "baseline":

            self.backbone = nn.Sequential(
                ResidualBlock(32),
                ResidualBlock(32),
                ResidualBlock(32)
            )
        # 模型2：原始MSSE
        elif model_type == "msse":

            self.backbone = nn.Sequential(
                MSSEBlock(32),
                ResidualBlock(32),
                ResidualBlock(32)
            )

        # 模型3：改进后的MA-MSSE
        elif model_type == "mamsse":

            self.mamsse = MAMSSEBlock(32)

            self.backbone = nn.Sequential(
                ResidualBlock(32),
                ResidualBlock(32)
            )
        #  模型4：MR-MA-MSSE
        elif model_type in ("mr_mamsse", *OA_MODELS):

            # 缺失感知多尺度空间编码
            self.mamsse = MAMSSEBlock(32)

            # 多分辨率上下文编码
            self.mr_context = MRContextBlock(32)

            # 后续残差特征提取
            self.backbone = nn.Sequential(
                ResidualBlock(32),
                ResidualBlock(32)
            )

        else:
            raise ValueError(
                "model_type must be baseline or msse"
            )
        # 四通道特征重建
        self.head = nn.Sequential(

            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 4, 1)
        )

        if model_type in OA_MODELS:
            self.occupancy_head = nn.Sequential(nn.Conv2d(32,16,3,padding=1), nn.ReLU(inplace=True), nn.Conv2d(16,1,1))

    def forward(self, x, return_occ=False):
        # 第5通道：观测占用图
        observed = x[:, 4:5]
        # 第6通道：空间保留掩码
        keep = x[:, 5:6]
        # 初始特征编码
        features = self.stem(x)

        # 缺失感知多尺度编码
        if self.model_type in ["mamsse", "mr_mamsse", *OA_MODELS]:
            features = self.mamsse(
                features,
                keep,
                observed
            )

        # 多分辨率上下文增强
        if self.model_type in ("mr_mamsse", *OA_MODELS):
            features = self.mr_context(
                features,
                keep
            )

        # 后续空间特征提取 残差空间特征编码
        features = self.backbone(features)
        # 重建四通道BEV特征
        out = self.head(features)
        pred = torch.sigmoid(out)
        logits = self.occupancy_head(features) if self.model_type in OA_MODELS else None
        if self.model_type == "oa_mr_mamsse":
            pred = pred * logits.sigmoid()
        return (pred, logits) if return_occ else pred


# =================================
# 6. 损失函数
# =================================

def masked_l1_loss(pred, target, mask):

    mask = mask.expand_as(target)

    loss = torch.abs(pred - target) * mask

    return loss.sum() / (mask.sum() + 1e-6)



# =================================
# 7. 训练
# =================================

def balanced_occupancy_loss(logits, pos, neg):
    # 类别分别归一化；空类别不参与平均
    a = (F.softplus(-logits) * pos).sum() / pos.sum().clamp_min(1)
    b = (F.softplus(logits) * neg).sum() / neg.sum().clamp_min(1)
    return (a+b) / ((pos.sum()>0).float()+(neg.sum()>0).float()).clamp_min(1)

def joint_loss(model, inputs, targets, pos, neg, weight, occ_weight):
    pred, logits = model(inputs, return_occ=True)
    rec = masked_l1_loss(pred, targets, pos) + weight * masked_l1_loss(pred, targets, neg)
    occ = balanced_occupancy_loss(logits, pos, neg) if logits is not None else rec.new_zeros(())
    return rec + occ_weight * occ, rec, occ

def experiment_name(model, weight):
    return f"{model}_neg{weight:.1f}"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["baseline", "msse", "mamsse", "mr_mamsse", *OA_MODELS],
        default="baseline"
    )

    parser.add_argument("--neg-weight", type=float, choices=[0.1, 0.3, 0.5], default=0.1)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--occ-weight", type=float, default=0.1)
    args = parser.parse_args()
    if args.occ_weight < 0: parser.error("occ-weight must be nonnegative")
    if args.epochs < 1:
        parser.error("epochs must be positive")
    run_dir = SAVE_DIR / experiment_name(args.model, args.neg_weight)
    # 禁止覆盖已有实验；如需重跑，请先归档旧目录
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.json").write_text(json.dumps({**vars(args), "seed": SEED, "batch_size": BATCH_SIZE, "lr": LR}, indent=2), encoding="utf-8")
    history = []

    seed_everything(SEED)

    print("Device:", DEVICE)
    print("Model:", args.model)

    train_dataset = BEVDataset(
        TRAIN_DIR,
        training=True
    )

    val_dataset = BEVDataset(
        VAL_DIR,
        training=False
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE == "cuda"),
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = BEVCompletionNet(
        model_type=args.model
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4
    )

    best_val = float("inf")

    for epoch in range(args.epochs):

        train_dataset.set_epoch(epoch)

        model.train()

        train_loss = 0.0
        train_rec = train_occ = 0.0

        for inputs, targets, positive_masks, negative_masks in train_loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)
            # masks = masks.to(DEVICE)

            # 清除上一轮梯度
            optimizer.zero_grad()

            positive_masks = positive_masks.to(DEVICE)
            negative_masks = negative_masks.to(DEVICE)

            loss, rec, occ = joint_loss(model, inputs, targets, positive_masks, negative_masks, args.neg_weight, args.occ_weight)
            train_rec += rec.item()
            train_occ += occ.item()

            # 计算损失后执行反向传播
            loss.backward()
            # 更新网络权重
            optimizer.step()

            train_loss += loss.item()

        train_loss /= max(len(train_loader), 1)

        model.eval()

        val_loss = 0.0
        val_rec = val_occ = 0.0

        with torch.no_grad():

            for inputs, targets, positive_masks, negative_masks in val_loader:

                inputs = inputs.to(DEVICE)
                targets = targets.to(DEVICE)
                positive_masks = positive_masks.to(DEVICE)
                negative_masks = negative_masks.to(DEVICE)

                loss, rec, occ = joint_loss(model, inputs, targets, positive_masks, negative_masks, args.neg_weight, args.occ_weight)
                val_rec += rec.item()
                val_occ += occ.item()

                val_loss += loss.item()

        val_loss /= max(len(val_loader), 1)

        # 使用共同的重建目标选择checkpoint，便于同权重比较
        val_rec /= len(val_loader)
        scheduler.step(val_rec)

        print(
            f"Epoch [{epoch + 1}/{args.epochs}] "
            f"Train: {train_loss:.6f} "
            f"Val: {val_loss:.6f} "
            f"LR: {optimizer.param_groups[0]['lr']:.7f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": optimizer.param_groups[0]["lr"],
            "train_rec": train_rec / len(train_loader),
            "train_occ": train_occ / len(train_loader),
            "val_rec": val_rec,
            "val_occ": val_occ / len(val_loader)
        })

        with (run_dir / "history.csv").open(
                "w", newline = "", encoding = "utf-8"
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames = list(history[0])
            )
            writer.writeheader()
            writer.writerows(history)
        
        if val_rec < best_val:

            best_val = val_rec

            save_path = (
                run_dir / "best.pth"
            )

            torch.save(
                model.state_dict(),
                save_path
            )

            print("Saved:", save_path)

    print("\nTraining completed.")
    print("Best validation reconstruction loss:", best_val)


if __name__ == "__main__":
    main()
