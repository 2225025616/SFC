# =======================
# Author: sun_s
# Date: 2026/12/10 上午10:48
# Desprite: 
# E1 梯度解耦:验证门控路径梯度解耦是否能够提高占用判别能力
# E2 非对称占用损失:提高负样本占用损失权重是否能够减少虚假占用
# E3 梯度解耦 + 非对称占用损失:验证两种改进机制联合使用的效果
# E4 梯度解耦 + Focal Loss:验证难负样本监督是否能够进一步提高占用判别能力。
# =======================
"""最后一轮占用优化：复用原始网络、数据及训练协议，独立保存 E1–E4。"""
import argparse
import csv
import json
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train_OAMRMAMSSE_completion import (ROOT, DEVICE, SEED, LR, BEVDataset,
                                         BEVCompletionNet, seed_everything, masked_l1_loss)

# 每组只改变指定因素；E0 复用旧模型，不在此脚本中训练。
EXPERIMENTS = {'E1': (True, .5, 0.), 'E2': (False, .3, 0.),
               'E3': (True, .3, 0.), 'E4': (True, .3, 2.)}


class GDNet(BEVCompletionNet):
    """参数名与原网络完全一致；只改变门控路径的梯度。"""

    def __init__(self, detach_gate):
        super().__init__(model_type = 'oa_mr_mamsse')
        self.detach_gate = detach_gate

    def forward(self, x, return_occ = False):
        keep, observed = x[:, 5:6], x[:, 4:5]
        f = self.mamsse(self.stem(x), keep, observed)
        f = self.backbone(self.mr_context(f, keep))
        raw = self.head(f).sigmoid()
        logits = self.occupancy_head(f)
        p = logits.sigmoid()
        pred = raw * (p.detach() if self.detach_gate else p)
        return (pred, logits) if return_occ else pred


def occupancy_loss(logits, pos, neg, alpha, gamma):
    """类别独立归一化；缺失类别不参与权重归一化。gamma=0 即 BCE。"""
    a, b = F.softplus(-logits), F.softplus(logits)
    if gamma:
        a = a * (-logits).sigmoid().pow(gamma)
        b = b * logits.sigmoid().pow(gamma)
    np_, nn_ = pos.sum(), neg.sum()
    wa = alpha * (np_ > 0).float()
    wb = (1 - alpha) * (nn_ > 0).float()
    return (wa * (a * pos).sum() / np_.clamp_min(1) + wb * (b * neg).sum() / nn_.clamp_min(1)) / (
                wa + wb).clamp_min(1e-8)


def losses(model, batch, alpha, gamma):
    x, y, pos, neg = [t.to(DEVICE) for t in batch]
    pred, logits = model(x, return_occ = True)
    lp, ln = masked_l1_loss(pred, y, pos), masked_l1_loss(pred, y, neg)
    rec = lp + .3 * ln
    occ = occupancy_loss(logits, pos, neg, alpha, gamma)
    return dict(loss = rec + .1 * occ, rec = rec, occ = occ, pos = lp, neg = ln)


def train(args, exp):
    detach, alpha, gamma = EXPERIMENTS[exp]
    seed_everything(SEED)
    tr = BEVDataset(args.root / 'features' / 'mini_train', training = True)
    va = BEVDataset(args.root / 'features' / 'mini_val', training = False)
    out = args.root / 'checkpoints' / 'gd_sa_oa' / exp
    out.mkdir(parents = True, exist_ok = False)  # 禁止覆盖旧实验
    config = dict(experiment = exp, detach_gate = detach, alpha = alpha, focal_gamma = gamma,
                  neg_weight = .3, occ_weight = .1, seed = SEED, lr = LR, epochs = args.epochs,
                  batch_size = args.batch_size, train_samples = len(tr), val_samples = len(va))
    (out / 'config.json').write_text(json.dumps(config, indent = 2), encoding = 'utf-8')
    gen = torch.Generator().manual_seed(SEED)
    tl = DataLoader(tr, batch_size = args.batch_size, shuffle = True, generator = gen,
                    num_workers = 0, pin_memory = DEVICE == 'cuda')
    vl = DataLoader(va, batch_size = args.batch_size, shuffle = False, num_workers = 0)
    model = GDNet(detach).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr = LR, weight_decay = 1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode = 'min', factor = .5, patience = 4)
    history = []
    best = float('inf')
    for epoch in range(args.epochs):
        start = time.perf_counter()
        tr.set_epoch(epoch)
        row = {'epoch': epoch + 1}
        for phase, loader in [('train', tl), ('val', vl)]:
            training = phase == 'train'
            model.train(training)
            totals = {k: 0. for k in ['loss', 'rec', 'occ', 'pos', 'neg']}
            with torch.set_grad_enabled(training):
                for batch in loader:
                    if training: opt.zero_grad()
                    ls = losses(model, batch, alpha, gamma)
                    if not torch.isfinite(ls['loss']): raise RuntimeError('Nonfinite loss')
                    if training: ls['loss'].backward(); opt.step()
                    for k, v in ls.items(): totals[k] += v.item()
            row.update({phase + '_' + k: v / len(loader) for k, v in totals.items()})
        # 保持与旧实验相同的按批平均重建损失选模协议。
        sched.step(row['val_rec'])
        row['lr'] = opt.param_groups[0]['lr']
        row['epoch_seconds'] = time.perf_counter() - start
        history.append(row)
        with (out / 'history.csv').open('w', newline = '', encoding = 'utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames = list(row))
            w.writeheader()
            w.writerows(history)
        torch.save(model.state_dict(), out / 'last.pth')
        if row['val_rec'] < best:
            best = row['val_rec']
            torch.save(model.state_dict(), out / 'best.pth')
            (out / 'best.json').write_text(json.dumps({'epoch': epoch + 1, 'val_rec': best}),
                                           encoding = 'utf-8')
        line = f"{exp} Epoch {epoch + 1}/{args.epochs} train={row['train_loss']:.6f} val_rec={row['val_rec']:.6f}"
        print(line, flush = True)
        with (out / 'train.log').open('a', encoding = 'utf-8') as f:
            f.write(line + '\n')
    fig, axes = plt.subplots(2, 3, figsize = (13, 7))
    for ax, k in zip(axes.flat, ['loss', 'rec', 'occ', 'pos', 'neg', 'lr']):
        for field in ([k] if k == 'lr' else ['train_' + k, 'val_' + k]): ax.plot(
            [r['epoch'] for r in history], [r[field] for r in history], label = field)
        ax.set(xlabel = 'Epoch', title = k)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'training_curves.png', dpi = 160)
    plt.close(fig)
    print('Saved:', out)


def main():
    p = argparse.ArgumentParser(description = __doc__)
    p.add_argument('--experiments', nargs = '+', choices = list(EXPERIMENTS),
                   default = list(EXPERIMENTS))
    p.add_argument('--root', type = Path, default = ROOT)
    p.add_argument('--epochs', type = int, default = 30)
    p.add_argument('--batch-size', type = int, default = 4)
    a = p.parse_args()
    if min(a.epochs, a.batch_size) < 1: p.error('epochs and batch-size must be positive')
    for exp in dict.fromkeys(a.experiments): train(a, exp)


if __name__ == '__main__': main()
