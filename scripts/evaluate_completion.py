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
固定验证掩码，按模型与负样本权重保存指标和可视化。
'''

import argparse
import csv
from datetime import datetime
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import numpy as np
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from train_completion import (
    BEVDataset,
    ROOT,
    VAL_DIR,
    DEVICE,
    experiment_name,
    BEVCompletionNet
)


MODELS = ['baseline', 'msse', 'mamsse', 'mr_mamsse']
CHANNELS = ['Density', 'Max Height', 'Mean Height', 'Intensity']

SAVE_DIR = ROOT / "results"

SAVE_DIR.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(model_type,  weight, checkpoint, out, indices):
    out.mkdir(parents=True, exist_ok=False)
    dataset = BEVDataset(VAL_DIR, training=False)
    model = BEVCompletionNet(model_type=model_type).to(DEVICE)
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE))
    model.eval()
    # 每个区域累计绝对误差、平方误差、元素数量（整个验证集）
    sums = {
            k: np.zeros(3) for k in [
                    'positive',
                    'negative',
                    'masked',
                    'full',
                    'no_completion_positive',
                    'no_completion_negative',
                    'no_completion_masked',
                    'no_completion_full'
                ]
            + CHANNELS
            }

    def add(key, err, mask):
        sums[key] += [(err.abs() * mask).sum().item(), (err.square() * mask).sum().item(), mask.sum().item()]
    with torch.no_grad():
        for idx, batch in enumerate(DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)):
            x, target, pos, neg = [t.to(DEVICE) for t in batch]
            keep = x[:, 5:6]
            damaged = x[:, :4]
            completed = damaged + model(x)*(1-keep)
            err = completed-target
            base = damaged-target
            pos4, neg4 = pos.expand_as(target), neg.expand_as(target)
            masks = {
                'positive': pos4,
                'negative': neg4,
                'masked': pos4+neg4,
                'full': torch.ones_like(target)
            }
            for key, mask in masks.items():
                add(key, err, mask)
                add('no_completion_'+key, base, mask)
            for c, name in enumerate(CHANNELS):
                add(name, err[:,c], pos4[:,c])
            if idx in indices:
                arrays = {
                    k: t[0].cpu().numpy() for k, t in dict(
                            target=target, damaged=damaged, completed=completed, keep=keep, positive=pos, negative=neg
                        ).items()
                }
                arrays['error'] = np.abs(arrays['completed']-arrays['target'])
                np.savez_compressed(out/f'sample_{idx:04d}.npz', **arrays)
                fig, ax = plt.subplots(5,4,figsize=(14,15))
                for c,name in enumerate(CHANNELS):
                    for r,key in enumerate(['target','damaged','completed','error']):
                        ax[r,c].imshow(arrays[key][c], origin='lower', cmap='viridis', vmin=0,vmax=1)
                        ax[r,c].set_title(f'{key}: {name}')
                    ax[4,c].imshow(arrays['error'][c]*arrays['negative'][0],origin='lower',cmap='viridis',vmin=0,vmax=1)
                    ax[4,c].set_title('False response: '+name)
                fig.suptitle(f'{experiment_name(model_type,weight)} | sample {idx}')
                fig.tight_layout(); fig.savefig(out/f'sample_{idx:04d}_comparison.png',dpi=160); plt.close(fig)
                fig, ax = plt.subplots(1,3,figsize=(10,4))
                for a,k,v in zip(ax,['Missing','Positive','Negative'],[1-arrays['keep'][0],arrays['positive'][0],arrays['negative'][0]]):
                    a.imshow(v,origin='lower',vmin=0,vmax=1,cmap='gray'); a.set_title(k)
                fig.tight_layout(); fig.savefig(out/f'sample_{idx:04d}_masks.png',dpi=160); plt.close(fig)
    row = {'model':model_type,'neg_weight':weight,'checkpoint':str(checkpoint),'samples':len(dataset)}
    for k,(a,b,n) in sums.items():
        row[k+'_mae'] = float(a/n) if n else float('nan')
        row[k+'_rmse'] = float(np.sqrt(b/n)) if n else float('nan')
    row['positive_grid_count']=int(sums['positive'][2]/4)
    row['negative_grid_count']=int(sums['negative'][2]/4)
    save_csv(out/'metrics.csv',[row])
    print(row)
    return row

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
    parser.add_argument('--weights',nargs='+',type=float,choices=[0.1,0.3,0.5],default=[0.1,0.3,0.5])
    parser.add_argument('--samples',nargs='+',type=int,default=[0,5,10])
    parser.add_argument('--legacy-01',action='store_true',help='仅在确认旧权重为原结构且训练系数0.1时使用')
    args=parser.parse_args()
    n=len(BEVDataset(VAL_DIR,training=False))
    indices=sorted(set(args.samples))
    if any(i<0 or i>=n for i in indices): parser.error(f'sample indices must be 0..{n-1}')
    root=ROOT/'results'/'weight_ablation'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True)
    rows=[]
    for m in args.models:
        for w in args.weights:
            tag=experiment_name(m,w)
            ck=ROOT/'checkpoints'/tag/'best.pth'
            if not ck.exists() and w==0.1 and args.legacy_01: ck=ROOT/'checkpoints'/f'{m}_best.pth'
            if not ck.exists(): print('SKIP missing:',ck); continue
            rows.append(evaluate(m,w,ck,root/tag,indices))
            save_csv(root/'summary.csv',rows)
    if not rows: raise RuntimeError('No checkpoints found')
    # 同一验证样本：原图、受损图、所有实验补全图
    for idx in indices:
        fig,ax=plt.subplots(len(rows)+2,4,figsize=(14,2.7*(len(rows)+2)),squeeze=False)
        first=np.load(root/experiment_name(rows[0]['model'],rows[0]['neg_weight'])/f'sample_{idx:04d}.npz')
        for r in range(len(rows)+2):
            if r<2: data=first[['target','damaged'][r]]; label=['Ground truth','Damaged'][r]
            else:
                label=experiment_name(rows[r-2]['model'],rows[r-2]['neg_weight'])
                with np.load(root/label/f'sample_{idx:04d}.npz') as f: data=f['completed']
            for c in range(4):
                ax[r,c].imshow(data[c],origin='lower',cmap='viridis',vmin=0,vmax=1); ax[r,c].set_title(label+' | '+CHANNELS[c],fontsize=9); ax[r,c].axis('off')
        first.close(); fig.tight_layout(); fig.savefig(root/f'all_models_sample_{idx:04d}.png',dpi=150); plt.close(fig)
    for metric in ['positive_mae','positive_rmse','negative_mae','negative_rmse','masked_mae','masked_rmse','full_mae']:
        fig,ax=plt.subplots(figsize=(7,4))
        for m in args.models:
            group=sorted([r for r in rows if r['model']==m],key=lambda r:r['neg_weight'])
            if group: ax.plot([r['neg_weight'] for r in group],[r[metric] for r in group],marker='o',label=m)
        ax.set(xlabel='Negative loss weight',ylabel=metric,xticks=args.weights); ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(root/f'{metric}.png',dpi=180); plt.close(fig)
    print('Results:',root)


if __name__ == "__main__": main()
