# =======================
# Author: sun_s
# Date: 2026/12/10 上午10:48
# Desprite: 评价模型
# 增加0.91～0.99高置信度区间的细化搜索
# 包括原始模型、无门控、不补全、Power Gate、Sigmoid Gate和Hard Gate.
# =======================
"""统一评价 E0–E4，复用 SA-OA 指标和门控代码，增加高阈值搜索。"""
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import evaluate_SA_OA_completion as sa
from train_OAMRMAMSSE_completion import ROOT, BEVDataset


def main():
    p = argparse.ArgumentParser(description = __doc__)
    p.add_argument('--root', type = Path, default = ROOT)
    p.add_argument('--experiments', nargs = '+', choices = ['E0', 'E1', 'E2', 'E3', 'E4', 'OCC'],
                   default = ['E0', 'E1', 'E2', 'E3', 'E4', 'OCC'])
    p.add_argument('--samples', nargs = '*', type = int, default = [0, 5, 10])
    p.add_argument('--batch-size', type = int, default = 1)
    a = p.parse_args()
    ds = BEVDataset(a.root / 'features' / 'mini_val', training = False)
    samples = sorted(set(a.samples))
    if a.batch_size < 1 or any(i < 0 or i >= len(ds) for i in samples): p.error(
        'invalid batch size or sample index')
    # 检查所有权重，避免静默跳过导致不完整消融。
    runs = []
    for e in dict.fromkeys(a.experiments):
        model = 'mr_mamsse_occ' if e == 'OCC' else 'oa_mr_mamsse'
        ck = a.root / 'checkpoints' / (
            (model + '_neg0.3') if e in ('E0', 'OCC') else 'gd_sa_oa/' + e) / 'best.pth'
        if not ck.is_file(): raise FileNotFoundError(ck)
        runs.append((e, model, ck))
    # 原评价函数同时使用此数组生成分类阈值与门控参数。
    sa.THRESHOLDS = np.r_[np.arange(3, 10) / 10, np.arange(91, 100) / 100]
    out = a.root / 'results' / 'gd_sa_oa' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents = True)
    thresholds = []
    gates = []
    metas = []
    for e, m, ck in runs:
        # detach 只影响反向传播，原始网络可严格加载新权重并评价。
        t, g, meta = sa.evaluate(m, .3, ck, ds, out / e, samples, a.batch_size)
        thresholds.extend(dict(experiment = e, **r) for r in t)
        gates.extend(dict(experiment = e, **r) for r in g)
        original = next(r for r in g if r['gate'] == 'original')
        best = min((r for r in g if r['gate'] not in ('original', 'no_completion')),
                   key = lambda r: r['balanced_mae'])
        metas.append(dict(experiment = e, **meta, original_balanced_mae = original['balanced_mae'],
                          selected_balanced_mae = best['balanced_mae'],
                          selected_positive_mae = best['positive_mae'],
                          selected_negative_mae = best['negative_mae']))
        for name, rows in [('threshold_summary', thresholds), ('gate_summary', gates),
                           ('run_summary', metas)]: sa.save_csv(out / (name + '.csv'), rows)
    print('Results:', out)


if __name__ == '__main__': main()
