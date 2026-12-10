# =======================
# Author: sun_s
# Date: 2026/12/10 上午9:51
# Desprite: 稀疏感知占用引导BEV特征补全
# =======================
"""SA-OA 独立推理评价：固定验证掩码，严格加载旧权重，不修改训练程序。"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from train_OAMRMAMSSE_completion import (ROOT, DEVICE, BEVDataset,
                                         BEVCompletionNet, experiment_name)

CHANNELS = ['Density', 'Max Height', 'Mean Height', 'Intensity']
THRESHOLDS = np.arange(3, 10) / 10


def save_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline = '', encoding = 'utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames = list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ratio(a, b):
    return float(a / b) if b else float('nan')


def classification(tp, fp, fn, tn):
    return dict(tp = int(tp), fp = int(fp), fn = int(fn), tn = int(tn),
                precision = ratio(tp, tp + fp), recall = ratio(tp, tp + fn),
                f1 = ratio(2 * tp, 2 * tp + fp + fn), iou = ratio(tp, tp + fp + fn),
                fpr = ratio(fp, fp + tn))


def gate_specs():
    # 原始线性门控等价于 gamma=1；none 是无门控诊断对照。
    yield ('none', 0., 0.)
    for gamma in [1, 1.5, 2, 3, 4]:
        yield ('power', gamma, 0.)
    for tau in THRESHOLDS:
        for k in [5, 10, 15, 20]:
            yield ('sigmoid', float(tau), k)
        yield ('hard', float(tau), 0.)


def gate(p, spec):
    kind, a, b = spec
    if kind == 'none': return torch.ones_like(p)
    if kind == 'power': return p.pow(a)
    if kind == 'sigmoid': return torch.sigmoid(b * (p - a))
    if kind == 'hard': return (p >= a).to(p.dtype)
    raise ValueError(kind)


def tag(spec):
    return f'{spec[0]}_{spec[1]:g}_{spec[2]:g}'


class ErrorStats:
    """累计全验证集误差和元素数，而非对各批次MAE直接平均。"""

    def __init__(self):
        self.sums = np.zeros((8, 3), dtype = np.float64)

    def update(self, err, pos, neg):
        pos4, neg4 = pos.expand_as(err), neg.expand_as(err)
        masks = [pos4, neg4, pos4 + neg4, torch.ones_like(err)]
        absolute, squared = err.abs(), err.square()
        values = [torch.stack([(absolute * m).sum(), (squared * m).sum(), m.sum()]) for m in masks]
        for c in range(4):
            m = pos4[:, c]
            values.append(
                torch.stack([(absolute[:, c] * m).sum(), (squared[:, c] * m).sum(), m.sum()]))
        self.sums += torch.stack(values).cpu().numpy()

    def metrics(self):
        row = {}
        for name, (a, b, n) in zip(['positive', 'negative', 'masked', 'full'] + CHANNELS,
                                   self.sums):
            row[name + '_mae'] = ratio(a, n)
            row[name + '_rmse'] = np.sqrt(ratio(b, n))
        row['balanced_mae'] = (row['positive_mae'] + row['negative_mae']) / 2
        return row


def exact_pr(scores, labels):
    """按相同分数分组，计算精确PR及非插值AP，避免并列分数顺序影响。"""
    order = np.argsort(-scores, kind = 'stable')
    s, y = scores[order], labels[order].astype(np.int64)
    ends = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]
    tp = np.cumsum(y)[ends]
    precision = tp / (ends + 1)
    recall = tp / max(int(y.sum()), 1)
    ap = float(np.sum(np.diff(np.r_[0., recall]) * precision)) if y.sum() else float('nan')
    return s[ends], precision, recall, ap


def evaluate(model_name, weight, checkpoint, dataset, out, samples, batch_size):
    out.mkdir(parents = True, exist_ok = False)
    model = BEVCompletionNet(model_type = model_name).to(DEVICE)
    model.load_state_dict(torch.load(checkpoint, map_location = DEVICE, weights_only = True),
                          strict = True)
    model.eval()
    cache = {}

    # head 输出尚未经过 sigmoid；不能对已经门控的 pred 再乘门控。
    def capture(module, inputs, output):
        cache['raw'] = output.detach().sigmoid()

    handle = model.head.register_forward_hook(capture)
    specs = list(gate_specs())
    stats = {tag(s): ErrorStats() for s in specs}
    original, damaged_stats = ErrorStats(), ErrorStats()
    scores, labels = [], []
    offset = 0
    try:
        with torch.inference_mode():
            for batch in DataLoader(dataset, batch_size = batch_size, shuffle = False,
                                    num_workers = 0):
                x, target, pos, neg = [t.to(DEVICE) for t in batch]
                keep, damaged = x[:, 5:6], x[:, :4]
                cache.clear()
                pred, logits = model(x, return_occ = True)
                raw, p = cache['raw'], logits.sigmoid()
                expected = raw * p if model_name == 'oa_mr_mamsse' else raw
                torch.testing.assert_close(pred, expected, rtol = 1e-5, atol = 1e-6)
                missing = 1 - keep
                valid = (pos + neg).bool()
                scores.append(p[valid].cpu().numpy())
                labels.append(pos[valid].cpu().numpy().astype(bool))
                original.update(damaged + pred * missing - target, pos, neg)
                damaged_stats.update(damaged - target, pos, neg)
                for spec in specs:
                    completed = damaged + raw * gate(p, spec) * missing
                    stats[tag(spec)].update(completed - target, pos, neg)
                for j in range(x.shape[0]):
                    idx = offset + j
                    if idx in samples:
                        np.savez_compressed(out / f'sample_{idx:04d}.npz',
                                            **{k: v[j].cpu().numpy() for k, v in
                                               dict(raw = raw, probability = p,
                                                    target = target, damaged = damaged, keep = keep,
                                                    positive = pos, negative = neg).items()})
                offset += x.shape[0]
                if offset % 20 == 0 or offset == len(dataset): print(
                    f'{out.name}: {offset}/{len(dataset)}', flush = True)
    finally:
        handle.remove()
    s, y = np.concatenate(scores), np.concatenate(labels)
    thresholds = []
    for t in THRESHOLDS:
        b = s >= t
        thresholds.append(dict(model = model_name, neg_weight = weight, threshold = float(t),
                               **classification((b & y).sum(), (b & ~y).sum(), (~b & y).sum(),
                                                (~b & ~y).sum())))
    pt, pp, pr, ap = exact_pr(s, y)
    save_csv(out / 'threshold_metrics.csv', thresholds)
    np.savez_compressed(out / 'pr_curve.npz', threshold = pt, precision = pp, recall = pr, ap = ap)
    rows = []
    for spec in specs:
        rows.append(dict(model = model_name, neg_weight = weight, gate = tag(spec), kind = spec[0],
                         parameter_a = spec[1], parameter_b = spec[2],
                         **stats[tag(spec)].metrics()))
    for name, st in [('original', original), ('no_completion', damaged_stats)]:
        rows.append(dict(model = model_name, neg_weight = weight, gate = name, kind = name,
                         parameter_a = '', parameter_b = '', **st.metrics()))
    save_csv(out / 'gate_metrics.csv', rows)
    # 对照原始模型，确保 hook 重建与原始门控一致。
    reference = stats['power_1_0' if model_name == 'oa_mr_mamsse' else 'none_0_0']
    np.testing.assert_allclose(reference.sums, original.sums, rtol = 1e-5, atol = 1e-5)
    fig, ax = plt.subplots()
    ax.plot(pr, pp, label = f'AP={ap:.4f}')
    ax.set(xlabel = 'Recall', ylabel = 'Precision', xlim = (0, 1), ylim = (0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'pr_curve.png', dpi = 160)
    plt.close(fig)
    fig, ax = plt.subplots()
    for key in ['precision', 'recall', 'f1', 'iou', 'fpr']: ax.plot(THRESHOLDS,
                                                                    [r[key] for r in thresholds],
                                                                    marker = 'o', label = key)
    ax.set(xlabel = 'Occupancy threshold', ylabel = 'Score', ylim = (0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'threshold_curves.png', dpi = 160)
    plt.close(fig)
    fig, ax = plt.subplots()
    for kind in ['none', 'power', 'sigmoid', 'hard', 'original', 'no_completion']:
        group = [r for r in rows if r['kind'] == kind]
        ax.scatter([r['positive_mae'] for r in group], [r['negative_mae'] for r in group],
                   label = kind, s = 22)
    ax.set(xlabel = 'Positive MAE', ylabel = 'Negative MAE')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'pareto_scatter.png', dpi = 160)
    plt.close(fig)
    candidates = [r for r in rows if r['kind'] not in ('original', 'no_completion')]
    frontier = [r for r in candidates if not any(
        q['positive_mae'] <= r['positive_mae'] and q['negative_mae'] <= r['negative_mae'] and (
                    q['positive_mae'] < r['positive_mae'] or q['negative_mae'] < r['negative_mae'])
        for q in candidates)]
    save_csv(out / 'pareto_front.csv', frontier)
    best = min(candidates, key = lambda r: r['balanced_mae'])
    best_spec = next(z for z in specs if tag(z) == best['gate'])
    best_t = max(thresholds, key = lambda r: r['f1'])['threshold']
    for idx in samples:
        with np.load(out / f'sample_{idx:04d}.npz') as f:
            p = f['probability']
            raw = f['raw']
            keep = f['keep']
            d = f['damaged']
            target = f['target']
            pos = f['positive'].astype(bool)
            neg = f['negative'].astype(bool)
            orig = d + raw * (p if model_name == 'oa_mr_mamsse' else 1) * (1 - keep)
            new = d + raw * gate(torch.from_numpy(p), best_spec).numpy() * (1 - keep)
            fig, axes = plt.subplots(5, 4, figsize = (12, 13))
            for i, (name, arr) in enumerate(
                    [('Target', target), ('Damaged', d), ('Original', orig), ('Selected gate', new),
                     ('Negative error', abs(new - target) * neg)]):
                for c in range(4): axes[i, c].imshow(arr[c], origin = 'lower', vmin = 0, vmax = 1)
                axes[i, c].set_title(name + ' / ' + CHANNELS[c]); axes[i, c].axis('off')
            fig.tight_layout()
            fig.savefig(out / f'sample_{idx:04d}_comparison.png', dpi = 150)
            plt.close(fig)
            binary = p >= best_t
            fig, axes = plt.subplots(2, 3, figsize = (10, 7))
            for ax, (name, arr) in zip(axes.flat, [('GT', pos), ('Probability', p * (1 - keep)),
                                                   ('Prediction', binary * (1 - keep)),
                                                   ('TP', binary & pos), ('FP', binary & neg),
                                                   ('FN', ~binary & pos)]):
                ax.imshow(arr[0], origin = 'lower', vmin = 0, vmax = 1)
                ax.set_title(name)
                ax.axis('off')
            fig.tight_layout()
            fig.savefig(out / f'sample_{idx:04d}_occupancy.png', dpi = 150)
            plt.close(fig)
    meta = dict(model = model_name, neg_weight = weight, checkpoint = str(checkpoint),
                samples = len(dataset), positive_grids = int(y.sum()),
                negative_grids = int((~y).sum()), ap = ap, best_f1_threshold = best_t,
                best_balanced_gate = best['gate'])
    (out / 'metadata.json').write_text(json.dumps(meta, indent = 2), encoding = 'utf-8')
    return thresholds, rows, meta


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument('--runs', nargs = '+',
                        default = ['mr_mamsse_occ:0.3', 'oa_mr_mamsse:0.1', 'oa_mr_mamsse:0.3'])
    parser.add_argument('--samples', nargs = '*', type = int, default = [0, 5, 10])
    parser.add_argument('--batch-size', type = int, default = 1)
    parser.add_argument('--root', type = Path, default = ROOT)
    args = parser.parse_args()
    if args.batch_size < 1: parser.error('batch-size must be positive')
    runs = []
    for item in args.runs:
        try:
            m, w = item.split(':'); w = float(w)
        except ValueError:
            parser.error('runs must be model:weight')
        if m not in ('mr_mamsse_occ', 'oa_mr_mamsse') or w not in (.1, .3, .5): parser.error(
            'unsupported run: ' + item)
        if (m, w) not in runs: runs.append((m, w))
    dataset = BEVDataset(args.root / 'features' / 'mini_val', training = False)
    samples = sorted(set(args.samples))
    if any(i < 0 or i >= len(dataset) for i in samples):
        parser.error('sample index out of range')
    root = args.root / 'results' / 'sa_oa_sensitivity' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    root.mkdir(parents = True, exist_ok = False)
    thresholds, gates, metas = [], [], []
    for m, w in runs:
        name = experiment_name(m, w)
        ck = args.root / 'checkpoints' / name / 'best.pth'
        if not ck.is_file(): print('SKIP missing:', ck); continue
        t, g, meta = evaluate(m, w, ck, dataset, root / name, samples, args.batch_size)
        thresholds.extend(t)
        gates.extend(g)
        metas.append(meta)
        save_csv(root / 'threshold_summary.csv', thresholds)
        save_csv(root / 'gate_summary.csv', gates)
        save_csv(root / 'run_summary.csv', metas)
    if not metas: raise RuntimeError('No checkpoints evaluated')
    print('Results:', root)


if __name__ == '__main__':
    main()
