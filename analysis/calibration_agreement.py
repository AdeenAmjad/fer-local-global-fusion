"""Extra analyses: paired bootstrap of accuracy differences, calibration (ECE, NLL), stream agreement."""
import numpy as np, pandas as pd, json
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, 'results', 'runs_revision'); O = os.path.join(ROOT, 'results', 'runs'); OUT = os.path.join(ROOT, 'results', 'tables_revision')
SEEDS = (42, 43, 44)


def pr(run):
    d = np.load(f'{R}/{run}/probs.npz'); return {k: (d[k].astype(np.float64) if d[k].dtype.kind == 'f' else d[k]) for k in d.files}


def ece(p, y, bins=15):
    conf = p.max(1); pred = p.argmax(1); e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return 100 * e


rows_cal, rows_boot, rows_agree = [], [], []
rng = np.random.default_rng(0)
for s in SEEDS:
    e, v, j = pr(f'fer_effnet_s{s}'), pr(f'fer_vit_s{s}'), pr(f'fer_late_s{s}')
    y = e['test_y']
    P = {'EfficientNet-B0': e['test'], 'ViT-B/16': v['test'], 'Joint late fusion': (j['test'][0] + j['test'][1]) / 2,
         'Decoupled fusion': (e['test'] + v['test']) / 2}
    for m, p in P.items():
        rows_cal.append(dict(seed=s, model=m, acc=100 * (p.argmax(1) == y).mean(), ece=ece(p, y),
                             nll=-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))),
                             conf=100 * p.max(1).mean()))
    # paired bootstrap of accuracy difference (decoupled minus other), same resampled images
    pd_ = P['Decoupled fusion'].argmax(1) == y
    others = {'EfficientNet-B0': P['EfficientNet-B0'].argmax(1) == y, 'Joint late fusion': P['Joint late fusion'].argmax(1) == y,
              'Feature fusion': (lambda a: a[1] == a[0])(np.load(f'{O}/fusion_s{s}/test_predictions.npy'))}
    idx = rng.integers(0, len(y), (5000, len(y)))
    for m, c in others.items():
        diff = 100 * (pd_[idx].mean(1) - c[idx].mean(1))
        rows_boot.append(dict(seed=s, other=m, diff=100 * (pd_.mean() - c.mean()), lo=np.percentile(diff, 2.5), hi=np.percentile(diff, 97.5),
                              p_gt0=(diff > 0).mean()))
    # agreement of the two separately trained streams
    pe, pv = e['test'].argmax(1), v['test'].argmax(1); pf = P['Decoupled fusion'].argmax(1)
    agree = pe == pv; dis = ~agree; one_right = dis & ((pe == y) | (pv == y))
    rows_agree.append(dict(seed=s, agree_pct=100 * agree.mean(), acc_when_agree=100 * (pf[agree] == y[agree]).mean(),
                           acc_when_disagree=100 * (pf[dis] == y[dis]).mean(), one_right_pct=100 * one_right.sum() / dis.sum(),
                           resolved_pct=100 * (pf[one_right] == y[one_right]).mean(),
                           conf_agree=100 * P['Decoupled fusion'].max(1)[agree].mean(), conf_dis=100 * P['Decoupled fusion'].max(1)[dis].mean()))

cal = pd.DataFrame(rows_cal); boot = pd.DataFrame(rows_boot); agr = pd.DataFrame(rows_agree)
cal.to_csv(f'{OUT}/calibration.csv', index=False); boot.to_csv(f'{OUT}/paired_bootstrap.csv', index=False); agr.to_csv(f'{OUT}/agreement.csv', index=False)
print(cal.groupby('model')[['acc', 'ece', 'nll', 'conf']].agg(['mean', 'std']).round(3).to_string())
print(boot.round(2).to_string())
print(agr.round(2).to_string()); print(agr.mean().round(2).to_string())
