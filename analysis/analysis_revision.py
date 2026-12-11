"""Revision analyses (decoupled fusion, stream diagnostics, fusion rules, label noise, FER+). Writes CSV/JSON to results/tables_revision."""
import numpy as np, json, os, glob, itertools, pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support, cohen_kappa_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, 'results', 'runs_revision'); O = os.path.join(ROOT, 'results', 'runs')
OUT = os.path.join(ROOT, 'results', 'tables_revision'); os.makedirs(OUT, exist_ok=True)
FP = os.path.join(ROOT, 'data', 'fer2013new.csv')  # FER+ labels: github.com/microsoft/FERPlus
CL = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
FPCL = ["Neutral", "Happy", "Surprise", "Sad", "Angry", "Disgust", "Fear", "Contempt"]
SEEDS = (42, 43, 44)
res = {}


def met(y, p):
    P, Rc, F, _ = precision_recall_fscore_support(y, p, average='macro', zero_division=0)
    return dict(acc=100 * (y == p).mean(), prec=100 * P, rec=100 * Rc, f1=100 * F,
                wf1=100 * f1_score(y, p, average='weighted'), kappa=cohen_kappa_score(y, p))


def pr(run):
    d = np.load(f'{R}/{run}/probs.npz')
    return {k: (d[k].astype(np.float64) if d[k].dtype.kind == 'f' else d[k]) for k in d.files}


def have(run): return os.path.exists(f'{R}/{run}/probs.npz')


# ---------------- FER-2013 main table ----------------
preds = {}
for m, old in [('CNN', 'cnn'), ('VGG16', 'vgg16'), ('ResNet50', 'resnet50')]:
    preds[(m, 42)] = tuple(np.load(f'{O}/{old}_s42/test_predictions.npy'))
for s in SEEDS:
    preds[('Feature fusion', s)] = tuple(np.load(f'{O}/fusion_s{s}/test_predictions.npy'))
    preds[('Joint late fusion', s)] = tuple(np.load(f'{R}/fer_late_s{s}/test_predictions.npy'))
    e, v = pr(f'fer_effnet_s{s}'), pr(f'fer_vit_s{s}'); y = e['test_y']; assert (y == v['test_y']).all()
    preds[('EfficientNet-B0', s)] = (y, e['test'].argmax(1)); preds[('ViT-B/16', s)] = (y, v['test'].argmax(1))
    preds[('Decoupled fusion', s)] = (y, (e['test'] + v['test']).argmax(1))
    preds[('Decoupled fusion + TTA', s)] = (y, (e['test'] + v['test'] + e['test_flip'] + v['test_flip']).argmax(1))
df = pd.DataFrame([dict(model=m, seed=s, **met(y, p)) for (m, s), (y, p) in preds.items()])
df.to_csv(f'{OUT}/fer2013_all_runs.csv', index=False)
order = ['CNN', 'VGG16', 'ResNet50', 'EfficientNet-B0', 'ViT-B/16', 'Feature fusion', 'Joint late fusion',
         'Decoupled fusion', 'Decoupled fusion + TTA']
g = df.groupby('model')[['acc', 'prec', 'rec', 'f1', 'wf1', 'kappa']]
summ = pd.concat([g.mean().add_suffix('_mean'), g.std().add_suffix('_sd'), g.size().rename('n')], axis=1).loc[order]
summ.round(4).to_csv(f'{OUT}/fer2013_summary.csv')

# training accuracy / epochs / time per run
cost = []
for name, run, root in [('EfficientNet-B0', 'fer_effnet_s{}', R), ('ViT-B/16', 'fer_vit_s{}', R),
                        ('Joint late fusion', 'fer_late_s{}', R), ('Feature fusion', 'fusion_s{}', O)]:
    for s in SEEDS:
        j = json.load(open(f'{root}/{run.format(s)}/result.json'))
        cost.append(dict(model=name, seed=s, train_acc=100 * j['train_eval']['acc' if 'acc' in j['train_eval'] else 'accuracy'],
                         val_acc=100 * (j['val'].get('acc') or j['val']['accuracy']), best_epoch=j['best_epoch'],
                         epochs=j.get('epochs_run'), minutes=j.get('train_time_min'), params=j.get('params_M'), gmacs=j.get('GMACs')))
pd.DataFrame(cost).to_csv(f'{OUT}/fer2013_cost.csv', index=False)

# ---------------- streams inside the joint late-fusion model vs trained alone ----------------
inside = []
for s in SEEDS:
    d = pr(f'fer_late_s{s}'); y = d['test_y']
    e_alone, v_alone = pr(f'fer_effnet_s{s}'), pr(f'fer_vit_s{s}')
    inside.append(dict(seed=s,
                       joint_eff=100 * (d['test'][0].argmax(1) == y).mean(), joint_vit=100 * (d['test'][1].argmax(1) == y).mean(),
                       joint_fused=100 * ((d['test'][0] + d['test'][1]).argmax(1) == y).mean(),
                       alone_eff=100 * (e_alone['test'].argmax(1) == y).mean(), alone_vit=100 * (v_alone['test'].argmax(1) == y).mean(),
                       decoupled=100 * ((e_alone['test'] + v_alone['test']).argmax(1) == y).mean(),
                       joint_best_epoch=json.load(open(f'{R}/fer_late_s{s}/result.json'))['best_epoch'],
                       eff_best_epoch=json.load(open(f'{R}/fer_effnet_s{s}/result.json'))['best_epoch'],
                       vit_best_epoch=json.load(open(f'{R}/fer_vit_s{s}/result.json'))['best_epoch']))
pd.DataFrame(inside).to_csv(f'{OUT}/streams_inside_vs_alone.csv', index=False)

# ---------------- fusion rules on decoupled streams ----------------
rules = []
for s in SEEDS:
    e, v = pr(f'fer_effnet_s{s}'), pr(f'fer_vit_s{s}'); yv, yt = e['val_y'], e['test_y']
    Ev, Vv, Et, Vt, Ef, Vf = e['val'], v['val'], e['test'], v['test'], e['test_flip'], v['test_flip']
    ws = np.linspace(0, 1, 21); w = ws[int(np.argmax([((w * Ev + (1 - w) * Vv).argmax(1) == yv).mean() for w in ws]))]
    lr = LogisticRegression(max_iter=3000).fit(np.hstack([Ev, Vv]), yv)
    cand = {'Sum (average)': Et + Vt, 'Product': np.log(Et + 1e-8) + np.log(Vt + 1e-8), 'Max': np.maximum(Et, Vt),
            'Weighted (val-tuned)': w * Et + (1 - w) * Vt, 'Stacking (logistic regression)': lr.predict_proba(np.hstack([Et, Vt])),
            'Sum + flip TTA': Et + Vt + Ef + Vf}
    for k, P in cand.items():
        rules.append(dict(seed=s, rule=k, weight=w if 'Weighted' in k else np.nan, **met(yt, P.argmax(1))))
pd.DataFrame(rules).to_csv(f'{OUT}/fusion_rules.csv', index=False)

# ---------------- diversity of independently trained streams ----------------
div = []
for s in SEEDS:
    y, pe = preds[('EfficientNet-B0', s)]; _, pv = preds[('ViT-B/16', s)]
    a, b = pe == y, pv == y
    n11, n10, n01, n00 = int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum()), int((~a & ~b).sum())
    div.append(dict(seed=s, both=n11, eff_only=n10, vit_only=n01, neither=n00, Q=(n11 * n00 - n01 * n10) / (n11 * n00 + n01 * n10),
                    disagreement=(n10 + n01) / len(y), pred_disagree=(pe != pv).mean(), double_fault=n00 / len(y), oracle=100 * (1 - n00 / len(y)),
                    **{f'vit_only_{c}': int(((~a & b) & (y == k)).sum()) for k, c in enumerate(CL)},
                    **{f'eff_only_{c}': int(((a & ~b) & (y == k)).sum()) for k, c in enumerate(CL)}))
pd.DataFrame(div).to_csv(f'{OUT}/stream_diversity.csv', index=False)

# ---------------- McNemar: decoupled vs every other model, same seed where available ----------------
mc = []
for s in SEEDS:
    y, pd_ = preds[('Decoupled fusion', s)]
    for m in ['CNN', 'VGG16', 'ResNet50', 'EfficientNet-B0', 'ViT-B/16', 'Feature fusion', 'Joint late fusion']:
        _, po = preds[(m, s)] if (m, s) in preds else preds[(m, 42)]
        a = int(((pd_ == y) & (po != y)).sum()); b = int(((pd_ != y) & (po == y)).sum())
        mc.append(dict(seed=s, other=m, dec_only=a, other_only=b, p=binomtest(a, a + b, 0.5).pvalue))
mc = pd.DataFrame(mc); p = mc['p'].values; o = np.argsort(p); m_ = len(p); adj = np.empty(m_); run = 0
for i, j in enumerate(o): run = max(run, (m_ - i) * p[j]); adj[j] = min(run, 1)
mc['p_holm'] = adj; mc.to_csv(f'{OUT}/mcnemar_decoupled.csv', index=False)

# ---------------- bootstrap CI (seed 42) ----------------
rng = np.random.default_rng(0); boots = {}
for m in ['Decoupled fusion', 'Joint late fusion', 'Feature fusion', 'EfficientNet-B0', 'ResNet50']:
    y, p_ = preds[(m, 42)]; A, F = [], []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y)); A.append(100 * (y[i] == p_[i]).mean()); F.append(100 * f1_score(y[i], p_[i], average='macro'))
    boots[m] = dict(acc=list(np.percentile(A, [2.5, 97.5])), f1=list(np.percentile(F, [2.5, 97.5])))
json.dump(boots, open(f'{OUT}/bootstrap_s42.json', 'w'), indent=1)

# ---------------- per-class F1 (mean over seeds) ----------------
pc = {}
for m in ['EfficientNet-B0', 'ViT-B/16', 'Feature fusion', 'Joint late fusion', 'Decoupled fusion']:
    arr = np.array([f1_score(*preds[(m, s)], average=None, labels=range(7)) for s in SEEDS]) * 100
    pc[m] = arr.mean(0); pc[m + ' sd'] = arr.std(0, ddof=1)
for m in ['CNN', 'VGG16', 'ResNet50']: pc[m] = f1_score(*preds[(m, 42)], average=None, labels=range(7)) * 100
pd.DataFrame(pc, index=CL).T.round(2).to_csv(f'{OUT}/per_class_f1.csv')
# per-class P/R/F1 decoupled
prf = np.array([precision_recall_fscore_support(*preds[('Decoupled fusion', s)], labels=range(7), zero_division=0)[:3] for s in SEEDS]) * 100
pd.DataFrame(np.hstack([prf.mean(0).T, prf.std(0, ddof=1).T]), index=CL,
             columns=['P', 'R', 'F1', 'P_sd', 'R_sd', 'F1_sd']).round(2).to_csv(f'{OUT}/per_class_decoupled.csv')
y, p_ = preds[('Decoupled fusion', 42)]
pd.DataFrame(confusion_matrix(y, p_, labels=range(7)), index=CL, columns=CL).to_csv(f'{OUT}/confusion_decoupled_s42.csv')

# ---------------- repeat runs (GPU nondeterminism) ----------------
rep = []
for s in (42, 43):
    for tag, suf in [('first', ''), ('repeat', '_repeat')]:
        e, v = pr(f'fer_effnet_s{s}{suf}'), pr(f'fer_vit_s{s}{suf}'); y = e['test_y']
        rep.append(dict(seed=s, run=tag, eff=100 * (e['test'].argmax(1) == y).mean(), vit=100 * (v['test'].argmax(1) == y).mean(),
                        decoupled=100 * ((e['test'] + v['test']).argmax(1) == y).mean(),
                        decoupled_f1=100 * f1_score(y, (e['test'] + v['test']).argmax(1), average='macro')))
pd.DataFrame(rep).to_csv(f'{OUT}/repeat_runs.csv', index=False)

# ---------------- label noise: FER+ majority labels on the FER-2013 test images ----------------
fp = pd.read_csv(FP); test = fp[fp.Usage == 'PrivateTest'].reset_index(drop=True)
emo = ['neutral', 'happiness', 'surprise', 'sadness', 'anger', 'disgust', 'fear', 'contempt', 'unknown', 'NF']
m7 = ['anger', 'disgust', 'fear', 'happiness', 'sadness', 'surprise', 'neutral']
votes = test[emo].values; mx = votes.max(1); top = np.array(emo)[votes.argmax(1)]
valid = test['Image name'].notna().values & np.isin(top, m7) & ((votes == mx[:, None]).sum(1) == 1)
fpl = np.array([m7.index(t) if t in m7 else -1 for t in top])
y0 = preds[('Decoupled fusion', 42)][0]; agree = valid & (fpl == y0)
ln = dict(n_valid=int(valid.sum()), n_agree=int(agree.sum()), agree_pct=100 * agree.sum() / valid.sum(), models={})
for m in ['EfficientNet-B0', 'ViT-B/16', 'Feature fusion', 'Joint late fusion', 'Decoupled fusion']:
    a1, a2, a3 = [], [], []
    for s in SEEDS:
        y, p_ = preds[(m, s)]
        a1.append(100 * (p_ == y).mean()); a2.append(100 * (p_[valid] == fpl[valid]).mean()); a3.append(100 * (p_[agree] == y[agree]).mean())
    ln['models'][m] = dict(fer2013=[np.mean(a1), np.std(a1, ddof=1)], ferplus_majority=[np.mean(a2), np.std(a2, ddof=1)],
                           clean_subset=[np.mean(a3), np.std(a3, ddof=1)])
json.dump(ln, open(f'{OUT}/label_noise.json', 'w'), indent=1)

# ---------------- FER+ ----------------
fpr = []
for s in SEEDS:
    for m, run in [('EfficientNet-B0', f'fp_effnet_s{s}'), ('ViT-B/16', f'fp_vit_s{s}'), ('Feature fusion', f'fp_feat_s{s}'),
                   ('Joint late fusion', f'fp_late_s{s}')]:
        if have(run):
            d = pr(run); P = d['test'] if d['test'].ndim == 2 else d['test'][0] + d['test'][1]
            fpr.append(dict(model=m, seed=s, **met(d['test_y'], P.argmax(1))))
    if have(f'fp_effnet_s{s}') and have(f'fp_vit_s{s}'):
        e, v = pr(f'fp_effnet_s{s}'), pr(f'fp_vit_s{s}')
        fpr.append(dict(model='Decoupled fusion', seed=s, **met(e['test_y'], (e['test'] + v['test']).argmax(1))))
        fpr.append(dict(model='Decoupled fusion + TTA', seed=s,
                        **met(e['test_y'], (e['test'] + v['test'] + e['test_flip'] + v['test_flip']).argmax(1))))
fpr = pd.DataFrame(fpr); fpr.to_csv(f'{OUT}/ferplus_all_runs.csv', index=False)
fps = fpr.groupby('model')[['acc', 'f1', 'prec', 'rec', 'kappa']].agg(['mean', 'std', 'count'])
fps.round(3).to_csv(f'{OUT}/ferplus_summary.csv')

print(summ[['acc_mean', 'acc_sd', 'f1_mean', 'f1_sd', 'prec_mean', 'rec_mean', 'kappa_mean', 'wf1_mean', 'n']].round(2).to_string())
print(pd.DataFrame(inside).round(2).to_string())
print(pd.DataFrame(rules).groupby('rule')[['acc', 'f1']].agg(['mean', 'std']).round(2).to_string())
print(pd.DataFrame(div)[['seed', 'Q', 'disagreement', 'pred_disagree', 'oracle', 'both', 'eff_only', 'vit_only', 'neither']].round(3).to_string())
print(mc.round(4).to_string())
print(json.dumps(boots, indent=0))
print(pd.DataFrame(pc, index=CL).T.round(1).to_string())
print(pd.DataFrame(rep).round(2).to_string())
print(json.dumps({k: v for k, v in ln.items() if k != 'models'}), {m: {k: [round(x, 2) for x in v] for k, v in d.items()} for m, d in ln['models'].items()})
print(fps.round(2).to_string())
print(pd.DataFrame(cost).round(2).to_string())
