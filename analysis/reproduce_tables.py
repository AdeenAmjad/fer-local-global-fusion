"""Reproduce every table of the paper from the saved test predictions (no GPU needed).

Usage:  python analysis/reproduce_tables.py            # writes results/tables/*.csv
Each results/runs/<run>/test_predictions.npy holds a (2, 3589) int array:
row 0 = true labels, row 1 = predicted labels, on the FER-2013 PrivateTest set.
"""
import json, os, itertools
import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "results", "runs")
OUT = os.path.join(ROOT, "results", "tables")
CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
BASELINES = ["cnn_s42", "vgg16_s42", "resnet50_s42", "effnet_b0_s42", "vit_b16_s42"]
SEEDS = [42, 43, 44]


def load(run):
    y, p = np.load(os.path.join(RUNS, run, "test_predictions.npy"))
    return y, p


def per_class(y, p):
    rows = []
    for k in range(7):
        tp = np.sum((p == k) & (y == k)); fp = np.sum((p == k) & (y != k)); fn = np.sum((p != k) & (y == k))
        P = tp / (tp + fp) if tp + fp else 0.0; R = tp / (tp + fn) if tp + fn else 0.0
        F = 2 * P * R / (P + R) if P + R else 0.0
        rows.append((P, R, F, np.sum(y == k)))
    return np.array(rows)


def metrics(y, p):
    pc = per_class(y, p); n = len(y); acc = np.mean(y == p)
    pe = sum(np.sum(y == k) * np.sum(p == k) for k in range(7)) / n ** 2
    return dict(acc=100 * acc, prec=100 * pc[:, 0].mean(), rec=100 * pc[:, 1].mean(), f1=100 * pc[:, 2].mean(),
                wf1=100 * np.average(pc[:, 2], weights=pc[:, 3]), kappa=(acc - pe) / (1 - pe))


def mcnemar(y, a, b):
    n_a = int(np.sum((a == y) & (b != y))); n_b = int(np.sum((a != y) & (b == y)))
    return n_a, n_b, binomtest(n_a, n_a + n_b, 0.5).pvalue if n_a + n_b else 1.0


def holm(p):
    p = np.asarray(p); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j]); adj[j] = min(run, 1.0)
    return adj


def diversity(y, a, b):
    ca, cb = a == y, b == y
    n11, n10, n01, n00 = [int(np.sum(x)) for x in (ca & cb, ca & ~cb, ~ca & cb, ~ca & ~cb)]
    N = len(y)
    return dict(Q=(n11 * n00 - n01 * n10) / (n11 * n00 + n01 * n10), dis=(n01 + n10) / N, df=n00 / N,
                oracle=100 * (1 - n00 / N), both=n11, only_a=n10, only_b=n01, neither=n00)


def bootstrap(y, p, B=2000, seed=0):
    rng = np.random.default_rng(seed); n = len(y); accs, f1s = [], []
    for _ in range(B):
        i = rng.integers(0, n, n); m = metrics(y[i], p[i]); accs.append(m["acc"]); f1s.append(m["f1"])
    return np.percentile(accs, [2.5, 97.5]), np.percentile(f1s, [2.5, 97.5])


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = sorted(os.listdir(RUNS))
    rows = {}
    for r in runs:
        y, p = load(r); m = metrics(y, p); js = json.load(open(os.path.join(RUNS, r, "result.json")))
        m.update(train=js.get("train_eval", {}).get("acc"), val=js.get("val", {}).get("acc"),
                 params_M=js.get("params_M"), GMACs=js.get("GMACs"), best_epoch=js.get("best_epoch"),
                 epochs=js.get("epochs_run"), minutes=js.get("train_time_min"))
        rows[r] = m
    tab = pd.DataFrame(rows).T
    tab.round(3).to_csv(os.path.join(OUT, "all_runs.csv"))
    for v in ["fusion", "late_fusion"]:
        sub = tab.loc[[f"{v}_s{s}" for s in SEEDS], ["acc", "prec", "rec", "f1", "wf1", "kappa"]].astype(float)
        print(v, "mean:", sub.mean().round(2).to_dict(), "sd:", sub.std().round(2).to_dict())

    # per-class mean +- sd over seeds
    for v in ["fusion", "late_fusion"]:
        arr = np.stack([per_class(*load(f"{v}_s{s}"))[:, :3] for s in SEEDS]) * 100
        pd.DataFrame(np.hstack([arr.mean(0), arr.std(0, ddof=1)]), index=CLASSES,
                     columns=["P_mean", "R_mean", "F1_mean", "P_sd", "R_sd", "F1_sd"]).round(1)\
            .to_csv(os.path.join(OUT, f"per_class_{v}.csv"))

    # McNemar, late fusion vs every other model, Holm over 18 tests
    recs = []
    for s in SEEDS:
        y, pl = load(f"late_fusion_s{s}")
        for o in BASELINES + [f"fusion_s{s}"]:
            na, nb, pv = mcnemar(y, pl, load(o)[1]); recs.append(dict(seed=s, other=o, late_only=na, other_only=nb, p=pv))
    mc = pd.DataFrame(recs); mc["p_holm"] = holm(mc["p"]); mc.to_csv(os.path.join(OUT, "mcnemar_holm.csv"), index=False)
    print(mc.round(4).to_string(index=False))

    # stream complementarity and pairwise diversity of baselines
    y = load("effnet_b0_s42")[0]
    div = {f"{a}/{b}": diversity(y, load(a)[1], load(b)[1]) for a, b in itertools.combinations(BASELINES, 2)}
    pd.DataFrame(div).T.round(4).to_csv(os.path.join(OUT, "pairwise_diversity.csv"))
    print("EffNet/ViT:", {k: round(v, 4) for k, v in div["effnet_b0_s42/vit_b16_s42"].items()})

    # bootstrap CIs (seed 42)
    for r in ["late_fusion_s42", "fusion_s42", "resnet50_s42"]:
        ca, cf = bootstrap(*load(r)); print(r, "acc CI", ca.round(2), "F1 CI", cf.round(2))

    # post-hoc majority vote over the three seeds
    for v in ["fusion", "late_fusion"]:
        preds = np.stack([load(f"{v}_s{s}")[1] for s in SEEDS]); y = load(f"{v}_s42")[0]
        vote = np.array([np.bincount(c, minlength=7).argmax() if np.bincount(c).max() > 1 else c[0] for c in preds.T])
        m = metrics(y, vote); print(v, "3-seed vote acc %.2f macro-F1 %.2f" % (m["acc"], m["f1"]))


if __name__ == "__main__":
    main()
