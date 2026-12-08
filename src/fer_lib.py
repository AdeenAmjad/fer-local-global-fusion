# fer_lib.py (v2) - data, models, training and evaluation for the FER fusion paper.
# v2 adds: FER+ and RAF-DB loaders, any number of classes, saved class probabilities
# (per stream for late fusion, with and without horizontal-flip TTA) and optional checkpoint keeping.
import json, math, os, random, time
from dataclasses import dataclass, asdict
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
FERPLUS_CLASSES = ["Neutral", "Happy", "Surprise", "Sad", "Angry", "Disgust", "Fear", "Contempt"]
RAF_CLASSES = ["Surprise", "Fear", "Disgust", "Happy", "Sad", "Angry", "Neutral"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = True


def load_fer2013(path):
    """fer2013.csv official split: Training / PublicTest (val) / PrivateTest (test)."""
    df = pd.read_csv(path); df.columns = df.columns.str.strip()
    imgs = np.stack([np.asarray(p.split(), dtype=np.uint8).reshape(48, 48) for p in df["pixels"]])
    labels = df["emotion"].to_numpy().astype(np.int64); usage = df["Usage"].to_numpy()
    return {s: (imgs[usage == k], labels[usage == k])
            for s, k in [("train", "Training"), ("val", "PublicTest"), ("test", "PrivateTest")]}


def load_ferplus(fer_csv, ferplus_csv):
    """FER+ (Barsoum et al., 2016): the FER-2013 images with 10 crowd votes each.
    Majority-vote protocol, 8 classes: keep an image if it has a face, its most-voted label is
    one of the 8 emotions (not 'unknown' or 'NF') and that maximum is unique. Official split."""
    df = pd.read_csv(fer_csv); df.columns = df.columns.str.strip()
    fp = pd.read_csv(ferplus_csv); fp.columns = fp.columns.str.strip()
    assert len(df) == len(fp), "fer2013.csv and fer2013new.csv must have the same rows"
    imgs = np.stack([np.asarray(p.split(), dtype=np.uint8).reshape(48, 48) for p in df["pixels"]])
    cols = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt", "unknown", "NF"]
    v = fp[cols].to_numpy(); mx = v.max(1); top = v.argmax(1)
    keep = fp["Image name"].notna().to_numpy() & (top < 8) & ((v == mx[:, None]).sum(1) == 1)
    usage = fp["Usage"].to_numpy()
    return {s: (imgs[keep & (usage == k)], top[keep & (usage == k)].astype(np.int64))
            for s, k in [("train", "Training"), ("val", "PublicTest"), ("test", "PrivateTest")]}


def load_rafdb(root, val_frac=0.1, seed=0):
    """RAF-DB basic (aligned 100x100 RGB) in folders root/train/<1..7>/ and root/test/<1..7>/.
    RAF labels 1..7 = Surprise, Fear, Disgust, Happy, Sad, Angry, Neutral. A stratified 10% of the
    training set (seed 0) is held out for validation; the official test set is used only for testing."""
    import glob as _g
    def read(split):
        X, Y = [], []
        for k in range(1, 8):
            for f in sorted(_g.glob(os.path.join(root, split, str(k), "*"))):
                X.append(np.asarray(Image.open(f).convert("RGB").resize((100, 100)))); Y.append(k - 1)
        return np.stack(X), np.asarray(Y, dtype=np.int64)
    xtr, ytr = read("train"); xte, yte = read("test")
    rng = np.random.default_rng(seed); val = np.zeros(len(ytr), bool)
    for k in range(7):
        idx = np.flatnonzero(ytr == k); val[rng.choice(idx, int(round(val_frac * len(idx))), replace=False)] = True
    return {"train": (xtr[~val], ytr[~val]), "val": (xtr[val], ytr[val]), "test": (xte, yte)}


def load_dataset(name, path, labels=None):
    if name == "fer2013": return load_fer2013(path), CLASSES
    if name == "ferplus": return load_ferplus(path, labels), FERPLUS_CLASSES
    if name == "rafdb": return load_rafdb(path), RAF_CLASSES
    raise ValueError(name)


def _to_rgb(im):
    return im.convert("RGB")


def build_transforms(train, augment, size=224, flip=False, rgb=False):
    tf = ([T.RandomHorizontalFlip(1.0)] if flip else []) + ([T.Lambda(_to_rgb)] if rgb else [T.Grayscale(3)]) + [T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR)]
    if train and augment:
        tf += [T.RandomHorizontalFlip(), T.RandomAffine(degrees=15, scale=(0.9, 1.1)), T.ColorJitter(brightness=0.2)]
    return T.Compose(tf + [T.ToTensor(), T.Normalize(MEAN, STD)])


class FERDataset(Dataset):
    def __init__(self, x, y, tf): self.x, self.y, self.tf = x, y, tf
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.tf(Image.fromarray(self.x[i])), int(self.y[i])


def feat_dim(m, size=224):
    was = m.training; m.eval()
    with torch.no_grad(): d = m(torch.zeros(1, 3, size, size)).shape[1]
    m.train(was); return d


def mlp_head(d, hidden=(512, 256), n=7, p=0.5, bn=False):
    L = []
    for h in hidden:
        L += [nn.Linear(d, h)] + ([nn.BatchNorm1d(h), nn.ReLU(True)] if bn else [nn.ReLU(True), nn.Dropout(p)]); d = h
    return nn.Sequential(*L, nn.Linear(d, n))


class SimpleCNN(nn.Module):
    def __init__(self, n=7):
        super().__init__()
        blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True), nn.MaxPool2d(2))
        self.features = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(True), blk(32, 64), blk(64, 128),
                                      blk(128, 256), blk(256, 384), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = mlp_head(384, n=n)
    def forward(self, x): return self.head(self.features(x))


class BackboneClassifier(nn.Module):
    def __init__(self, name, pretrained=True, bn=False, n=7):
        super().__init__(); import timm
        self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=0)
        self.head = mlp_head(feat_dim(self.backbone), bn=bn, n=n)
    def forward(self, x): return self.head(self.backbone(x))


class DualStreamFusion(nn.Module):
    """EfficientNet-B0 (local, 1280-d) + ViT-B/16 (global, 768-d) -> concat -> 512 -> 256 -> 7."""
    def __init__(self, eff_pre=True, vit_pre=True, bn=False, late=False, n=7):
        super().__init__(); import timm
        self.eff = timm.create_model(EFF_NAME, pretrained=eff_pre, num_classes=0)
        self.vit = timm.create_model(VIT_NAME, pretrained=vit_pre, num_classes=0)
        dE, dV = feat_dim(self.eff), feat_dim(self.vit); self.late = late
        if late: self.head_e, self.head_v = mlp_head(dE, bn=bn, n=n), mlp_head(dV, bn=bn, n=n)
        else: self.head = mlp_head(dE + dV, bn=bn, n=n)
    def forward(self, x):
        fE, fV = self.eff(x), self.vit(x)
        return (self.head_e(fE), self.head_v(fV)) if self.late else self.head(torch.cat([fE, fV], 1))


EFF_NAME = "efficientnet_b0.ra_in1k"
VIT_NAME = "vit_base_patch16_224.augreg_in21k"
BASELINES = {"vgg16": "vgg16.tv_in1k", "resnet50": "resnet50.tv_in1k", "effnet_b0": EFF_NAME, "vit_b16": VIT_NAME}


def build_model(c):
    n = c.num_classes
    if c.model == "cnn": return SimpleCNN(n)
    if c.model in BASELINES: return BackboneClassifier(BASELINES[c.model], bn=c.bn_instead_of_dropout, n=n)
    return DualStreamFusion(not c.eff_random_init, not c.vit_random_init, c.bn_instead_of_dropout, c.late_fusion, n)


def count_gmacs(model, size=224):
    try:
        from torch.utils.flop_counter import FlopCounterMode
        model.eval(); x = torch.zeros(1, 3, size, size, device=next(model.parameters()).device)
        with FlopCounterMode(display=False) as fc, torch.no_grad(): model(x)
        return fc.get_total_flops() / 2 / 1e9
    except Exception as e:
        print("FLOP count failed:", e); return None


@dataclass
class Config:
    data: str
    dataset: str = "fer2013"
    labels: str = ""
    num_classes: int = 7
    keep_ckpt: bool = False
    model: str = "fusion"
    run_name: str = ""
    seed: int = 42
    epochs: int = 50
    batch_size: int = 32
    lr: float = 1e-4
    lr_factor: float = 0.5
    lr_patience: int = 4
    early_stop_patience: int = 10
    no_augment: bool = False
    bn_instead_of_dropout: bool = False
    eff_random_init: bool = False
    vit_random_init: bool = False
    late_fusion: bool = False
    num_workers: int = 2
    amp: bool = True
    out_dir: str = "results"
    max_steps_per_epoch: int = 0
    deadline: float = 0.0


class TimeBudgetExceeded(Exception):
    pass


def _logits(o):
    return torch.log((F.softmax(o[0], 1) + F.softmax(o[1], 1)) / 2 + 1e-8) if isinstance(o, tuple) else o


def _loss(o, y):
    return F.cross_entropy(o[0], y) + F.cross_entropy(o[1], y) if isinstance(o, tuple) else F.cross_entropy(o, y)


def run_epoch(model, loader, dev, opt=None, scaler=None, amp=True, max_steps=0):
    train = opt is not None; model.train(train)
    tot, n, cor, P, Y = 0.0, 0, 0, [], []
    for step, (x, y) in enumerate(loader):
        if max_steps and step >= max_steps: break
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.set_grad_enabled(train), torch.autocast(dev.type, enabled=amp and dev.type == "cuda"):
            o = model(x); loss = _loss(o, y)
        if train:
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        p = _logits(o).argmax(1)
        tot += loss.item() * y.size(0); n += y.size(0); cor += (p == y).sum().item()
        P.append(p.cpu()); Y.append(y.cpu())
    return tot / n, cor / n, torch.cat(Y).numpy(), torch.cat(P).numpy()


@torch.no_grad()
def predict_probs(model, loader, dev, amp=True):
    """Class probabilities: (N, C) for single-head models, (2, N, C) [EfficientNet, ViT] for late fusion."""
    model.eval(); out, Y = [], []
    for x, y in loader:
        with torch.autocast(dev.type, enabled=amp and dev.type == "cuda"):
            o = model(x.to(dev, non_blocking=True))
        out.append(torch.stack([F.softmax(o[0].float(), 1), F.softmax(o[1].float(), 1)]).cpu() if isinstance(o, tuple)
                   else F.softmax(o.float(), 1).cpu())
        Y.append(y)
    return torch.cat(out, -2).numpy(), torch.cat(Y).numpy()


def metrics(yt, yp, names=CLASSES):
    p, r, f, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(yt, yp, average="weighted", zero_division=0)
    return {"accuracy": accuracy_score(yt, yp), "macro_precision": p, "macro_recall": r, "macro_f1": f,
            "weighted_precision": pw, "weighted_recall": rw, "weighted_f1": fw,
            "confusion_matrix": confusion_matrix(yt, yp, labels=list(range(len(names)))).tolist(),
            "per_class": classification_report(yt, yp, labels=list(range(len(names))), target_names=names,
                                               output_dict=True, zero_division=0)}


def train_and_evaluate(c, data, names=CLASSES):
    set_seed(c.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rd = os.path.join(c.out_dir, c.run_name); os.makedirs(rd, exist_ok=True)
    g = torch.Generator(); g.manual_seed(c.seed)
    rgb = c.dataset == "rafdb"
    tr_tf, ev_tf = build_transforms(True, not c.no_augment, rgb=rgb), build_transforms(False, False, rgb=rgb)
    dl = lambda s, tf, sh: DataLoader(FERDataset(*data[s], tf), batch_size=c.batch_size, shuffle=sh, drop_last=sh,
                                      num_workers=c.num_workers, pin_memory=True, generator=g if sh else None)
    train_dl, val_dl, test_dl = dl("train", tr_tf, True), dl("val", ev_tf, False), dl("test", ev_tf, False)

    model = build_model(c).to(dev)
    params = sum(p.numel() for p in model.parameters()) / 1e6; gmacs = count_gmacs(model)
    opt = torch.optim.Adam(model.parameters(), lr=c.lr, betas=(0.9, 0.999), eps=1e-8)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", factor=c.lr_factor, patience=c.lr_patience)
    scaler = torch.amp.GradScaler("cuda", enabled=c.amp and dev.type == "cuda")

    hist, best, best_ep, bad, start, prev = [], math.inf, -1, 0, 1, 0.0
    ckpt, last = os.path.join(rd, "best.pt"), os.path.join(rd, "last.pt")
    if os.path.exists(last):
        st = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sch.load_state_dict(st["sch"]); scaler.load_state_dict(st["scaler"])
        hist, best, best_ep, bad, prev = st["hist"], st["best"], st["best_ep"], st["bad"], st["elapsed"]
        start = st["epoch"] + 1; print(f"[{c.run_name}] resuming from epoch {start}")
    t0 = time.time() - prev; stopped = bad >= c.early_stop_patience
    for ep in range(start, c.epochs + 1):
        if stopped: break
        e0 = time.time()
        tl, ta, _, _ = run_epoch(model, train_dl, dev, opt, scaler, c.amp, c.max_steps_per_epoch)
        vl, va, _, _ = run_epoch(model, val_dl, dev, amp=c.amp, max_steps=c.max_steps_per_epoch)
        sch.step(vl); lr = opt.param_groups[0]["lr"]
        hist.append({"epoch": ep, "train_loss": tl, "train_acc": ta, "val_loss": vl, "val_acc": va, "lr": lr})
        print(f"[{c.run_name}] epoch {ep:3d}  train {tl:.4f}/{ta:.4f}  val {vl:.4f}/{va:.4f}  lr {lr:.1e}", flush=True)
        if vl < best:
            best, best_ep, bad = vl, ep, 0; torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= c.early_stop_patience:
                print(f"[{c.run_name}] early stopping at epoch {ep}"); stopped = True
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                    "scaler": scaler.state_dict(), "hist": hist, "best": best, "best_ep": best_ep, "bad": bad,
                    "epoch": ep, "elapsed": time.time() - t0}, last + ".tmp")
        os.replace(last + ".tmp", last)
        if c.deadline and not stopped and ep < c.epochs and time.time() + 1.5 * (time.time() - e0) > c.deadline:
            raise TimeBudgetExceeded(f"[{c.run_name}] session time nearly used up after epoch {ep}; progress saved")
    train_min = (time.time() - t0) / 60

    model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=False))
    _, _, ytr, ptr = run_epoch(model, dl("train", ev_tf, False), dev, amp=c.amp, max_steps=c.max_steps_per_epoch)
    vl, _, yv, pv = run_epoch(model, val_dl, dev, amp=c.amp, max_steps=c.max_steps_per_epoch)
    tl, _, yt, pt = run_epoch(model, test_dl, dev, amp=c.amp, max_steps=c.max_steps_per_epoch)
    np.save(os.path.join(rd, "test_predictions.npy"), np.stack([yt, pt]))
    pv_val, yv_p = predict_probs(model, val_dl, dev, c.amp)
    pv_test, yt_p = predict_probs(model, test_dl, dev, c.amp)
    flip_dl = DataLoader(FERDataset(*data["test"], build_transforms(False, False, flip=True, rgb=rgb)), batch_size=c.batch_size,
                         shuffle=False, num_workers=c.num_workers, pin_memory=True)
    pv_flip, _ = predict_probs(model, flip_dl, dev, c.amp)
    np.savez_compressed(os.path.join(rd, "probs.npz"), val_y=yv_p, val=pv_val.astype(np.float16), test_y=yt_p,
                        test=pv_test.astype(np.float16), test_flip=pv_flip.astype(np.float16))
    res = {"config": asdict(c), "split_sizes": {k: int(len(v[1])) for k, v in data.items()},
           "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
           "params_M": params, "GMACs": gmacs, "train_time_min": train_min, "epochs_run": len(hist),
           "best_epoch": best_ep, "history": hist, "train_eval": {"accuracy": accuracy_score(ytr, ptr)},
           "val": dict(metrics(yv, pv, names), loss=vl), "test": dict(metrics(yt, pt, names), loss=tl)}
    json.dump(res, open(os.path.join(rd, "result.json"), "w"), indent=2, default=float)
    for f in ((last,) if c.keep_ckpt else (last, ckpt)):
        if os.path.exists(f): os.remove(f)
    print(f"[{c.run_name}] TEST acc {res['test']['accuracy']:.4f}  macro-F1 {res['test']['macro_f1']:.4f}")
    return res
