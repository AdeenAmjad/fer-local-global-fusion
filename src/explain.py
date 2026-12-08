# explain.py - attention maps for the late-fusion model and inference timing of every model.
# Usage (after group 1 has finished):  python explain.py --fer /path/fer2013.csv --ckpt results/fer_late_s42/best.pt
# Writes results/explain/explain_data.npz, results/explain/preview.png and results/explain/timing.json
import argparse, json, os, time
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from fer_lib import (DualStreamFusion, BackboneClassifier, SimpleCNN, BASELINES, build_transforms, load_fer2013,
                     CLASSES, count_gmacs)

ap = argparse.ArgumentParser()
ap.add_argument("--fer", required=True)
ap.add_argument("--ckpt", default="results/fer_late_s42/best.pt")
ap.add_argument("--per_class", type=int, default=4, help="examples per class for the attention figure")
ap.add_argument("--skip_timing", action="store_true")
ap.add_argument("--pretrained", type=int, default=1, help="0 = random weights (for offline testing only)")
a = ap.parse_args()
out = "results/explain"; os.makedirs(out, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- model and data ----------
model = DualStreamFusion(bool(a.pretrained), bool(a.pretrained), late=True).to(dev)
model.load_state_dict(torch.load(a.ckpt, map_location=dev, weights_only=False)); model.eval()
x_test, y_test = load_fer2013(a.fer)["test"]
tf = build_transforms(False, False)

# ViT attention capture: use the explicit (non-fused) attention path and hook the softmax output
attn_maps, CAPTURE = [], {"on": False}
for blk in model.vit.blocks:
    blk.attn.fused_attn = False
    blk.attn.attn_drop.register_forward_hook(
        lambda m, i, o: attn_maps.append(i[0].detach().float().cpu()) if CAPTURE["on"] else None)

# EfficientNet Grad-CAM on the last feature map (output of bn2, 7x7x1280)
feats = {}
def _fwd(m, i, o):
    if CAPTURE["on"] and o.requires_grad:
        feats["a"] = o; o.register_hook(lambda g: feats.__setitem__("g", g))
model.eff.bn2.register_forward_hook(_fwd)


def explain_one(img):
    x = tf(Image.fromarray(img)).unsqueeze(0).to(dev).requires_grad_(False)
    attn_maps.clear(); feats.clear(); CAPTURE["on"] = True
    with torch.enable_grad():
        le, lv = model(x)
        pe, pv = F.softmax(le, 1), F.softmax(lv, 1); p = (pe + pv) / 2; k = int(p.argmax())
        model.zero_grad(set_to_none=True); le[0, k].backward()
    CAPTURE["on"] = False
    A, G = feats["a"][0].detach(), feats["g"][0].detach()                     # (1280,7,7)
    cam = F.relu((G.mean((1, 2))[:, None, None] * A).sum(0))
    cam = F.interpolate(cam[None, None], size=(48, 48), mode="bilinear", align_corners=False)[0, 0]
    cam = (cam / (cam.max() + 1e-8)).cpu().numpy()
    # attention rollout (Abnar & Zuidema, 2020): head-averaged attention + identity, multiplied over layers
    R = torch.eye(attn_maps[0].shape[-1])
    for At in attn_maps:
        At = At[0].mean(0); At = At + torch.eye(At.shape[-1]); At = At / At.sum(-1, keepdim=True); R = At @ R
    roll = R[0, 1:].reshape(14, 14)[None, None]
    roll = F.interpolate(roll, size=(48, 48), mode="bilinear", align_corners=False)[0, 0]
    roll = (roll / (roll.max() + 1e-8)).numpy()
    return cam, roll, pe[0].detach().cpu().numpy(), pv[0].detach().cpu().numpy()


# examples: for each class, the most confident correctly fused images, plus complementarity cases
with torch.no_grad():
    probs = []
    for i in range(0, len(y_test), 64):
        xb = torch.stack([tf(Image.fromarray(im)) for im in x_test[i:i + 64]]).to(dev)
        le, lv = model(xb); probs.append(torch.stack([F.softmax(le, 1), F.softmax(lv, 1)]).cpu())
    P = torch.cat(probs, 1).numpy()
pe_all, pv_all = P[0], P[1]; pf = (pe_all + pv_all) / 2
pred_e, pred_v, pred_f = pe_all.argmax(1), pv_all.argmax(1), pf.argmax(1)
sel = []
for k in range(7):
    idx = np.flatnonzero((y_test == k) & (pred_f == k))
    sel += list(idx[np.argsort(-pf[idx, k])][:a.per_class])
comp_v = np.flatnonzero((pred_e != y_test) & (pred_v == y_test) & (pred_f == y_test))   # ViT rescues
comp_e = np.flatnonzero((pred_e == y_test) & (pred_v != y_test) & (pred_f == y_test))   # EffNet rescues
both_wrong = np.flatnonzero((pred_e != y_test) & (pred_v != y_test))
rng = np.random.default_rng(0)
sel_c = list(rng.choice(comp_v, min(6, len(comp_v)), replace=False)) + list(rng.choice(comp_e, min(6, len(comp_e)), replace=False)) \
    + list(rng.choice(both_wrong, min(6, len(both_wrong)), replace=False))
ids = np.array(sel + sel_c)
cams, rolls, PE, PV = [], [], [], []
for i in ids:
    c, r, e, v = explain_one(x_test[i]); cams.append(c); rolls.append(r); PE.append(e); PV.append(v)
np.savez_compressed(os.path.join(out, "explain_data.npz"), idx=ids, n_class_examples=len(sel), images=x_test[ids],
                    labels=y_test[ids], cam_eff=np.array(cams), rollout_vit=np.array(rolls), p_eff=np.array(PE),
                    p_vit=np.array(PV), stream_counts=np.array([len(comp_v), len(comp_e), len(both_wrong)]))
print("stream-level counts on the test set: ViT rescues", len(comp_v), "| EffNet rescues", len(comp_e),
      "| both streams wrong", len(both_wrong))
print("inside the late-fusion model: EffNet-head acc %.4f  ViT-head acc %.4f  fused acc %.4f" %
      ((pred_e == y_test).mean(), (pred_v == y_test).mean(), (pred_f == y_test).mean()))

try:  # quick preview so the run can be checked on Kaggle
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    n = min(7, len(sel)); fig, ax = plt.subplots(3, n, figsize=(2 * n, 6))
    for j in range(n):
        i = j * a.per_class if a.per_class else j
        ax[0, j].imshow(x_test[ids[i]], cmap="gray"); ax[0, j].set_title(CLASSES[y_test[ids[i]]], fontsize=8)
        ax[1, j].imshow(x_test[ids[i]], cmap="gray"); ax[1, j].imshow(cams[i], cmap="jet", alpha=0.45)
        ax[2, j].imshow(x_test[ids[i]], cmap="gray"); ax[2, j].imshow(rolls[i], cmap="jet", alpha=0.45)
        for r in range(3): ax[r, j].axis("off")
    fig.savefig(os.path.join(out, "preview.png"), dpi=120, bbox_inches="tight"); plt.close(fig)
except Exception as e:
    print("preview skipped:", e)

# ---------- inference timing ----------
if not a.skip_timing:
    def bench(m, bs, reps):
        m.eval(); x = torch.randn(bs, 3, 224, 224, device=dev)
        with torch.no_grad(), torch.autocast(dev.type, enabled=dev.type == "cuda"):
            for _ in range(10): m(x)
            if dev.type == "cuda": torch.cuda.synchronize()
            ts = []
            for _ in range(reps):
                t = time.perf_counter(); m(x)
                if dev.type == "cuda": torch.cuda.synchronize()
                ts.append(time.perf_counter() - t)
        return float(np.median(ts))
    models = {"cnn": lambda: SimpleCNN(), **{k: (lambda v=v: BackboneClassifier(v, pretrained=False)) for k, v in BASELINES.items()},
              "feature_fusion": lambda: DualStreamFusion(False, False, late=False),
              "late_fusion": lambda: DualStreamFusion(False, False, late=True)}
    timing = {}
    for name, make in models.items():
        m = make().to(dev)
        t1 = bench(m, 1, 50 if dev.type == "cuda" else 3); t64 = bench(m, 64, 20 if dev.type == "cuda" else 1)
        timing[name] = {"params_M": sum(p.numel() for p in m.parameters()) / 1e6, "GMACs": count_gmacs(m),
                        "latency_ms_bs1": 1000 * t1, "throughput_img_s_bs64": 64 / t64, "device": str(dev)}
        print(name, {k: round(v, 2) if isinstance(v, float) else v for k, v in timing[name].items()})
        del m; torch.cuda.empty_cache() if dev.type == "cuda" else None
    json.dump(timing, open(os.path.join(out, "timing.json"), "w"), indent=2)
print("done:", out)
