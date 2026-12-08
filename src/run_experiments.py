# run_experiments.py - runs the listed experiments; finished runs are skipped, unfinished ones resume
import argparse, os, time
from fer_lib import Config, train_and_evaluate, load_fer2013, TimeBudgetExceeded

ALL = {
    "fusion_s42": dict(model="fusion", seed=42), "fusion_s43": dict(model="fusion", seed=43),
    "fusion_s44": dict(model="fusion", seed=44),
    "cnn_s42": dict(model="cnn"), "vgg16_s42": dict(model="vgg16"), "resnet50_s42": dict(model="resnet50"),
    "effnet_b0_s42": dict(model="effnet_b0"), "vit_b16_s42": dict(model="vit_b16"),
    "abl_no_aug": dict(model="fusion", no_augment=True),
    "abl_bn_instead_of_dropout": dict(model="fusion", bn_instead_of_dropout=True),
    "abl_eff_random_init": dict(model="fusion", eff_random_init=True),
    "abl_vit_random_init": dict(model="fusion", vit_random_init=True),
    "abl_late_fusion": dict(model="fusion", late_fusion=True),
    "late_fusion_s43": dict(model="fusion", late_fusion=True, seed=43),
    "late_fusion_s44": dict(model="fusion", late_fusion=True, seed=44),
}

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--only", required=True)
ap.add_argument("--num_workers", type=int, default=4)
ap.add_argument("--time_budget_hours", type=float, default=8.5)
ap.add_argument("--max_steps_per_epoch", type=int, default=0)
ap.add_argument("--epochs", type=int, default=50)
ap.add_argument("--batch_size", type=int, default=32)
a = ap.parse_args()

runs = a.only.split(",")
data = load_fer2013(a.data)
print("Split sizes:", {k: len(v[1]) for k, v in data.items()})
deadline = time.time() + 3600 * a.time_budget_hours
for name in runs:
    if os.path.exists(f"results/{name}/result.json"):
        print(f"skip {name} (already done)"); continue
    if deadline - time.time() < 1800:
        print("Less than 30 min left in this session: stopping."); break
    cfg = Config(data=a.data, run_name=name, num_workers=a.num_workers, deadline=deadline,
                 max_steps_per_epoch=a.max_steps_per_epoch, epochs=a.epochs,
                 batch_size=a.batch_size, **ALL[name])
    try:
        train_and_evaluate(cfg, data)
    except TimeBudgetExceeded as e:
        print(e); break
