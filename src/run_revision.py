# run_revision.py - experiments added in the revision. Finished runs are skipped; unfinished ones resume.
# Usage:  python run_revision.py --fer /path/fer2013.csv --ferplus /path/fer2013new.csv --group 1
import argparse, os, time
from fer_lib import Config, train_and_evaluate, load_dataset, TimeBudgetExceeded

L = dict(model="fusion", late_fusion=True)
RUNS = {
    # Group 1 (done): joint late fusion on FER-2013 with saved probabilities, first FER+ runs
    "fer_late_s42": dict(dataset="fer2013", seed=42, keep_ckpt=True, **L),
    "fer_late_s43": dict(dataset="fer2013", seed=43, **L),
    "fer_late_s44": dict(dataset="fer2013", seed=44, **L),
    "fp_late_s42": dict(dataset="ferplus", seed=42, **L),
    "fp_feat_s42": dict(dataset="ferplus", model="fusion", seed=42),
    # Streams trained separately, each to its own early-stopping point (decoupled decision-level fusion)
    "fer_effnet_s42": dict(dataset="fer2013", model="effnet_b0", seed=42, keep_ckpt=True),
    "fer_effnet_s43": dict(dataset="fer2013", model="effnet_b0", seed=43),
    "fer_effnet_s44": dict(dataset="fer2013", model="effnet_b0", seed=44),
    "fer_vit_s42": dict(dataset="fer2013", model="vit_b16", seed=42, keep_ckpt=True),
    "fer_vit_s43": dict(dataset="fer2013", model="vit_b16", seed=43),
    "fer_vit_s44": dict(dataset="fer2013", model="vit_b16", seed=44),
    "fp_effnet_s42": dict(dataset="ferplus", model="effnet_b0", seed=42),
    "fp_effnet_s43": dict(dataset="ferplus", model="effnet_b0", seed=43),
    "fp_effnet_s44": dict(dataset="ferplus", model="effnet_b0", seed=44),
    "fp_vit_s42": dict(dataset="ferplus", model="vit_b16", seed=42),
    "fp_vit_s43": dict(dataset="ferplus", model="vit_b16", seed=43),
    "fp_vit_s44": dict(dataset="ferplus", model="vit_b16", seed=44),
    # FER+ joint fusion, remaining seeds
    "fp_late_s43": dict(dataset="ferplus", seed=43, **L),
    "fp_late_s44": dict(dataset="ferplus", seed=44, **L),
    "fp_feat_s43": dict(dataset="ferplus", model="fusion", seed=43),
    "fp_feat_s44": dict(dataset="ferplus", model="fusion", seed=44),
}
GROUPS = {  # hours on one T4
    1: ["fer_late_s42", "fer_late_s43", "fer_late_s44", "fp_late_s42", "fp_feat_s42"],              # done
    2: ["fer_effnet_s42", "fer_effnet_s43", "fer_effnet_s44", "fer_vit_s42", "fer_vit_s43"],          # ~7.5 (pilot)
    3: ["fer_vit_s44", "fp_effnet_s42", "fp_effnet_s43", "fp_effnet_s44", "fp_vit_s42", "fp_vit_s43"],  # ~10.5
    4: ["fp_vit_s44", "fp_late_s43", "fp_late_s44", "fp_feat_s43", "fp_feat_s44"],                   # ~9.3
}

ap = argparse.ArgumentParser()
ap.add_argument("--fer", required=True, help="path to fer2013.csv")
ap.add_argument("--ferplus", default="", help="path to fer2013new.csv (FER+ labels)")
ap.add_argument("--group", type=int, default=0)
ap.add_argument("--only", default="", help="comma-separated run names instead of a group")
ap.add_argument("--num_workers", type=int, default=4)
ap.add_argument("--time_budget_hours", type=float, default=11.3)
ap.add_argument("--max_steps_per_epoch", type=int, default=0)
ap.add_argument("--epochs", type=int, default=50)
ap.add_argument("--batch_size", type=int, default=32)
a = ap.parse_args()

runs = a.only.split(",") if a.only else GROUPS[a.group]
deadline = time.time() + 3600 * a.time_budget_hours
cache = {}
for name in runs:
    if os.path.exists(f"results/{name}/result.json"):
        print(f"skip {name} (already done)"); continue
    if deadline - time.time() < 1800:
        print("Less than 30 min left in this session: stopping. Run the same group again to continue."); break
    spec = dict(RUNS[name]); ds = spec.pop("dataset")
    if ds not in cache:
        cache[ds] = load_dataset(ds, a.fer, a.ferplus)
        print(ds, "split sizes:", {k: len(v[1]) for k, v in cache[ds][0].items()})
    data, names = cache[ds]
    cfg = Config(data=a.fer, dataset=ds, labels=a.ferplus, num_classes=len(names), run_name=name,
                 num_workers=a.num_workers, deadline=deadline, max_steps_per_epoch=a.max_steps_per_epoch,
                 epochs=a.epochs, batch_size=a.batch_size, **spec)
    try:
        train_and_evaluate(cfg, data, names)
    except TimeBudgetExceeded as e:
        print(e); print("Run the same group again (with this version's output attached) to continue."); break
