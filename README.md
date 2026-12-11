# Train Apart, Decide Together: Decoupled Decision-Level Fusion of EfficientNet and ViT for FER

Code, results and analysis for the paper

> **Train Apart, Decide Together: Decoupled Decision-Level Fusion of EfficientNet and Vision Transformer for Facial Emotion Recognition**
> Muhammad Waqas, Aleena Jamil, Zainab Shahid, Adeen Amjad, Salman Ali, Muhammad Jameel, Muhammad Akmal.
> Department of Computer Science, University of Sahiwal, Pakistan. *Submitted to the Journal of Visual Communication and Image Representation.*

![Decoupled fusion](figures/fig_architecture_v2.png)

## Summary

CNN + ViT hybrids for FER are usually trained jointly. On FER-2013, EfficientNet-B0 reaches its best validation loss after 3–5 epochs and ViT-B/16 after 26–38, so a jointly trained model stops while its ViT is under-trained: inside a joint late-fusion model the ViT head reaches only 51.0% test accuracy (66.0% when trained alone).

**Decoupled decision-level fusion** trains each stream separately to its own early-stopping point and averages their class probabilities. Same inference cost, no new hyperparameters.

| FER-2013 PrivateTest (3 seeds) | Accuracy (%) | Macro-F1 (%) | Cohen's κ |
|---|---|---|---|
| ViT-B/16 | 65.98 ± 0.90 | 62.99 ± 1.30 | 0.588 |
| EfficientNet-B0 | 68.59 ± 1.23 | 64.68 ± 2.76 | 0.620 |
| Joint feature-level fusion | 68.60 ± 1.23 | 64.10 ± 2.35 | 0.620 |
| Joint late fusion | 69.57 ± 0.60 | 67.52 ± 1.39 | 0.631 |
| **Decoupled fusion** | **70.33 ± 1.73** | 67.23 ± 2.85 | **0.641** |
| Decoupled fusion + flip TTA | 70.47 ± 1.61 | 67.48 ± 2.72 | 0.643 |

On the 2,196 test images whose FER-2013 and FER+ labels agree, decoupled fusion reaches 87.3%. Full results, McNemar tests (Holm-corrected), fusion rules and FER+ results are in `results/tables_revision/`.

## Dataset

FER-2013 (Goodfellow et al., 2013): 35,887 grey-scale 48×48 faces, 7 classes.

* Official source: [Kaggle – Challenges in Representation Learning: Facial Expression Recognition Challenge](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data) (`fer2013.csv`)
* We use the **official split**: `Training` (28,709) for training, `PublicTest` (3,589) for validation and model selection, and `PrivateTest` (3,589) for the final test only.
* `kaggle/cell1_setup.py` checks the file's MD5 (`f8428a1edbd21e88f42c73edd2a14f95`) to confirm that it is the original release.

The dataset is not redistributed here; please download it from the official page and accept its terms.

## Reproducing the revision analyses (no GPU)

```bash
python analysis/analysis_revision.py   # decoupled fusion, stream diagnostics, fusion rules, label noise, FER+
```
`results/runs_revision/<run>/probs.npz` holds validation and test class probabilities (and flipped-test probabilities) of every revision run; for joint late fusion they are stored per stream. `data/fer2013new.csv` is Microsoft's FER+ label file (MIT licence, see `data/FERPlus_LICENSE.txt`).

To re-train the revision runs on Kaggle: `python src/run_revision.py --fer fer2013.csv --ferplus data/fer2013new.csv --group N` (groups 1–4).

## Repository structure

```
src/
  fer_lib.py            data loading, models (CNN, VGG16, ResNet50, EfficientNet-B0, ViT-B/16,
                        dual-stream fusion with feature- or decision-level heads), training loop
  run_experiments.py    the 15 runs of the paper (baselines, fusion seeds, ablations); resumable
kaggle/                 how we ran everything on a free Kaggle T4 GPU
analysis/
  reproduce_tables.py   rebuilds every table of the paper from the saved predictions (CPU, seconds)
results/
  runs/<run>/result.json            config, training history, train/val/test metrics, cost
  runs/<run>/test_predictions.npy   (2, 3589) array: true labels, predicted labels
  tables/*.csv                      summary tables used in the paper
  dataset_stats.json                class counts and pixel statistics
figures/                all figures of the paper
```

The folder `late_fusion_s42` was produced under the run name `abl_late_fusion`; it is the seed-42 late-fusion model.

## Reproducing the results

**Statistics and tables only (no GPU):**

```bash
pip install -r requirements.txt
python analysis/reproduce_tables.py
```

This prints the mean ± sd of each fusion variant, all 18 McNemar tests with Holm-adjusted p-values, the stream-diversity measures, the bootstrap confidence intervals and the three-seed vote, and writes the CSV tables to `results/tables/`.

**Training (GPU):**

```bash
cd src
python run_experiments.py --data /path/to/fer2013.csv --only late_fusion_s43
python run_experiments.py --data /path/to/fer2013.csv --only cnn_s42,vgg16_s42,resnet50_s42,effnet_b0_s42,vit_b16_s42
```

Available run names: `fusion_s42/43/44`, `abl_late_fusion` (= late fusion seed 42), `late_fusion_s43/44`, `cnn_s42`, `vgg16_s42`, `resnet50_s42`, `effnet_b0_s42`, `vit_b16_s42`, `abl_no_aug`, `abl_bn_instead_of_dropout`, `abl_eff_random_init`, `abl_vit_random_init`.

Training settings: Adam (lr 1e-4), batch size 32, mixed precision, ReduceLROnPlateau (×0.5, patience 4), early stopping (patience 10, max 50 epochs), and the checkpoint with the lowest validation loss. Each fusion run takes about 85–112 min on one Tesla T4.

## Citation

```bibtex
@article{jamil2026localglobal,
  title   = {Local--Global Fusion of EfficientNet and Vision Transformer for Facial Emotion Recognition:
             Decision-Level versus Feature-Level Integration},
  author  = {Jamil, Aleena and Waqas, Muhammad and Amjad, Adeen and Shahid, Zainab and Jameel, Muhammad and Ali, Salman},
  journal = {Submitted to the Journal of Visual Communication and Image Representation},
  year    = {2026}
}
```

## License

Code: MIT (see `LICENSE`). FER-2013 is subject to its own terms of use.
