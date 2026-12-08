# Local–Global Fusion of EfficientNet and Vision Transformer for Facial Emotion Recognition

Code, results and analysis for the paper

> **Local–Global Fusion of EfficientNet and Vision Transformer for Facial Emotion Recognition: Decision-Level versus Feature-Level Integration**
> Aleena Jamil, Muhammad Waqas, Adeen Amjad, Zainab Shahid, Muhammad Jameel, Salman Ali.
> Department of Computer Science, University of Sahiwal, Pakistan. *Submitted to the Journal of Visual Communication and Image Representation.*

![Architecture](figures/fig_architecture.png)

## Summary

We pair an ImageNet-pre-trained **EfficientNet-B0** (local stream) with a **ViT-B/16** (global stream) and compare two ways of combining them under one matched protocol on FER-2013:

* **Feature-level fusion:** 1280-d + 768-d embeddings are concatenated and classified by one head.
* **Decision-level (late) fusion, proposed:** each stream has its own head and loss (`CE_E + CE_V`), and the two softmax outputs are averaged at inference.

The two streams disagree on 28.2% of test images, and an oracle combining them would reach 77.6%. Late fusion exploits this complementarity better than feature concatenation.

| Model (FER-2013 PrivateTest) | Accuracy (%) | Macro-F1 (%) | Cohen's κ |
|---|---|---|---|
| CNN (from scratch) | 68.10 | 65.60 | 0.614 |
| VGG16 | 67.37 | 63.28 | 0.605 |
| ResNet50 | 68.49 | 63.77 | 0.618 |
| EfficientNet-B0 | 67.51 | 62.00 | 0.607 |
| ViT-B/16 | 66.98 | 64.85 | 0.601 |
| Feature-level fusion (3 seeds) | 68.60 ± 1.23 | 64.10 ± 2.35 | 0.620 |
| **Late fusion (3 seeds)** | **69.47 ± 0.91** | **67.88 ± 1.69** | **0.630** |

Late fusion raises the mean F1 of the rare *Disgust* class from 46.8% to 70.0%. Significance is tested with exact McNemar tests and Holm correction (`results/tables/mcnemar_holm.csv`).

## Dataset

FER-2013 (Goodfellow et al., 2013): 35,887 grey-scale 48×48 faces, 7 classes.

* Official source: [Kaggle – Challenges in Representation Learning: Facial Expression Recognition Challenge](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data) (`fer2013.csv`)
* We use the **official split**: `Training` (28,709) for training, `PublicTest` (3,589) for validation and model selection, and `PrivateTest` (3,589) for the final test only.
* `kaggle/cell1_setup.py` checks the file's MD5 (`f8428a1edbd21e88f42c73edd2a14f95`) to confirm that it is the original release.

The dataset is not redistributed here; please download it from the official page and accept its terms.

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
