# Running the experiments on Kaggle

1. Create a Kaggle notebook, set **Accelerator: GPU T4** and **Internet: on**.
2. Add the FER-2013 data (`fer2013.csv`) as an input, or let `cell1_setup.py` download it.
3. Upload `src/fer_lib.py` and `src/run_experiments.py` to the working directory.
4. Cell 1: paste `cell1_setup.py` (checks the GPU, finds the dataset, verifies its MD5, installs timm).
5. Cell 2: run one group of experiments, for example
   `!python run_experiments.py --data "$DATA" --only late_fusion_s43,late_fusion_s44`
6. Use **Save Version → Save & Run All** so the run continues after you close the browser.
   Finished runs are skipped and unfinished ones resume from `last.pt`, so long jobs can be split
   across several sessions within Kaggle's 12-hour limit.
