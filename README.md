# AISE 4010 Course Project - Group 13
## One-hour-ahead forecasting of Beijing PM2.5 with deep learning

## 1. Problem
Forecast PM2.5 (ug/m3) one hour ahead from the previous 24 hours of PM2.5 (univariate input, horizon 1 h, lookback 24 h).
The data are split chronologically 60 / 20 / 20 (train 2010-2012, validation 2013, test 2014); imputer and scaler are fitted on training data
only; hyperparameters and the final model are chosen on validation data only. Models: naive baseline, MLP, 1D CNN, RNN, LSTM, GRU, TCN and a
Transformer, compared under the same split, windows, metrics and seed (42).

## 2. Dataset and data placement
- **Source:** Beijing PM2.5 (UCI "Beijing PM2.5 Data", Liang et al., 2015; hourly, 2010-01-01 to 2014-12-31, 43,824 rows), CSV copy at
  https://raw.githubusercontent.com/jbrownlee/Datasets/master/pollution.csv
- **Target:** column `pm2.5` (ug/m3). Only the target is used as input. About 4.7 % of the hours are missing (`NA`); the notebook handles them (section 4).
- **Placement:** the file is expected at `data/pollution.csv`, relative to the notebook. **The notebook downloads it automatically if it is missing.**
  To place it manually:
  ```
  mkdir -p data
  curl -L -o data/pollution.csv https://raw.githubusercontent.com/jbrownlee/Datasets/master/pollution.csv
  ```
- The raw file (about 2 MB) is not committed to the repository.

## 3. Setup
```
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook AISE4010_Project_Group13.ipynb
```
Tested with Python 3.13, TensorFlow 2.21.0 and Keras 3.15.1 on a 2-core CPU (no GPU needed).

## 4. Exact run order
Run `AISE4010_Project_Group13.ipynb` **top to bottom** (Kernel -> Restart and Run All). All code is in the notebook.
1. Sections 1-8 (Stage 1): data audit, chronological split, exploratory figures, naive baseline, MLP and CNN with grid search, test evaluation.
2. Sections 9-16 (Stage 2): RNN, LSTM, GRU and TCN, grid-search HPO, finalist selection and locking, test comparison, checkpoint, smoke test.
   Writes `artifacts/hpo_trials.csv`, `finalist_config.json`, `final_test_results.csv` and `finalist_refit.keras`.
3. Sections 17-28 (Stage 3): Transformer and its HPO, final selection and lock, final test table, time/frequency analysis, failure regimes,
   error bands, robustness, reproducibility cells and smoke test, conclusions. This part starts with its own setup cell and reads the Stage 2 artifacts.
4. The smoke test at the end of section 27 trains nothing and runs in under a second.

## 5. Expected runtime (estimate)
| Part | From scratch | Repeated run |
|---|---|---|
| Stage 1 (sections 1-8) | about 7 minutes | about 7 minutes |
| Stage 2 (sections 9-16) | about 35 minutes | about 35 minutes |
| Stage 3 (sections 17-28) | about 30 minutes | under 1 minute |

The Stage 3 Transformer search and the final refits are logged in `artifacts/stage3_*` and `artifacts/models/`, so a repeated run reuses them.
Delete those files to retrain from scratch.

**Final commit:** 3b3fec5 (notebook, requirements and data/README.md; the rtifacts/ folder is created when the notebook runs). The only later commit adds this line.
