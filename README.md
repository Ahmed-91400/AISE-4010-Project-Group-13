# AISE 4010 Course Project - Group 13
## Deep learning for time series: one-hour-ahead forecasting of Beijing PM2.5

**Final commit:** `TODO - paste the final git commit hash here`

## 1. Problem and data
- **Task:** forecast PM2.5 (ug/m3) one hour ahead from the previous 24 hours of PM2.5 (univariate input, horizon 1 h, lookback 24 h).
- **Protocol:** chronological 60 / 20 / 20 split (train 2010-2012, validation 2013, test 2014); no shuffling across time; imputer and scaler
  fitted on training data only (train + validation for the final refit); only observed targets are scored; same windows, metrics and
  seed (42) for every model; hyperparameters and the finalist are chosen on validation data only.
- **Metrics:** MAE, RMSE, MASE, improvement over the naive baseline (%), parameters, training time, inference time.

### Data
- **Dataset:** Beijing PM2.5 (hourly air-quality and weather records, 2010-01-01 to 2014-12-31, 43,824 rows). Source: UCI "Beijing PM2.5 Data"
  (Liang et al., 2015), CSV copy at https://raw.githubusercontent.com/jbrownlee/Datasets/master/pollution.csv
- **Target:** column `pm2.5` (ug/m3). Only the target is used as input; the weather columns are not used.
- **Placement:** the file is expected at `data/pollution.csv` (relative to the notebook). **The notebook downloads it automatically if it is
  missing.** To place it manually:
  ```
  mkdir -p data
  curl -L -o data/pollution.csv https://raw.githubusercontent.com/jbrownlee/Datasets/master/pollution.csv
  ```
- **Not committed:** the raw file (about 2 MB) is not in this repository. Suggested `.gitignore` entries: `data/pollution.csv`, `__pycache__/`, `.ipynb_checkpoints/`, `*.pyc`.
- **Missing values:** columns are `No, year, month, day, hour, pm2.5, DEWP, TEMP, PRES, cbwd, Iws, Is, Ir`; missing PM2.5 values are written as `NA`
  (about 4.7 % of the hours). They are handled in the notebook (section 4): imputed by forward fill after the split, and never scored as targets.

## 2. Models
Naive baseline (repeat the last hour), MLP, 1D CNN, RNN, LSTM, GRU, TCN (causal dilated residual blocks) and a patch-based Transformer encoder.
Grid-search HPO for every family (Stage 2) and for the Transformer (Stage 3, 8 trials, validation only).

## 3. Results (test year 2014, seed 42, 8,637 scored hours)
| Model | MAE | RMSE | RMSE improvement over naive |
|---|---|---|---|
| Naive | 11.958 | 22.152 | - |
| MLP | 12.326 | 21.666 | 2.2 % |
| **CNN (locked finalist)** | **11.836** | **21.431** | **3.3 %** |
| RNN | 11.669 | 21.265 | 4.0 % |
| LSTM | 11.702 | 21.943 | 0.9 % |
| GRU | 18.205 | 31.407 | -41.8 % |
| TCN | 11.689 | 21.174 | 4.4 % |
| Transformer | 11.878 | 21.931 | 1.0 % |

The CNN was selected on validation data and locked before any Stage 3 test evaluation; the TCN and RNN score lower on the test year but were not
selected. Full table with parameters and timings: Table 7 in the notebook and `artifacts/stage3_final_table.csv`.
Further analysis in the notebook: time/frequency (sections 23), failure regimes (24), empirical error bands (25), robustness (26),
reproducibility and smoke test (27), conclusions and limits (28).

## 4. Repository contents
```
AISE4010_Project_Group13.ipynb   the single executable notebook (Stage 1 sections 1-8, Stage 2 sections 9-16, Stage 3 sections 17-28), with outputs
README.md                        this file
requirements.txt                 pinned dependencies
data/README.md                   pointer to the data section of this README (file required by the project sheet)
artifacts/                       small checkpoints, logs and result tables written by the notebook
    finalist_config.json         Stage 2 locked finalist, preprocessing state
    finalist_refit.keras         locked finalist checkpoint (CNN)
    hpo_trials.csv               Stage 2 HPO trials
    final_test_results.csv       Stage 2 test results
    stage3_lock.json             Stage 3 selection decision, locked before the Stage 3 test evaluation
    stage3_transformer_hpo.csv   Transformer HPO trials (+ stage3_transformer_histories.json)
    stage3_refits.csv, stage3_test_preds.npz, stage3_final_table.csv   final refits and test results
    stage3_*.csv                 analysis tables (error bands, regimes, error energy, robustness)
    models/                      seed-42 refit checkpoints of the seven models
```

## 5. Setup
```
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook AISE4010_Project_Group13.ipynb
```
Tested with Python 3.13, TensorFlow 2.21.0, Keras 3.15.1 on a 2-core CPU (no GPU needed).

## 6. Exact run order
1. Run `AISE4010_Project_Group13.ipynb` **top to bottom** (Kernel -> Restart and Run All). Everything runs in the notebook; there are no helper scripts.
2. Sections 1-8 (Stage 1): data audit, split, exploratory figures, naive baseline, MLP and CNN with grid search, test evaluation.
3. Sections 9-16 (Stage 2): RNN family and TCN, grid-search HPO, finalist selection and locking, test comparison, checkpoint and smoke test.
   Writes `artifacts/hpo_trials.csv`, `finalist_config.json`, `final_test_results.csv`, `finalist_refit.keras`.
4. Sections 17-28 (Stage 3): Transformer, HPO, selection and lock, final test table, analyses, smoke test, conclusions.
   Stage 3 starts with its own setup cell (section 17) and reads the Stage 2 artifacts.
5. **Smoke test** (end of section 27): trains nothing, runs in under a second; reloads the locked finalist, rebuilds the preprocessing from the
   saved state and checks the stored forecasts and tables.

## 7. Expected runtime (2-core CPU)
| Part | From scratch | Repeated run |
|---|---|---|
| Stage 1 (sections 1-8) | about 7 minutes | about 7 minutes |
| Stage 2 (sections 9-16) | about 35 minutes | about 35 minutes |
| Stage 3 (sections 17-28) | about 30 minutes (Transformer HPO about 16, seven refits about 10) | under 1 minute (results logged in `artifacts/`) |

The Stage 3 Transformer HPO and the seven final refits are logged in `artifacts/stage3_*` and `artifacts/models/`, so an interrupted or repeated run
resumes from the logs. Delete those files to retrain from scratch. Numbers can differ slightly between machines (floating-point and thread order).

## 8. Reproducibility notes
- Seed 42 for every training run; perturbation tests use seed 7. The seeds are set in the notebook (`SEED = 42`).
- All paths are relative. No credentials, tokens or private data are used.
- The Stage 2 test numbers were shown at the Lab 9 demo, so the 2014 test year was not unseen at Stage 3; no Stage 3 decision uses a test number
  (stated in section 19 of the notebook).

## 9. Not included
- No hardware (Jetson) deployment and no bonus claim.
- No fairness analysis (optional in the project sheet).

## 10. Group contributions
See the contribution log at the end of the notebook and the git history.

## 11. References
UCI Beijing PM2.5 Data (Liang et al., 2015); TensorFlow / Keras; scikit-learn; SciPy; course Assignments 2 and 3 and Lecture 7 (STFT, TCN, Transformer).
