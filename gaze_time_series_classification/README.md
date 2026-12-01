# MS vs HC from raw gaze — time-series classification

Tests whether raw gaze, with no gazeNET labels and no engineered features, separates MS from HC. It uses standard time-series classifiers and participant-level validation. Nothing in the existing pipeline is changed: this folder only imports existing modules.

## Environment

Run it in the **`gaze_tsc`** conda env, a clone of `gaze` with aeon 1.6 and TensorFlow 2.17.1 added. The clone was needed because installing aeon into `gaze` would change packages the main pipeline uses (scikit-learn, scipy, numpy).

```
conda activate gaze_tsc
cd "<repo>"
python -m gaze_time_series_classification.run --dry-run   # 10 participants, check it runs
python -m gaze_time_series_classification.run             # full run (hours; see run_log.txt)
python -m gaze_time_series_classification.run --skip-inception
python -m gaze_time_series_classification.run --method model_based --date 11_11_26   # pick the Stage 1 run
```

**From the full pipeline.** `run_full_pipeline.py` runs this as its last stage, on the same Stage 1 run as the rest of the pipeline. It launches it with the `gaze_tsc` python (`config.TSC_PYTHON`; override with the `GAZE_TSC_PYTHON` env var) and streams its output into the pipeline log. The pipeline runs MiniRocket and the baselines only (`--skip-inception`, decision 2026-12-01); InceptionTime is run separately with the commands above. `python run_full_pipeline.py model_based --skip-tsc` leaves it out.

**Local files.** The window cache, fold checkpoints and log are kept in this folder (`_cache_*`, `_checkpoints_*`, `_logs_*`, git-ignored), named by method and Stage 1 date. A rerun after a crash or a share drop resumes from the finished folds.

## Outputs

Outputs go to `<Noam_M>/12_11_26/analysis_results/gaze_time_series_classification/`; a dry run writes to its own `dry_run/` subfolder.

| File | What |
|---|---|
| `results_table.csv` | model/baseline × participant-level AUC, bootstrap 95% CI, AUC mean ± SD over CV repeats, permutation p |
| `incremental_value_vs_SDMT.csv` | LRT (SDMT vs SDMT + gaze score) and DeLong test between the two AUCs |
| `roc_all_models.png` | ROC curves of all models and baselines overlaid |
| `oof_participant_predictions.csv` | out-of-fold score per participant and model, plus covariates and window counts |
| `window_counts_per_participant.csv`, `window_counts_per_group.csv` | windows kept |
| `minirocket_chosen_alpha.csv`, `null_aucs_*.npy`, `run_settings.json`, `run_log.txt` | details |
| `README_results.md` | written after the full run |

## Method

**Data.** The source is Stage 1 `SDMT_annotated_gaze_11_11_26_model`: 132 participants (60 HC, 72 MS), 600 Hz. Only `t`, `eye_horizontal` and `eye_vertical` are used. The *missing* channel is Stage 1's `panel_<p>_interpolated_samples.csv`, which marks the samples that were missing in the raw recording (NaN, off-screen or outlier) and were filled in by linear interpolation.

**Signal.**
- **Velocity:** x and y velocity come from a Savitzky–Golay derivative (2nd order, 13 samples ≈ 20 ms; Nyström & Holmqvist, 2010), set to 0 on missing samples.
- **Downsampling:** to 300 Hz, keeping every 2nd sample. A downsampled sample counts as missing if either source sample was.
- **Windows:** non-overlapping 2 s windows (600 samples × 3 channels: vx, vy, missing). Windows with more than 20% missing samples are dropped.
- **Standardization:** the velocity channels are z-scored with training-fold statistics, pooled over all training windows; never within a participant.

**Participants weigh equally.** In the ridge, every window gets weight 1/(that participant's number of windows). In InceptionTime, every participant contributes the same number of training windows (up to 40). A participant's prediction is the mean over their windows.

**Models.**
- **MiniRocket** (aeon; Dempster, Schmidt & Webb, 2021), followed by the standard MiniRocket head: ridge classification on ±1 targets over the alpha grid 1e-3 to 1e5 (MiniRocket's standard 1e-3–1e3, widened because the optimum reached its top).
  - The ridge is fitted in closed form, with the same objective as scikit-learn's `RidgeClassifier` with `sample_weight`; the dry run checks they match numerically.
  - Why closed form: refitting `RidgeClassifierCV` for every alpha, inner fold and permutation would take weeks.
  - Memory: each inner block's Gram matrix is stored in float32 and every training matrix is built and factorized in one reused float64 buffer (about 3 GB peak at 10k features, for an 8 GB machine). The features are centered on the training mean; with an unpenalized intercept the model is unchanged, and the float32 sums stay accurate.
  - The participant score is the mean ridge decision value; it is ranked, not a probability.
- **InceptionTime** (aeon network, default architecture; Ismail Fawaz et al., 2020): an ensemble of 5, each member trained with early stopping on 20% held-out *participants*. The score is the mean P(MS).
  - It is run for **1 outer repeat** (5 folds × 5 networks; `INCEPTION_REPEATS`), not 10: on this CPU-only machine 10 repeats would be 250 network fits, i.e. days. It also has **no permutation p-value**, since refitting it 1,000 times is not feasible. Its AUC is compared with MiniRocket's repeat-0 AUC on the same splits.

**Validation.**
- **Outer CV:** 5-fold, stratified by group, repeated 10 times. All of a participant's windows stay in one fold.
- **Tuning:** an inner 3-fold CV chooses the ridge alpha.
- **Metrics:** participant-level AUC on scores averaged over the repeats, with a stratified bootstrap 95% CI (2,000 resamples). Following Varoquaux (2018), the spread over repeats is also reported.
- **Permutation null:** 1,000 permutations, shuffling labels across participants and refitting the whole model (inner tuning included) on the first repeat's splits.

**Baselines**, all logistic regression on the same splits:
- (a) mean SDMT score
- (b) missing-data rate, computed from the masks (the fraction of all samples that were missing)
- (c) age + sex, from `df_clean_behavioral_summary_20261110_183415.xlsx`

**Incremental value.** Nested logistic models, SDMT vs SDMT + the gaze model's out-of-fold score: a likelihood-ratio test (df = 1), and DeLong's test between the two models' AUCs (in-sample; the LRT is the formal test).

## References
- Dempster, A., Schmidt, D. F., & Webb, G. I. (2021). MiniRocket: A very fast (almost) deterministic transform for time series classification. *KDD '21*.
- Ismail Fawaz, H., et al. (2020). InceptionTime: Finding AlexNet for time series classification. *Data Mining and Knowledge Discovery*, 34, 1936–1962.
- Varoquaux, G. (2018). Cross-validation failure: Small sample sizes lead to large error bars. *NeuroImage*, 180, 68–77.
- Nyström, M., & Holmqvist, K. (2010). An adaptive algorithm for fixation, saccade, and glissade detection in eyetracking data. *Behavior Research Methods*, 42(1), 188–204.
- Ojala, M., & Garriga, G. C. (2010). Permutation tests for studying classifier performance. *JMLR*, 11, 1833–1863.
- DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated ROC curves. *Biometrics*, 44, 837–845.
