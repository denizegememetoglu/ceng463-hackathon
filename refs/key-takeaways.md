# Key takeaways for the hackathon (one page)

Tags: **[E]** = evidence from the cited source (keys refer to `refs.bib`, details and page locations in `README.md`). **[P]** = common practice, not tied to a specific study in this pack. Defend [P] points with reasoning, not with a citation.

## 1. Data collection protocol
- [E] Record several people and several sessions per person. Performance on new subjects is much lower than on already-seen subjects, and per-subject scores vary widely [gholamiangonabadi2020loso, dehghani2019overlapping].
- [E] Phone placement and device model change the signal. Device heterogeneity significantly impairs HAR [stisen2015smart], and position changes which sensor works best [shoaib2014fusion]. Fix and write down placement and orientation (e.g. "right front pocket, screen facing the body") or vary it deliberately and say so.
- [P] Log metadata for every file: subject ID, phone model, placement, activity label, start/stop, session. Store files as `data/raw/<subject>/<label>_<trial>.zip` (the repo-wide convention, see `docs/playbook.md`). Trim a few seconds at the start and end of each recording (time spent pressing start or stop).
- [P] Get informed consent and keep data anonymous (subject IDs, not names). The announcement asks for responsible data collection.

## 2. Sampling rate and filtering
- [E] 50 Hz is the rate used in UCI HAR [anguita2013public] and Shoaib et al., who state it is enough for physical activities [shoaib2014fusion].
- [E] UCI HAR preprocessing: median filter plus 3rd-order Butterworth low-pass at 20 Hz for noise, and a 0.3 Hz Butterworth low-pass to separate gravity from body acceleration [anguita2013public].
- [P] phyphox rates differ between phones. Resample all recordings to one common rate (e.g. 50 Hz by interpolation on the timestamp column) before windowing. Fit any data-dependent step (scaling, imputation) on training folds only.

## 3. Window length and overlap
- [E] Search window lengths roughly in 1-2 s first. That range gave the best speed/accuracy trade-off, and longer windows did not help in general [banos2014window]. UCI HAR used 2.56 s / 50% overlap, chosen so that a window covers a full walking cycle [anguita2013public]. Shoaib used 2 s / 50% [shoaib2014fusion].
- [E] Overlap gives no real gain under subject-independent CV, but it inflates subject-dependent CV, and the inflation grows with overlap [dehghani2019overlapping, dehghani2019subjectcv].
- [P] Treat window length as a hyperparameter chosen inside the training folds, and keep the window long enough to hold at least one cycle of the slowest movement (one repetition, one gesture).

## 4. Feature sets
- [E] Very small time-domain sets (mean; mean+std; mean, std, max, min, mean-crossing rate) are already strong baselines [banos2014window]. A full catalogue (std, MAD, IQR, energy, entropy, SMA, correlation between axes, dominant frequency, band energy, angle with gravity) is listed in Table 3 of [anguita2013public]. Feature domains: time, frequency, symbolic [figo2010preprocessing]. Libraries: [christ2018tsfresh, barandas2020tsfel] (not installed, hand-code a few features instead).
- [E] Use accelerometer and gyroscope and report an ablation. Each sensor wins for different activities, and fusion helps mainly when single sensors are weak [shoaib2014fusion].
- [P] Add the magnitude `sqrt(x^2+y^2+z^2)`, which is robust to phone orientation.

## 5. Model choices
- [E] Always include simple baselines and try several model types [lones2024pitfalls, Sections 3.2 and 5.2]. kNN, decision tree, naive Bayes and nearest centroid are the standard HAR comparison set [banos2014window]. SVM on hand-crafted features reached 96% on UCI HAR [anguita2013public].
- [P] Practical order: majority-class dummy, then logistic regression, then random forest (or LightGBM), all inside a scikit-learn `Pipeline`. Deep models are rarely worth it with minutes of data [lones2024pitfalls, Section 3.5, "Don't assume deep learning will be the best approach"].

## 6. Validation
- [E] **Split by subject (GroupKFold or LeaveOneGroupOut with `groups=subject`), never by random window.** Record-wise CV inflated F1 by about 10% (16-21% with overlapping windows) [dehghani2019overlapping]. In another study, accuracy went from 85.1% (LOSO) to 99.85% (10-fold) for the same CNN [gholamiangonabadi2020loso]. Adjacent windows are not independent [hammerla2015stick]. This is leakage type L3.2 [kapoor2023leakage].
- [E] If there is only one subject, split by recording session or contiguous time block, not by window [hammerla2015stick, lones2024pitfalls, Section 4.8].
- [E] Tune hyperparameters in an inner loop (nested CV, inner `GroupKFold` too). Tuning on the reported folds is optimistic. On data with no real signal, tuned CV error was below 30% for up to 38% of datasets, while true performance was chance level [varma2006bias]. Selection over-fitting can be as large as the differences between algorithms [cawley2010overfitting].
- [E] Fit scalers, feature selection and any augmentation inside the training fold only [kapoor2023leakage, L1.2-L1.3; lones2024pitfalls, Sections 3.6 and 4.2].
- [P] Window the data **after** assigning recordings to folds, and keep a final untouched test subject if time allows [lones2024pitfalls, Section 4.5].

## 7. Metrics
- [E] Do not rely on accuracy alone with imbalanced classes. Report MCC, macro-F1 and the confusion matrix [chicco2020mcc]. F1 is the standard metric in HAR window studies [banos2014window, dehghani2019overlapping]. For rare-event detection, use precision-recall curves rather than ROC alone [saito2015prc].
- [E] For counting tasks, report the error in repetitions (e.g. share of sets within ±1, as RecoFit did) [morris2014recofit]. [P] Report MAE/RMSE for regression and compare against a constant-prediction baseline.

## 8. Comparing models and reporting
- [E] Compare models with paired scores on the same folds. Wilcoxon signed-ranks for two models, Friedman with post-hoc tests for more [demsar2006comparisons]. McNemar for two models on one test set, nested CV or 5x2cv F-test for small data [raschka2018evaluation, Fig. 23]. With about 5 subjects, state that such tests have low power.
- [E] Report mean ± std across folds and per-subject results, not a single best number [gholamiangonabadi2020loso; lones2024pitfalls, Section 6.2]. Do not generalise beyond the people, phones and activities you recorded [lones2024pitfalls, Section 6.3].
- [P] Reproducibility: fixed `random_state`, one notebook that runs top to bottom, raw data plus a README of the protocol, library versions printed at the top. List limitations explicitly (few subjects, same room, same phone positions).

## Two sentences to say in the oral defence
- "We split by subject because windows from the same person, and especially overlapping windows, are correlated. Record-wise CV is known to inflate HAR scores by about 10-16% [dehghani2019overlapping, dehghani2019subjectcv]."
- "All preprocessing and tuning happened inside the training folds (nested, grouped CV), so the reported score never influenced a modelling choice [varma2006bias, cawley2010overfitting]."
