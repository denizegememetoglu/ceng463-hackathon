# Oral defence: likely questions and model answers

Any member may be asked any of these ([hackathon-brief.md](hackathon-brief.md#bonus-points)). Answers assume the most likely setup: phyphox sensor data, windowed features, a classifier, group-wise CV by subject. Replace bracketed parts with your actual numbers and choices. Never quote a number you did not compute; "we did not test that, we would do X" is a good answer. Background: [ml-cheatsheet.md](ml-cheatsheet.md), [phyphox-guide.md](phyphox-guide.md).

How to practise: at the T+150 sync each member answers three questions from a section they did not own.

Sections: [A Problem](#a-problem-understanding) · [B Data and collection](#b-data-understanding-and-collection) · [C Preprocessing and signal processing](#c-preprocessing-and-signal-processing) · [D Features](#d-features) · [E Models](#e-methodological-soundness-models) · [F Validation](#f-model-evaluation-validation) · [G Metrics and results](#g-model-evaluation-metrics-and-results) · [H Critical thinking](#h-critical-thinking-limitations-and-generalisation) · [I Implementation and reproducibility](#i-technical-implementation-and-reproducibility) · [J Collaboration, AI use, communication](#j-collaboration-ai-use-communication) · [K Unsupervised and tabular variants](#k-if-the-task-is-unsupervised-or-tabular)

## A. Problem understanding

**A1. What exactly is your ML task?**
A [multiclass classification] task: given a [2 s] window of phone sensor data, predict the [activity]. The input is a feature vector computed from the window, the output is one of [k] labels, and the unit of prediction is the window. We chose this formulation because [the task asks for activity recognition from short segments].

**A2. Why classification and not regression (or vice versa)?**
The target is [a discrete set of activities with no order], so classification fits. If the target were a quantity such as a repetition count or speed, regression (or detection plus counting) would be appropriate, and the metric would change to MAE/RMSE.

**A3. What is one sample, and why is that the right unit?**
One sample is one window of [N s] from one recording. A single sensor reading carries too little information, while a whole recording gives too few samples; windows give many samples that each contain at least one movement cycle. Windows from the same recording are not independent, which is why we split by group.

**A4. What would a useful model look like in practice?**
It would recognise [activities] for a new person carrying a phone in [the same placement], in near real time (one prediction per window). Our evaluation simulates exactly that case by testing on subjects not seen in training.

**A5. What assumptions does your formulation make?**
Labels are constant within a recording, the phone placement is fixed, the activities are performed naturally, and future users resemble our subjects. We state each of these as a limitation.

**A6. What is your success criterion?**
Clearly beating the Dummy baseline on [macro-F1] under subject-wise CV, with an honest error analysis. The announcement values a sound method over a high score, so the criterion is methodological, not a fixed number.

## B. Data understanding and collection

**B1. How did you collect the data?**
[5] subjects × [k] activities × [2] trials, phyphox "[Acceleration with g / simple experiment with accelerometer + gyroscope]", phone in [right front pocket, screen facing the body], timed run with [3 s] delay and [30 s] duration. Each recording was saved as `data/raw/<subject>/<label>_<trial>.zip` and logged in a metadata sheet.

**B2. Why these sensors?**
The accelerometer captures body movement and, with gravity, posture; the gyroscope captures rotation, which helps separate activities with similar acceleration (e.g. stairs vs walking). We did not use GPS, audio or camera because they add privacy risk and are not needed for the task.

**B3. What is the difference between acceleration with g and without g?**
"With g" is the raw accelerometer: it includes the gravity vector, so a resting phone reads about 9.81 m/s² on the axis pointing up. "Without g" (linear acceleration) is produced by the phone's sensor fusion, which subtracts an estimate of gravity, so a resting phone reads about 0. With g keeps posture information (useful for sit/stand/lie), without g isolates motion.

**B4. Which did you use and why?**
[With g], because [posture matters for our classes] and it is the raw signal without fusion artefacts. We can still separate gravity with a low-pass filter (below about 0.3 Hz) if we want both components.

**B5. What sampling rate did you get?**
Our phones delivered about [X-Y Hz], measured as 1/median time step. phyphox timestamps are irregular and rates differ between phones, so we resampled everything to [50 Hz] on a uniform grid.

**B6. How balanced is the dataset?**
[Show `pd.crosstab(subject, label)`.] Each subject recorded every activity [twice], so classes are [roughly balanced] at recording level; window counts differ slightly because of trimming. We still report macro-F1 so that every class counts equally.

**B7. What are the main limitations of your dataset?**
Few subjects ([5], all students), one phone placement, controlled indoor conditions, short recordings, and [different phone models]. The model may not transfer to other people, placements or devices, and our estimates have high variance.

**B8. Did you find data quality problems?**
[Recording s02/jump_1 stopped early; s04 used a phone without a gyroscope; edges contain handling.] We trimmed [2 s] from both ends, logged and [excluded / kept] problem recordings by a rule decided before looking at model results.

**B9. How did you handle consent and privacy?**
Subjects agreed verbally, are identified only by pseudonyms (s01-s05), and we recorded no location, audio or images. We did not paste raw personal data into external AI tools.

**B10. Why did several subjects matter for your design?**
With one subject we could only test on the same person, which measures memorisation of that person's movement. Several subjects allow leave-one-subject-out validation, which estimates performance on a new person.

## C. Preprocessing and signal processing

**C1. Why did you trim the recordings?**
The first and last seconds contain pressing the button, putting the phone in the pocket and stopping, which belong to no class. Trimming [2 s] per side removes these transitions; the value is one constant in the code.

**C2. Why resample?**
Different phones sample at different, irregular rates. Interpolating onto a uniform [50 Hz] grid makes windows contain the same number of samples and makes frequency features comparable across phones.

**C3. What does Nyquist mean for your choice of rate?**
A signal sampled at fs can represent frequencies only up to fs/2 (the Nyquist frequency). Voluntary human movement has most of its energy below about 15-20 Hz, so 50 Hz (Nyquist 25 Hz) keeps the relevant content. Content above 25 Hz in the native 100-500 Hz signal would alias, that is, fold back into the 0-25 Hz band. Our loader (`hackkit.io.load_recordings`) prevents this by default: a sensor whose median native rate is above 1.2 × 50 Hz is first interpolated onto a uniform grid at its own rate, low-passed with a zero-phase 4th-order Butterworth filter at 0.4 × 50 = 20 Hz, and only then interpolated onto the 50 Hz grid; sensors already close to 50 Hz are only interpolated. In our smoke test a 40 Hz tone sampled at 200 Hz leaves a 10 Hz alias of amplitude 1.0 without the filter and 0.002 with it, while a 5 Hz tone passes unchanged. (`antialias_filter=False` switches it off.)

**C4. Why this filter?**
A [4th-order Butterworth low-pass at 20 Hz] removes high-frequency noise while keeping movement frequencies; Butterworth has a maximally flat passband (no ripple). We applied it forward and backward (`hackkit.signal.butter_filter` uses `scipy.signal.sosfiltfilt`, a numerically stabler form of `filtfilt`), which gives zero phase shift and doubles the effective order, within each recording only.

**C5. Is `filtfilt` a leakage problem?**
It uses samples on both sides of each point, so it is not causal; that is fine for offline analysis within one recording because recordings never cross train and test. For a real-time system we would use a causal filter (`lfilter`) and evaluate with it.

**C6. Why this window length?**
[2.56 s, the hackkit default] covers about two gait cycles of the slowest periodic activity (walking cadence is roughly 1.6-2 steps per second, and one gait cycle is two steps, about 1-1.2 s) while giving enough windows per recording. Banos et al. (2014) found short windows of about 1-2 s sufficient for many activities; longer windows add latency and reduce the number of samples. [If tested: we compared 1, 2, 4 s under the same CV and 2 s was best within noise.]

**C7. Why this overlap?**
[50%] overlap doubles the number of windows and reduces the chance of cutting every movement at a bad position. It also makes neighbouring windows highly correlated, which is harmless only if they stay on the same side of every split.

**C8. How did you prevent leakage from overlapping windows?**
Every window carries its recording and subject ID, and CV splits by subject (`GroupKFold` / `LeaveOneGroupOut`), so all windows of a recording are in the same fold. A random split would put half-shared windows in train and test and inflate the score (Dehghani et al. 2019 in our refs show this effect).

**C9. Did you scale features? Where?**
Yes, with `StandardScaler` inside the `Pipeline`, so in each fold it is fitted on the training windows only. Scaling matters for [logistic regression / SVM / kNN]; tree models do not need it.

**C10. How did you handle missing values?**
phyphox pads shorter columns of a data set with the text `NaN`. The loader drops rows without a time stamp and skips NaN values column by column when it interpolates onto the uniform grid; sparse sensors that only report changes (light, proximity, GPS below 1 Hz) are held at their last value, and empty tables are skipped with a warning. Any remaining missing feature values are imputed by `SimpleImputer(strategy="median")`, the first step of every hackkit pipeline, so the median is learned on the training folds only.

**C11. How did you handle outliers?**
We inspected plots and found [spikes from phone knocks]. We did not delete windows by label-dependent rules; robust features (median, IQR) and tree models limit their effect. Deletions, if any, followed a rule fixed in advance and are reported.

## D. Features

**D1. Which features did you use and why?**
Per axis and magnitude: mean, std, min, max, RMS, IQR (intensity), skewness and kurtosis (shape), zero/mean-crossing rate and dominant frequency (rhythm), spectral energy in bands, axis correlations (coordination). Each has a physical meaning, so we can explain what separates the classes.

**D2. What is the magnitude feature and why use it?**
Magnitude = √(x² + y² + z²). It does not depend on how the phone is rotated, so it is robust to orientation changes in the pocket. Per-axis features carry orientation information that helps when placement is fixed but hurts when it varies.

**D3. How does your model cope with phone orientation?**
We fixed the orientation in the protocol and added orientation-invariant magnitude features. With more time we would test robustness by evaluating on recordings with a different orientation, or project onto the gravity direction (vertical vs horizontal components).

**D4. Why frequency-domain features?**
Periodic activities (walking, running, jumping) differ in rhythm, which shows as a dominant frequency and band energy in the spectrum. The magnitude spectrum hardly depends on where in the window a step happens to fall, whereas time-domain features such as the position of the maximum do.

**D5. Did you do feature selection? Was it leak-free?**
[No, all ~N features are used; with N small relative to samples and regularised/tree models this is fine.] If we selected, it was `SelectKBest` or `SelectFromModel` inside the pipeline, so selection was redone in every training fold.

**D6. Which features are most important?**
Permutation importance on the held-out folds shows [magnitude std and dominant frequency] matter most. That fits physics: [intensity and rhythm separate dynamic activities]. Correlated features share importance, so a low score does not prove a feature is useless.

**D7. Why not deep learning on raw signals?**
With [5] subjects and a 3-hour limit, a CNN/LSTM would likely overfit and is hard to validate well, and it is not in the required stack. Hand-crafted features with classical models are fast, interpretable and a strong baseline for this data size.

## E. Methodological soundness: models

**E1. What is your baseline and why?**
`DummyClassifier(strategy="most_frequent")` [and `"stratified"`], evaluated with the same CV and metric. It shows the score achievable without learning anything, so any claim of improvement is relative to it. For k balanced classes the majority baseline has accuracy 1/k and macro-F1 2/(k(k+1)) (the one predicted class has precision 1/k and recall 1, the others score 0): for k = 5 that is 0.20 accuracy and 0.067 macro-F1.

**E2. Why did you choose [random forest]?**
It handles non-linear interactions between features, needs no scaling, is robust to outliers and irrelevant features, and works well on small tabular feature sets. It was [the best under group-wise CV], and the gap to [logistic regression] was [larger / not larger] than the fold-to-fold spread.

**E3. Explain how a random forest works.**
It trains many decision trees, each on a bootstrap sample of the training data, and at each split considers only a random subset of features. Averaging (voting) many decorrelated trees reduces variance compared with one deep tree.

**E4. Explain gradient boosting.**
Trees are added sequentially; each new shallow tree fits the negative gradient of the loss (for squared loss, the residuals) of the current ensemble, scaled by a learning rate. This reduces bias step by step; learning rate, tree depth and number of iterations control overfitting.

**E5. Explain logistic regression and its regularisation.**
It models class probabilities with a linear function passed through the logistic (softmax for multiclass) function and minimises log loss plus a penalty. In scikit-learn 1.10 the strength is `alpha` (= 1/C of older versions): larger alpha, stronger shrinkage; `l1_ratio` switches between L2 and L1.

**E6. Explain SVM and what C and gamma do.**
An SVM finds the maximum-margin boundary; the RBF kernel makes it non-linear. C trades margin width against training errors (small C = stronger regularisation), gamma sets how local each support vector's influence is (large gamma = wiggly boundary, overfitting risk). Features must be scaled.

**E7. Explain kNN and its weaknesses here.**
It predicts the majority label of the k nearest training windows. It needs scaling, is sensitive to irrelevant features, and with overlapping windows a random split makes the nearest neighbour almost a copy of the test window, which is why group-wise CV is critical.

**E8. Was the comparison between models fair?**
All models used the same features, the same CV object with the same folds and seed, the same metric, and [the same tuning budget: a randomized search of 20 candidates each / defaults for all]. We report mean ± std over identical folds.

**E9. How did you tune hyperparameters?**
[A small grid search with an inner group-wise CV (`hackkit.evaluate.nested_cv`: `GridSearchCV` with `StratifiedGroupKFold`, 3 inner folds, grids from `hackkit.models.get_param_grids`)] on the training folds only, optimising macro-F1. The tuned model was evaluated in the outer loop (nested CV), because the best inner score is optimistically biased.

**E10. When did you stop tuning?**
When improvements became smaller than the standard deviation across folds, or at our fixed time box. Further tuning would mostly fit noise in [5] folds.

**E11. Did you handle class imbalance?**
[Classes were balanced by design.] If not: stratified group folds, `class_weight="balanced"`, and macro-F1/balanced accuracy. We did not oversample before splitting, as copies would leak into test folds.

**E12. Why not an ensemble/stacking?**
[It did not beat the single model by more than the fold spread, and adds complexity.] Stacking's internal CV must also respect groups, which adds risk under time pressure.

## F. Model evaluation: validation

**F1. Why group-wise CV by subject?**
Windows from one person share that person's movement style, and windows from one recording overlap. Random splits would test on near-copies of training data and measure memorisation. Splitting by subject measures generalisation to new people, which is the realistic use case.

**F2. Why LeaveOneGroupOut rather than GroupKFold (or the reverse)?**
With [5] subjects, LOSO gives five folds, each testing on one unseen person, and per-subject scores we can inspect. `GroupKFold(n_splits=5)` on 5 subjects produces the same folds; with many subjects, GroupKFold with fewer folds is cheaper and each test fold holds several people. hackkit's default is `StratifiedGroupKFold`, which also tries to keep the class proportions similar in every fold, and falls back to LOSO when there are fewer subjects than folds. Either way no subject is in both train and test.

**F3. Why not a simple train/test split?**
With so few subjects, one split's score depends heavily on which person ends up in test. CV uses every subject once as test and gives a spread, which is a more reliable estimate.

**F4. Did you have a separate test set?**
[No: we used nested group CV, because holding out a subject would leave too little data.] / [Yes: subject sX was held out from the start and evaluated once at the end.] In both cases the reported number never influenced model choice.

**F5. What would random K-fold have given?**
[We ran it as a diagnostic: about X, much higher than group CV.] The gap is the leakage from overlapping windows and subject identity. We report the group-wise number. (Notebook 03_leakage_demo_uci_har shows the same effect on UCI HAR.)

**F6. Where exactly is the preprocessing fitted?**
Everything fitted (imputer, scaler, selector, PCA, model) is a step of one `Pipeline` passed to `cross_validate`, so each fold refits it on training data. Windowing and fixed filters have no learned parameters and are applied per recording, so they cannot leak across splits.

**F7. What is nested cross-validation and did you need it?**
An outer CV estimates performance and an inner CV inside each outer training set does model selection. It is needed when you report a tuned model's performance; otherwise the tuning score is optimistic. [We used it / we tuned little and say so.]

**F8. How do you pass groups to the inner search?**
In scikit-learn 1.10 `cross_validate(groups=...)` only reaches the outer splitter; we either enabled metadata routing and passed `params={"groups": g}`, or wrote the outer loop manually and called `search.fit(X_tr, y_tr, groups=g_tr)`.

**F9. How variable are your results across folds?**
Macro-F1 ranges from [a] to [b] across subjects (std [s]). Subject [sX] is hardest, probably because [different gait / phone / slipped placement]. The variance tells us how much a single number can be trusted.

## G. Model evaluation: metrics and results

**G1. Why macro-F1 rather than accuracy?**
Macro-F1 averages F1 over classes with equal weight, so poor performance on a small or hard class cannot hide behind large easy classes. Accuracy can look good while a class is never predicted. We report accuracy too, alongside the confusion matrix.

**G2. What do precision and recall mean for one of your classes?**
For [jump], precision is the fraction of windows predicted "jump" that really are jumps; recall is the fraction of real jump windows we detected. F1 is their harmonic mean, low if either is low.

**G3. What is the difference between macro, weighted and micro averaging?**
Macro: plain mean over classes. Weighted: mean weighted by class support, dominated by frequent classes. Micro: pools all TP/FP/FN; for single-label multiclass it equals accuracy.

**G4. What does your confusion matrix reveal?**
[Walking and stairs are confused; sitting and standing are confused.] Physically, [stairs and walking have similar rhythm; sit and stand are both static and differ only by thigh orientation]. This suggests [barometer or gravity-direction features] as improvements.

**G5. Is your improvement over the baseline meaningful?**
The model's macro-F1 is [0.85 ± 0.06] vs [0.07] for the Dummy on the same folds, and it is better in every fold, so the gain is far beyond the fold spread. A permutation test (`permutation_test_score`) can confirm it is above chance.

**G6. Is the difference between your two best models meaningful?**
[RF 0.85 ± 0.06 vs HGB 0.84 ± 0.07]: the difference is smaller than the fold-to-fold spread, so we do not claim one is better. We chose [RF] for [simplicity and speed]. With only [5] paired fold scores a statistical test has little power, and fold scores are not independent.

**G7. Why not ROC-AUC?**
ROC-AUC measures ranking quality for binary problems; for multiclass it needs one-vs-rest averaging and probabilities, and under heavy imbalance it can look optimistic, where PR-AUC is more informative. For a balanced multiclass decision task, macro-F1 plus the confusion matrix is more interpretable.

**G8. What is MCC and when would you use it?**
Matthews correlation coefficient correlates predictions with truth using all four confusion-matrix cells, ranges from −1 to 1 with 0 = chance, and stays informative under imbalance. It is a good single-number summary for binary problems and has a multiclass version.

**G9. Are your probabilities calibrated?**
[We did not check; we use only hard predictions.] If probabilities mattered, we would check with a reliability curve (`CalibrationDisplay`) and log loss, and calibrate with `CalibratedClassifierCV` inside CV.

**G10. What do your learning curves show?**
[The validation score still rises with more training subjects], so more people would help more than tuning. If both curves had plateaued low, we would need better features or a more flexible model.

**G11. Is your model over- or underfitting?**
Training macro-F1 is [0.99] and validation [0.85]: there is a gap, typical for random forests, but validation is stable across folds. A gap alone is not a problem; what matters is the validation score and its variance. Regularising (e.g. `min_samples_leaf`) [did / did not] improve validation.

## H. Critical thinking, limitations and generalisation

**H1. Will this generalise to new people?**
Our subject-wise CV estimates exactly that, but only for people similar to our [5] subjects (age, fitness, way of moving). Generalising to elderly people or patients would need data from them.

**H2. Will it generalise to other phones?**
Partly: different phones have different rates, noise and axis calibration. We resampled and used magnitude features, but [all/most data came from N phone models]. A proper test would hold out a phone model (group by phone).

**H3. Will it generalise to another phone placement?**
Probably not well: pocket, hand and bag produce very different signals, and we trained on one placement. We would collect several placements and test leave-one-placement-out, or train placement-specific models.

**H4. What are the main sources of error?**
[Similar activities (walk/stairs), transitions inside windows, subject-specific style, one subject's phone slipped.] The confusion matrix and per-subject scores point to these.

**H5. What could be confounded in your data?**
If an activity was always recorded in one place, at one time, or by one phone, the model could learn that condition instead of the activity. We [balanced phones and order across activities / note this as a limitation].

**H6. Which conclusions are not supported by your results?**
We cannot claim real-world performance, performance for other populations or placements, or that [RF] is better than [HGB]. We can claim that, under our protocol, the model recognises [activities] for an unseen subject well above chance.

**H7. What would you do with more time?**
More subjects and placements, a held-out test subject evaluated once, orientation-invariant features (vertical/horizontal decomposition), a window-length study, and a real-time causal pipeline. Then compare models with a proper statistical test.

**H8. What failed and why?**
[Gyroscope features did not help / PCA reduced performance.] Likely because [information was already in acceleration features / PCA mixed physically meaningful features]. Negative results are reported, not hidden.

**H9. What would change if the classes were very imbalanced?**
Accuracy would become misleading, so we would use macro-F1, balanced accuracy or PR-AUC per class, stratified group folds and `class_weight="balanced"`, and look at per-class recall.

**H10. Could your high score be due to leakage?**
We checked the standard sources: no subject or recording appears in both train and test (asserted in code), all fitted steps are inside the pipeline, no identifier columns are features, and tuning used inner folds only. The gap between random and group CV shows we chose the honest number.

## I. Technical implementation and reproducibility

**I1. Walk us through your code.**
Load recordings (`hackkit.io.load_recordings`) → trim, resample, filter (`hackkit.signal`) → sliding windows with subject/recording IDs → features (`hackkit.features`) → `Pipeline` (scaler + model) → group-wise CV with Dummy baseline (`hackkit.evaluate.compare_models`) → confusion matrix and importance. [Owner points to the cells.]

**I2. Can someone else reproduce your numbers?**
Yes: the notebook runs top to bottom from raw files with "Restart and run all", seeds are fixed (`random_state`), file order is sorted, versions are printed, and parameters are constants at the top. The raw data and metadata sheet are in `data/raw/`.

**I3. Why a Pipeline?**
It bundles preprocessing and model so that CV refits everything on each training fold, which prevents leakage, and it makes tuning parameters of any step possible with `step__param` names.

**I4. Explain this specific line [e.g. `GroupKFold(n_splits=5)`].**
[Answer concretely: what it does, why that argument, what would break without it.] Every member should be able to do this for every cell; that is checked at our sync points.

**I5. How did you verify the windowing is correct?**
We checked on a toy signal that window count = floor((n − w)/step) + 1, that no window crosses two recordings, and that each window's label and group match its recording.

**I6. How long does training take, and does it matter?**
[Seconds on a laptop.] It matters for real-time use and for how many experiments we could run in 3 hours; it does not change the scientific conclusions.

**I7. What random effects remain?**
Model randomness (forest bootstrap) and fold assignment. We fixed seeds; with more time we would repeat CV with several seeds to show results do not depend on one seed.

## J. Collaboration, AI use, communication

**J1. Who did what, and how do you know everyone understands everything?**
[Roles from playbook.md.] We held knowledge-sync points at T+25, T+90, T+130 and a rotation rehearsal where each member explained a part they did not build.

**J2. How did you use AI tools?**
For [boilerplate loading/plotting code, explaining an error, a leakage review of our pipeline]. Every generated piece was run on a small test, checked against scikit-learn documentation, and explained by the person who used it.

**J3. Give an example where the AI was wrong.**
[It suggested `train_test_split` with shuffling on windows / used the outdated `penalty=` argument / proposed scaling before the split.] We caught it because [the score was suspiciously high / the docs showed the parameter changed in 1.10].

**J4. Did you send personal data to an AI service?**
No. We shared column names, shapes and code, never names or raw recordings tied to identities.

**J5. Summarise your result in two sentences.**
Using phone [accelerometer] data from [5] subjects, our [random forest] on [2 s] window features recognises [k] activities for unseen subjects with macro-F1 [0.85 ± 0.06], versus [0.07] for a majority baseline. The main remaining confusion is [walk vs stairs], and results are limited to one phone placement and a small, homogeneous group.

**J6. Which figure best supports your conclusion?**
[The per-fold comparison of baseline vs models with error bars, and the normalised confusion matrix.] Together they show the gain is consistent across subjects and where the model still fails.

## K. If the task is unsupervised or tabular

**K1. How did you choose the number of clusters?**
We compared silhouette scores (and inertia for k-means) over a range of k and checked whether clusters are interpretable. Silhouette favours convex, well-separated clusters, so we also looked at plots.

**K2. How do you evaluate clustering without labels?**
Internal indices (silhouette, Davies-Bouldin), stability across seeds/subsamples, and interpretability. If labels exist only for evaluation, ARI or NMI measure agreement, adjusted for chance in ARI's case.

**K3. Why scale before k-means?**
k-means uses Euclidean distance, so features with large units would dominate the clustering. Standardising gives every feature comparable influence.

**K4. Why did you use t-SNE, and what can it not show?**
Only to visualise structure in 2D. It does not preserve global distances or cluster sizes, depends on perplexity and seed, and has no transform for new data, so it is not used as model input.

**K5. Where did you fit PCA?**
Inside the pipeline, so it is fitted on each training fold. Fitting PCA on all data would let test samples shape the components.

**K6. How did you treat categorical features?**
`OneHotEncoder(handle_unknown="ignore")` in a `ColumnTransformer` for nominal features, ordinal encoding only for truly ordered ones; tree boosting can use native categorical support. Encoders are fitted inside the pipeline.

**K7. For regression, why MAE and not MAPE?**
MAE is in the target's unit and robust to outliers. MAPE explodes near zero targets and penalises over- and under-prediction asymmetrically. We report RMSE too, which penalises large errors more.

**K8. How do you know your regression model is better than trivial?**
We compare with `DummyRegressor(strategy="mean")` on the same folds and the same metric (MAE). Its R² is about 0, usually slightly negative, because the training mean differs from the test fold's mean; our model's R² is [0.7], with residual plots showing no strong pattern (`PredictionErrorDisplay`).

**K9. The data has a time order. How did you validate?**
With `TimeSeriesSplit` (train on the past, test on the future) and a `gap` so that windows or lagged features do not overlap the split. Shuffled K-fold would use the future to predict the past.

**K10. What would you check first on an unfamiliar tabular dataset?**
Target definition, what one row is and whether rows are grouped (customers, patients), missing values and duplicates, class balance, identifier or post-outcome columns that could leak the target, and whether there is a time order.
