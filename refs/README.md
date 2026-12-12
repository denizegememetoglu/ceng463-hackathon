# Reading pack: sensor-data ML for the CENG 463 hackathons

24 verified references, grouped by topic. 15 of them have a local, legally open-access PDF in `refs/pdfs/`.
BibTeX keys (in brackets) match `refs/refs.bib`. Actionable rules distilled from these papers are in `refs/key-takeaways.md`.

## Read these first (one evening)

1. **Dehghani et al. 2019, Sensors** [dehghani2019overlapping], Sections 3.2, 5 and 6 (`pdfs/2019_dehghani_overlapping-windows.pdf`). Why record-wise CV and overlapping windows inflate HAR scores. This is the single most likely trap in a phyphox challenge.
2. **Lones, "How to avoid machine learning pitfalls"** [lones2024pitfalls], table of contents plus Sections 3.1, 4.1-4.8 and 5 (`pdfs/2021_lones_ml-pitfalls.pdf`). A checklist that maps almost one-to-one onto the instructors' list (leakage, unfair comparison, misleading metrics).
3. **Anguita et al. 2013, ESANN** [anguita2013public], Section 2 (`pdfs/2013_anguita_uci-har.pdf`). Four pages: a complete, citable smartphone HAR pipeline (50 Hz, filtering, 2.56 s windows, feature list, SVM).
4. **Banos et al. 2014, Sensors** [banos2014window], Sections 4.1, 4.2 and 6 (`pdfs/2014_banos_window-size.pdf`). How window length affects accuracy; read it together with item 1, because it used record-wise 10-fold CV.
5. **Varma and Simon 2006, BMC Bioinformatics** [varma2006bias], Abstract and Conclusion (`pdfs/2006_varma_cv-model-selection-bias.pdf`). Why tuning hyperparameters on the same CV folds you report is biased, and why nested CV fixes it.

How the entries were checked: every DOI was resolved through the Crossref API, arXiv IDs through the arXiv API, and open-access status through OpenAlex. Every local PDF was checked with `file` and its first page compared with the citation. The bullets below come from the PDF text when a local PDF exists. Entries marked "abstract only" were annotated from the publisher or OpenAlex abstract, because the full text is not open access.

---

## 1. phyphox

### Staacks, Hütz, Heinke and Stampfer (2018) [staacks2018phyphox]
S. Staacks, S. Hütz, H. Heinke, C. Stampfer. "Advanced tools for smartphone-based experiments: phyphox." *Physics Education* 53(4), 045009, 2018.
DOI: https://doi.org/10.1088/1361-6552/aac05e. arXiv: https://arxiv.org/abs/1804.06239
PDF: `pdfs/2018_staacks_phyphox.pdf` (arXiv v1 preprint, the author version)
- The citable reference for the tool used to collect your data. Cite it in the data-acquisition section.
- Section 3 (Remote access): the phone acts as a web server. Any device on the **same network** opens the URL the app shows (e.g. `http://192.168.x.x`) in a browser, starts and stops the recording, sees live plots, and can download the data straight to the laptop. Only raw data is streamed, not video.
- Section 4: phyphox can run analysis steps inside the app. For ML work, export the **raw** sensor channels and do every processing step in your own notebook, so that each step is visible and reproducible.

Official documentation (URLs checked on 2026-12-12, all returned HTTP 200):
- Remote control: https://phyphox.org/remote-control/
- Remote interface (REST-style protocol behind remote access): https://phyphox.org/docs/remote-interface/ (the old wiki page https://phyphox.org/wiki/index.php/Remote-interface_communication redirects there)
- Supported sensors: https://phyphox.org/sensors/
- phyphox file format (.phyphox experiment definitions): https://phyphox.org/wiki/index.php/Phyphox_file_format
- Experiment list: https://phyphox.org/experiments/ and wiki main page: https://phyphox.org/wiki/
- For the column layout of exported CSV/Excel files and the verified REST endpoints, see the team's own [../docs/phyphox-export-format.md](../docs/phyphox-export-format.md).

## 2. Smartphone / inertial-sensor human activity recognition (HAR)

### Anguita et al. (2013), UCI HAR dataset [anguita2013public]
D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz. "A Public Domain Dataset for Human Activity Recognition Using Smartphones." *ESANN 2013*, Bruges, pp. 437-442. ISBN 978-2-87419-081-0.
URL: https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf. Dataset: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
PDF: `pdfs/2013_anguita_uci-har.pdf` (byte-identical to the ESANN copy)
- Protocol (Section 2): 30 volunteers aged 19-48, waist-mounted Samsung Galaxy S II, six activities (standing, sitting, lying, walking, walking up and down stairs). Each subject did the protocol twice, once with a fixed phone position and once with a self-chosen one.
- Signal processing (Section 2.1): accelerometer and gyroscope at **50 Hz**, median filter plus a 3rd-order low-pass Butterworth filter at **20 Hz**. Gravity was separated from body acceleration with a Butterworth low-pass at **0.3 Hz**. Jerk and Euclidean magnitude signals were added.
- Windowing (Section 2.1): **2.56 s windows with 50% overlap** (128 samples, a power of two for the FFT). This was justified by walking cadence: a window should hold at least one full walking cycle (two steps), even for slow walkers.
- Features (Section 2.2, Table 3): mean, std, MAD, max, min, SMA, energy, IQR, entropy, AR coefficients, correlation, dominant frequency, mean frequency, skewness, kurtosis, band energy and angle, 561 features in total. A multiclass SVM (hyperparameters chosen by 10-fold CV) reached 96% test accuracy on 2947 test windows (Section 3). The UCI page states the 70/30 split was made **by volunteer**, which is the split to copy.

### Kwapisz, Weiss and Moore (2011), WISDM [kwapisz2011activity]
J. R. Kwapisz, G. M. Weiss, S. A. Moore. "Activity recognition using cell phone accelerometers." *ACM SIGKDD Explorations Newsletter* 12(2):74-82, 2011.
DOI: https://doi.org/10.1145/1964897.1964918. PDF: not open access (abstract only). Dataset page: https://www.cis.fordham.edu/wisdm/dataset.php
- One of the first phone-in-pocket accelerometer HAR studies. The abstract describes labelled data from **29 users** (walking, jogging, stairs, sitting, standing), summarised into examples over **10-second intervals**.
- A good precedent for "phone in trouser pocket, accelerometer only, simple per-window statistics plus a standard classifier".

### Bulling, Blanke and Schiele (2014) [bulling2014tutorial]
A. Bulling, U. Blanke, B. Schiele. "A tutorial on human activity recognition using body-worn inertial sensors." *ACM Computing Surveys* 46(3):1-33, 2014.
DOI: https://doi.org/10.1145/2499621. PDF: not open access (abstract only).
- Introduces the **Activity Recognition Chain (ARC)**: acquisition, preprocessing, segmentation, feature extraction, classification, evaluation. Useful as the backbone of your pipeline diagram and presentation.
- The abstract says it covers challenges specific to HAR and the community's best-practice evaluation methods, with a worked hand-gesture example from arm-worn inertial sensors. It is relevant if the challenge is gesture recognition.

### Banos et al. (2014), window size [banos2014window]
O. Banos, J.-M. Galvez, M. Damas, H. Pomares, I. Rojas. "Window Size Impact in Human Activity Recognition." *Sensors* 14(4):6474-6499, 2014.
DOI: https://doi.org/10.3390/s140406474. PDF: `pdfs/2014_banos_window-size.pdf` (CC BY 3.0)
- Setup (Section 4.1): 17 subjects, 33 fitness and warm-up exercises, acceleration only, **non-overlapping** windows from **0.25 s to 7 s in 0.25 s steps**, three small feature sets (FS1 = mean; FS2 = mean and std; FS3 = mean, std, max, min, mean-crossing rate), with DT, kNN (k = 3), NB and nearest centroid. Metric: F1, chosen for robustness to class imbalance.
- Findings (Section 4.2, Fig. 3; Abstract; Section 6): **1-2 s** gave the best trade-off between speed and accuracy. NB and NCC improved by up to 30% from 0.25 s to 1 s, with little gain after 1 s. kNN reached F1 above 0.95 already at 0.25-0.5 s. Longer windows do not automatically help: kNN decreased steadily beyond 2-3 s.
- **Caveat to say aloud**: evaluation was **10-fold CV repeated 100 times, not subject-wise** (Section 4.1). Dehghani et al. 2019 re-ran this design and showed that subject-wise CV lowers the scores (see Section 3 below). Use Banos for the window-length range to search, not for the absolute numbers.

### Figo, Diniz, Ferreira and Cardoso (2010) [figo2010preprocessing]
D. Figo, P. C. Diniz, D. R. Ferreira, J. M. P. Cardoso. "Preprocessing techniques for context recognition from accelerometer data." *Personal and Ubiquitous Computing* 14(7):645-662, 2010.
DOI: https://doi.org/10.1007/s00779-010-0293-9. PDF: not open access (the abstract is withheld from open indexes; content checked only through secondary listings).
- A survey of accelerometer feature-extraction techniques grouped into **time-domain** (simple statistics), **frequency-domain** (e.g. FFT-based features, from which the DC component is the first coefficient) and **discrete/symbolic** representations, evaluated on experimental data.
- Cite it to justify a hand-crafted time-plus-frequency feature set. Do not quote specific numbers from it (we did not read the full text).

### Shoaib et al. (2014), sensor fusion [shoaib2014fusion]
M. Shoaib, S. Bosch, O. Durmaz Incel, H. Scholten, P. J. M. Havinga. "Fusion of Smartphone Motion Sensors for Physical Activity Recognition." *Sensors* 14(6):10146-10176, 2014.
DOI: https://doi.org/10.3390/s140610146. PDF: `pdfs/2014_shoaib_sensor-fusion.pdf` (CC BY 3.0)
- Data (Section 3): 10 participants, phones at five positions (both jeans pockets, belt, upper arm, wrist), **50 samples/s**. The authors state that 50 Hz is enough for physical activity recognition. Windows were **2 s with 50% overlap** (Section 4).
- Findings (Section 7): neither sensor always wins. The **gyroscope** was better for stairs up and down, the **accelerometer** for sitting and standing, and slightly better for walking, biking and jogging. Combining them improves or at least keeps the better of the two "in almost all situations", mainly when single-sensor performance leaves room to improve (Abstract). Linear acceleration behaved much like the raw accelerometer.
- Practical: record both accelerometer and gyroscope in phyphox, then report an ablation (acc only, gyro only, both) as a fair, cheap experiment. Note that their evaluation used stratified 10-fold CV on pooled windows (Section 5), so their absolute accuracies have the same caveat as Banos.

### Stisen et al. (2015), device heterogeneity [stisen2015smart]
A. Stisen, H. Blunck, S. Bhattacharya, T. S. Prentow, M. B. Kjærgaard, A. Dey, T. Sonne, M. M. Jensen. "Smart Devices are Different: Assessing and Mitigating Mobile Sensing Heterogeneities for Activity Recognition." *Proc. 13th ACM SenSys*, pp. 127-140, 2015.
DOI: https://doi.org/10.1145/2809695.2809718. PDF: not downloaded (OpenAlex lists a green copy in the Aarhus University repository, which blocked automated access) (abstract only).
- Abstract: 36 smartphones and smartwatches (13 models, four manufacturers) and nine users. Sensor and sensor-handling differences between devices **significantly impair** HAR performance, and the effect depends on the recognition technique.
- Directly relevant when five students record with five different phones: sampling rates and noise differ. Resample to a common rate, and consider a leave-one-device/person-out test.

## 3. Evaluation pitfalls specific to sensor data

### Dehghani, Sarbishei, Glatard and Shihab (2019), overlapping windows [dehghani2019overlapping]
A. Dehghani, O. Sarbishei, T. Glatard, E. Shihab. "A Quantitative Comparison of Overlapping and Non-Overlapping Sliding Windows for Human Activity Recognition Using Inertial Sensors." *Sensors* 19(22):5026, 2019.
DOI: https://doi.org/10.3390/s19225026. PDF: `pdfs/2019_dehghani_overlapping-windows.pdf` (CC BY 4.0)
- Setup (Sections 3.1-3.2): re-runs the Banos design (same 17-subject, 33-exercise dataset, plus the RecoFit dataset). Window sizes 0.25-7 s, overlapping windows sliding by 200 ms versus disjoint windows, scikit-learn DT, kNN, NB and NCC. **Subject-dependent** (record-wise) versus **subject-independent** CV, scored with F1.
- Findings (Section 5): with non-overlapping windows, switching to subject-independent CV lowered kNN/DT F1 by about **10% and 11%** on average (datasets 1 and 2). With overlapping windows the drop was about **16% and 21%**, and it grew with window size (more overlap means more correlated neighbours).
- Under subject-independent CV, overlapping windows gave **no meaningful gain** (Sections 4.1.2-4.1.3, Figs. 7-9, Table 3), yet cost about 2x segmentation time, 4x training time and about 9x storage (Table 6).
- Takeaway: split by subject (or by recording session) before windowing. If you use overlap for more training windows, never let overlapping windows from the same recording appear on both sides of a split.

### Dehghani, Glatard and Shihab (2019), subject CV [dehghani2019subjectcv]
A. Dehghani, T. Glatard, E. Shihab. "Subject Cross Validation in Human Activity Recognition." arXiv:1904.02666, 2019.
arXiv: https://arxiv.org/abs/1904.02666. PDF: `pdfs/2019_dehghani_subject-cv.pdf` (arXiv v2)
- The short preliminary version of the Sensors paper above. Abstract: k-fold CV **"artificially increases the performance of recognizers by about 10%, and even by 16% when overlapping windows are used"**, and overlapping windows bring no gain under subject CV.
- Explains why: windows from the same subject are not i.i.d. (same body, same phone placement, fatigue and learning effects). Its Figures 3-4 show k-fold versus 17-fold subject CV and make good presentation diagrams.

### Gholamiangonabadi, Kiselov and Grolinger (2020), LOSO CV [gholamiangonabadi2020loso]
D. Gholamiangonabadi, N. Kiselov, K. Grolinger. "Deep Neural Networks for Human Activity Recognition With Wearable Sensors: Leave-One-Subject-Out Cross-Validation for Model Selection." *IEEE Access* 8:133982-133994, 2020.
DOI: https://doi.org/10.1109/ACCESS.2020.3010715. PDF: `pdfs/2020_gholamiangonabadi_loso-cv.pdf` (CC BY 4.0)
- On the MHEALTH dataset (10 subjects; Section V-A), the same CNN scored **85.1% accuracy with leave-one-subject-out CV but 99.85% with ordinary 10-fold CV** (Abstract; Section V). This is the most striking single number on record-wise leakage.
- Per-subject accuracy varied strongly, and the best model differed from subject to subject (Table 4, Fig. 6). Report the per-subject or per-fold spread, not only the mean.
- Also notes that evaluating on one or a few hand-picked subjects gives estimates that depend heavily on which subjects were picked (Abstract). This argues for rotating LOSO folds instead of a single held-out person.

### Hammerla and Plötz (2015) [hammerla2015stick]
N. Y. Hammerla, T. Plötz. "Let's (not) stick together: pairwise similarity biases cross-validation in activity recognition." *Proc. ACM UbiComp 2015*, pp. 1041-1051.
DOI: https://doi.org/10.1145/2750858.2807551. PDF: not open access (the Newcastle repository record has no file) (abstract only).
- Abstract: adjacent segments of a time series are **not statistically independent**, so random CV is a poor fit. The authors propose **meta-segmented CV** (split on contiguous blocks, not on individual windows) and report a significant drop in performance once the bias is removed. Prolonged, repetitive activities are affected most.
- Use it to justify splitting on recordings or contiguous blocks even when the challenge has only one subject per class.

## 4. General ML methodology and leakage

### Lones (2024; arXiv 2021-2024) [lones2024pitfalls]
M. A. Lones. "Avoiding common machine learning pitfalls." *Patterns* 5(10):101046, 2024. Extended preprint: "How to avoid machine learning pitfalls: a guide for academic researchers", arXiv:2108.02497.
DOI: https://doi.org/10.1016/j.patter.2024.101046. arXiv: https://arxiv.org/abs/2108.02497
PDF: `pdfs/2021_lones_ml-pitfalls.pdf` (arXiv v5, 29 Aug 2024; the section numbers below refer to this version)
- Organised as do/don't rules. The most relevant here: 3.1 "Don't allow test data to leak into the training process", 3.6 "Do be careful where and how you do feature selection", 4.2 "Don't do data augmentation before splitting your data", 4.3 "Do avoid sequential overfitting", 4.8 "Don't ignore temporal dependencies in time series data".
- Comparison and reporting: 5.2 "Do use meaningful baselines", 5.3 statistical tests, 5.4 correct for multiple comparisons, 6.2 "Do report performance in multiple ways", 6.3 "Don't generalise beyond the data".
- Use it as the team's pre-presentation checklist.

### Kapoor and Narayanan (2023) [kapoor2023leakage]
S. Kapoor, A. Narayanan. "Leakage and the reproducibility crisis in machine-learning-based science." *Patterns* 4(9):100804, 2023.
DOI: https://doi.org/10.1016/j.patter.2023.100804. arXiv: https://arxiv.org/abs/2207.07048
PDF: `pdfs/2022_kapoor_leakage-arxiv-preprint.pdf` (arXiv v1, July 2022; the published version is open access at the DOI but could not be downloaded automatically)
- Taxonomy of leakage (preprint, Section 2.4 and Table 1): [L1] no clean train/test separation (L1.1 no test set, L1.2 preprocessing on train+test, L1.3 feature selection on train+test, L1.4 duplicates); [L2] illegitimate features; [L3] test set not from the target distribution (L3.1 temporal leakage, **L3.2 non-independence between train and test samples**, L3.3 sampling bias).
- L3.2 is exactly the HAR subject problem: the preprint names "train and test samples come from the same people or units" as the extreme, common case.
- Preprint abstract: errors were found in 17 fields, affecting 329 papers. Numbers in the published 2023 version may differ, so quote the version you cite. They propose "model info sheets" as a reporting checklist.

### Kaufman, Rosset, Perlich and Stitelman (2012) [kaufman2012leakage]
S. Kaufman, S. Rosset, C. Perlich, O. Stitelman. "Leakage in data mining: Formulation, detection, and avoidance." *ACM Transactions on Knowledge Discovery from Data* 6(4):1-21, 2012.
DOI: https://doi.org/10.1145/2382577.2382579. PDF: not open access (abstract only).
- Defines leakage as "the introduction of information about the data mining target that should not be legitimately available to mine from" (Abstract). This is a quotable definition for the oral defence.
- Recommends a **learn-predict separation** in data management and discusses detection when you do not control data collection. Typical sensor example: a feature such as recording timestamp or file order that encodes the label.

### Cawley and Talbot (2010) [cawley2010overfitting]
G. C. Cawley, N. L. C. Talbot. "On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation." *JMLR* 11:2079-2107, 2010.
URL: https://jmlr.org/papers/v11/cawley10a.html. PDF: `pdfs/2010_cawley_overfitting-model-selection.pdf`
- Abstract: over-fitting the model-selection criterion (e.g. a CV score used to tune hyperparameters) produces errors "often of comparable magnitude to differences in performance between learning algorithms".
- Conclusion (Section 6): treat model selection as part of model fitting and repeat it independently inside every evaluation trial (i.e. nested CV). Otherwise the reported performance carries selection bias.
- Defence line: "we tuned inside the inner loop only; the outer-fold score was never used for any choice".

### Varma and Simon (2006) [varma2006bias]
S. Varma, R. Simon. "Bias in error estimation when using cross-validation for model selection." *BMC Bioinformatics* 7:91, 2006.
DOI: https://doi.org/10.1186/1471-2105-7-91. PDF: `pdfs/2006_varma_cv-model-selection-bias.pdf` (CC BY)
- On "null" data with no real class difference, the CV error of the tuned classifier was below 30% for **18.5%** of datasets (shrunken centroids) and **38%** (SVM), while independent test performance was **no better than chance** (Abstract, Results).
- Nested CV (inner loop tunes, outer loop estimates) gave estimates very close to the independent test error (Abstract, Conclusion).
- Strong evidence for "tuning on the reported folds makes results optimistic", even with few hyperparameters.

### Raschka (2018) [raschka2018evaluation]
S. Raschka. "Model Evaluation, Model Selection, and Algorithm Selection in Machine Learning." arXiv:1811.12808, 2018 (v3, 2020).
arXiv: https://arxiv.org/abs/1811.12808. PDF: `pdfs/2018_raschka_model-evaluation.pdf`
- A practical tutorial: holdout and its pessimistic bias (1.5-1.6), bootstrap confidence intervals (2.4), choosing k in k-fold CV (3.6), feature selection inside model selection (3.9), McNemar's test (4.3), 5x2cv tests (4.11-4.12), nested CV (4.14).
- Figure 23 (Section 4.15) summarises the recommendations: for small datasets, compare algorithms with the **combined 5x2cv F-test or nested CV**. For two models on one large test set, use **McNemar's test**.
- Abstract: the holdout method is not recommended for small datasets, which is your situation with a few minutes of phyphox data per person.

### Demšar (2006) [demsar2006comparisons]
J. Demšar. "Statistical Comparisons of Classifiers over Multiple Data Sets." *JMLR* 7:1-30, 2006.
URL: https://jmlr.org/papers/v7/demsar06a.html. PDF: `pdfs/2006_demsar_classifier-comparison.pdf`
- Abstract: recommends the **Wilcoxon signed-ranks test** for two classifiers and the **Friedman test with post-hoc tests** (shown as critical-difference diagrams) for several classifiers over multiple datasets.
- In a hackathon the "multiple datasets" can be the LOSO folds (one score per held-out subject). A paired Wilcoxon over per-subject scores is a defensible, cheap way to claim "model A beats model B". With only five subjects, say clearly that the test has very little power.

### Saito and Rehmsmeier (2015) [saito2015prc]
T. Saito, M. Rehmsmeier. "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets." *PLOS ONE* 10(3):e0118432, 2015.
DOI: https://doi.org/10.1371/journal.pone.0118432. PDF: `pdfs/2015_saito_pr-vs-roc.pdf` (CC BY 4.0)
- Abstract: on imbalanced data, ROC plots can be visually deceptive because of an intuitive but wrong reading of specificity. Precision-recall plots evaluate the fraction of true positives among positive predictions and better predict future performance.
- Use it if the task is event or anomaly detection (e.g. "detect falls, jumps or gestures in a continuous stream"): report PR curves or average precision, not only ROC AUC.

### Chicco and Jurman (2020) [chicco2020mcc]
D. Chicco, G. Jurman. "The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation." *BMC Genomics* 21:6, 2020.
DOI: https://doi.org/10.1186/s12864-019-6413-7. PDF: `pdfs/2020_chicco_mcc.pdf` (CC BY 4.0)
- Abstract: accuracy and F1 "can dangerously show overoptimistic inflated results, especially on imbalanced datasets". MCC is high only if all four confusion-matrix cells are good.
- Report MCC (scikit-learn `matthews_corrcoef`, which also supports multiclass) next to macro-F1 and the confusion matrix. Always show the majority-class baseline.

## 5. Repetition counting and feature-extraction libraries (context)

### Morris, Saponas, Guillory and Kelner (2014), RecoFit [morris2014recofit]
D. Morris, T. S. Saponas, A. Guillory, I. Kelner. "RecoFit: using a wearable sensor to find, recognize, and count repetitive exercises." *Proc. ACM CHI 2014*, pp. 3225-3234.
DOI: https://doi.org/10.1145/2556288.2557116. PDF: not open access (abstract only).
- Splits the problem into three stages: (1) **segment** exercise from non-exercise, (2) **recognise** the exercise, (3) **count** repetitions, using an arm-worn inertial sensor and no user-specific training (Abstract). This is a ready-made structure for a "count your squats/jumping jacks" challenge.
- Abstract numbers: 114 participants over 146 sessions. Precision and recall above 95% for finding exercise periods, recognition of 99/98/96% on circuits of 4/7/13 exercises, counting within ±1 repetition 93% of the time. For counting, report the mean absolute error in repetitions and the share of sets within ±1.

### Christ, Braun, Neuffer and Kempa-Liehr (2018), tsfresh [christ2018tsfresh]
M. Christ, N. Braun, J. Neuffer, A. W. Kempa-Liehr. "Time Series FeatuRe Extraction on basis of Scalable Hypothesis tests (tsfresh – A Python package)." *Neurocomputing* 307:72-77, 2018.
DOI: https://doi.org/10.1016/j.neucom.2018.03.067. PDF: open access (CC BY) at the publisher, but the automated download was blocked (abstract only).
- Abstract: 63 characterisation methods, 794 features by default, plus hypothesis-test-based feature selection.
- Not in the course's required library list. If used, it must be installed (ask first). Its feature selection must run **inside** the training folds only (see Lones 3.6, Kapoor L1.3).

### Barandas et al. (2020), TSFEL [barandas2020tsfel]
M. Barandas, D. Folgado, L. Fernandes, S. Santos, M. Abreu, P. Bota, H. Liu, T. Schultz, H. Gamboa. "TSFEL: Time Series Feature Extraction Library." *SoftwareX* 11:100456, 2020.
DOI: https://doi.org/10.1016/j.softx.2020.100456. PDF: open access (CC BY-NC-ND) at the publisher, but the automated download was blocked (abstract only).
- Abstract: over 60 features across temporal, statistical and spectral domains. A good catalogue to copy a handful of features by hand with NumPy/SciPy instead of adding a dependency.

---

## Notes on the earlier drafts in `refs/pdfs/`
All 11 earlier PDFs were checked (`file`, `pdfinfo`, first-page text). All are real PDFs of the papers their filenames claim and come from open sources (JMLR, ESANN, MDPI, PLOS, arXiv). All 11 were kept under their original names. Four PDFs were added: Staacks (arXiv), Varma (BMC), Chicco (BMC) and Gholamiangonabadi (IEEE Access, CC BY). Three downloads that returned HTML instead of a PDF (Kapoor published version, tsfresh, TSFEL) were deleted.
