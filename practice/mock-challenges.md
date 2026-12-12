# Mock challenges for rehearsal

Three invented challenge statements written in the style of the CENG 463 announcement. They are practice material only; the real problems are revealed on 22 and 29 December. Run each one under a strict 180-minute clock (see [README.md](README.md)).

| Mock | Data source | Rehearses |
|---|---|---|
| A. "New Person, Same Motion" | Public dataset (MotionSense), fully offline | windowing, subject-wise CV, fair model comparison, leakage demonstration |
| B. "Move, Count, Explain" | Self-collected with phyphox | collection protocol, roles, exercise classification + repetition counting |
| C. "Gesture Remote and the Unlabelled Pile" | Self-collected with phyphox + unsupervised part | segment classification, new-user generalisation, clustering and PCA |

---

## Mock A: "New Person, Same Motion" (offline)

**Challenge statement.** A fitness start-up wants to recognise everyday activities from a phone carried in the trouser pocket. The model will be used by people who were never part of the training data. Your task is to build, validate and critically evaluate an activity recognition pipeline that generalises to unseen users.

**Dataset.** MotionSense (Malekzadeh et al.), https://github.com/mmalekzadeh/motion-sense . Verified on 12 Dec 2026: repository license MIT (per GitHub; the README states no separate data license), 24 subjects, iPhone 6s in the front trouser pocket, 50 Hz, activities `dws` (downstairs), `ups` (upstairs), `wlk`, `jog`, `sit`, `std`. Use `data/A_DeviceMotion_data.zip` (73.7 MB; folders such as `wlk_7/sub_1.csv`, columns `attitude.*`, `gravity.*`, `rotationRate.*`, `userAcceleration.*`) and `data/data_subjects_info.csv` (code, weight, height, age, gender). Trial codes per activity from the README: dws 1, 2, 11; ups 3, 4, 12; wlk 7, 8, 15; jog 9, 16; std 6, 14; sit 5, 13. A Kaggle mirror exists (linked from the README). **Download it before the rehearsal evening**, not during it. Fallback: UCI HAR (https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones, CC BY 4.0, 58.2 MB), already used by notebook 03.

**Tasks.**
1. Formulate the problem: unit of prediction, label set, what "unseen user" means for the split.
2. Explore: class balance per subject, recording durations, example signals per class.
3. Segment the signals into windows (justify length and overlap) and extract features.
4. Implement at least one baseline and at least two learning algorithms.
5. Evaluate with a validation scheme that matches the deployment scenario. Also run a random window-level split once and explain the difference.
6. Analyse errors: confusion matrix, worst subjects, worst class pairs.
7. State limitations (single phone model, single placement, one campus, 24 people).

**Deliverables.** One notebook that runs top to bottom; a 5-minute demo with 3-5 figures; a short "Limitations and threats to validity" section.

**Constraints.** Only NumPy, pandas, SciPy, Matplotlib, seaborn, scikit-learn. No tuning on the final test subjects. Fixed random seeds.

**Timeline (180 min).** 0-10 formulate + roles; 10-35 load + EDA; 35-70 windowing + features; 70-110 baseline + models with group CV; 110-135 leaky vs subject-wise comparison, error analysis; 135-160 clean run + slides; 160-180 demo rehearsal.

**Stretch.** Predict gender from walking windows (subject attributes), with an honest discussion of whether 24 people are enough, and of the privacy implications.

**Tough follow-up questions (Mock A)**
- Why is LeaveOneGroupOut over subject the right split? What exactly leaks in the random split?
- Your windows overlap 50%. Does overlap matter inside the training set? Inside the test set?
- How did you choose hyperparameters without touching the held-out subject? Is the reported score still unbiased?
- The std of macro-F1 across subjects is large. What does that tell you, and what would you report to the start-up?
- Why `userAcceleration` and not raw acceleration? What happens if the phone is in a different pocket?
- Is the random forest really better than logistic regression, or is the difference within fold-to-fold noise? How would you test that?
- What would change if users carried a different phone model?

---

## Mock B: "Move, Count, Explain" (self-collected with phyphox)

**Challenge statement.** Using only your smartphones and the phyphox app, build a system that (1) recognises which bodyweight exercise a person is doing and (2) counts the repetitions. Each team collects its own data during the session. The system must be evaluated as if it were used by a new person.

**Data.** Collected by the team following [collection-cards.md](collection-cards.md) Card B: exercises `squat`, `jumping-jack`, `lunge`, `arm-circle`, `rest`; all five members as subjects; true repetition counts logged at recording time. Files in `data/raw/<subject>/<label>_<trial>.zip`, metadata in [metadata_template.csv](metadata_template.csv).

**Tasks.**
1. Write a data-collection protocol before recording (placement, durations, label order, ground truth).
2. Record, check quality, and document every recording.
3. Exploratory analysis: signal plots per exercise, sampling-rate check across phones.
4. Exercise classification: windowing, features, baseline + two models, subject-wise validation.
5. Repetition counting: a signal-processing method and/or a learned regressor, evaluated per set against the true counts, with thresholds tuned without the test subject.
6. Discuss limitations: 5 subjects, all young students, one placement, possible confounds.

**Deliverables.** Raw data folder and metadata file; one reproducible notebook; demo of the counter on a set recorded live during the demo by a team member who is held out from training (if time allows).

**Constraints.** Same libraries as above. Every member must appear in the data as a subject or explain why not (accessibility). No personal names in files.

**Timeline (180 min, same checkpoints as the [playbook](../docs/playbook.md#time-plan)).** 0-10 formulate; 10-25 protocol, pilot recording + loader check; 25-60 full collection (Analyst builds the pipeline on arriving files), all data loaded by 60; 60-90 EDA, windowing, Dummy + one model with group CV; 90-130 second model, counting + evaluation, then freeze; 130-150 final numbers + clean run + slides; 150-165 knowledge sync + rehearsal; 165-180 demo.

**Tough follow-up questions (Mock B)**
- How do you know your true counts are correct? What is the error of the ground truth itself?
- You tuned the peak-detection prominence. On which data? Show me that the test subject was not involved.
- Did every exercise get recorded in the same order? Could fatigue or time explain your classifier?
- With 5 subjects, how reliable is a leave-one-subject-out estimate? What would you do with more time?
- Two phones have different sampling rates. How did you handle it, and could the classifier learn the phone instead of the exercise?
- Why did you choose that window length for squats, which are slower than jumping jacks?
- Would your counter work for someone who does half squats? What is your evidence?

---

## Mock C: "Gesture Remote and the Unlabelled Pile" (self-collected + unsupervised)

**Challenge statement.** Design a gesture-based remote control: the phone, held in the hand, should recognise a small vocabulary of air gestures. Part 2: the instructors give you (in this mock: a teammate prepares) a pile of unlabelled windows from mixed movements; find structure in it without labels and explain what you found.

**Data.** Part 1: collected by the team following Card C (gestures `circle`, `shake`, `flick-left`, `flick-right`, `up-down`, `none`, two sessions per subject). Part 2: before the rehearsal, one teammate takes recordings from Mock B or from MotionSense, removes the labels, shuffles, and saves a feature table plus a hidden answer key that the rest of the team only sees at the end.

**Tasks.**
1. Part 1 formulation: one recording (gesture) = one sample. Justify why windows are not appropriate here.
2. Segment gestures, resample to fixed length, extract features.
3. Compare user-dependent (cross-session) and user-independent (leave-one-subject-out) performance for a baseline and at least two models.
4. Part 2: scale features, apply PCA, cluster with at least two algorithms, choose the number of clusters with internal criteria, then compare to the answer key (adjusted Rand index, contingency table).
5. Discuss whether clusters correspond to activities, to people, or to phones.

**Deliverables.** Notebook; confusion matrices for both evaluation settings; PCA plots coloured by cluster, by true label and by subject; live gesture demo.

**Constraints.** Same libraries. Part 2 answer key may only be opened after the cluster count is fixed (write the choice down first).

**Timeline (180 min).** 0-10 formulate; 10-40 gesture collection (two sessions interleaved); 40-60 segmentation + features; 60-100 Part 1 models and both validation settings; 100-140 Part 2 clustering; 140-160 clean run + slides; 160-180 demo.

**Tough follow-up questions (Mock C)**
- Why is cross-session accuracy higher than leave-one-subject-out accuracy? Which number should a product page report?
- How did you segment the gestures? Could the segmentation threshold leak label information?
- Why did you scale before PCA? What happens if you do not?
- Silhouette suggested k = 3 but there are 6 activities. Which do you trust and why?
- Your clusters line up with subjects rather than activities. Is that a failure of the method or a property of the data?
- Would k-NN with Euclidean distance on resampled signals fail if someone performs the gesture twice as slowly? What would you change?

---

## Self-assessment rubric

Score each dimension 0-2 after every rehearsal (0 = missing, 1 = partly, 2 = convincing). It mirrors the ten evaluation dimensions in the announcement; it is our own scale, not the instructors' (they explicitly say there is no fixed numerical rubric).

| Dimension (announcement) | 2 points looks like | Evidence to point at |
|---|---|---|
| Problem understanding | One-sentence formulation with unit of prediction, labels, deployment scenario | First markdown cell |
| Data understanding | Class balance, per-subject counts, sampling rates, example plots, data-quality issues found and handled | EDA section |
| Methodological soundness | Split matches deployment (group by subject/recording); choices justified; preprocessing inside the CV loop | Pipeline + CV code |
| Technical implementation | Correct, readable code; no copy-paste errors; functions/notebook cells in order | "Restart and run all" passes |
| Model evaluation | Baseline, ≥2 models on identical folds, metric fits class balance, mean ± spread reported | Results table |
| Critical thinking | Leaky vs correct split shown or discussed; confounds and limitations listed; failure cases analysed | Limitations section, confusion matrix |
| Reproducibility | Seeds fixed, relative paths, data + metadata saved, versions noted, runs on a teammate's laptop | Clean run on a second machine |
| Creativity and innovation | One idea beyond the template (orientation-invariant features, physics baseline, live demo) that is justified | Demo |
| Collaboration | Everyone recorded and was recorded, everyone wrote some code, roles rotated | Metadata operator column, short contribution log at the end of the notebook |
| Scientific communication | Any member answers a random question from the lists above in under a minute; observations kept separate from interpretation | Mock Q&A round |

Pass mark for a rehearsal: no 0 in Methodological soundness, Model evaluation, Reproducibility; total ≥ 15/20. More questions: [../docs/oral-defense-qa.md](../docs/oral-defense-qa.md); red-flag list: [../docs/pitfalls-checklist.md](../docs/pitfalls-checklist.md).
