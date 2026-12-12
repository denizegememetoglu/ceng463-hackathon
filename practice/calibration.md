# Calibration: what public sources say about the likely challenges

Searched on 12 Dec 2026. Goal: find public phyphox + machine learning classroom material and the instructor's public profile, and decide what that implies. Short version: **there is no public phyphox ML curriculum or hackathon kit to copy. The challenges will most likely be the instructor's own design, built on a standard smartphone activity / movement setup.** Everything below is what we actually found, with links.

## 1. The instructor (public profile only)

| Source | What it says |
|---|---|
| IYTE CENG people page: https://ceng.iyte.edu.tr/people/aytug-onan/ | Full Professor, CENG, IZTECH since Sept 2025. Research areas: machine learning, NLP, computational linguistics. Courses: CENG 463 Introduction to Machine Learning, CENG 599 Generative AI for Interdisciplinary Research, SEDS 537 Machine Learning. |
| Personal site and CV: https://aytugonan.github.io , https://aytugonan.github.io/cv | Research areas listed: data mining / data science, text mining / sentiment analysis, machine learning / deep learning, AI / intelligent systems. Many papers on **ensemble learning** (e.g. hybrid ensemble pruning for sentiment classification, 2017) and **feature selection** (e.g. genetic rank aggregation feature selection, 2017). Several educational data mining papers. |
| CV, conference proceedings | **Öztürk, O., Özer-Kaya, D., & Onan, A. (2023). "Comparing the accuracy of machine learning models for accelorometer-based movement measurements." ESMAC 2023.** (spelling as in the CV). This is the only sensor / movement ML item we found. We could not find the abstract or full text online, so its content (sensor placement, task, models) is **unverified**. ESMAC is a gait and movement analysis conference. |
| Research projects page: https://aytugonan.github.io/research/ | Projects in NLP, biomedical imaging (GAN, CNN), EEG analysis for rTMS response in stroke patients, AI in education and assessment, predictive maintenance, energy and emissions monitoring. No activity recognition project. |
| CENG 463 course page: https://ceng.iyte.edu.tr/courses/ceng-463/ | Generic catalogue: Bayesian decision theory, supervised learning, model selection, dimensionality reduction, clustering, SVMs, graphical models, neural networks, reinforcement learning. Textbook: Alpaydın, Introduction to Machine Learning. |

What this implies (our interpretation, not a fact):

- He has published on comparing ML models for accelerometer-based movement measurement. A challenge of the type "collect movement data, compare several classifiers fairly" fits his own work. "Fair model comparison" is also one of the red flags in the announcement.
- Ensemble methods and feature selection are his home ground. Expect questions like "why random forest and not a single tree", "which features matter and how do you know", "did you select features inside the CV loop".
- He is not a signal-processing or physics person. Expect the challenge to be framed as a **standard ML workflow problem** (formulate, explore, validate, compare, interpret) that happens to use phone sensors, not as a physics lab.
- Supervised + clustering + dimensionality reduction are core syllabus items, so one of the two sessions may include an unsupervised or PCA component.
- The phrase "Your smartphone is a mobile lab" in the announcement is phyphox's own slogan (phyphox.org header), so it tells us nothing extra.

## 2. phyphox itself (official sources)

| Source | What it says | Relevance |
|---|---|---|
| Staacks et al. 2018, "Advanced tools for smartphone-based experiments: phyphox", https://arxiv.org/abs/1804.06239 | App designed for physics teaching; same features on Android and iOS; remote access so the phone need not be touched during the experiment. | Remote access lets one team member start/stop and download from the laptop while the phone is on someone's body. |
| Staacks et al. 2022, "Collaborative smartphone experiments for large audiences with phyphox", https://arxiv.org/abs/2206.07157 | Methods for collecting data from a whole audience (web forms, network interface), tested in a lecture hall with 350 undergraduates. | Shows the instructors *could* collect a pooled class dataset. If they do, the data will come from many phones and many people: device heterogeneity and person-wise splits matter. |
| phyphox wiki built-in experiments: https://phyphox.org/wiki/index.php/Category:Built-in_experiments | Built-in experiments listed on the wiki: Acceleration Spectrum, Acoustic Stopwatch, Audio Amplitude, Audio Autocorrelation, Audio Scope, Audio Spectrum, Centrifugal Acceleration, Doppler Effect, **Elevator**, Frequency History, Inclination, Inelastic Collision, Magnetic Ruler, Magnetic Spectrum, Motion Stopwatch, Optical Stopwatch, **Pendulum**, Proximity Stopwatch, **Roll**, Sonar, **Spring**, Tone Generator; raw sensors: Acceleration with g, Acceleration (without g), Gyroscope, Light, Location (GPS), Magnetic field, Pressure. | The wiki list may lag behind the app (the app also lets you build multi-sensor experiments). Raw "Acceleration with g", "Acceleration (without g)" and "Gyroscope" are what an activity task needs. |
| phyphox experiments page: https://phyphox.org/experiments/ | Featured: Free Fall, Speed of an Elevator. | Nothing ML-related. |
| Export and remote interface details | See [../docs/phyphox-export-format.md](../docs/phyphox-export-format.md) and [../docs/phyphox-guide.md](../docs/phyphox-guide.md). | Already covered by the docs agent. |

We found **no** official phyphox page, blog post or publication about machine learning, classification or activity recognition.

## 3. Third-party phyphox + ML material

| Source | What it is | Takeaway |
|---|---|---|
| Queen's University ELEC 390 project report (Group 77, April 2023), hosted at https://matthewmamelak.github.io/images/ELEC390-ML%20Project.pdf (link returned 404 when we fetched it; content known only from search-engine snippets, so treat as **partly unverified**) | Students collected accelerometer data with phyphox (about one minute per person per session) and built a **walking vs. jumping** classifier. They reported that phone orientation shifted between sessions. | The closest public analogue to our hackathon: a course project, phyphox recordings, binary activity classification. Orientation drift is a real-world issue: use orientation-invariant features (magnitude). |
| salvinax/HAR-app, https://github.com/salvinax/HAR-app | Real-time walking vs. jumping app; tech list includes scikit-learn and phyphox. | Same ELEC 390-style task; confirms "walking vs jumping with phyphox + scikit-learn" is a common student exercise. |
| Kurniawan et al., "Dual-Location Smartphone IMU Human Activity Recognition Dataset (Hand & Ankle, 60s Trials)", Mendeley Data, v2, 19 Jan 2026, DOI 10.17632/9d77352dcf.2, https://data.mendeley.com/datasets/9d77352dcf , license CC BY 4.0 (checked via the Mendeley public API) | Recorded with phyphox on Android; 6 activities (walk, upstairs, downstairs, stand, sit, lay) x 2 placements (hand, ankle); about 60 s per activity; accelerometer, gyroscope, magnetometer CSVs. Size and number of subjects not stated. | Good template for a protocol. **Also a textbook leakage example**: their stated baseline uses overlapping windows (150 samples, stride 100) and then a random 80/20 split of windows, reporting RF about 96%. Overlapping windows from the same recording land in both train and test. This is exactly what the instructors will check. |
| Pirinen et al. 2023, "Learning digital signal processing using an interactive Jupyter notebook and smartphone accelerometer data", https://arxiv.org/abs/2306.08436 | University physics lab: DFT on smartphone accelerometer vibration data with a Jupyter companion notebook. | Spectral features (dominant frequency) are a normal teaching topic; cheap to add to our feature set. |
| Generic HAR course projects (e.g. Stanford CS229 2013 accelerometer activity project, https://cs229.stanford.edu/proj2013/PratkanisKuspa-ClassificationOfMobileDeviceAccelerometerDataforUniqueActivityIdentification.pdf) | Accelerometer activity classification projects without phyphox. | Activity recognition is the default "first ML project with phone sensors". |

We found **no** public "in-class ML hackathon with phyphox" description, no university course that runs phyphox data through scikit-learn as a lab sheet, and no Kaggle dataset recorded with phyphox (searches for these returned nothing relevant).

## 4. Public smartphone-sensor datasets usable for offline rehearsal (verified, not downloaded)

| Dataset | URL | License | Size | Notes |
|---|---|---|---|---|
| UCI HAR (Anguita et al. 2013), UCI id 240, DOI 10.24432/C54S4K | https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones | CC BY 4.0 | 58.2 MB zip | 30 subjects, waist-mounted phone, 6 activities, 10,299 windows. Used by the leakage demo notebook (03). |
| UCI HAPT (activities + postural transitions), UCI id 341 | https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions | CC BY 4.0 | about 81 MB (page lists 75.9 MB / 81 MB entries; exact total not confirmed) | Same lab as UCI HAR, raw signals plus transitions. |
| WISDM 2019, UCI id 507 | https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset | CC BY 4.0 | about 295 MB | 51 subjects, 18 activities, phone in pocket + watch. Heavy for Colab; use a subset. |
| MotionSense (Malekzadeh et al.) | https://github.com/mmalekzadeh/motion-sense | MIT (GitHub repo license; no separate data license found in the README) | `data/A_DeviceMotion_data.zip` 73.7 MB; accelerometer-only zip 20.7 MB | 24 subjects, iPhone 6s in front trouser pocket, 50 Hz, 6 activities (downstairs, upstairs, walking, jogging, sitting, standing), subject attributes (age, gender, height, weight). Supports activity, person-identification and attribute tasks. |
| HHAR, UCI id 344 | https://archive.ics.uci.edu/dataset/344/heterogeneity+activity+recognition | not checked | large (43.9 M rows) | Many phone and watch models: good for the "device heterogeneity" discussion, too big for rehearsal. |

## 5. Implications for our preparation

1. **Activity / movement classification with phyphox data is the most likely core**, either self-collected (most likely, given "bring a phone" and "comfortable clothing") or a pooled class dataset the instructors collect and share.
2. Because the team collects its own data, the **unit of independence is the recording and the person**, not the window. Group-wise validation (leave-one-subject-out or group k-fold by subject) is the single most important methodological choice. The Mendeley baseline above shows how easy it is to get it wrong.
3. **Fair model comparison** (same folds, same preprocessing inside a Pipeline, a Dummy baseline, more than one metric) is likely to be checked hard, given the instructor's own paper title.
4. Expect at least one question on **ensembles** and **feature selection inside CV**.
5. One of the two sessions may be a non-activity task (provided tabular dataset, unsupervised, or a physics-style regression). The toolkit templates (tabular, unsupervised) cover this.
6. Little public material exists. Do not over-fit our preparation to one guess; rehearse the general workflow on two or three different task types (see [likely-challenges.md](likely-challenges.md) and [mock-challenges.md](mock-challenges.md)).

## 6. What we could not verify

- Content of the ESMAC 2023 accelerometer paper (only the CV citation).
- Full text of the ELEC 390 report (404 at fetch time; snippets only).
- Size and subject count of the Mendeley phyphox dataset (API reports size 0, file list empty to anonymous access).
- Any past CENG 463 hackathon or project materials (none public).
