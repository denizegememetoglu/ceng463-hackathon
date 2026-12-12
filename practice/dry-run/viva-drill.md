# Viva drill on the Mock A dry run

Practice questions an instructor could ask about [mockA_solution.ipynb](mockA_solution.ipynb), answered with the numbers in [REPORT.md](REPORT.md). Rehearse them out loud with roles rotated: on the day the numbers change but the reasoning stays the same. Generic questions are in [../../docs/oral-defense-qa.md](../../docs/oral-defense-qa.md).

**1. What is your headline result, and how was it measured?**
Nested subject-wise CV gives macro-F1 0.936 ± 0.038 for LDA, against 0.064 for the Dummy baseline. The outer loop is `StratifiedGroupKFold(5)` grouped by subject, and the shrinkage parameter is tuned in an inner 3-fold split, also by subject. Every score therefore comes from people the model never saw during training or tuning.

**2. Why is the nested score lower than the 0.943 in your comparison table?**
The table picks the best of nine models on the same folds, so its top score is optimistic (selection bias). Nested CV repeats the selection inside each outer training set and scores the result on untouched subjects. In fold 0 the inner best was 0.97 but the outer score was 0.87: that gap is the optimism nested CV removes.

**3. SVM and Extra Trees are about as good. Why LDA?**
The differences are inside the fold-to-fold noise: paired on the same folds, LDA beats the SVM on only 1 of 5 folds (mean difference 0.002 ± 0.034). With no real winner we took the simplest and fastest model (2.2 s per fold), whose shrinkage also copes with the strongly correlated window features.

**4. Random K-fold gives 0.978. Why not report that?**
A random split puts windows of the same person in training and test, so the model can recognise each person's gait. Our windows do not overlap, so this is not near-duplicate leakage but identity leakage (the "person leak"). The question we answer is how the model works for a new user, which is what subject-wise CV measures (0.933 for the same Extra Trees model).

**5. Which classes fail, and why?**
Stairs: upstairs F1 0.87 and downstairs 0.86, against 0.94-1.00 for the rest. The largest confusions are walk → downstairs (82 windows) and upstairs → downstairs (66). The three gaits have similar cadence and acceleration patterns; they differ mainly in small vertical changes. A barometer channel (pressure drift per floor) is the obvious next feature.

**6. Does the model work equally well for everyone?**
No. Per-subject macro-F1 ranges from 0.79 (s10) to 0.99 (s06). For s10, 71 of 110 walking windows were predicted as downstairs, because this person's walking looks like other people's stair descent. That is why we report the spread and the worst subject, not only the mean.

**7. Which inputs matter most?**
Permutation importance on held-out folds, with all features of one sensor channel shuffled together: acc_y (0.10 drop in macro-F1), acc_z (0.08), body_y (0.06), gyr_y (0.04), acc_mag (0.04). The y and z axes carry thigh orientation (sit vs stand) and vertical motion (stairs). We shuffle by channel because features of one channel are strongly correlated, and shuffling them one at a time underestimates their importance.

**8. Why held-out permutation importance and not the tree importances?**
On training data, importance measures what the model memorised; on held-out folds it measures what generalises. Impurity-based importances are also biased towards continuous, high-cardinality features, and they exist only for trees, while permutation importance works for any model, including LDA.

**9. How did you handle sampling rate and aliasing?**
phyphox delivers irregular samples at roughly 100-500 Hz. The loader puts fast sensors on a uniform grid at their own rate, low-passes them at 20 Hz with a zero-phase 4th-order Butterworth filter, and only then resamples to 50 Hz (Nyquist 25 Hz). In the smoke test a 40 Hz tone leaves an alias of amplitude 1.0 without the filter and 0.002 with it. MotionSense is already a regular 50 Hz stream, so the filter did not act in this dry run; that path is covered by real phyphox exports in the smoke test.

**10. Why no window overlap?**
Overlapping windows share most of their samples, so they add compute without adding independent information. Under subject-wise CV they cannot leak across folds, and the literature in [../../refs/key-takeaways.md](../../refs/key-takeaways.md) reports no real gain from overlap in that setting. In the dry run, 50 % overlap with all models had not finished after 20 minutes, which a 3-hour hackathon cannot afford.

**11. What are the limitations?**
24 subjects, one phone model (iPhone 6s) in one placement, a scripted protocol, and data converted to the phyphox layout rather than recorded with phyphox. The six classes are not balanced, and timings come from a heavily loaded laptop. Generalisation to other phones, placements or free-living behaviour was not tested.

**12. Could someone else reproduce your numbers?**
Yes. Seeds are fixed, `hackkit.repro` saves the configuration, package versions and results table under `results/<timestamp>/`, the conversion is scripted (`scripts/motionsense_to_phyphox.py`), and the notebook passes "Restart and run all". The data are public (MotionSense, MIT licence).

**13. Why macro-F1 and not accuracy?**
Macro-F1 averages the per-class F1 scores, so every activity counts equally and a failure on the harder stair classes shows up. The Dummy baseline makes this concrete: it scores 0.064 macro-F1 and 0.167 balanced accuracy (1/6 for six classes), while its accuracy would simply equal the share of the most frequent class.
