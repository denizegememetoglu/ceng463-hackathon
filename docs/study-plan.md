# Study plan: Sat 12 Dec to Mon 21 Dec 2026

A light plan of 30-60 minutes per day for one team member who also has other courses and a thesis. Each day lists what to **read**, what to **run** and what to **rehearse**. Run everything from the repo root with `uv run ...` (see the [README](../README.md)). The two longer team rehearsals in [../practice/README.md](../practice/README.md) are optional extras on top of this plan; if the team can meet only once, do the 180-minute self-collected mock (Evening 2). One-page summary for the last evening: [cram-sheet.md](cram-sheet.md).

Fixed dates: team registration closes **Tue 15 Dec**; Hackathon I is **Tue 22 Dec**, Hackathon II **Tue 29 Dec**, both 09:45-12:45 ([hackathon-brief.md](hackathon-brief.md)).

## Day by day

| Day | Time | Read | Run | Rehearse |
|---|---|---|---|---|
| **Sat 12 Dec** | 40 min | [00-announcement.md](00-announcement.md), [hackathon-brief.md](hackathon-brief.md) | `uv sync`; `uv run python scripts/smoke_test.py` (about 1 min, exit code 0); open `notebooks/00_env_check.ipynb` | Install phyphox on your phone; record 10 s of "Acceleration with g" and export "CSV (Comma, decimal point)" |
| **Sun 13 Dec** | 45 min | [ml-cheatsheet.md](ml-cheatsheet.md) sections 7, 8 and 14 (splits, nested CV, leakage); [pitfalls-checklist.md](pitfalls-checklist.md) | `notebooks/03_leakage_demo_uci_har.ipynb` (downloads about 60 MB once; expect random K-fold about 0.98 vs subject-wise about 0.94 macro-F1) | Explain to yourself, out loud, why the two numbers differ |
| **Mon 14 Dec** | 45 min | [phyphox-guide.md](phyphox-guide.md) sections 2-4 and 6; [phyphox-export-format.md](phyphox-export-format.md) sections 1, 3, 5 and 7 | The two-minute real-phone check (export-format section 7): load your export with `hackkit.io.load_phyphox("<path to the zip>")` straight from where it landed (keep test files out of `data/raw/`, which is for hackathon data). With a phone hotspot: `uv run python scripts/phyphox_pull.py --url <URL the app shows> --check` | Team chat: confirm the five members and who registers |
| **Tue 15 Dec** | 30 min | [playbook.md](playbook.md): time plan, roles, decision rules | (nothing new) | **Registration deadline: check that the team row exists and every name is correct.** Agree on provisional roles |
| **Wed 16 Dec** | 60 min | Docstrings of `io.load_recordings`, `signal.trim`, `signal.sliding_windows`, `features.extract_features`, `evaluate.make_cv`, `evaluate.compare_models` in `src/hackkit/` | `uv run python scripts/make_synthetic_phyphox.py`, then `notebooks/02_phyphox_sensor_template.ipynb` top to bottom (3-4 min) | Narrate the notebook cell by cell as if to an instructor. (Optional team Evening 1, Mock A: [../practice/mock-challenges.md](../practice/mock-challenges.md)) |
| **Thu 17 Dec** | 45 min | [oral-defense-qa.md](oral-defense-qa.md) sections A-F; ml-cheatsheet section 11 (metrics) | Recompute one fold score by hand from a confusion matrix in notebook 02 | Answer 10 random questions from A-F aloud, one minute each |
| **Fri 18 Dec** | 45 min | oral-defense-qa sections G-K; ml-cheatsheet sections 9, 12, 13 (regularisation, ensembles, interpretation) | Build `hackkit.zip` (`cd src && zip -r ../hackkit.zip hackkit`) and test it in Colab: upload, `!unzip -q -o hackkit.zip`, `import hackkit`, run a few cells of notebook 02 | Explain random forest, gradient boosting, logistic regression (with `alpha`) and SVM (C, gamma) in two sentences each |
| **Sat 19 Dec** | 60 min | [../practice/likely-challenges.md](../practice/likely-challenges.md): decision tree and challenges 1-4 | `notebooks/01_tabular_template.ipynb` and `notebooks/04_unsupervised_template.ipynb` (skim the outputs) | Run the decision tree on three invented statements, 10 minutes each. (Optional team Evening 2: 180-minute Mock B or C with real phyphox collection, [../practice/README.md](../practice/README.md)) |
| **Sun 20 Dec** | 45 min | [../refs/key-takeaways.md](../refs/key-takeaways.md); skim [../refs/README.md](../refs/README.md) "Read these first" items 1 and 2 (Dehghani 2019, Lones) | (nothing new) | Say the two oral-defence sentences at the end of key-takeaways; rehearse your demo part (playbook demo outline) in 60 s |
| **Mon 21 Dec** | 30-40 min | [cram-sheet.md](cram-sheet.md), twice | `uv run python scripts/smoke_test.py` once more after the last `git pull` | Go through the pre-hackathon checklist below; sleep |

If a day is lost, drop the reading first and keep the running and rehearsing: being able to run and explain the pipeline matters more than having read every section.

## Pre-hackathon checklist (evening of Mon 21 Dec)

- [ ] Phone charged to 100%, power bank packed, battery saver off, enough storage; phyphox updated; the team's experiment (for example accelerometer + gyroscope "simple experiment") saved in the app.
- [ ] One export recorded today and loaded on the laptop with `hackkit.io`.
- [ ] Phone hotspot works and you know its password; remote access tested once ([phyphox-guide.md](phyphox-guide.md#4-remote-access)).
- [ ] Laptop charged, charger packed; repo pulled; `smoke_test.py` passes; `uv run jupyter lab` opens `notebooks/00_env_check.ipynb`.
- [ ] Colab login works and `hackkit.zip` is on the laptop (the Colab path is the zip upload; the repo is private and `pip install` from it fails on Colab's Python < 3.13).
- [ ] Teams course channel opens and files download.
- [ ] Offline copies of `docs/`, `practice/collection-cards.md` and `refs/key-takeaways.md`; printed cram sheet and pitfalls checklist if you like paper.
- [ ] Your role agreed and your row in the [playbook roles table](playbook.md#roles) re-read.
- [ ] Comfortable clothes and shoes; arrive before 09:45.

## Between Hackathon I (22 Dec) and Hackathon II (29 Dec)

| Day | Time | What |
|---|---|---|
| Tue 22 or Wed 23 Dec | 30 min, all five | Retrospective ([../practice/README.md](../practice/README.md#between-hackathon-i-22-dec-and-hackathon-ii-29-dec)): write down the instructors' questions verbatim, where time was lost, which red flag we nearly hit |
| Thu 24 Dec | 30 min | Fix the one or two things that cost the most minutes (naming, loading, a missing plot); small fixes only, no rebuild |
| Fri 25 or Sat 26 Dec | 60 min | Re-rank [likely-challenges.md](../practice/likely-challenges.md) (Hackathon II has a different challenge); read the plan for the top remaining type; run notebook 01 or 04 if that type is tabular or unsupervised |
| Sun 27 Dec | 60-120 min, team if possible | The mock not yet run (Mock B or C) at 120 minutes, with rotated roles |
| Mon 28 Dec | 30-40 min | Add the instructors' Hackathon I questions to your answers; re-read the cram sheet; repeat the pre-hackathon checklist |

The term project is still due separately (announcement, section 1); keep it moving in parallel.
