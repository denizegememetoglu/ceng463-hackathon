# practice/: challenge anticipation and team rehearsal

| File | What it is |
|---|---|
| [calibration.md](calibration.md) | What public sources (phyphox, course projects, datasets, the instructor's public profile) say about the likely challenges, with URLs |
| [likely-challenges.md](likely-challenges.md) | First-10-minutes decision tree + 12 ranked challenge types, each with formulation, protocol, features, models, validation, metrics, pitfalls, demo angle |
| [collection-cards.md](collection-cards.md) | Printable phyphox recording protocols for the 4 most likely data-collection challenges |
| [metadata_template.csv](metadata_template.csv) | One row per recording (delete the example row before use) |
| [mock-challenges.md](mock-challenges.md) | 3 mock challenges in the instructor's style, self-assessment rubric, tough follow-up questions |

Related: workflow and checklists in [../docs/playbook.md](../docs/playbook.md), phone setup in [../docs/phyphox-guide.md](../docs/phyphox-guide.md), concepts in [../docs/ml-cheatsheet.md](../docs/ml-cheatsheet.md), question bank in [../docs/oral-defense-qa.md](../docs/oral-defense-qa.md), red flags in [../docs/pitfalls-checklist.md](../docs/pitfalls-checklist.md), templates in [../notebooks/](../notebooks/), toolkit `hackkit` in [../src/hackkit/](../src/hackkit/), literature in [../refs/](../refs/).

## Team formation checklist (deadline: Tue 15 Dec 2026)

- [ ] **Exactly 5 members**, each in only one team (announcement, section 3).
- [ ] Registered in the SharePoint registration sheet linked in the announcement ([../docs/00-announcement.md](../docs/00-announcement.md)) **by Tue 15 Dec 2026**, all names and student numbers spelled correctly. One person registers, a second person checks the row.
- [ ] Every member has confirmed both dates: Tue 22 Dec and Tue 29 Dec, 09:45-12:45, on time.
- [ ] Complementary skills covered (the announcement asks for this):
  - Python / pandas / scikit-learn fluency (at least 2 people)
  - signal intuition: plots, filtering, FFT, windowing (1)
  - statistics and validation design: CV, metrics, leakage (1)
  - experiment design + data collection organiser (1)
  - communication: notebook narrative, slides, demo (1)
- [ ] At least 2 phones with an accelerometer and gyroscope working in phyphox; ideally one with a barometer (most iPhones have one; many cheaper Android phones do not; check in phyphox).
- [ ] Everyone: Colab works with their Google account, or local env passes notebook `00_env_check`; Teams course channel opens and files download.
- [ ] Anyone with an accessibility or medical constraint has contacted the instructors privately (announcement, section 9D) and the team has agreed who replaces them as subject.
- [ ] A shared folder (Teams files or Google Drive) for data and the notebook; one person owns the "official" notebook.

## Roles (rotate them every rehearsal)

Same five roles as [../docs/playbook.md](../docs/playbook.md#roles), with a rehearsal focus:

| Role (playbook name) | During the hackathon | Must still be able to explain |
|---|---|---|
| Lead / integrator (timekeeper) | Owns the clock and the decision tree; makes the scope calls; owns the shared notebook | Everything, at summary level |
| Data acquisition | Runs collection (card), metadata, quality checks | Preprocessing, why the split is grouped |
| EDA and preprocessing | Loading, plots, windowing, filtering, feature extraction | The models and metrics |
| Modelling | Pipelines, baseline, candidate models, tuning | Data collection and its limits |
| Evaluation and communication | CV scheme, comparison, confusion matrix, figures, slides, limitations | The code, line by line, for one section |

Divide the work, never the knowledge (announcement, section 7). Each role holder gives a 2-minute "teach-back" to the others at the playbook's knowledge-sync points (T+25, T+90, T+130, and the T+150 rotation rehearsal).

## Two-evening rehearsal plan (before 22 Dec)

Suggested dates: one evening around 16-17 Dec, one around 19-20 Dec. Each evening is about 3.5 hours. Bring laptops, phones, chargers.

### Evening 1: tooling and the offline mock (Mock A)

| Time | Activity |
|---|---|
| 0:00-0:20 | Setup check for all 5: Colab/local env (`00_env_check`), phyphox installed, record 20 s, export CSV zip, load it with `hackkit.io` on a laptop. Try phyphox remote access from a laptop on the same Wi-Fi (note: university Wi-Fi may block device-to-device traffic; test a phone hotspot as fallback) |
| 0:20-0:30 | Read [likely-challenges.md](likely-challenges.md) decision tree together |
| 0:30-2:30 | **Mock A**, strictly timed but compressed to 120 min (skip the stretch task). MotionSense or UCI HAR downloaded beforehand. Roles assigned at random |
| 2:30-3:00 | Demo to an imaginary instructor: one member presents, the others ask the Mock A questions; then a random member must answer 3 random questions from [../docs/oral-defense-qa.md](../docs/oral-defense-qa.md) |
| 3:00-3:30 | Score with the rubric; list the 3 things that cost the most time; fix templates (within the team's own copy) |

### Evening 2: full 180-minute self-collected mock (Mock B or C)

| Time | Activity |
|---|---|
| 0:00-3:00 | **Mock B** (or C if B went well in a quick pilot), full 180 min, real clock, rotated roles (nobody repeats their Evening 1 role). Collect with [collection-cards.md](collection-cards.md), print the card and the metadata sheet |
| 3:00-3:30 | Rubric scoring, Q&A round with the Mock B/C questions (each member answers at least 2 questions about a part they did *not* build) |

If there is a third free slot: run the remaining mock at 120 min, or do 30-minute drills: (1) decision tree on 3 invented statements, 10 min each; (2) "find the leak" in a deliberately broken notebook (notebook 03 shows the classic one); (3) explain a confusion matrix out loud in 60 s.

### How to time it

- One visible countdown timer for the whole team; the lead calls the playbook's hard checkpoints (T+60 all data loaded, T+90 end-to-end CV score + Dummy score, T+130 feature and model freeze, T+150 clean "Restart and run all").
- Log the time each phase actually took in a small table at the end of the notebook. Compare with plan after each rehearsal.
- If a phase overruns by more than 10 minutes, cut scope (fewer labels, fewer models), never cut validation or the baseline.

## Day-of checklist (both hackathons)

- Phones charged (≥ 80%), phyphox updated, the multi-sensor experiment for the likely card already saved in the app; free storage.
- Laptops charged + chargers; repo notebooks and `hackkit` available offline in case Wi-Fi is slow; Colab tested that morning with `hackkit.zip` (zip of `src/hackkit`, uploaded and unzipped in Colab; see the repo README).
- Printed: decision tree page, collection cards, metadata sheet, pitfalls checklist.
- Comfortable clothes and shoes.
- Arrive before 09:45; read the whole statement together before anyone touches code.

## Between Hackathon I (22 Dec) and Hackathon II (29 Dec)

1. **Same or next day: 30-minute retrospective** (all 5). Questions: What did the instructors ask, and who struggled to answer? Where did we lose time (collection, loading, debugging, slides)? Which red flag from the pitfalls checklist did we nearly hit? What feedback did we get on methodology?
2. **Write down the instructors' questions** verbatim in the team's notes and add them to the Q&A practice; they show what the graders care about.
3. **Fix what slowed us down**, in order of minutes lost: loader or naming issues, missing plots, slow feature code, notebook not running top to bottom, unclear roles. Keep fixes small; do not rebuild the toolkit.
4. **Re-rank [likely-challenges.md](likely-challenges.md)**: Hackathon II has a different challenge. If I was supervised HAR, II may be a different type (counting/regression, gestures, unsupervised, provided dataset). Rehearse the top remaining type once at 120 min (Mock B or C, whichever was not run).
5. **Rotate roles for Hackathon II** so each member has held a different role in front of the instructors.
6. Keep the term project on track in parallel; it is still due separately (announcement, section 1).
