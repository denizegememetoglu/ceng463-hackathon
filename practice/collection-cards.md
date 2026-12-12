# Data-collection protocol cards

One card per page when printed (page breaks are marked with `---`). Cards cover the four most likely challenges that need self-collected data: activity recognition, exercise + repetition counting, air gestures, phone placement. (Challenge 4 in [likely-challenges.md](likely-challenges.md), "dataset provided", needs no collection.) Adjust labels and counts to the actual challenge statement; keep the structure.

## Rules for every card

- **Roles while recording** (rotate between sessions so everyone records and everyone is recorded):
  - **Subject**: performs the movement. Phone placement exactly as on the card.
  - **Operator**: starts/stops phyphox (on the phone, or from the laptop via remote access, see [../docs/phyphox-guide.md](../docs/phyphox-guide.md) and `scripts/phyphox_pull.py`), says "start" and "stop" aloud.
  - **Logger**: fills one row of [metadata_template.csv](metadata_template.csv) per recording *at the moment of recording* (id, label, trial, placement, start time, notes, true count if any).
  - **Checker**: loads the file on the laptop right after each subject finishes and runs the quality checks (below).
  - **Analyst**: keeps building the pipeline on the first files that arrive; does not wait for all data.
- **Naming**: `data/raw/<subject>/<label>_<trial>.zip`, subjects `s01`..`s05`, two-digit trials, hyphens inside labels (`stairs-up_01.zip`). The recording_id in the metadata is `<subject>/<label>_<trial>` (e.g. `s03/walk_02`), exactly what `hackkit.io.load_recordings` produces (`<subject>/<file stem>`), so the two tables join on it (or on `subject`, `label`, `trial`; `load_recordings` turns trial `02` into the integer 2, and pandas reads `02` from the CSV as 2 too).
- **Same phyphox experiment, same settings on every phone.** Write each phone's model and the sampling rate (from the export's `meta/device.csv` or the time column) into the metadata.
- **Consent**: ask each subject before recording, write `yes` in the `consent` column. Use subject codes, never names, in files and notebooks. Anyone with a medical or accessibility constraint skips the physical part and takes operator/logger/checker roles (the announcement asks such students to contact the instructors in advance).
- **Quality checks (Checker, before the subject moves on)**
  1. File opens; expected columns present; duration within ±20% of the target.
  2. Sampling rate: median time step sensible and similar to other files of the same phone; no gaps longer than 0.2 s.
  3. Plot the magnitude: the activity part is visibly different from the still parts; no flat line (sensor off), no clipping.
  4. File name, label and metadata row agree.
  5. If any check fails: re-record now (trial number +1, note "re-take of trial X" in notes). Never rename files later from memory.

---

## Card A: Human activity recognition (target: 35-40 min for 5 subjects)

| Setting | Value |
|---|---|
| phyphox | "Acceleration with g" (or multi-sensor: accelerometer + gyroscope) |
| Placement | Front right trouser pocket, screen facing the thigh, top of phone pointing down. If no pocket: held in right hand at the side, screen facing the leg |
| Labels | `sit`, `stand`, `walk`, `stairs-up`, `stairs-down`, `jump` (drop stairs if no stairs nearby; add `run` only if there is a safe corridor) |
| Per subject | 2 trials per label, 40 s each, 3 s still at start and end |
| Total | 5 x 6 x 2 = 60 files, about 50 min of signal; with 2 subjects in parallel on two phones it fits in ~35 min |

Steps
1. (2 min) Operator opens the experiment, sets the same settings on both phones; Logger opens the metadata sheet.
2. (per trial 1 min) Subject puts the phone in place, stands still. Operator: "start". Subject waits 3 s, performs the activity for 40 s, stops, waits 3 s. Operator: "stop", exports as CSV zip, saves with the correct name.
3. Randomise label order per subject (write the order down before starting) so time-of-session is not confounded with the label.
4. After each subject's 12 files: Checker runs the quality checks; Analyst starts windowing on them.
5. Record a 30 s "phone on desk" file once per phone (sensor noise and gravity calibration reference).

---

## Card B: Exercise recognition and repetition counting (target: 30-35 min)

| Setting | Value |
|---|---|
| phyphox | Multi-sensor experiment: accelerometer + gyroscope |
| Placement | Front right trouser pocket as in Card A (or held flat against the chest with both hands for upper-body moves; pick one and keep it) |
| Labels | `squat`, `jumping-jack`, `lunge`, `arm-circle`, `rest` |
| Per subject | 2 sets per exercise; each set 8-12 reps at the subject's own pace, varying the count between sets (e.g. 8 and 12) so a counter cannot just memorise "10" |
| Ground truth | Logger counts reps aloud and writes the **true count** in the `true_count` column (e.g. `11`) |

Steps
1. Brief the subject on the exercise form; skip any exercise they are not comfortable with (note it).
2. Operator: "start". 3 s still, the set, 3 s still. "stop". Save `s02/squat_01.zip`.
3. Between sets 30 s rest (also lowers fatigue effects). Randomise exercise order per subject.
4. Checker: plots magnitude, counts the visible peaks roughly, flags if it disagrees with the logged count by more than 2.
5. Keep 1 full subject untouched as a final hold-out if time allows; otherwise use leave-one-subject-out.

---

## Card C: Air-gesture recognition (target: 25-30 min)

| Setting | Value |
|---|---|
| phyphox | Multi-sensor experiment: accelerometer + gyroscope, highest available rate |
| Placement | Phone in the right hand, screen up, held in front of the body; same grip for everyone (left-handers: record with the right hand and note `left-handed` or record both and label the hand) |
| Labels | `circle`, `shake`, `flick-left`, `flick-right`, `up-down`, `none` (holding still / natural small motions) |
| Per subject | 10 repetitions per gesture, ~2 s each, split over **two sessions** (5 + 5, other subjects in between) |
| Total | 5 x 6 x 10 = 300 short files. To save time: one file per gesture per session with 5 repetitions separated by 2 s pauses, segmented later by an energy threshold (trial = session) |

Steps
1. Demonstrate each gesture once; everyone copies it (size and speed are up to the subject, record it in notes if unusual).
2. Operator starts recording from the laptop (remote access) so the subject's hand is free; subject holds still 1 s, does the gesture(s), holds still 1 s.
3. Randomise the gesture order within each session.
4. Checker: verify the number of detected gesture bursts equals the number performed (5 per file in the batched variant).
5. Keep a few extra gestures from one teammate for a live demo.

---

## Card D: Phone placement detection (target: 30 min)

| Setting | Value |
|---|---|
| phyphox | Multi-sensor experiment: accelerometer + gyroscope (+ light, + proximity if the phone offers them) |
| Placements (labels) | `front-pocket`, `back-pocket`, `hand-reading`, `hand-swinging`, `backpack`, `desk` |
| Activity | Walk the same marked route (corridor, ~30 s) for every placement except `desk`; `desk` = phone lying on a table while the subject sits nearby |
| Per subject | 2 trials per placement, 30 s; plus one `standing` trial per placement (note `activity=stand` in notes) |

Steps
1. Mark start and end of the route; same route for everyone, same direction.
2. Randomise placement order per subject; write it down.
3. Operator starts, subject places the phone, waits 3 s, walks the route, waits 3 s, operator stops.
4. Logger records orientation in the `orientation` column (screen in/out, top up/down) so the effect of orientation can be analysed later.
5. Checker: confirm light sensor file exists if used; compare mean gravity direction across trials of the same placement.

---

## Timing check (all cards)

Aligned with the [playbook time plan](../docs/playbook.md#time-plan).

| Minute | Target |
|---|---|
| 0-10 | Understand challenge, pick card |
| 10-25 | Plan (validation scheme first), assign roles, set up phones; pilot: one subject, one trial per label; Checker validates; Analyst loads it with `hackkit.io` |
| 25-55 | Full collection, two phones in parallel; Analyst builds windowing + features on arriving files |
| by 60 | Collection closed and all data loaded into one DataFrame. Late recordings go into a separate "extra" folder, used only if documented |
