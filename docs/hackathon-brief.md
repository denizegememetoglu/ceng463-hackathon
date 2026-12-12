# Hackathon brief (one page)

Night-before summary: [cram-sheet.md](cram-sheet.md). Day-by-day preparation until 21 Dec (and between the two hackathons): [study-plan.md](study-plan.md).

Source of truth: [00-announcement.md](00-announcement.md), a verbatim copy of the Teams post by Prof. Aytuğ Onan (11 Dec 2026). If this page and the announcement disagree, the announcement wins. Challenge-specific completion criteria are announced only at the start of each session.

## Dates and format

| Item | Value |
|---|---|
| Course | CENG 463 Machine Learning, Fall 2026 (IZTECH) |
| Hackathon I | Tue 22 Dec 2026, 09:45-12:45 (180 min) |
| Hackathon II | Tue 29 Dec 2026, 09:45-12:45 (180 min) |
| Challenges | A different challenge each session. Problem, datasets, requirements, instructions and deliverables are revealed at the start |
| Communication | Microsoft Teams course channel (announcements, challenge text, starter notebooks, datasets, submission instructions) |
| Final step | Each team demonstrates and explains its solution to the instructors at the end of the session |
| Workflow stressed | Understand → Explore → Design → Implement → Experiment → Evaluate → Interpret → Communicate |

The hackathons replace only the term project presentations. The term project itself is still mandatory and due by the previously announced deadline (instructor's follow-up reply: most likely early January, before the finals; the exact date is not in the announcement).

## Team rules and registration

| Rule | Detail |
|---|---|
| Team size | Exactly 5 students |
| Membership | Each student in exactly one team; all members correctly identified on the form |
| Deadline | **Tue 15 Dec 2026** |
| Where | SharePoint registration sheet ("CENG 463 – Hackathon Team Registration Form"); link at the top of [00-announcement.md](00-announcement.md) |
| Also required | All members informed of the schedule and participation requirements |
| Advice | Complementary skills: programming, maths, data analysis, experimental design, critical thinking, communication |

## Bonus points

- **+8 per hackathon, +16 maximum, added directly to the midterm exam grade.**
- Each hackathon is assessed independently, in class. Passing one does not depend on the other.
- To qualify you must: attend; participate actively throughout; complete the assigned tasks in time; contribute meaningfully; take part in the presentation and demo; show satisfactory understanding of **every** component; explain and justify methods, implementation and findings.
- Eligibility is **individual** (participation, contribution and understanding are considered per student).
- Does **not** qualify: attendance alone, team registration alone, passive participation, submitting AI-generated code without sufficient understanding.
- Any member may be asked about any part: problem formulation, dataset characteristics and limitations, preprocessing rationale, algorithm principles, pipeline design, training and validation, metric interpretation, specific code sections, strengths and weaknesses, alternatives and improvements. "Dividing responsibilities is encouraged; dividing knowledge is not." See [playbook.md](playbook.md#roles) for knowledge-sync points and [oral-defense-qa.md](oral-defense-qa.md) for practice questions.

## Evaluation dimensions

General principles, not a fixed numerical rubric.

| Dimension | Expected competency |
|---|---|
| Problem understanding | Correct interpretation and formulation of the problem |
| Data understanding | Meaningful exploration and appropriate handling of the data |
| Methodological soundness | Justified algorithm selection and experimental design |
| Technical implementation | Correct, functional, good-quality solution |
| Model evaluation | Appropriate metrics, reliable validation |
| Critical thinking | Awareness of assumptions, limitations, potential errors |
| Reproducibility | Clear, organised, executable implementation |
| Creativity and innovation | Effective, original approaches |
| Collaboration | Meaningful contributions from all members |
| Scientific communication | Clear explanation and justification of decisions |

## Explicit methodological red flags

"A high accuracy score alone does not necessarily indicate a successful machine learning solution." They look for:

1. Data leakage
2. Overfitting and underfitting
3. Inappropriate validation procedures
4. Unfair model comparisons
5. Misleading performance metrics
6. Experimental bias
7. Unsupported conclusions
8. Lack of reproducibility

A sound solution with modest performance can be worth more than a high score from an unreliable method. Pre-demo check: [pitfalls-checklist.md](pitfalls-checklist.md).

## What to bring and install

| Item | Detail |
|---|---|
| Laptop + charger | Fully charged |
| Python | Google Colab with an active Google account, or a local Jupyter/JupyterLab (or similar) with NumPy, pandas, SciPy, Matplotlib, seaborn, scikit-learn. Verify beforehand: imports, running code, loading data, training a model, plotting |
| Smartphone | Fully charged, enough storage, **phyphox** installed (free, Android and iOS, https://phyphox.org/). Practise: access sensors, record, view plots, export data |
| Microsoft Teams | Working access to the CENG 463 course team; you can download shared files |
| Clothing | Comfortable clothes and footwear ("light physical movement or interactive data collection"); no sports equipment needed |
| Accessibility | Medical or other constraints: contact the instructors privately in advance |

Details: [phyphox-guide.md](phyphox-guide.md); checklists in [playbook.md](playbook.md#checklists).

## Generative AI rules

- **Explicitly permitted**: ChatGPT, Claude, Gemini, GitHub Copilot and other AI tools, for brainstorming, methodological exploration, algorithm selection, code, debugging, data analysis and visualisation, documentation, experimental design, interpretation.
- **You remain responsible for**: understanding all generated code and explanations; verifying correctness; finding technical and methodological errors; making sure findings are genuine and reproducible; judging the reliability of AI advice; justifying algorithms, parameters and evaluation; protecting personal or sensitive data sent to external services; owning the final solution.
- Key sentence: "AI assistance is permitted. Substituting AI-generated output for genuine understanding is not." How to do it well: [playbook.md](playbook.md#using-ai-assistants).

## Conduct

Respect teammates, include everyone, disagree constructively, report results accurately, never fabricate or manipulate results, respect privacy in data collection, separate observations from interpretations, state limitations. Failed experiments are acceptable if you can explain why they failed.

## Recommended review topics (Section 10)

Covered in [ml-cheatsheet.md](ml-cheatsheet.md): supervised/unsupervised learning; classification, regression, clustering; EDA; cleaning and preprocessing; missing data and outliers; normalisation and standardisation; feature extraction, engineering, selection; dimensionality reduction; train/validation/test construction; cross-validation; model selection and hyperparameter optimisation; regularisation and generalisation; evaluation metrics; ensembles; over/underfitting; leakage and experimental bias; interpretation; reproducibility; scientific visualisation.

## Not stated in the announcement (check Teams)

- Exact term project deadline.
- Deliverable format and where to submit (one team notebook or more; revealed at the start).
- Whether phone-based data collection will actually happen (strongly hinted by phyphox and clothing requirements, not stated).
- Demo length per team (this guide assumes about 5 minutes).
