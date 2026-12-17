# Personalized Course Recommendation System

University **Data Mining** graduation project: a Streamlit web app that recommends courses from academic history, interests, completed courses, learning activity, and similar students.

**Status: complete through Phase 10** — all nine pipeline stages implemented, evaluated, and exposed through a six-page UI. **174 tests pass.**

## What the system does

1. **Association rule mining (Apriori and FP-Growth)**
   Each student who completed a set of courses is treated as a *transaction* (a market basket). Frequent course combinations and rules such as `{Python, Statistics} → {Machine Learning}` are mined with **support**, **confidence**, and **lift**.

2. **User-based collaborative filtering**
   A student–course grade-point matrix and **cosine similarity** find students with similar patterns. Courses those neighbors completed (and the target student has not) are recommended, scored as the similarity-weighted average of neighbors' grade points.

3. **Student profile matching**
   Interests, major, academic level, difficulty fit, past performance, and engagement produce a normalized 0–100 matching score for every eligible course — and it works for cold-start students with no history.

4. **Hybrid engine**
   The three signals are fused with weights **CF 40% / association rules 35% / profile 25%** after normalization to a common scale. Apriori and FP-Growth are alternative implementations of the *same* association signal — only one miner runs. Missing signals drop out and weights renormalize, so cold-start students are never penalized.

5. **Temporal evaluation**
   A leak-free train/test split: per student, the last ~20% of passed courses (by `enrollment_date`) are hidden as test targets; everything before the cutoff trains the models. Precision/Recall/F1/MAP/NDCG @ K=5,10, coverage, and runtime are measured on 381 students.

## Architecture

```
personalized-course-recommender/
├── app.py                          # Streamlit home / system overview
├── config.py                       # Paths, seeds, mining thresholds, weights
├── requirements.txt
├── pytest.ini
├── data/                           # 4 CSVs: students, courses, enrollments, activity
├── data_generation/                # Realistic synthetic data generator + catalog
├── preprocessing/                  # Transactions, grade/engagement matrices, eligibility
├── algorithms/                     # apriori, fp_growth, collaborative_filtering,
│                                  # profile_matching, hybrid_recommender
├── evaluation/                     # evaluate.py — temporal split + ranking metrics
├── services/recommendation_service.py  # Cached engine bundle + per-student API
├── pages/                          # 6 Streamlit pages
├── utils/                          # helpers, ui theme, plotly builders
├── tests/                          # 174 tests across all layers
└── eval_*.csv                      # Saved Phase 9 results (consumed by the UI)
```

**Layering rule:** pages never call mining internals — they go through `services/recommendation_service.py`, which owns all caching (`st.cache_resource` for the one-time rule-mining bundle, `st.cache_data` for per-student results keyed by `student_id`).

## Requirements

- Windows 10/11
- Python **3.10–3.12**
- Internet access once, to install packages

Packages: Streamlit, Pandas, NumPy, MLxtend, Scikit-learn, Plotly, Pytest.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If activation is blocked: `Set-ExecutionPolicy -Scope Process ExecutionPolicy Bypass`.

## Run the app

```powershell
streamlit run app.py
# or
.\.venv\Scripts\python.exe -m streamlit run app.py
```

First load builds the engine bundle once (mines association rules) — expect a short spinner; afterwards every page is instant.

## Pages

| Page | Contents |
| --- | --- |
| Home (`app.py`) | Dataset KPIs, architecture summary, navigation |
| 1 · Dashboard | Per-student snapshot + top hybrid pick |
| 2 · Student Profile | Transcript, grade/engagement charts, what-if interest preview (read-only) |
| 3 · Recommendations | Ranked hybrid list, score breakdowns, explanations, filters, per-algorithm comparison |
| 4 · Data Mining | Apriori vs FP-Growth itemsets/rules, support & lift filters, runtime comparison |
| 5 · Evaluation | Phase 9 metrics tables + charts loaded from `eval_*.csv` |
| 6 · Admin | Dataset health checks, config summary, pipeline status |
| 7 · Add Student | Create a student profile → append to CSVs → immediate hybrid recommendations |

## Run tests

```powershell
pytest
# or
.\.venv\Scripts\python.exe -m pytest -q
```

## Evaluation results (Phase 9, measured)

Temporal split: 381 students, 1,249 held-out courses, last ~20% of passed courses per student. Ineligible rate = **0.0** for every algorithm.

| Algorithm | P@5 | R@5 | F1@5 | MAP@5 | NDCG@5 | P@10 | R@10 | F1@10 | MAP@10 | NDCG@10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Profile matching | **0.344** | 0.514 | **0.397** | 0.356 | 0.469 | **0.280** | **0.877** | **0.412** | **0.475** | **0.634** |
| Hybrid | 0.324 | 0.495 | 0.376 | 0.293 | 0.412 | 0.275 | 0.845 | 0.403 | 0.409 | 0.574 |
| Collaborative filtering | 0.331 | **0.515** | 0.387 | **0.361** | **0.476** | 0.211 | 0.631 | 0.308 | 0.409 | 0.535 |
| Association rules | 0.301 | 0.491 | 0.357 | 0.329 | 0.447 | 0.160 | 0.521 | 0.237 | 0.339 | 0.461 |

**Honest finding:** profile matching is the strongest single baseline — expected, since the data generator plants interest/major signals. The hybrid's value is robustness: 100% recommendation coverage and graceful degradation for cold-start students, not raw metric dominance. Association-rule coverage of the catalog is only 42.5% — rules need large antecedents.

Runtime: CF ≈ 2.8s, profile ≈ 3.2s, hybrid ≈ 15.6s (includes one-time mining) for all evaluated students. On this dataset mlxtend's `fpgrowth` was *slower* than `apriori` — measured, not assumed.

## Academic note on scores

Recommendation scores are **normalized ranking scores**, not calibrated probabilities of passing. Association-rule **confidence** is a conditional frequency; **lift** measures enrichment over chance. Hybrid weights are mixing weights chosen for interpretability and robustness, validated to sum to 1.0 — all tunable in `config.py`.

## Documentation

| Deliverable | Location |
| --- | --- |
| Academic project report (9 chapters) | `docs/final_report/report.md` |
| Defense presentation (Marp slides) | `docs/presentation/slides.md` |
| Defense Q&A guide (48 questions) | `docs/defense_guide/defense_guide.md` |

The slides use Marp format — render with `marp docs/presentation/slides.md` or the Marp VS Code extension.

## Regenerating the dataset

```powershell
.\.venv\Scripts\python.exe -m data_generation.generate_dataset
```

After regeneration, delete `eval_*.csv` and re-run `evaluation/evaluate.py` (see `evaluation/` for the entry point) to refresh the Evaluation page.
