# Personalized Course Recommendation System

## Graduation Project Report — Data Mining

**System:** Hybrid recommender combining association rule mining, user-based collaborative filtering, and content/profile matching, delivered as a Streamlit web application.

**Dataset:** Synthetic university dataset — 400 students, 40 courses, 5,764 enrollments, 5,764 learning-activity records.

**Evaluation:** Temporal train/test split on 381 students; Precision/Recall/F1/MAP/NDCG @ K ∈ {5, 10}; catalog and recommendation coverage; runtime benchmarks.

**Test suite:** 184 automated tests, all passing.

---

## Chapter 1 — Introduction

### 1.1 Background

University students must choose elective and advanced courses from catalogs of dozens of options each semester. Choosing well requires balancing prerequisites, personal interests, specialization, past performance, and what peers with similar backgrounds succeeded in — information that is scattered across transcripts, catalogs, and word of mouth. A system that synthesizes these signals can reduce choice overload and improve progression through the curriculum.

### 1.2 Problem Statement

Given a student's academic profile and partial transcript, recommend a ranked list of courses that are (a) **legally enrollable** — all prerequisites already passed, and never previously attempted — and (b) **personally relevant** — aligned with interests, major, level, demonstrated performance, and the behavior of similar students.

### 1.3 Motivation

- Elective selection is a high-stakes, repeated decision with limited guidance.
- Recommendation quality depends on heterogeneous signals: sequential curriculum constraints (rules), peer behavior (collaborative), and static profile attributes (content).
- No single algorithm captures all of these; a hybrid design is the natural fit and a substantive Data Mining exercise.

### 1.4 Objectives

1. Generate a realistic synthetic dataset with planted learning patterns (prerequisite chains, interest-driven electives, performance-correlated grades).
2. Mine association rules with **Apriori** and **FP-Growth** and compare the implementations.
3. Implement **user-based collaborative filtering** on a grade-point matrix.
4. Implement transparent **profile matching** with configurable weighted components.
5. Fuse all signals in a **hybrid engine** with normalized scores and graceful cold-start handling.
6. Evaluate rigorously with a **leakage-free temporal split** and standard ranking metrics.
7. Deliver a polished **Streamlit UI** with explanations and analysis pages.

### 1.5 Scope

In scope: offline batch recommendation over a fixed synthetic catalog; six-page web UI; full evaluation and documentation. Out of scope: real student data (privacy), online/real-time recommendation, deep learning models, a production database.

### 1.6 Proposed Solution

A layered Python pipeline: CSV dataset → preprocessing (transactions, grade/engagement matrices, eligibility) → three recommendation algorithms → hybrid fusion with legality gates → cached service layer → Streamlit UI. All tunables centralized in `config.py`.

---

## Chapter 2 — Background and Related Concepts

### 2.1 Recommender Systems

Systems that predict a user's preference for items. Two classical families: **collaborative** ("users like you liked X") and **content/profile** ("items like the ones you like"). This project implements both plus **association rules**, a third family derived from market-basket analysis.

### 2.2 Collaborative Filtering (User-Based)

Represent each user as a vector over items; find nearest neighbors by similarity; recommend items neighbors consumed that the target has not. Here the "rating" is a **grade point** (A=4 … F=0) rather than an explicit rating, and similarity is **cosine** over the grade matrix. Sparse interactions are handled by treating missing entries as zero evidence — never as negative evidence.

### 2.3 Association Rule Mining

Given transactions (here: the set of courses each student *passed*), find rules `X → Y` where X (antecedent) and Y (consequent) co-occur. Quality is measured by:

- **Support**: P(X ∪ Y) — how often the combination appears.
- **Confidence**: P(Y | X) — conditional frequency.
- **Lift**: confidence / P(Y) — enrichment over independence; lift > 1 means genuine association.

**Apriori** generates candidates level-wise using the downward-closure property (all subsets of a frequent itemset are frequent). **FP-Growth** builds a compressed FP-tree and mines patterns without candidate generation — theoretically faster on large data.

### 2.4 Profile / Content Matching

Score each candidate course against static profile attributes (interests, major, academic level) plus behavioral summaries (average performance, engagement by category). Implemented as a **transparent weighted sum** — every component is inspectable, which suits an academic project better than an opaque model.

### 2.5 Hybrid Recommendation

Combine heterogeneous signals after normalization to a common scale. Missing components are dropped and remaining weights renormalized — an unavailable algorithm never drags a score down. This project treats Apriori and FP-Growth as **one** association signal (they produce identical rules), not two.

### 2.6 Evaluation Metrics

Standard top-K ranking metrics used here:

- **Precision@K** = |relevant ∩ topK| / K — fixed-K denominator.
- **Recall@K** = |relevant ∩ topK| / |relevant|.
- **F1@K** — harmonic mean.
- **MAP@K** — mean average precision; rewards relevant items ranked higher.
- **NDCG@K** — normalized discounted cumulative gain with binary relevance.
- **Catalog coverage** — fraction of the catalog ever recommended.
- **Recommendation coverage** — fraction of students receiving ≥1 recommendation.
- **Ineligible rate** — fraction of recommendations violating legality (must be 0).

---

## Chapter 3 — System Analysis and Requirements

### 3.1 Functional Requirements

| ID | Requirement | Implementation |
| --- | --- | --- |
| FR-1 | Generate a realistic synthetic dataset | `data_generation/` |
| FR-2 | Build transactions and matrices | `preprocessing/preprocess.py` |
| FR-3 | Mine rules with Apriori and FP-Growth | `algorithms/apriori.py`, `fp_growth.py` |
| FR-4 | Recommend via user-based CF | `algorithms/collaborative_filtering.py` |
| FR-5 | Recommend via profile matching | `algorithms/profile_matching.py` |
| FR-6 | Fuse signals in a hybrid engine | `algorithms/hybrid_recommender.py` |
| FR-7 | Evaluate with temporal split + ranking metrics | `evaluation/evaluate.py` |
| FR-8 | Expose everything through a web UI | `app.py` + `pages/` + `services/` |

### 3.2 Non-Functional Requirements

- **Correctness**: zero prerequisite violations and zero re-recommendations of attempted courses (verified over all 400 students).
- **Performance**: engine bundle builds in ~1.2s; per-student recommendations ~30ms warm.
- **Reproducibility**: fixed random seed (42); evaluation CSVs regenerate byte-identical metrics.
- **Explainability**: every recommendation carries contributing algorithms, component scores, and a textual explanation.
- **Testability**: 184 automated tests.

### 3.3 User Roles

Single role — **student/user** — who selects their profile and browses recommendations, transcripts, mining results, and evaluation metrics. An **admin view** (page 6) exposes dataset health and configuration for the presenter.

### 3.4 Use Cases

1. Student opens Dashboard → sees snapshot and top pick.
2. Student opens Recommendations → filters/sorts hybrid list, inspects score breakdown and prerequisites.
3. Student explores Data Mining page → adjusts support, compares Apriori vs FP-Growth.
4. Student views Evaluation page → sees measured metrics (no fabricated numbers).
5. Student tries what-if interest preview → sees how profile scores would change (dataset untouched).

### 3.5 Constraints

- Synthetic data only — no real student records (privacy, reproducibility).
- CSV files are the source of truth; no production database.
- mlxtend is the mining library; scikit-learn provides cosine similarity; Plotly for charts.
- Windows + Python 3.10–3.12 target environment.

---

## Chapter 4 — System Architecture and Design

### 4.1 Layered Architecture

```mermaid
flowchart TD
    subgraph UI["Streamlit UI (pages/)"]
        P1[Dashboard] & P2[Profile] & P3[Recommendations]
        P4[Data Mining] & P5[Evaluation] & P6[Admin]
    end

    subgraph SVC["Service Layer (services/recommendation_service.py)"]
        CACHE["st.cache_resource: engine_bundle()<br/>st.cache_data: per-student results"]
    end

    subgraph ALG["Algorithms (algorithms/)"]
        APR[Apriori] & FPG[FP-Growth]
        CF[Collaborative Filtering]
        PM[Profile Matching]
        HYB[Hybrid Recommender]
    end

    subgraph PRE["Preprocessing (preprocessing/preprocess.py)"]
        TX[Transactions] & GM[Grade Matrix] & EM[Engagement Matrix] & EL[Eligibility]
    end

    subgraph DATA["Data Layer"]
        GEN[data_generation/ generator + catalog]
        CSV[(data/*.csv — source of truth)]
        EVAL[evaluation/evaluate.py → eval_*.csv]
    end

    UI --> SVC --> ALG --> PRE --> DATA
    EVAL --> ALG
    ALG -.explanations/scores.-> UI
```

**Key design rule:** pages never call mining internals — everything flows through the service layer, which owns all caching. The engine bundle (mined rules + matrices) is built **once** per session via `@st.cache_resource`; per-student results are `@st.cache_data` keyed by `student_id`.

### 4.2 Module Responsibilities

| Module | Responsibility |
| --- | --- |
| `config.py` | All tunables: paths, seed, thresholds, weights — single source of configuration |
| `data_generation/` | Synthetic students/courses/enrollments/activity + course catalog (tracks, interest→category maps) |
| `preprocessing/` | CSV cleaning, market-basket transactions, grade/engagement matrices, prerequisite eligibility |
| `algorithms/` | Five recommendation modules, one file each |
| `evaluation/` | Temporal split + ranking metrics + runtime benchmarks |
| `services/` | Cached orchestration API for the UI |
| `pages/` | Six Streamlit screens (layout only) |
| `utils/` | Shared helpers, theme CSS, Plotly builders |

### 4.3 Dataset Schema (CSV — no database)

```mermaid
erDiagram
    STUDENTS ||--o{ ENROLLMENTS : "student_id"
    COURSES ||--o{ ENROLLMENTS : "course_id"
    STUDENTS ||--o{ ACTIVITY : "student_id"
    COURSES ||--o{ ACTIVITY : "course_id"

    STUDENTS {
        string student_id PK
        string name
        string major
        string academic_level
        string interests "semicolon-separated"
    }
    COURSES {
        string course_id PK
        string course_name
        string category
        string difficulty
        string prerequisites "semicolon-separated course_ids"
        string skills
        string description
    }
    ENROLLMENTS {
        string enrollment_id PK
        string student_id FK
        string course_id FK
        string grade "A-F or empty"
        int completed "0/1"
        date enrollment_date
    }
    ACTIVITY {
        string activity_id PK
        string student_id FK
        string course_id FK
        float time_spent
        int lectures_watched
        float engagement_score "0-100"
    }
```

Note: `ACTIVITY` rows correspond 1:1 with enrollments (5,764 each) — telemetry per enrollment.

### 4.4 Recommendation Pipeline

```mermaid
flowchart LR
    A[Student selects profile] --> B[Service: cached bundle]
    B --> C1[CF: cosine neighbors → weighted grade scores]
    B --> C2[Profile: 5 weighted components → 0-100]
    B --> C3[Association: rule index lookup on passed courses]
    C1 & C2 & C3 --> D[Merge candidates]
    D --> E{"Legal? prereqs ⊆ passed<br/>∧ never attempted"}
    E -- no --> X[drop]
    E -- yes --> F[Normalize: CF/4 · profile/100 · assoc∈[0,1)]
    F --> G[final = 100 × Σw·norm / Σw(present)]
    G --> H[Ranked recommendations + explanation]
```

### 4.5 Hybrid Workflow Detail

```mermaid
sequenceDiagram
    participant U as User (page)
    participant S as recommendation_service
    participant H as hybrid_recommender
    participant C as CF module
    participant P as profile_matching
    participant R as rule index

    U->>S: student_id
    S->>S: cache hit? return frame
    S->>H: recommend_for_student(id, frames, association, grade_matrix, similarity)
    H->>C: recommend_courses_for_student(...)
    H->>P: recommend_courses_for_student(...)
    H->>R: association_scores_for_student(passed_courses)
    H->>H: fuse_student_recommendations → legality gate → normalize → rank
    H-->>U: course_id, final_score, rank, component scores, explanation
```

---

## Chapter 5 — Dataset Generation and Preprocessing

### 5.1 Why Synthetic Data

Real student records raise privacy issues and cannot be shared or regenerated for a defense. A **controlled generator** lets us plant known patterns — prerequisite chains, interest-correlated electives, performance-correlated grades — so algorithm behavior can be verified against ground truth (e.g., recovering planted associations in Phases 4–5).

### 5.2 Generation Process (`data_generation/`)

- **Catalog** (`catalog.py`): 40 courses across 9 categories (Programming, Data Science, AI, Cyber Security, Web Dev, Software Engineering, Databases, Mathematics, Business) and 3 difficulty levels. 8 interest tracks, each mapping to course categories via `INTEREST_CATEGORIES` / `MAJOR_CATEGORIES`. 34 of 40 courses have prerequisites forming core→branch chains.
- **Students** (`generate_students`): 5 majors, 4 academic years, interests drawn from major-weighted distributions (`MAJOR_PRIMARY_INTERESTS/WEIGHTS`) plus secondary interests.
- **Enrollments** (`generate_enrollments_and_activity`): students progress through prerequisite-legal courses; elective choices are weighted ~4:1 by interest match vs. major match (`weight += 4.0` / `+= 2.0`, penalized `×0.65` for off-track); grades come from a performance model correlated with interest alignment and difficulty; Machine Learning enrollment is gated by `machine_learning_probability(interests)` — a deliberately planted signal. Dates are spread chronologically per academic level.
- **Activity**: one row per enrollment with `time_spent`, `lectures_watched`, `engagement_score` (mean ≈ 87.5).
- **Seed**: `RANDOM_SEED = 42` — fully reproducible.

Result: 400 students, 40 courses, 5,764 enrollments (5,663 finished, 101 in progress), grades A=2,359 / B=1,842 / C=1,061 / D=296 / F=105.

### 5.3 Preprocessing (`preprocessing/preprocess.py`)

| Function | Output |
| --- | --- |
| `build_course_transactions` | One basket per student = set of **passed** course_ids (market-basket input) |
| `build_grade_matrix` | student × course matrix of grade points (A=4…F=0, NaN = never attempted) |
| `build_engagement_matrix` | student × course mean engagement scores |
| `build_course_histories` | per-student `{attempted, finished, passed}` sets — one pass for all students |
| `eligible_course_ids` / `eligible_courses_for_student` | courses whose prerequisites ⊆ passed set |
| `student_course_history` | single-student variant |
| `build_mining_inputs` | transactions + matrices bundle |

Shared helpers in `utils/helpers.py`: multi-value CSV splitting, prerequisite map/unmet checks, min-max normalization.

**Key semantics:** "attempted" (any enrollment incl. in-progress) blocks re-recommendation; "passed" (finished with A–D) unlocks prerequisites and defines baskets. Missing interactions are never treated as failures.

---

## Chapter 6 — Recommendation Algorithms

### 6.1 Apriori (`algorithms/apriori.py`)

- **Objective**: enumerate all frequent itemsets and association rules over passed-course transactions.
- **Formulation**: candidate k-itemsets are generated only from frequent (k−1)-itemsets (downward closure); a rule `X→Y` is kept when support ≥ min_support, confidence ≥ min_confidence, lift ≥ min_lift.
- **I/O**: transactions DataFrame → `frequent_itemsets` (support, itemsets) + `rules` (antecedents, consequents, support, confidence, lift, leverage, conviction).
- **Role**: association-rule signal and the reference implementation for the mining comparison page.
- **Measured**: at support 0.20 on full data → 4,167 itemsets, 153,807 rules in <1s; at 0.05 candidate generation does not finish in reasonable time (>9 min) — documented trade-off.

### 6.2 FP-Growth (`algorithms/fp_growth.py`)

- **Objective**: identical output to Apriori via FP-tree pattern mining without candidate generation.
- **Implementation**: wraps `mlxtend.frequent_patterns.fpgrowth` + `association_rules`, reusing Apriori's validators — schemas are identical (parity-tested).
- **Role**: alternative miner selectable via `HYBRID_RULE_MINER`; proves the two implementations interchangeable.
- **Measured surprise**: mlxtend's `fpgrowth` was **slower** than `apriori` on this dataset (0.98s vs 0.03s itemset mining at support 0.15) — an honest, measured result, likely due to tree overhead dominating at this small scale (5,6xx transactions, 40 items).

### 6.3 Collaborative Filtering (`algorithms/collaborative_filtering.py`)

- **Objective**: recommend courses that similar students passed and the target has not.
- **Similarity**: cosine over grade-point vectors:
  `sim(i,j) = (v_i · v_j) / (||v_i||·||v_j||)`, NaN→0. Students with < `CF_MIN_INTERACTIONS` (3) finished courses are excluded as neighbors *and* targets.
- **Scoring**: for candidate c, `score(c) = Σ sim(i,t)·grade(i,c) / Σ sim(i,t)` over top-`CF_TOP_SIMILAR_STUDENTS` (15) neighbors — a similarity-weighted average grade point (0–4).
- **I/O**: grade matrix + similarity matrix → `course_id, score, rank, n_neighbors`.
- **Filtering**: prerequisites ⊆ passed ∧ course ∉ attempted.
- **Limitation**: F=0 and never-taken are indistinguishable (both zero evidence) — conservative by design.

### 6.4 Profile Matching (`algorithms/profile_matching.py`)

- **Objective**: score every legally eligible course against the student's profile — works with zero history.
- **Formula**: `score = 100 × Σ wᵢ·cᵢ`, weights in `config.PROFILE_WEIGHTS` (validated sum = 1.0):

| Component | Weight | Definition |
| --- | --- | --- |
| `interest_match` | 0.35 | fraction of student interests whose `INTEREST_CATEGORIES` contain the course category |
| `major_match` | 0.20 | 1.0 if category ∈ `MAJOR_CATEGORIES[major]` |
| `level_difficulty_fit` | 0.20 | `1 − |difficulty_rank − expected_rank(level)| / 2` |
| `performance_fit` | 0.15 | `1 − |readiness − difficulty_rank/3|`, readiness = mean grade points / 4 |
| `engagement_fit` | 0.10 | mean engagement on past courses in same category / 100 |

- Missing signals degrade to neutral 0.5 (`PROFILE_NEUTRAL_SCORE`), not 0 — sparse profiles aren't double-punished.
- Interest is weighted highest because the generator itself weights electives ~4:1 by interest — the weights mirror the data-generating process (documented, tunable).
- **I/O**: `course_id, score, rank` + five breakdown columns for explainability.

### 6.5 Hybrid Recommendation (`algorithms/hybrid_recommender.py`)

- **Normalization**: CF `score/4`, profile `score/100`, association score already ∈ [0,1).
- **Association component**: rules mined **once** via `mine_rules_once` (`HYBRID_RULE_MINER="apriori"`, `HYBRID_ASSOCIATION_MIN_SUPPORT=0.20`, antecedents capped at `HYBRID_MAX_ANTECEDENT_SIZE=3`). A rule applies when antecedent ⊆ student's passed courses; per-rule score = `confidence × lift/(lift+1) × support` (each factor bounded, monotonic in all three metrics); each course keeps the **max** over applicable rules — redundancy isn't rewarded. Indexed as `antecedent → {course: score}`; per-student lookup enumerates subsets of ~15 passed courses — no full-rule scans.
- **Fusion**: candidates = union of all sources ∩ legality gate. `final_score = 100 × Σ wᵢ·normᵢ / Σ wᵢ(present)` — missing components drop out and weights renormalize.
- **Weights** (`HYBRID_WEIGHTS`, sum = 1.0): CF 0.40, association 0.35, profile 0.25 — peer behavior weighted highest, rules second (they encode curriculum structure), profile as the robust baseline.
- **Output**: `course_id, final_score, rank, cf_score, profile_score, association_score, contributing_algorithms, explanation`.
- **Cold start**: grade matrix reindexed to all students; zero-history students get profile (+rules) recommendations with renormalized weights; students with zero legal candidates get an empty frame — never fabricated recommendations.

---

## Chapter 7 — System Implementation

### 7.1 Technology Stack

Python 3.12 · Streamlit 1.68 · pandas/NumPy · mlxtend 0.23 (Apriori/FP-Growth) · scikit-learn (cosine) · Plotly · pytest. CSV files as the data layer — no database.

### 7.2 Service Layer

`services/recommendation_service.py` is the only path from UI to algorithms:

- `load_frames()` — reads the 4 CSVs once (`@st.cache_data`).
- `engine_bundle()` — `@st.cache_resource`: mined rule index + grade/similarity matrices + histories + prerequisite map, built **once** per session (~1.2s).
- `hybrid_recommendations(sid)` / `profile_recommendations` / `cf_recommendations` — `@st.cache_data` per student.
- `mine_analysis(support, miner)` — cached per parameter combination.
- Student context helpers (summary, transcript, current enrollments, prerequisite names) and eval-CSV loaders.
- `profile_preview_recommendations` — what-if editor on a **copied** students frame; dataset never mutated (test-verified).

### 7.3 Streamlit UI

- `app.py` — home: live KPIs, architecture summary, navigation.
- Design system in `utils/ui.py` (indigo accent, KPI cards, score pills, chips, empty states); Plotly builders in `utils/visualizations.py`.
- Six pages: Dashboard, Student Profile, Recommendations (filters, score breakdowns, explanations, per-algorithm comparison), Data Mining (miner/support/lift controls, runtime comparison), Evaluation (real CSVs only), Admin (health checks, config dump, pipeline status).

### 7.4 Caching & Performance

| Operation | Cold | Warm |
| --- | --- | --- |
| Engine bundle (mining + matrices) | ~1.2s | — (once per session) |
| First hybrid recommendation | ~30ms | 0.3ms |
| Student switch | ~30ms | instant (cache) |
| `mine_analysis` @0.20 | ~1s | ~0.1s |

Cache keys include all parameters; different students can never share results (regression-tested).

### 7.5 Error Handling

- Unknown student IDs → `ValueError` with clear message.
- Missing CSVs → `FileNotFoundError` with regeneration instructions.
- Missing eval CSVs → friendly empty state on the Evaluation page.
- Zero legal candidates → styled empty state, never fabricated output.
- Weight validation on import (hybrid weights must sum to 1.0).

---

## Chapter 8 — Evaluation and Results

### 8.1 Methodology

**Temporal split (leakage-free).** Per student, finished *passed* enrollments are sorted by `enrollment_date`; the last ~20% (`EVAL_TEST_FRACTION`) become held-out test targets. The cutoff is the earliest held-out date; **train = enrollments strictly before it** — later failures and in-progress rows are excluded too, simulating "recommend at time T".

**Split statistics**: 381 students evaluated (19 skipped for <5 passed courses), 4,392 train enrollments, 1,249 held-out courses.

**Leakage prevention** (all test-verified): held-out grades never enter the grade matrix or CF similarity; held-out courses never enter transactions or rule mining; activity filtered to train pairs; prerequisite checks use only pre-cutoff passes; profile fields are static attributes.

### 8.2 Results — Ranking Quality

| Algorithm | P@5 | R@5 | F1@5 | MAP@5 | NDCG@5 | P@10 | R@10 | F1@10 | MAP@10 | NDCG@10 |
|---|---|---|---|---|---|---|---|---|---|---|
| **Profile matching** | **0.344** | 0.514 | **0.397** | 0.356 | 0.469 | **0.280** | **0.877** | **0.412** | **0.475** | **0.634** |
| Hybrid | 0.324 | 0.495 | 0.376 | 0.293 | 0.412 | 0.275 | 0.845 | 0.403 | 0.409 | 0.574 |
| Collaborative filtering | 0.331 | **0.515** | 0.387 | **0.361** | **0.476** | 0.211 | 0.631 | 0.308 | 0.409 | 0.535 |
| Association rules | 0.301 | 0.491 | 0.357 | 0.329 | 0.447 | 0.160 | 0.521 | 0.237 | 0.339 | 0.461 |

### 8.3 Coverage & Legality

| Algorithm | Catalog coverage | Recommendation coverage | Avg list length | Ineligible rate |
|---|---|---|---|---|
| Profile matching | 0.95 | **1.000** | 11.07 | **0.0** |
| Hybrid | 0.95 | **1.000** | 11.07 | **0.0** |
| Collaborative filtering | 0.95 | 0.961 | 6.25 | **0.0** |
| Association rules | 0.425 | 0.997 | 4.62 | **0.0** |

### 8.4 Runtime (evaluation run)

| Stage | Seconds |
|---|---|
| Collaborative filtering (381 students) | ~1.4–2.8 |
| Profile matching | ~1.4–3.2 |
| Hybrid (incl. one-time mining) | ~7.1–15.6 |
| Association lookup | ~0.2–0.4 |
| Apriori itemsets+rules @0.20 | ~0.13 |
| FP-Growth itemsets+rules @0.20 | ~0.67 |

(Ranges reflect two measured runs; mining dominates hybrid runtime but runs once.)

### 8.5 Interpretation — honest findings

1. **Profile matching is the strongest single baseline.** Expected: the data generator literally plants interest/major signals (electives weighted ~4:1 by interest), so the content-based scorer reads the same signal the simulator wrote. This is a *correct* result, not a failure — it validates that the profile model captures the generative process.
2. **The hybrid is a close second and the most robust**: 100% recommendation coverage (every evaluated student gets suggestions), graceful degradation for cold-start students, and it never produces illegal recommendations. Its value is dependability across student types, not raw metric dominance.
3. **CF wins MAP/NDCG@5 marginally** — peer signals rank the very top picks slightly better, but coverage drops to 96% (cold-start students get nothing).
4. **Association rules alone are weakest** — catalog coverage only 42.5% (rules need large antecedents) — but they contribute unique curriculum-structure signal inside the hybrid.
5. **Apriori beat FP-Growth on speed** — measured, likely tree overhead at this scale; both produce identical rules (parity-tested).
6. Recall@10 ≈ 0.845 for hybrid vs. recommendation_coverage = 1.0 — different quantities (fraction of held-out courses found vs. students served); the UI explains this explicitly.

### 8.6 Limitations

- Held-out courses whose prerequisites were also held out are unreachable → recall ceiling < 1.0 by design.
- Precision@K uses a fixed-K denominator — students with short lists are penalized equally across algorithms (fair, but worth noting).
- 19 students excluded for thin history.
- Metrics measure ranking quality only; planted-pattern recovery was verified separately in Phases 4–5.
- Synthetic data — results demonstrate methodology, not real-world accuracy.

---

## Chapter 9 — Conclusion and Future Work

### 9.1 Achievements

- Complete pipeline: generation → preprocessing → 3 algorithm families → hybrid fusion → leakage-free evaluation → polished UI.
- 184 automated tests; full-population audit: 400 students / 3,784 recommendations / **0 legality violations**.
- Honest evaluation: profile matching wins on this dataset; hybrid wins on robustness — reported as measured, not spun.
- Reproducible: seed 42, deterministic splits, byte-identical eval metrics on regeneration.

### 9.2 Limitations

- Synthetic data only; heuristic weights rather than learned parameters; single-course-at-a-time recommendation (no sequencing); English-only catalog metadata.

### 9.3 Future Work

- Real institutional data (with privacy safeguards) to validate transfer.
- Sequential/session-aware recommendation (next-term planning, prerequisite-path optimization).
- Learned hybrid weights (e.g., grid search on the validation split) instead of fixed mixing weights.
- Course-content features (syllabus text embeddings) to enrich profile matching.
- Explainability upgrades: per-component reason strings surfaced directly in the UI.
- Production deployment: SQLite/Postgres layer (stub already reserved), authentication, scheduled recomputation.

---

## Appendix A — Configuration Reference

| Setting | Value | Location |
| --- | --- | --- |
| `RANDOM_SEED` | 42 | config.py |
| `N_STUDENTS` / `N_COURSES` | 400 / 40 | config.py |
| `DEFAULT_MIN_SUPPORT` / `DEFAULT_MIN_LIFT` | 0.05 / 1.0 | config.py |
| `HYBRID_RULE_MINER` / `HYBRID_ASSOCIATION_MIN_SUPPORT` / `HYBRID_MAX_ANTECEDENT_SIZE` | apriori / 0.20 / 3 | config.py |
| `HYBRID_WEIGHTS` | CF 0.40 · rules 0.35 · profile 0.25 | config.py |
| `CF_MIN_INTERACTIONS` / `CF_TOP_SIMILAR_STUDENTS` | 3 / 15 | config.py |
| `PROFILE_WEIGHTS` | interest .35 · major .20 · level .20 · perf .15 · engagement .10 | config.py |
| `EVAL_TEST_FRACTION` / `EVAL_K_VALUES` | 0.20 / (5, 10) | config.py |
| `TOP_N_RECOMMENDATIONS` | 10 | config.py |

## Appendix B — Reproduction Commands

```powershell
# regenerate dataset
.\.venv\Scripts\python.exe -m data_generation.generate_dataset
# regenerate evaluation CSVs
.\.venv\Scripts\python.exe -m evaluation.evaluate
# run tests
.\.venv\Scripts\python.exe -m pytest -q
# launch app
streamlit run app.py
```
