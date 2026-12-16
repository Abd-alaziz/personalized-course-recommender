---
marp: true
theme: default
paginate: true
backgroundColor: #ffffff
style: |
  section { font-family: 'Segoe UI', system-ui, sans-serif; }
  h1 { color: #1F2937; }
  h2 { color: #4F46E5; }
  table { font-size: 0.75em; }
  .accent { color: #4F46E5; font-weight: 700; }
---

<!-- _class: lead -->
# Personalized Course Recommendation System

**Data Mining — Graduation Project**

Hybrid recommender: Association Rules + Collaborative Filtering + Profile Matching

Streamlit Web Application · Python · 184 tests passing

---

## Problem Statement

Students choose electives from large catalogs with **no unified guidance**:

- Prerequisite chains are hard to track manually
- Interests, major, and past performance are scattered signals
- "What did students like me take?" has no answer

**Goal:** ranked, *legal*, *personalized* course recommendations with explanations.

---

## Motivation & Objectives

**Why hybrid?** No single algorithm captures all signals:

| Signal type | Algorithm | Captures |
|---|---|---|
| Behavioral | Association rules | Curriculum co-occurrence patterns |
| Peer-based | Collaborative filtering | What similar students succeeded in |
| Profile-based | Profile matching | Interests, major, level, performance |

**Objectives:** synthetic dataset → 3 algorithm families → hybrid fusion → leak-free evaluation → web UI.

---

## System Architecture

```mermaid
flowchart LR
    UI["Streamlit UI<br/>6 pages"] --> SVC["Service layer<br/>cached engine bundle"]
    SVC --> PRE["Preprocessing<br/>transactions · matrices · eligibility"]
    SVC --> ALG["Algorithms<br/>Apriori · FP-Growth · CF · Profile · Hybrid"]
    PRE --> DATA[("data/*.csv<br/>400 students · 40 courses")]
    ALG --> EVAL["Evaluation<br/>temporal split + metrics"]
```

*Pages never touch mining code — everything flows through the cached service layer.*

---

## Dataset

**Synthetic, seed=42, fully reproducible**

| Table | Rows | Key contents |
|---|---|---|
| students | 400 | major, academic year, interests |
| courses | 40 | category, difficulty, prerequisites, description |
| enrollments | 5,764 | grade (A–F), completed flag, date |
| activity | 5,764 | time spent, lectures, engagement 0–100 |

- 5 majors · 4 year levels · 9 course categories · 3 difficulty levels
- Electives weighted ~4:1 by interest — **planted signal**
- 34/40 courses have prerequisites (core → branch chains)

---

## Preprocessing

Four representations built once, shared by all algorithms:

- **Transactions** — each student's *passed* courses = one market basket
- **Grade matrix** — student × course grade points (A=4 … F=0, NaN=never taken)
- **Engagement matrix** — mean engagement per student-course
- **Eligibility gate** — prerequisites ⊆ passed ∧ never attempted

*Missing interactions are never treated as failures.*

---

## Association Rule Mining

Each passed-course set is a **market basket**. Rules `X → Y` scored by:

- **Support** = P(X∪Y) · **Confidence** = P(Y|X) · **Lift** = conf/P(Y)

**Apriori:** level-wise candidate generation via downward closure.
**FP-Growth:** FP-tree mining without candidates — *identical output* (parity-tested).

> Example planted pattern recovered: Python+Statistics → ML, lift ≈ 2.4

---

## Collaborative Filtering

**User-based CF** over grade-point vectors:

```
sim(i,j) = cosine(v_i, v_j)        # grade points A=4…F=0
score(c) = Σ sim(i,t)·grade(i,c) / Σ sim(i,t)   # over top-15 neighbors
```

- Students with <3 finished courses excluded (cold-start safe)
- Missing ≠ failed: absent courses contribute zero evidence
- Output: `course_id, score, rank, n_neighbors`

---

## Profile Matching

Transparent weighted sum, `score = 100 × Σ wᵢ·cᵢ`:

| Component | Weight | Signal |
|---|---|---|
| Interest match | 0.35 | interests → course categories |
| Major match | 0.20 | major → aligned categories |
| Level–difficulty fit | 0.20 | year vs. course difficulty |
| Performance fit | 0.15 | avg grade readiness vs. difficulty |
| Engagement fit | 0.10 | engagement by category |

Missing signals → neutral 0.5. **Works with zero history.**

---

## Hybrid Recommendation

Normalize all signals to [0,1], then fuse:

```
final = 100 × Σ wᵢ·normᵢ / Σ wᵢ(present)
```

| Component | Weight | Normalization |
|---|---|---|
| Collaborative filtering | 0.40 | score ÷ 4 |
| Association rules | 0.35 | conf·lift/(lift+1)·support, max over rules |
| Profile matching | 0.25 | score ÷ 100 |

- Missing components **renormalize** — cold-start never penalized
- Apriori & FP-Growth = **one** signal, not two
- Rules mined **once**, indexed by antecedent — no per-student scans

---

## Application Demo

**6 Streamlit pages** — service layer caches everything:

- **Dashboard** — student snapshot + top pick
- **Profile** — transcript, grade/engagement charts, what-if preview
- **Recommendations** — ranked cards, score breakdowns, explanations, filters
- **Data Mining** — Apriori vs FP-Growth, support/lift controls
- **Evaluation** — real measured metrics from `eval_*.csv`
- **Admin** — dataset health, config, pipeline status

*First load ~1.3s (one-time mining); student switch ~30ms.*

---

## Evaluation Methodology

**Temporal split — no leakage:**

- Per student: last ~20% of *passed* courses (by date) = hidden test targets
- Train = enrollments **strictly before** the earliest held-out date
- Held-out grades/courses/activity never enter training matrices or mining

**Split:** 381 students · 1,249 held-out courses · 19 skipped (thin history)

**Metrics:** Precision@K, Recall@K, F1@K, MAP@K, NDCG@K (K=5,10) + coverage + ineligible rate.

---

## Experimental Results

| Algorithm | P@5 | R@5 | F1@5 | NDCG@5 | P@10 | R@10 | F1@10 | NDCG@10 |
|---|---|---|---|---|---|---|---|---|
| **Profile** | **.344** | .514 | **.397** | .469 | **.280** | **.877** | **.412** | **.634** |
| Hybrid | .324 | .495 | .376 | .412 | .275 | .845 | .403 | .574 |
| CF | .331 | **.515** | .387 | **.476** | .211 | .631 | .308 | .535 |
| Rules | .301 | .491 | .357 | .447 | .160 | .521 | .237 | .461 |

**Coverage:** profile & hybrid = **100%** of students · ineligible rate = **0.0** everywhere

---

## Honest Interpretation

**Why profile matching wins:** the generator plants interest/major signals — profile matching reads the same signal the simulator wrote. *Correct result, not a failure.*

**Why hybrid still matters:**
- 100% coverage vs CF's 96% (cold-start students still get served)
- Graceful degradation — missing signals renormalize, never penalize
- Most explainable: every rec shows which signals fired

**Association rules alone:** weakest (42.5% catalog coverage) but add unique curriculum signal inside the hybrid.

---

## Apriori vs FP-Growth

| | Apriori | FP-Growth |
|---|---|---|
| Itemsets @0.20 | 4,167 | identical |
| Rules @0.20 | 153,807 | identical |
| Runtime | **faster** (~0.03s) | slower (~0.98s) |

*Measured surprise:* mlxtend's FP-Growth loses at this scale — tree overhead dominates on 5.7k transactions × 40 items. Both selectable via config; hybrid uses Apriori.

---

## Limitations & Future Work

**Limitations:**
- Synthetic data — demonstrates methodology, not real-world accuracy
- Heuristic weights, not learned parameters
- Single-course recommendations (no sequencing/planning)
- Recall ceiling <1.0 by design (held-out prereqs unreachable)

**Future:** real institutional data · learned hybrid weights · sequential planning · content embeddings · production DB + auth.

---

<!-- _class: lead -->
# Conclusion

A complete, evaluated, explainable hybrid recommender —
**184 tests · 0 legality violations · honest measured results**

*Thank you — questions?*
