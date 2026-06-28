# 🇮🇳 India Runs — Redrob AI Candidate Ranking System
### Track 1: Intelligent Candidate Discovery | Data & AI Challenge

> **Build what next India runs on.**  
> An AI-powered pipeline that ranks candidates for any job description — going beyond keywords to understand semantic fit, behavioral intent, and career trajectory.

---

## 🎯 Problem Statement

Recruiters face a critical challenge: filtering thousands of profiles to find the right candidate. Traditional keyword filters miss contextual signals — a candidate who's never used the exact phrase "LLM fine-tuning" may still be the best ML hire. We need a system that **understands**, not just matches.

---

## 🏗️ Architecture

```
                       ┌─────────────────────────────────┐
                       │         Job Description          │
                       └────────────────┬────────────────┘
                                        │
              ┌─────────────────────────▼──────────────────────────┐
              │                   4-Layer Scorer                    │
              │                                                      │
              │  Layer 1: Semantic (40%)  ← TF-IDF bigram cosine   │
              │  Layer 2: Skill F1 (30%)  ← Weighted keyword match  │
              │  Layer 3: Behavior (20%)  ← Activity + intent       │
              │  Layer 4: Growth   (10%)  ← Experience + trajectory │
              └─────────────────────────┬──────────────────────────┘
                                        │
                              ┌─────────▼────────┐
                              │   Score Fusion    │
                              │  Weighted Sum     │
                              │  + Normalization  │
                              └─────────┬────────┘
                                        │
                              ┌─────────▼────────┐
                              │  LLM Explainer    │
                              │  (Claude API)     │
                              │  Top 5 per JD     │
                              └─────────┬────────┘
                                        │
                              ┌─────────▼────────┐
                              │  Ranked Output    │
                              │  CSV + Terminal   │
                              └──────────────────┘
```

### Layer 1 — Semantic Similarity (40%)
TF-IDF with bigrams (1–2 grams), sublinear TF scaling, 8,000 features. Fitted on the full corpus (JD + all candidates) to capture domain-specific IDF weighting for hiring vocabulary. Cosine similarity between JD vector and each candidate profile vector.

**Why this works:** A candidate describing "building ranking systems for product search" will match a JD asking for "ML engineer — search & ranking" even without exact keyword overlap.

### Layer 2 — Skill Match Score (30%)
F1-weighted overlap between required skills (from JD) and candidate skills. Uses both precision (candidate's skills that are relevant) and recall (how many required skills the candidate has).

**Why F1 not just recall:** Prevents gaming by candidates listing 50 irrelevant skills.

### Layer 3 — Behavioral Signals (20%)
Composite of:
| Signal | Weight | Logic |
|--------|--------|-------|
| Recency (last active) | 30% | Active within 7d = 1.0, 180d = 0.0 |
| Profile completeness | 25% | Raw % / 100 |
| Response rate | 20% | Direct 0–1 signal |
| Job-seeking intent | 15% | Applications in last 30d (capped at 20) |
| Open to work flag | 10% | Binary bonus |

### Layer 4 — Career Growth (10%)
Bell curve scoring on experience vs. JD requirement:
- In range → 1.0
- Under-experienced → linear ramp
- Over-qualified → soft penalty (0.5 floor, prevents discarding senior candidates)

Combined with `career_growth_score` (career trajectory velocity).

### Layer 5 — LLM Explainer (Claude)
Top 5 candidates per JD get a 3-sentence natural language assessment from Claude explaining *why* they rank highly — their specific skills, signals, and fit rationale. This makes the output actionable for recruiters.

---

## 📁 Project Structure

```
india_runs/
├── demo.py                    # ← Single command entry point
├── requirements.txt
├── README.md
├── ranker/
│   ├── __init__.py
│   └── ranker.py              # Core ranking engine (4 layers + LLM)
├── data/
│   ├── generate_data.py       # Synthetic dataset generator
│   ├── candidates.csv         # 200 candidate profiles
│   └── job_descriptions.json  # 3 JDs (Data Science, Backend, ML/Search)
└── output/
    └── ranked_candidates.csv  # ← Submission output
```

---

## 🚀 Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate dataset (already included)
```bash
python data/generate_data.py
```

### 3. Run the full ranking pipeline
```bash
python demo.py
```

### Options
```bash
python demo.py --jd JD001         # Rank for a specific JD
python demo.py --no-explain       # Skip LLM explanations (faster)
python demo.py --top 10           # Change top-K (default: 20)
```

---

## 📊 Output Format

`output/ranked_candidates.csv` contains:

| Column | Description |
|--------|-------------|
| `rank` | Final rank (1 = best fit) |
| `candidate_id` | Unique candidate ID |
| `name` | Candidate name |
| `job_id` | Job Description ID |
| `final_score` | Composite score (0–100) |
| `semantic_score` | Layer 1: Semantic similarity |
| `skill_score` | Layer 2: Skill F1 match |
| `behavior_score` | Layer 3: Behavioral signals |
| `growth_score` | Layer 4: Career trajectory |
| `llm_explanation` | Claude's recruiter assessment (top 5) |

---

## ⚙️ Score Weights (Configurable)

```python
WEIGHTS = {
    "semantic": 0.40,   # Tune this for JD-heavy matching
    "skill":    0.30,   # Tune for strict skill requirements
    "behavior": 0.20,   # Tune for candidate intent
    "growth":   0.10,   # Tune for seniority sensitivity
}
```

---

## 🧠 Key Design Decisions

**Why TF-IDF over raw embeddings?**
No GPU or external model download required. TF-IDF bigrams with sublinear scaling performs surprisingly well on structured hiring text because the vocabulary is domain-specific and consistent. The model is deployable anywhere.

**Why F1 for skill matching?**
Recall alone rewards skill stuffing. Precision alone penalizes specialists. F1 balances both — it rewards candidates who have *many of the right skills* relative to their total profile.

**Why a bell curve for experience?**
Linear scoring would always prefer more experience. In practice, a 4-year role requiring 4–6 years experience doesn't want a 12-year veteran — they'll leave in 6 months. The bell curve models this reality.

**Why Claude for explanations?**
Recruiters don't trust black boxes. A 3-sentence explanation per candidate makes the ranking *actionable* — the recruiter knows immediately why to call Vikram Singh first.

---

## 📈 Sample Output

```
🏆  TOP 10 CANDIDATES — Senior Data Scientist (JD001)
──────────────────────────────────────────────────────────────────
  #    Name                    Score  Semantic  Skills   Exp   Active
──────────────────────────────────────────────────────────────────
  1    Vikram Singh             92.5     100.0    97.1     5y  40d ago
  2    Harsh Agarwal            76.6      74.7    85.0     7y  61d ago
  3    Karan Mehta              76.2      97.7    45.3     7y  27d ago
  4    Amit Kumar               71.0      69.3    71.6     5y  69d ago
  5    Meera Krishnan           68.9      88.2    64.8     1y  98d ago
```

---

## 🔮 What's Next (Production Roadmap)

1. **Sentence-transformers / BERT embeddings** — swap TF-IDF with `all-MiniLM-L6-v2` for richer semantic understanding
2. **Learning to Rank (LTR)** — use recruiter feedback (shortlisted / rejected) to fine-tune weights via XGBoost LambdaMART
3. **Graph signals** — mutual connections, endorsement network, referral paths
4. **Real-time pipeline** — FastAPI serving layer with Redis caching for sub-100ms ranking
5. **Diversity-aware ranking** — fairness constraints to reduce demographic bias in shortlists

---

## 👤 Submission

**Event:** India Runs by Redrob AI — Track 1: Data & AI Challenge  
**Platform:** Hack2Skill  
**Prize Pool:** ₹10 Lakhs

---

*Built for India's hiring reality. 15M+ jobs. Millions of candidates. One ranked shortlist.*
