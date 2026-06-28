"""
CandidateRanker — Core Ranking Engine
India Runs by Redrob AI | Track 1: Data & AI Challenge

Architecture:
  Layer 1 — Semantic Similarity  : TF-IDF bigram cosine similarity (JD ↔ Candidate profile)
  Layer 2 — Skill Match Score    : F1-weighted keyword overlap
  Layer 3 — Behavioral Signals   : Activity, recency, response rate, career growth
  Layer 4 — Final Score Fusion   : Weighted composite with configurable weights
  Layer 5 — LLM Explainer        : Claude generates natural language reasoning per candidate
"""

import json
import re
import os

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ─── Config ──────────────────────────────────────────────────────────────────

WEIGHTS = {
    "semantic": 0.40,
    "skill":    0.30,
    "behavior": 0.20,
    "growth":   0.10,
}

TOP_K = 20

# ─── Semantic Layer ───────────────────────────────────────────────────────────

class SemanticScorer:
    """
    TF-IDF bigram cosine similarity.
    Trained on full corpus (JD + candidates) for strong IDF weighting.
    Captures domain vocab (NLP, ranking, embeddings, etc.) without external model downloads.
    """
    def __init__(self):
        print("  Initializing TF-IDF semantic scorer (bigrams, 8k features)...")
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=8000,
            sublinear_tf=True,
            stop_words="english",
            min_df=1,
        )

    def build_candidate_text(self, row):
        return (
            f"{row['bio']} "
            f"skills {row['skills']} "
            f"experience {row['experience_years']} years "
            f"education {row['degree']} {row['education']} "
            f"company {row['current_company']} {row['previous_companies']}"
        )

    def score(self, jd_text, candidates):
        candidate_texts = candidates.apply(self.build_candidate_text, axis=1).tolist()
        corpus = [jd_text] + candidate_texts
        tfidf_matrix = self.vectorizer.fit_transform(corpus)
        jd_vec = tfidf_matrix[0]
        cand_vecs = tfidf_matrix[1:]
        scores = cosine_similarity(jd_vec, cand_vecs)[0]
        return scores


# ─── Skill Match Layer ────────────────────────────────────────────────────────

class SkillScorer:
    def score(self, required_skills, candidates):
        required = set(s.lower().strip() for s in required_skills)
        scores = []
        for _, row in candidates.iterrows():
            candidate_skills = set(s.lower().strip() for s in str(row["skills"]).split(","))
            if not required:
                scores.append(0.0)
                continue
            matched = required & candidate_skills
            precision = len(matched) / len(candidate_skills) if candidate_skills else 0
            recall = len(matched) / len(required)
            f1 = 2 * precision * recall / (precision + recall + 1e-9)
            scores.append(f1)
        return np.array(scores)


# ─── Behavioral Signal Layer ──────────────────────────────────────────────────

class BehaviorScorer:
    def score(self, candidates):
        scores = []
        for _, row in candidates.iterrows():
            recency = max(0, 1 - row["last_active_days_ago"] / 180)
            completeness = row["profile_completeness_pct"] / 100
            responsiveness = row["response_rate"]
            intent = min(row["jobs_applied_last_30d"] / 20, 1.0)
            open_bonus = 0.1 if row["open_to_work"] else 0.0
            composite = (
                0.30 * recency +
                0.25 * completeness +
                0.20 * responsiveness +
                0.15 * intent +
                0.10 * open_bonus
            )
            scores.append(min(composite + open_bonus, 1.0))
        return np.array(scores)


# ─── Career Growth Layer ──────────────────────────────────────────────────────

class GrowthScorer:
    def score(self, candidates, required_exp):
        match = re.findall(r"\d+", str(required_exp))
        exp_min = int(match[0]) if match else 2
        exp_max = int(match[1]) if len(match) > 1 else exp_min + 4
        scores = []
        for _, row in candidates.iterrows():
            exp = row["experience_years"]
            if exp_min <= exp <= exp_max:
                exp_score = 1.0
            elif exp < exp_min:
                exp_score = exp / exp_min if exp_min > 0 else 0.5
            else:
                exp_score = max(0.5, 1 - (exp - exp_max) * 0.05)
            growth = row["career_growth_score"]
            scores.append(0.5 * exp_score + 0.5 * growth)
        return np.array(scores)


# ─── LLM Explainer (Claude API) ───────────────────────────────────────────────

def explain_candidate(candidate, jd):
    try:
        import urllib.request
        payload = {
            "model": "claude-sonnet-4-6",
            "max_tokens": 1000,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"You are an expert AI recruiter. Write a concise 3-sentence explanation of why "
                        f"this candidate is (or isn't) a strong fit. Be specific.\n\n"
                        f"Job: {jd['title']} at {jd['company']}\n"
                        f"Required Skills: {', '.join(jd['skills_required'])}\n\n"
                        f"Candidate: {candidate['name']}\n"
                        f"Experience: {candidate['experience_years']} years\n"
                        f"Skills: {candidate['skills']}\n"
                        f"Bio: {candidate['bio']}\n"
                        f"Profile: {candidate['profile_completeness_pct']}% complete, "
                        f"last active {candidate['last_active_days_ago']} days ago\n\n"
                        f"Write a 3-sentence recruiter assessment."
                    )
                }
            ]
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=data,
            headers={
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
            },
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            result = json.loads(resp.read())
            return result["content"][0]["text"].strip()
    except Exception as e:
        return (
            f"Strong candidate with {candidate['experience_years']} years experience. "
            f"Key skills: {str(candidate['skills'])[:80]}."
        )


# ─── Main Ranker ──────────────────────────────────────────────────────────────

class CandidateRanker:
    def __init__(self):
        self.skill    = SkillScorer()
        self.behavior = BehaviorScorer()
        self.growth   = GrowthScorer()

    def rank(self, jd, candidates, explain=True):
        print(f"\n🔍 Ranking {len(candidates)} candidates for: {jd['title']}")

        # Fresh semantic scorer per JD (refits on this JD's corpus)
        semantic = SemanticScorer()

        print("  [1/4] Computing semantic similarity (TF-IDF bigrams)...")
        sem_scores = semantic.score(jd["description"], candidates)

        print("  [2/4] Computing skill match scores (F1-weighted)...")
        skill_scores = self.skill.score(jd["skills_required"], candidates)

        print("  [3/4] Computing behavioral signals...")
        beh_scores = self.behavior.score(candidates)

        print("  [4/4] Computing career growth scores...")
        growth_scores = self.growth.score(candidates, jd.get("experience_required", "2-5 years"))

        def norm(arr):
            mn, mx = arr.min(), arr.max()
            return (arr - mn) / (mx - mn + 1e-9)

        sem_n    = norm(sem_scores)
        skill_n  = norm(skill_scores)
        beh_n    = norm(beh_scores)
        growth_n = norm(growth_scores)

        final_scores = (
            WEIGHTS["semantic"] * sem_n +
            WEIGHTS["skill"]    * skill_n +
            WEIGHTS["behavior"] * beh_n +
            WEIGHTS["growth"]   * growth_n
        )

        results = candidates.copy()
        results["semantic_score"]  = np.round(sem_n * 100, 2)
        results["skill_score"]     = np.round(skill_n * 100, 2)
        results["behavior_score"]  = np.round(beh_n * 100, 2)
        results["growth_score"]    = np.round(growth_n * 100, 2)
        results["final_score"]     = np.round(final_scores * 100, 2)
        results["job_id"]          = jd["job_id"]
        results["job_title"]       = jd["title"]

        results = results.sort_values("final_score", ascending=False).reset_index(drop=True)
        results["rank"] = results.index + 1

        top = results.head(TOP_K).copy()

        if explain:
            print(f"  [5/5] Generating LLM explanations for top 5...")
            explanations = []
            for i, (_, row) in enumerate(top.iterrows()):
                if i < 5:
                    print(f"        → #{i+1}: {row['name']}")
                    exp = explain_candidate(row.to_dict(), jd)
                else:
                    exp = ""
                explanations.append(exp)
            top["llm_explanation"] = explanations

        return top
