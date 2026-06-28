"""
demo.py — India Runs by Redrob AI | Track 1: Data & AI Challenge
=================================================================
Run this single file to:
  1. Load candidates + job descriptions
  2. Rank candidates using semantic embeddings + behavioral signals + LLM
  3. Save ranked output CSV to output/
  4. Print leaderboard to terminal

Usage:
    python demo.py                    # Rank all JDs, explain top 5 per JD
    python demo.py --jd JD001         # Rank for a specific JD only
    python demo.py --no-explain       # Skip LLM explanations (faster)
    python demo.py --top 10           # Change top-K (default: 20)
"""

import argparse
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from ranker.ranker import CandidateRanker

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║     🇮🇳  INDIA RUNS — Redrob AI Candidate Ranking System     ║
║         Track 1: Intelligent Candidate Discovery             ║
╚══════════════════════════════════════════════════════════════╝
"""

OUTPUT_COLS = [
    "rank", "candidate_id", "name", "job_id", "job_title",
    "final_score", "semantic_score", "skill_score", "behavior_score", "growth_score",
    "experience_years", "skills", "location", "current_company",
    "profile_completeness_pct", "last_active_days_ago", "open_to_work",
    "llm_explanation",
]


def print_leaderboard(df: pd.DataFrame, top_n: int = 10):
    print(f"\n{'─'*70}")
    print(f"  🏆  TOP {top_n} CANDIDATES — {df['job_title'].iloc[0]} ({df['job_id'].iloc[0]})")
    print(f"{'─'*70}")
    print(f"  {'#':<4} {'Name':<22} {'Score':>6}  {'Semantic':>8}  {'Skills':>6}  {'Exp':>4}  {'Active':>7}")
    print(f"{'─'*70}")
    for _, row in df.head(top_n).iterrows():
        active = f"{int(row['last_active_days_ago'])}d ago"
        print(
            f"  {int(row['rank']):<4} {row['name']:<22} "
            f"{row['final_score']:>6.1f}  "
            f"{row['semantic_score']:>8.1f}  "
            f"{row['skill_score']:>6.1f}  "
            f"{int(row['experience_years']):>4}y  "
            f"{active:>7}"
        )
    print(f"{'─'*70}")

    # Show LLM explanations for top 3
    print(f"\n  💡 AI Recruiter Insights — Top 3\n")
    for _, row in df.head(3).iterrows():
        if row.get("llm_explanation"):
            print(f"  #{int(row['rank'])} {row['name']}")
            print(f"  {row['llm_explanation']}")
            print()


def main():
    parser = argparse.ArgumentParser(description="Redrob AI Candidate Ranker")
    parser.add_argument("--jd", type=str, default=None, help="Job ID to rank for (e.g. JD001)")
    parser.add_argument("--no-explain", action="store_true", help="Skip LLM explanations")
    parser.add_argument("--top", type=int, default=20, help="Top-K candidates to output")
    args = parser.parse_args()

    print(BANNER)

    # ── Load data ────────────────────────────────────────────────────────────
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    candidates_path = os.path.join(data_dir, "candidates.csv")
    jd_path = os.path.join(data_dir, "job_descriptions.json")

    if not os.path.exists(candidates_path):
        print("❌  candidates.csv not found. Run: python data/generate_data.py")
        sys.exit(1)

    print("📂  Loading data...")
    candidates = pd.read_csv(candidates_path)
    with open(jd_path) as f:
        job_descriptions = json.load(f)

    print(f"    ✅ {len(candidates)} candidates loaded")
    print(f"    ✅ {len(job_descriptions)} job descriptions loaded")

    # Filter to specific JD if requested
    if args.jd:
        job_descriptions = [jd for jd in job_descriptions if jd["job_id"] == args.jd]
        if not job_descriptions:
            print(f"❌  JD '{args.jd}' not found.")
            sys.exit(1)

    # ── Rank ─────────────────────────────────────────────────────────────────
    ranker = CandidateRanker()
    all_results = []

    for jd in job_descriptions:
        t0 = time.time()
        ranked = ranker.rank(jd, candidates, explain=not args.no_explain)
        ranked = ranked.head(args.top)

        # Ensure llm_explanation column exists
        if "llm_explanation" not in ranked.columns:
            ranked["llm_explanation"] = ""

        all_results.append(ranked)
        print_leaderboard(ranked)
        print(f"  ⏱  Completed in {time.time()-t0:.1f}s")

    # ── Save output ───────────────────────────────────────────────────────────
    os.makedirs("output", exist_ok=True)
    combined = pd.concat(all_results, ignore_index=True)

    # Only keep columns that exist
    out_cols = [c for c in OUTPUT_COLS if c in combined.columns]
    combined[out_cols].to_csv("output/ranked_candidates.csv", index=False)

    print(f"\n✅  Ranked output saved → output/ranked_candidates.csv")
    print(f"    Total rows: {len(combined)} | JDs processed: {len(all_results)}")
    print(f"\n{'═'*70}\n")


if __name__ == "__main__":
    main()
