"""
Synthetic Dataset Generator — India Runs by Redrob AI
Generates realistic Indian job market candidate profiles + job descriptions.
"""

import json
import random
import pandas as pd

random.seed(42)

# ─── Job Descriptions ───────────────────────────────────────────────────────

JOB_DESCRIPTIONS = [
    {
        "job_id": "JD001",
        "title": "Senior Data Scientist",
        "company": "Redrob AI",
        "location": "Bengaluru",
        "experience_required": "4-7 years",
        "description": """
We are looking for a Senior Data Scientist to join Redrob AI's core intelligence team.
You will build ML models that power candidate-job matching at scale across 15M+ profiles.

Responsibilities:
- Design and deploy NLP models for semantic resume-JD matching
- Build ranking and recommendation systems using embeddings and LLMs
- Work with large-scale structured and unstructured hiring data
- Collaborate with product and engineering to ship AI features

Requirements:
- Strong Python skills (pandas, scikit-learn, PyTorch or TensorFlow)
- Experience with NLP, transformers, and embedding models
- Hands-on with LLMs (OpenAI, Claude, or open-source)
- Experience with SQL and working with large datasets
- Prior experience in hiring tech, HR tech, or recommendation systems is a plus
- Strong communication and ability to explain model decisions
        """.strip(),
        "skills_required": ["Python", "NLP", "Machine Learning", "LLMs", "SQL", "PyTorch", "Recommendation Systems"],
        "seniority": "Senior",
    },
    {
        "job_id": "JD002",
        "title": "Backend Engineer — Python",
        "company": "Zepto",
        "location": "Mumbai",
        "experience_required": "2-5 years",
        "description": """
Zepto is hiring a Backend Engineer to scale our core commerce platform serving 10M+ daily users.

Responsibilities:
- Build and maintain high-performance REST APIs using FastAPI / Django
- Design microservices architecture and distributed systems
- Optimize database queries and caching layers (Redis, PostgreSQL)
- Ensure 99.9% uptime via monitoring, alerting, and on-call

Requirements:
- Proficient in Python (FastAPI, Django, or Flask)
- Experience with PostgreSQL, Redis, and message queues (Kafka or RabbitMQ)
- Understanding of distributed systems and system design
- Familiar with Docker, Kubernetes, and CI/CD pipelines
- Experience scaling services to millions of users is a strong plus
        """.strip(),
        "skills_required": ["Python", "FastAPI", "Django", "PostgreSQL", "Redis", "Kafka", "Docker", "Kubernetes"],
        "seniority": "Mid",
    },
    {
        "job_id": "JD003",
        "title": "ML Engineer — Search & Ranking",
        "company": "Flipkart",
        "location": "Bengaluru",
        "experience_required": "3-6 years",
        "description": """
Flipkart's Search team is looking for an ML Engineer to improve product discovery for 400M users.

Responsibilities:
- Build and improve ranking models for search results
- Design learning-to-rank (LTR) systems using XGBoost, LambdaMART
- Work on query understanding, intent detection, and semantic search
- A/B test ranking changes and measure impact on business metrics

Requirements:
- Strong ML fundamentals — ranking, classification, regression
- Experience with LTR frameworks (XGBoost, LightGBM)
- Familiarity with vector search (FAISS, Elasticsearch)
- Python proficiency and experience with large-scale data pipelines
- Bonus: knowledge of transformer-based retrieval (DPR, ColBERT)
        """.strip(),
        "skills_required": ["Machine Learning", "Ranking", "XGBoost", "Python", "FAISS", "Elasticsearch", "NLP"],
        "seniority": "Mid-Senior",
    },
]

# ─── Candidate Pool ──────────────────────────────────────────────────────────

NAMES = [
    "Arjun Sharma", "Priya Nair", "Rohit Verma", "Sneha Iyer", "Karan Mehta",
    "Divya Reddy", "Aditya Gupta", "Pooja Pillai", "Vikram Singh", "Ananya Das",
    "Rahul Joshi", "Meera Krishnan", "Siddharth Patel", "Riya Chatterjee",
    "Nikhil Rao", "Tanvi Kulkarni", "Amit Kumar", "Shruti Bose", "Gaurav Mishra",
    "Kavya Menon", "Harsh Agarwal", "Deepika Nambiar", "Rajesh Subramaniam",
    "Swati Pandey", "Varun Tiwari", "Nidhi Saxena", "Pranav Jain", "Kritika Roy",
    "Manish Dubey", "Lakshmi Venkat",
]

COLLEGES = [
    "IIT Bombay", "IIT Delhi", "IIT Madras", "IIT Kharagpur", "NIT Trichy",
    "BITS Pilani", "VIT Vellore", "DTU Delhi", "IIIT Hyderabad", "IIT Roorkee",
    "Jadavpur University", "PES University", "Manipal Institute of Technology",
    "SRM University", "Anna University",
]

COMPANIES = [
    "Infosys", "TCS", "Wipro", "HCL", "Accenture", "Cognizant", "Tech Mahindra",
    "Paytm", "Swiggy", "Zomato", "CRED", "Razorpay", "PhonePe", "Ola",
    "Freshworks", "Zoho", "Meesho", "Byju's", "Unacademy", "ShareChat",
]

ALL_SKILLS = [
    "Python", "Java", "JavaScript", "C++", "SQL", "Machine Learning", "Deep Learning",
    "NLP", "PyTorch", "TensorFlow", "scikit-learn", "FastAPI", "Django", "Flask",
    "PostgreSQL", "MySQL", "MongoDB", "Redis", "Kafka", "Docker", "Kubernetes",
    "AWS", "GCP", "Azure", "LLMs", "Transformers", "FAISS", "Elasticsearch",
    "XGBoost", "LightGBM", "Spark", "Airflow", "Recommendation Systems", "Ranking",
    "Data Pipelines", "System Design", "React", "Node.js",
]

LOCATIONS = ["Bengaluru", "Mumbai", "Delhi NCR", "Hyderabad", "Pune", "Chennai", "Kolkata", "Ahmedabad"]


def generate_candidate(cid):
    exp_years = random.randint(0, 12)
    num_skills = random.randint(4, 14)
    skills = random.sample(ALL_SKILLS, num_skills)

    # Behavioral signals
    profile_completeness = random.randint(50, 100)
    last_active_days = random.randint(0, 180)
    jobs_applied = random.randint(0, 50)
    response_rate = round(random.uniform(0.1, 1.0), 2)
    endorsements = random.randint(0, 200)
    career_growth_score = round(random.uniform(0.3, 1.0), 2)

    companies = random.sample(COMPANIES, min(exp_years // 2 + 1, 4)) if exp_years > 0 else []

    bio_templates = [
        f"{exp_years}+ years of experience in software development and data engineering. Passionate about building scalable systems.",
        f"Data scientist with {exp_years} years specializing in NLP and machine learning for real-world applications.",
        f"Backend engineer experienced in high-throughput distributed systems. Love solving hard engineering problems.",
        f"ML practitioner with focus on ranking, retrieval, and recommendation systems at scale.",
        f"Full-stack engineer with {exp_years} years building products. Strong in Python and cloud infrastructure.",
        f"AI/ML engineer with expertise in transformer models, LLMs, and production deployment.",
        f"Software engineer with strong fundamentals in algorithms, system design, and backend development.",
    ]

    return {
        "candidate_id": f"C{cid:04d}",
        "name": random.choice(NAMES),
        "location": random.choice(LOCATIONS),
        "experience_years": exp_years,
        "education": random.choice(COLLEGES),
        "degree": random.choice(["B.Tech", "M.Tech", "MCA", "B.E.", "M.S.", "MBA"]),
        "current_company": random.choice(COMPANIES) if exp_years > 0 else "Fresher",
        "previous_companies": companies,
        "skills": skills,
        "bio": random.choice(bio_templates),
        "profile_completeness_pct": profile_completeness,
        "last_active_days_ago": last_active_days,
        "jobs_applied_last_30d": jobs_applied,
        "response_rate": response_rate,
        "endorsements": endorsements,
        "career_growth_score": career_growth_score,
        "open_to_work": random.choice([True, True, True, False]),
    }


def main():
    candidates = [generate_candidate(i + 1) for i in range(200)]
    df = pd.DataFrame(candidates)
    df["skills"] = df["skills"].apply(lambda x: ", ".join(x))
    df["previous_companies"] = df["previous_companies"].apply(lambda x: ", ".join(x))
    df.to_csv("candidates.csv", index=False)

    with open("job_descriptions.json", "w") as f:
        json.dump(JOB_DESCRIPTIONS, f, indent=2)

    print(f"✅ Generated {len(candidates)} candidates")
    print(f"✅ Generated {len(JOB_DESCRIPTIONS)} job descriptions")
    print("Files: candidates.csv, job_descriptions.json")


if __name__ == "__main__":
    main()
