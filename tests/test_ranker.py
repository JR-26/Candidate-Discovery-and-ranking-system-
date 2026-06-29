"""Focused tests for the offline Redrob ranker."""

from __future__ import annotations

import csv
import unittest
from pathlib import Path

from redrob_ranker.config import CONFIG
from redrob_ranker.parse_jd import ParsedJD
from redrob_ranker.scoring import behavior_score, reasoning, score_candidate
from rank import write_submission


def jd() -> ParsedJD:
    """Return a compact parsed JD for deterministic unit tests."""

    return ParsedJD(
        raw_text="Senior AI Engineer retrieval ranking embeddings python NDCG production Pune",
        mandatory_skills=["retrieval", "ranking", "embeddings", "python", "ndcg"],
        preferred_skills=["open source", "product engineering"],
        title_terms=["ai engineer", "ml engineer"],
        min_years=5.0,
        max_years=9.0,
        ideal_years_low=6.0,
        ideal_years_high=8.0,
        locations=["pune", "noida", "hyderabad"],
        service_company_penalties=["tcs", "infosys"],
    )


def candidate(candidate_id: str = "CAND_0000001") -> dict:
    """Return a high-signal synthetic candidate."""

    return {
        "candidate_id": candidate_id,
        "profile": {
            "headline": "Senior AI Engineer building retrieval ranking systems",
            "summary": "Shipped production embeddings search, NDCG evaluation, and Python services.",
            "location": "Pune",
            "country": "India",
            "years_of_experience": 7.0,
            "current_title": "AI Engineer",
            "current_company": "Product AI Labs",
            "current_company_size": "51-200",
            "current_industry": "Software",
        },
        "career_history": [
            {
                "company": "Product AI Labs",
                "title": "AI Engineer",
                "start_date": "2021-01-01",
                "end_date": None,
                "duration_months": 60,
                "is_current": True,
                "industry": "Software",
                "company_size": "51-200",
                "description": "Production vector search and offline ranking evaluation for users.",
            }
        ],
        "education": [{"institution": "IIT", "degree": "B.Tech", "field_of_study": "CS", "start_year": 2012, "end_year": 2016, "tier": "tier_1"}],
        "skills": [
            {"name": "Python", "proficiency": "expert", "endorsements": 20, "duration_months": 84},
            {"name": "Retrieval", "proficiency": "expert", "endorsements": 18, "duration_months": 60},
            {"name": "Embeddings", "proficiency": "advanced", "endorsements": 10, "duration_months": 48},
            {"name": "NDCG", "proficiency": "advanced", "endorsements": 8, "duration_months": 36},
        ],
        "redrob_signals": {
            "recruiter_response_rate": 0.85,
            "interview_completion_rate": 0.90,
            "github_activity_score": 70,
            "open_to_work_flag": True,
            "last_active_date": "2026-06-20",
            "notice_period_days": 20,
            "profile_completeness_score": 95,
            "saved_by_recruiters_30d": 8,
            "search_appearance_30d": 40,
            "endorsements_received": 80,
            "connection_count": 500,
            "expected_salary_range_inr_lpa": {"min": 35, "max": 55},
            "willing_to_relocate": True,
        },
    }


class RankerTests(unittest.TestCase):
    def test_behavior_score_range(self) -> None:
        self.assertGreaterEqual(behavior_score(candidate()), 0.0)
        self.assertLessEqual(behavior_score(candidate()), 1.0)

    def test_scoring_is_deterministic(self) -> None:
        first = score_candidate(candidate(), jd(), CONFIG)
        second = score_candidate(candidate(), jd(), CONFIG)
        self.assertEqual(first, second)

    def test_reasoning_mentions_real_profile_details(self) -> None:
        row = score_candidate(candidate(), jd(), CONFIG)
        text = reasoning(row)
        self.assertIn("AI Engineer", text)
        self.assertIn("7.0 years", text)
        self.assertNotIn("Kubernetes", text)

    def test_csv_header_and_rows(self) -> None:
        rows = [score_candidate(candidate(f"CAND_{i:07d}"), jd(), CONFIG) for i in range(1, 101)]
        out = Path.cwd() / "test_submission.csv"
        try:
            write_submission(rows, out)
            with out.open("r", encoding="utf-8", newline="") as handle:
                data = list(csv.reader(handle))
        finally:
            if out.exists():
                out.unlink()
        self.assertEqual(data[0], ["candidate_id", "rank", "score", "reasoning"])
        self.assertEqual(len(data), 101)
        self.assertEqual(data[1][1], "1")
        self.assertEqual(data[-1][1], "100")


if __name__ == "__main__":
    unittest.main()
