"""Configuration for the offline Redrob ranking pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class RankingWeights:
    """Top-level score weights."""

    semantic: float = 0.20
    engineered: float = 0.20
    behavioral: float = 0.50
    rules: float = 0.10


@dataclass(frozen=True)
class BehaviorWeights:
    """Behavioral signal weights before normalization."""

    recruiter_response_rate: float = 0.22
    interview_completion_rate: float = 0.18
    github_activity_score: float = 0.14
    open_to_work_flag: float = 0.12
    last_active_date: float = 0.11
    notice_period_days: float = 0.10
    profile_completeness_score: float = 0.05
    saved_by_recruiters_30d: float = 0.04
    search_appearance_30d: float = 0.025
    endorsements_received: float = 0.015
    connection_count: float = 0.01


@dataclass(frozen=True)
class Config:
    """Runtime configuration and JD-derived scoring preferences."""

    project_dir: Path = Path(__file__).resolve().parents[1]
    cache_dir: Path = project_dir / "cache"
    default_candidates: Path = project_dir / "candidates.jsonl"
    default_jd: Path = project_dir / "job_description.docx"
    default_output: Path = project_dir / "submission.csv"
    model_embedding_dir: Path = project_dir / "models" / "embedding"
    model_llm_dir: Path = project_dir / "models" / "llm"
    retrieval_count: int = 1000
    rerank_count: int = 10
    final_count: int = 100
    weights: RankingWeights = field(default_factory=RankingWeights)
    behavior_weights: BehaviorWeights = field(default_factory=BehaviorWeights)

    mandatory_phrases: tuple[str, ...] = (
        "embedding",
        "embeddings",
        "retrieval",
        "ranking",
        "search",
        "recommendation",
        "vector database",
        "vector search",
        "hybrid search",
        "faiss",
        "elasticsearch",
        "opensearch",
        "qdrant",
        "milvus",
        "weaviate",
        "pinecone",
        "python",
        "production",
        "evaluation",
        "ndcg",
        "mrr",
        "map",
        "a/b",
        "ab testing",
        "llm",
        "fine tuning",
        "lora",
        "qlora",
    )
    preferred_phrases: tuple[str, ...] = (
        "learning to rank",
        "xgboost",
        "marketplace",
        "hr tech",
        "recruiting",
        "distributed systems",
        "inference",
        "open source",
        "rag",
        "nlp",
        "information retrieval",
        "product engineering",
        "startup",
    )
    title_terms: tuple[str, ...] = (
        "ai engineer",
        "ml engineer",
        "machine learning engineer",
        "search engineer",
        "ranking engineer",
        "recommendation engineer",
        "data scientist",
        "nlp engineer",
        "backend engineer",
        "software engineer",
    )
    tier1_locations: tuple[str, ...] = (
        "pune",
        "noida",
        "delhi",
        "gurgaon",
        "gurugram",
        "ncr",
        "hyderabad",
        "mumbai",
        "bengaluru",
        "bangalore",
        "chennai",
    )
    service_companies: tuple[str, ...] = (
        "tcs",
        "infosys",
        "wipro",
        "accenture",
        "cognizant",
        "capgemini",
        "hcl",
        "tech mahindra",
    )


CONFIG = Config()

