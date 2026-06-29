"""Job-description parsing for the offline ranker."""

from __future__ import annotations

import json
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from xml.etree import ElementTree

from .config import CONFIG, Config
from .text import normalize_text, phrase_hits


@dataclass(frozen=True)
class ParsedJD:
    """Structured representation of the job description."""

    raw_text: str
    mandatory_skills: list[str]
    preferred_skills: list[str]
    title_terms: list[str]
    min_years: float
    max_years: float
    ideal_years_low: float
    ideal_years_high: float
    locations: list[str]
    service_company_penalties: list[str]
    education_hints: list[str] = field(default_factory=list)
    company_preferences: list[str] = field(default_factory=list)
    notice_period: str = "any"
    startup_preference: bool = True
    product_engineering_preference: bool = True
    retrieval_ranking_requirements: list[str] = field(default_factory=list)
    evaluation_experience: list[str] = field(default_factory=list)
    open_source_preference: bool = True


def extract_docx_text(path: Path) -> str:
    """Extract paragraph text from a DOCX file using only the standard library."""

    with zipfile.ZipFile(path) as docx:
        xml = docx.read("word/document.xml")
    root = ElementTree.fromstring(xml)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paragraphs: list[str] = []
    for para in root.findall(".//w:p", ns):
        chunks = [node.text or "" for node in para.findall(".//w:t", ns)]
        line = "".join(chunks).strip()
        if line:
            paragraphs.append(line)
    return "\n".join(paragraphs)


def parse_job_description(path: Path, config: Config = CONFIG) -> ParsedJD:
    """Convert the JD into structured fields used by the scorer."""

    raw_text = extract_docx_text(path)
    normalized = normalize_text(raw_text)

    # Simple heuristic-based extraction mapping to Stage 1 criteria
    education = []
    if "tier" in normalized or "iit" in normalized or "nit" in normalized or "bits" in normalized:
        education.extend(["tier_1", "tier_2"])
    
    companies = ["product", "startup", "saas"]
    notice = "sub-30-day" if "notice" in normalized and any(x in normalized for x in ["sub-30", "30 day", "immediate", "short"]) else "any"
    
    retrieval_reqs = ["embeddings", "vector search", "faiss", "vector database", "hybrid search"]
    eval_reqs = ["ndcg", "mrr", "map", "ab testing", "evaluation"]

    return ParsedJD(
        raw_text=raw_text,
        mandatory_skills=phrase_hits(normalized, config.mandatory_phrases),
        preferred_skills=phrase_hits(normalized, config.preferred_phrases),
        title_terms=list(config.title_terms),
        min_years=5.0,
        max_years=9.0,
        ideal_years_low=6.0,
        ideal_years_high=8.0,
        locations=list(config.tier1_locations),
        service_company_penalties=list(config.service_companies),
        education_hints=education,
        company_preferences=companies,
        notice_period=notice,
        startup_preference=True,
        product_engineering_preference=True,
        retrieval_ranking_requirements=retrieval_reqs,
        evaluation_experience=eval_reqs,
        open_source_preference=True
    )


def load_or_parse_jd(path: Path, config: Config = CONFIG) -> ParsedJD:
    """Load cached JD parsing if available, otherwise parse and cache it."""

    config.cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = config.cache_dir / "jd.json"
    if cache_path.exists() and cache_path.stat().st_mtime >= path.stat().st_mtime:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"[cache] JD parser used {cache_path}")
        return ParsedJD(**data)
    parsed = parse_job_description(path, config)
    cache_path.write_text(json.dumps(asdict(parsed), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[stage] parsed JD -> {cache_path}")
    return parsed

