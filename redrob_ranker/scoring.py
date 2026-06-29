"""Feature engineering, rule scoring, behavioral scoring, LLM re-ranking, and reasoning."""

from __future__ import annotations

import os
import sys
import time

# Ensure prefix and tf mock are set before importing torch or other heavy packages
sys.exec_prefix = 'F:\\'
sys.base_exec_prefix = 'F:\\'
sys.modules['tensorflow'] = None
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

import torch
import datetime as dt
import math
from dataclasses import dataclass
from typing import Any
import pandas as pd
import numpy as np

from transformers import AutoTokenizer, AutoModelForCausalLM

from .config import CONFIG, Config
from .parse_jd import ParsedJD
from .text import clamp, normalize_text, phrase_hits


PROFICIENCY = {"beginner": 0.25, "intermediate": 0.5, "advanced": 0.78, "expert": 1.0}


@dataclass(frozen=True)
class ScoreBreakdown:
    """All score components needed for final sorting and explanation."""

    candidate_id: str
    final_score: float
    semantic_score: float
    engineered_score: float
    behavior_score: float
    rule_score: float
    llm_raw_score: float
    recruiter_response_rate: float
    years: float
    title: str
    current_company: str
    matched_skills: list[str]
    strengths: list[str]
    concerns: list[str]


def compute_behavior_score(candidate_metadata: dict[str, Any], config: Config = CONFIG) -> float:
    """Stage 8: Score Redrob behavioral signals normalized to [0, 1]."""
    sig = candidate_metadata.get("redrob_signals") or {}
    today = dt.date(2026, 6, 27)

    # Activity recency
    try:
        last_active = dt.date.fromisoformat(str(sig.get("last_active_date", "")))
        recency = clamp(1.0 - ((today - last_active).days / 180.0))
    except (ValueError, TypeError):
        recency = 0.25

    # Notice period scaling
    notice = float(sig.get("notice_period_days") if sig.get("notice_period_days") is not None else 90)
    
    # Normalized signals dictionary
    vals = {
        "recruiter_response_rate": clamp(float(sig.get("recruiter_response_rate") or 0.0)),
        "interview_completion_rate": clamp(float(sig.get("interview_completion_rate") or 0.0)),
        "github_activity_score": clamp(float(sig.get("github_activity_score") or 0.0) / 100.0),
        "open_to_work_flag": 1.0 if sig.get("open_to_work_flag") else 0.25,
        "last_active_date": recency,
        "notice_period_days": clamp(1.0 - notice / 120.0),
        "profile_completeness_score": clamp(float(sig.get("profile_completeness_score") or 0.0) / 100.0),
        "saved_by_recruiters_30d": clamp(math.log1p(float(sig.get("saved_by_recruiters_30d") or 0.0)) / math.log(20)),
        "search_appearance_30d": clamp(math.log1p(float(sig.get("search_appearance_30d") or 0.0)) / math.log(100)),
        "endorsements_received": clamp(math.log1p(float(sig.get("endorsements_received") or 0.0)) / math.log(200)),
        "connection_count": clamp(math.log1p(float(sig.get("connection_count") or 0.0)) / math.log(1000)),
    }

    weights = config.behavior_weights.__dict__
    denom = sum(weights.values())
    return clamp(sum(vals[key] * weights[key] for key in weights) / denom)


def compute_rule_score(candidate_metadata: dict[str, Any], jd: ParsedJD, config: Config = CONFIG) -> tuple[float, list[str]]:
    """Stage 7: Soft rule modifiers that penalize red flags without elimination."""
    concerns: list[str] = []
    score = 0.70

    current_company = candidate_metadata["current_company"]
    career = candidate_metadata["career_history"]
    skills = candidate_metadata["raw_skills"]

    # 1. Services-company penalty
    companies = [normalize_text(job.get("company" or "")) for job in career]
    all_companies = companies + [current_company]
    service_hits = [c for c in all_companies if any(svc in c for svc in config.service_companies)]
    if service_hits and len(service_hits) >= max(1, len(career)):
        score -= 0.28
        concerns.append("mostly services-company background")

    # 2. Domain specialization mismatch
    all_skills_str = " ".join(candidate_metadata["skills"])
    if any(x in all_skills_str for x in ["computer vision", "speech", "robotics"]) and not any(x in all_skills_str for x in ["retrieval", "ranking", "search", "nlp"]):
        score -= 0.25
        concerns.append("AI focus appears outside NLP/retrieval")

    # 3. Pure research/academic profile
    all_text = " ".join([profile_field for job in career for profile_field in [job.get("title", ""), job.get("description", "")]])
    if any(x in all_text for x in ["research scientist", "academic lab", "phd researcher"]) and not any(x in all_text for x in ["production", "deployed", "users"]):
        score -= 0.18
        concerns.append("research-heavy profile")

    # 4. Expert skills with zero duration
    zero_duration_experts = [s for s in skills if normalize_text(s.get("proficiency")) == "expert" and int(s.get("duration_months") or 0) == 0]
    if len(zero_duration_experts) >= 4:
        score -= 0.30
        concerns.append("expert skills with no usage duration")

    # 5. Keyword stuffing check
    if len(skills) >= 30:
        score -= 0.16
        concerns.append("possible keyword-heavy skills list")

    # 6. Future-dated career entries
    future_dates = 0
    today = dt.date(2026, 6, 27)
    for job in career:
        for key in ("start_date", "end_date"):
            val = job.get(key)
            if val:
                try:
                    if dt.date.fromisoformat(str(val)) > today:
                        future_dates += 1
                except ValueError:
                    pass
    if future_dates:
        score -= 0.25
        concerns.append("future-dated career entry")

    # 7. Unrelated/Non-tech current title trap (e.g. Mechanical Engineer, Sales, Marketing)
    normalized_title = normalize_text(candidate_metadata["title"])
    unrelated_keywords = [
        "mechanical", "civil", "accountant", "hr manager", "human resources",
        "sales", "writer", "designer", "support", "marketing", "operations manager", 
        "project manager", "business analyst"
    ]
    is_unrelated = any(k in normalized_title for k in unrelated_keywords)
    if is_unrelated:
        score -= 0.50
        concerns.append(f"unrelated current title: {candidate_metadata['title']}")

    # 8. Inactivity / low responsiveness penalty
    sig = candidate_metadata.get("redrob_signals") or {}
    response_rate = float(sig.get("recruiter_response_rate") or 0.0)
    try:
        last_active = dt.date.fromisoformat(str(sig.get("last_active_date", "")))
        inactive_days = (today - last_active).days
    except (ValueError, TypeError):
        inactive_days = 180

    if response_rate < 0.30 or inactive_days > 90:
        score -= 0.20
        concerns.append("low engagement or inactivity on platform")

    if not concerns:
        score += 0.20

    return clamp(score), concerns


def compute_engineered_score(candidate_metadata: dict[str, Any], jd: ParsedJD, config: Config = CONFIG) -> tuple[float, dict[str, float], list[str]]:
    """Stage 6: Feature engineering computing 40-60 features and mapping to an engineered score."""
    feats = {}
    strengths = []

    # Basic stats
    years = candidate_metadata["years"]
    skills = candidate_metadata["skills"]
    raw_skills = candidate_metadata["raw_skills"]
    career = candidate_metadata["career_history"]
    education = candidate_metadata["education"]

    # 1. Semantic retrieval score (placeholder, filled in retrieval loop)
    feats["semantic_sim"] = 0.0

    # 2. Skills features (10 features)
    mand_hits = [s for s in skills if any(s in m or m in s for m in jd.mandatory_skills)]
    pref_hits = [s for s in skills if any(s in p or p in s for p in jd.preferred_skills)]
    feats["mand_skill_ratio"] = len(mand_hits) / max(1, len(jd.mandatory_skills))
    feats["pref_skill_ratio"] = len(pref_hits) / max(1, len(jd.preferred_skills))
    feats["total_skills_count"] = float(len(skills))
    
    # Proficiency breakdown
    expert_cnt = sum(1 for s in raw_skills if normalize_text(s.get("proficiency")) == "expert")
    advanced_cnt = sum(1 for s in raw_skills if normalize_text(s.get("proficiency")) == "advanced")
    feats["expert_skills_count"] = float(expert_cnt)
    feats["advanced_skills_count"] = float(advanced_cnt)
    
    # Skill endorsements and durations
    durations = [float(s.get("duration_months") or 0.0) for s in raw_skills]
    ends = [float(s.get("endorsements") or 0.0) for s in raw_skills]
    feats["skills_duration_sum"] = sum(durations)
    feats["skills_duration_avg"] = sum(durations) / max(1, len(durations))
    feats["skills_endorsements_sum"] = sum(ends)
    feats["skills_endorsements_avg"] = sum(ends) / max(1, len(ends))
    feats["skills_endorsements_max"] = max(ends) if ends else 0.0

    # 3. Experience features (6 features)
    feats["years_of_experience"] = years
    feats["experience_ideal_low_diff"] = max(0.0, jd.ideal_years_low - years)
    feats["experience_ideal_high_diff"] = max(0.0, years - jd.ideal_years_high)
    
    # Scale experience score
    if years <= 0:
        exp_score = 0.15
    elif jd.ideal_years_low <= years <= jd.ideal_years_high:
        exp_score = 1.0
    elif jd.min_years <= years <= jd.max_years:
        exp_score = 0.86
    elif 4 <= years < jd.min_years:
        exp_score = 0.68
    elif jd.max_years < years <= 12:
        exp_score = 0.62
    else:
        exp_score = 0.35
    feats["experience_score"] = exp_score

    job_durations = [float(job.get("duration_months") or 0.0) for job in career]
    feats["career_jobs_count"] = float(len(career))
    feats["career_avg_tenure"] = sum(job_durations) / max(1, len(job_durations)) if job_durations else 0.0

    # 4. Company features (5 features)
    feats["current_company_is_service"] = 1.0 if any(svc in candidate_metadata["current_company"] for svc in config.service_companies) else 0.0
    feats["service_companies_count"] = float(sum(1 for job in career if any(svc in normalize_text(job.get("company" or "")) for svc in config.service_companies)))
    feats["has_product_experience"] = 1.0 if not feats["current_company_is_service"] and len(career) > 0 else 0.0
    feats["has_startup_experience"] = 1.0 if any(x in candidate_metadata["current_company"] or any(x in normalize_text(job.get("company" or "")) for job in career) for x in ["startup", "labs", "series"]) else 0.0
    feats["tenure_score"] = clamp(feats["career_avg_tenure"] / 30.0)

    # 5. Career relevance strengths (4 features)
    text_corpus = " ".join([candidate_metadata["title"], candidate_metadata["current_company"]] + [j.get("description" or "") for j in career])
    product_context = any(x in text_corpus for x in ["product", "saas", "platform", "marketplace", "startup"])
    evaluation_context = any(x in text_corpus for x in ["ndcg", "mrr", "map", "ab test", "a/b", "evaluation"])
    production_context = any(x in text_corpus for x in ["production", "deployed", "scale", "users", "latency", "monitoring"])
    title_lower = normalize_text(candidate_metadata["title"])
    ai_keywords = ["ai", "ml", "machine learning", "search", "ranking", "recommendation", "nlp", "data science", "data scientist"]
    is_ai_title = any(kw in title_lower for kw in ai_keywords)
    is_software_title = any(term in title_lower for term in config.title_terms)
    
    if is_ai_title:
        title_match_val = 1.0
    elif is_software_title:
        title_match_val = 0.60
    else:
        title_match_val = 0.0

    feats["product_context_flag"] = 1.0 if product_context else 0.0
    feats["evaluation_context_flag"] = 1.0 if evaluation_context else 0.0
    feats["production_context_flag"] = 1.0 if production_context else 0.0
    feats["title_match_flag"] = title_match_val

    if product_context:
        strengths.append("product/startup context")
    if evaluation_context:
        strengths.append("ranking evaluation exposure")
    if production_context:
        strengths.append("production ML/search experience")
    if is_ai_title or is_software_title:
        strengths.append("aligned current title")

    # 6. Education features (3 features)
    has_tier1 = any(edu.get("tier") == "tier_1" for edu in education)
    has_tier2 = any(edu.get("tier") == "tier_2" for edu in education)
    feats["edu_has_tier1"] = 1.0 if has_tier1 else 0.0
    feats["edu_has_tier2"] = 1.0 if has_tier2 else 0.0
    feats["education_tier_score"] = 1.0 if has_tier1 else (0.75 if has_tier2 else 0.45)

    # 7. Location features (5 features)
    loc = candidate_metadata["location"]
    willing_relocate = candidate_metadata["redrob_signals"].get("willing_to_relocate", False)
    feats["loc_is_pune_noida"] = 1.0 if any(place in loc for place in ["pune", "noida"]) else 0.0
    feats["loc_is_tier1"] = 1.0 if any(place in loc for place in config.tier1_locations) else 0.0
    feats["loc_willing_relocate"] = 1.0 if willing_relocate else 0.0
    
    if feats["loc_is_pune_noida"]:
        loc_score = 1.0
    elif feats["loc_is_tier1"]:
        loc_score = 0.82
    elif willing_relocate:
        loc_score = 0.70
    else:
        loc_score = 0.35
    feats["location_score"] = loc_score

    # 8. Notice features (3 features)
    notice_days = float(candidate_metadata["redrob_signals"].get("notice_period_days") or 90)
    feats["notice_period_days"] = notice_days
    feats["notice_period_score"] = clamp(1.0 - notice_days / 120.0)
    feats["notice_sub_30_days"] = 1.0 if notice_days <= 30 else 0.0

    # 9. Open source features (2 features)
    has_os = any(x in text_corpus for x in ["github", "open source", "oss"])
    feats["has_open_source_signal"] = 1.0 if has_os else 0.0
    feats["open_source_score"] = 1.0 if has_os else 0.35

    # 10. Salary features (2 features)
    salary_range = candidate_metadata["redrob_signals"].get("expected_salary_range_inr_lpa") or {}
    max_salary = float(salary_range.get("max") or 0)
    feats["salary_max_expected"] = max_salary
    feats["salary_score"] = 0.75 if not max_salary else clamp(1.0 - max(0.0, max_salary - 80.0) / 80.0, 0.35, 1.0)

    # 11. Work Mode features (2 features)
    pref_mode = normalize_text(candidate_metadata["redrob_signals"].get("preferred_work_mode") or "flexible")
    feats["work_mode_flexible"] = 1.0 if "flexible" in pref_mode or "hybrid" in pref_mode else 0.0

    # Total engineered score (Stage 6 combined weight mapping)
    score = clamp(
        0.28 * feats["mand_skill_ratio"]
        + 0.20 * feats["experience_score"]
        + 0.22 * (0.22 * feats["product_context_flag"] + 0.25 * feats["evaluation_context_flag"] + 0.28 * feats["production_context_flag"] + 0.15 * feats["title_match_flag"] + 0.10 * feats["tenure_score"])
        + 0.13 * feats["location_score"]
        + 0.07 * feats["education_tier_score"]
        + 0.05 * feats["salary_score"]
        + 0.05 * feats["open_source_score"]
    )

    return score, feats, strengths


# Global LLM instance placeholders for Stage 10 re-ranking
_LLM_MODEL = None
_LLM_TOKENIZER = None


def load_local_llm(config: Config) -> None:
    """Load Qwen local model and tokenizer."""
    global _LLM_TOKENIZER, _LLM_MODEL
    if _LLM_MODEL is not None:
        return
    t0 = time.perf_counter()
    print(f"[stage] loading local LLM model from {config.model_llm_dir}...", flush=True)
    _LLM_TOKENIZER = AutoTokenizer.from_pretrained(str(config.model_llm_dir))
    
    _LLM_MODEL = AutoModelForCausalLM.from_pretrained(
        str(config.model_llm_dir),
        torch_dtype=torch.float32,
        device_map="cpu"
    )
    print(f"[stage] loaded LLM model in {time.perf_counter() - t0:.1f}s", flush=True)


def compute_llm_rerank_score(candidates: list[dict[str, Any]], jd: ParsedJD, config: Config = CONFIG) -> list[float]:
    """Stage 10: Re-rank top candidates using logit extraction (single forward pass scoring)."""
    load_local_llm(config)
    
    scores = []
    # Token IDs for grades "1", "2", "3", "4", "5" in Qwen tokenizer
    grade_tokens = ["1", "2", "3", "4", "5"]
    token_ids = [_LLM_TOKENIZER.convert_tokens_to_ids(t) for t in grade_tokens]

    print(f"[stage] LLM scoring {len(candidates)} candidates asynchronously...", flush=True)
    t0 = time.perf_counter()
    for idx, c in enumerate(candidates):
        if (idx + 1) % 20 == 0:
            print(f"[stage] LLM scored {idx+1}/{len(candidates)} candidates in {time.perf_counter() - t0:.1f}s", flush=True)

        metadata = c["candidate_metadata"]
        skills_str = ", ".join(metadata["skills"][:10])
        
        prompt = (
            f"Job Requirements:\n"
            f"- Title: Senior AI Engineer\n"
            f"- Experience: {jd.ideal_years_low} to {jd.ideal_years_high} years\n"
            f"- Key Skills: {', '.join(jd.mandatory_skills)}\n\n"
            f"Candidate Profile:\n"
            f"- Title: {metadata['title']}\n"
            f"- Experience: {metadata['years']} years\n"
            f"- Skills: {skills_str}\n"
            f"- Company: {metadata['current_company']}\n\n"
            f"Based on the alignment between the candidate and the job requirements, "
            f"grade the candidate's technical fit on a scale from 1 (unsuitable) to 5 (excellent). "
            f"Respond with exactly one digit: 1, 2, 3, 4, or 5.\n"
            f"Grade:"
        )

        messages = [
            {"role": "system", "content": "You are a precise technical recruiter. Output exactly one digit."},
            {"role": "user", "content": prompt}
        ]
        prompt_text = _LLM_TOKENIZER.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = _LLM_TOKENIZER([prompt_text], return_tensors="pt")

        with torch.inference_mode():
            outputs = _LLM_MODEL(**inputs)
            # Retrieve the logits of the very first predicted token
            logits = outputs.logits[0, -1, :]
            # Extract logits for grades "1" to "5" and convert to probabilities
            grade_logits = logits[token_ids]
            probs = torch.softmax(grade_logits, dim=-1).tolist()
            
            # Compute expected grade score normalized to [0, 1]
            expected_grade = sum(prob * (i + 1) for i, prob in enumerate(probs))
            norm_score = (expected_grade - 1.0) / 4.0 # map [1, 5] -> [0, 1]
            scores.append(norm_score)

        if (idx + 1) % 40 == 0:
            print(f"[stage] LLM scored {idx + 1}/{len(candidates)} candidates...", flush=True)

    print(f"[stage] LLM scoring complete in {time.perf_counter() - t0:.1f}s", flush=True)
    return scores


def reasoning(row: ScoreBreakdown) -> str:
    """Stage 12: Generate a candidate-specific, concise, non-hallucinated reasoning statement."""
    skills = ", ".join(row.matched_skills[:3]) if row.matched_skills else "adjacent AI/search signals"
    strengths = "; ".join(row.strengths[:2]) if row.strengths else "profile shows relevant engineering overlap"
    concern = f" Main concern: {row.concerns[0]}." if row.concerns else ""
    company = f" at {row.current_company}" if row.current_company else ""
    
    reason = (
        f"{row.title}{company} with {row.years:.1f} years; matches {skills}. "
        f"{strengths}; recruiter response {row.recruiter_response_rate:.2f}.{concern}"
    )
    return reason[:480]


def score_candidate(candidate: dict[str, Any], jd: ParsedJD, config: Config = CONFIG) -> ScoreBreakdown:
    """Compatibility scorer for unit testing."""
    from .caching import preprocess_candidate
    c = preprocess_candidate(candidate)
    metadata = c["candidate_metadata"]
    eng_score, feats, strengths = compute_engineered_score(metadata, jd, config)
    beh_score = compute_behavior_score(metadata, config)
    rule_score, concerns = compute_rule_score(metadata, jd, config)
    
    # Cosine similarity placeholder for non-index unit tests
    sem_score = 0.5
    
    weights = config.weights
    final_score = (
        weights.semantic * sem_score
        + weights.engineered * eng_score
        + weights.behavioral * beh_score
        + weights.rules * rule_score
    )
    
    return ScoreBreakdown(
        candidate_id=metadata["candidate_id"],
        final_score=final_score,
        semantic_score=sem_score,
        engineered_score=eng_score,
        behavior_score=beh_score,
        rule_score=rule_score,
        llm_raw_score=0.0,
        recruiter_response_rate=metadata["redrob_signals"].get("recruiter_response_rate") or 0.0,
        years=metadata["years"],
        title=metadata["title"],
        current_company=metadata["current_company"],
        matched_skills=metadata["skills"][:8],
        strengths=strengths[:4],
        concerns=concerns[:3]
    )


def behavior_score(candidate: dict[str, Any], config: Config = CONFIG) -> float:
    """Compatibility behavior scorer for unit testing."""
    from .caching import preprocess_candidate
    c = preprocess_candidate(candidate)
    return compute_behavior_score(c["candidate_metadata"], config)
