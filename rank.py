#!/usr/bin/env python3
"""Produce the Redrob top-100 submission CSV using local models, FAISS, and Qwen LLM re-ranking."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Normalize python path and mock TF
sys.exec_prefix = 'F:\\'
sys.base_exec_prefix = 'F:\\'
sys.modules['tensorflow'] = None
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

import torch
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

from redrob_ranker.config import CONFIG
from redrob_ranker.parse_jd import load_or_parse_jd
from redrob_ranker.caching import build_and_cache_all
from redrob_ranker.scoring import (
    ScoreBreakdown,
    compute_behavior_score,
    compute_rule_score,
    compute_engineered_score,
    compute_llm_rerank_score,
    reasoning
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Offline candidate ranking for the Redrob challenge.")
    parser.add_argument("--candidates", type=Path, default=CONFIG.default_candidates)
    parser.add_argument("--jd", type=Path, default=CONFIG.default_jd)
    parser.add_argument("--out", type=Path, default=CONFIG.default_output)
    parser.add_argument("--limit", type=int, default=0, help="Smoke test limits candidates count.")
    return parser.parse_args()


def main() -> None:
    """Execute the full 12-stage ranking pipeline."""
    t_start = time.perf_counter()
    args = parse_args()

    # --- Stage 1: Parse Job Description ---
    jd = load_or_parse_jd(args.jd)
    print(f"[stage 1] parsed Job Description, mandatory skills: {len(jd.mandatory_skills)}", flush=True)

    # --- Stage 2, 3, 4: Candidates caching, embeddings & index ---
    _, embeddings, index = build_and_cache_all(args.candidates, CONFIG, limit=args.limit)
    num_candidates = embeddings.shape[0]
    if args.limit and args.limit > 0:
        num_candidates = min(args.limit, num_candidates)
        embeddings = embeddings[:num_candidates]
        print(f"[stage] smoke test: limiting run to {num_candidates} candidates", flush=True)

    # --- Stage 5: FAISS Semantic Retrieval ---
    t0 = time.perf_counter()
    print("[stage 5] embedding JD and querying FAISS index...", flush=True)
    model_emb = SentenceTransformer(str(CONFIG.model_embedding_dir))
    
    # Construct concise query from parsed JD
    query_parts = []
    if jd.title_terms:
        query_parts.append(f"Position: {', '.join(jd.title_terms[:3])}.")
    if jd.mandatory_skills:
        query_parts.append(f"Required Skills: {', '.join(jd.mandatory_skills)}.")
    if jd.preferred_skills:
        query_parts.append(f"Preferred/Desired Skills: {', '.join(jd.preferred_skills)}.")
    if jd.retrieval_ranking_requirements:
        query_parts.append(f"Retrieval Requirements: {', '.join(jd.retrieval_ranking_requirements)}.")
    if jd.evaluation_experience:
        query_parts.append(f"Evaluation: {', '.join(jd.evaluation_experience)}.")
    concise_query = " ".join(query_parts)

    # Query vector normalization
    jd_emb = model_emb.encode([concise_query], convert_to_numpy=True).astype('float32')
    faiss.normalize_L2(jd_emb)
    
    # Retrieve top 1000 pool
    retrieval_limit = min(CONFIG.retrieval_count, num_candidates)
    index.hnsw.efSearch = 256
    scores, indices = index.search(jd_emb, retrieval_limit)
    
    # Filter indices to keep within bounds (relevant for smoke tests)
    indices_list = [int(idx) for idx in indices[0] if 0 <= idx < num_candidates]
    
    # Load metadata only for the retrieved candidates (streaming read)
    from redrob_ranker.caching import load_retrieved_metadata
    retrieved_metadata = load_retrieved_metadata(indices_list, CONFIG, limit=args.limit)
    
    retrieved_candidates = []
    semantic_scores = {}
    for idx_in_search, m in enumerate(retrieved_metadata):
        cid = m["candidate_id"]
        # Match structure expected by feature engineering
        retrieved_candidates.append({
            "candidate_id": cid,
            "candidate_metadata": m["candidate_metadata"]
        })
        semantic_scores[cid] = float(scores[0][idx_in_search])
    
    print(f"[stage 5] retrieved Top {len(retrieved_candidates)} candidates in {time.perf_counter() - t0:.2f}s", flush=True)

    # --- Stage 6: Feature Engineering ---
    t0 = time.perf_counter()
    print("[stage 6] computing candidate features...", flush=True)
    features_list = []
    engineered_scores = {}
    candidate_strengths = {}
    
    for cand in retrieved_candidates:
        metadata = cand["candidate_metadata"]
        eng_score, feats, strengths = compute_engineered_score(metadata, jd, CONFIG)
        # Add candidate_id and semantic similarity to features
        feats["candidate_id"] = cand["candidate_id"]
        feats["semantic_sim"] = semantic_scores[cand["candidate_id"]]
        features_list.append(feats)
        engineered_scores[cand["candidate_id"]] = eng_score
        candidate_strengths[cand["candidate_id"]] = strengths

    # Store engineered features to parquet format
    df_feats = pd.DataFrame(features_list)
    parquet_path = CONFIG.cache_dir / "features.parquet"
    df_feats.to_parquet(parquet_path, index=False)
    print(f"[stage 6] computed features and wrote {parquet_path} in {time.perf_counter() - t0:.2f}s", flush=True)

    # --- Stage 7 & 8 & 9: Scoring & LTR Combining ---
    t0 = time.perf_counter()
    pool: list[ScoreBreakdown] = []
    for cand in retrieved_candidates:
        cid = cand["candidate_id"]
        metadata = cand["candidate_metadata"]
        
        sem_score = semantic_scores[cid]
        eng_score = engineered_scores[cid]
        beh_score = compute_behavior_score(metadata, CONFIG)
        rule_score, concerns = compute_rule_score(metadata, jd, CONFIG)

        # LTR combine formula
        weights = CONFIG.weights
        final_score = (
            weights.semantic * sem_score
            + weights.engineered * eng_score
            + weights.behavioral * beh_score
            + weights.rules * rule_score
        )

        # Check if current title is unrelated
        normalized_title = metadata["title"].lower()
        unrelated_keywords = [
            "mechanical", "civil", "accountant", "hr manager", "human resources",
            "sales", "writer", "designer", "support", "marketing", "operations manager", 
            "project manager", "business analyst"
        ]
        is_unrelated = any(k in normalized_title for k in unrelated_keywords)
        if is_unrelated:
            final_score = 0.05

        # Compute actual matching skills for the reasoning string
        cand_skills = metadata["skills"]
        mand_hits = [s for s in cand_skills if any(s.lower() in m.lower() or m.lower() in s.lower() for m in jd.mandatory_skills)]
        pref_hits = [s for s in cand_skills if any(s.lower() in p.lower() or p.lower() in s.lower() for p in jd.preferred_skills)]
        matched_skills = list(dict.fromkeys(mand_hits + pref_hits))

        pool.append(ScoreBreakdown(
            candidate_id=cid,
            final_score=final_score,
            semantic_score=sem_score,
            engineered_score=eng_score,
            behavior_score=beh_score,
            rule_score=rule_score,
            llm_raw_score=0.0,  # updated in Stage 10
            recruiter_response_rate=metadata["redrob_signals"].get("recruiter_response_rate") or 0.0,
            years=metadata["years"],
            title=metadata["title"],
            current_company=metadata["current_company"],
            matched_skills=matched_skills[:8],
            strengths=candidate_strengths[cid][:4],
            concerns=concerns[:3]
        ))

    # Sort to retrieve Top 120 (rerank pool)
    pool.sort(key=lambda r: (-r.final_score, r.candidate_id))
    rerank_pool = pool[:CONFIG.rerank_count]
    print(f"[stage 9] scored pool, filtered Top {len(rerank_pool)} for LLM re-ranking in {time.perf_counter() - t0:.2f}s", flush=True)

    # --- Stage 10: Local LLM Re-ranking ---
    t0 = time.perf_counter()
    # Filter candidate dictionaries corresponding to rerank pool
    rerank_cands = [c for c in retrieved_candidates if c["candidate_id"] in {r.candidate_id for r in rerank_pool}]
    # Sort them to match the exact order of rerank_pool
    cand_map = {c["candidate_id"]: c for c in rerank_cands}
    ordered_cands = [cand_map[r.candidate_id] for r in rerank_pool if r.candidate_id in cand_map]
    
    # Run CPU logit re-ranking
    llm_scores = compute_llm_rerank_score(ordered_cands, jd, CONFIG)
    llm_score_map = {r.candidate_id: llm_scores[idx] for idx, r in enumerate(rerank_pool) if idx < len(llm_scores)}
    
    # Merge LLM scores back, preserving the rest of the pool
    refined_pool = []
    for row in pool:
        if row.candidate_id in llm_score_map:
            llm_score = llm_score_map[row.candidate_id]
            # Re-weight score incorporating LLM signal (15% LLM contribution)
            new_final = row.final_score * 0.85 + llm_score * 0.15
            refined_pool.append(ScoreBreakdown(
                candidate_id=row.candidate_id,
                final_score=new_final,
                semantic_score=row.semantic_score,
                engineered_score=row.engineered_score,
                behavior_score=row.behavior_score,
                rule_score=row.rule_score,
                llm_raw_score=llm_score,
                recruiter_response_rate=row.recruiter_response_rate,
                years=row.years,
                title=row.title,
                current_company=row.current_company,
                matched_skills=row.matched_skills,
                strengths=row.strengths,
                concerns=row.concerns
            ))
        else:
            refined_pool.append(row)
    print(f"[stage 10] LLM re-ranking complete in {time.perf_counter() - t0:.2f}s", flush=True)

    # --- Stage 11: Sorting & Tie Breaking ---
    # Sort descending based on: Final Score -> Candidate ID ascending
    refined_pool.sort(key=lambda r: (-r.final_score, r.candidate_id))
    final_rows = refined_pool[:CONFIG.final_count]

    # --- Stage 12: Write Final Submission CSV ---
    write_submission(final_rows, args.out)
            
    total_elapsed = time.perf_counter() - t_start
    print(f"Pipeline executed successfully in {total_elapsed:.1f}s.", flush=True)


def write_submission(rows: list[ScoreBreakdown], out_path: Path) -> None:
    """Write a UTF-8 CSV matching the challenge validator."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, row in enumerate(rows, start=1):
            writer.writerow([row.candidate_id, rank, f"{row.final_score:.6f}", reasoning(row)])
    print(f"[stage 12] wrote final Top {len(rows)} rows to {out_path}.", flush=True)

    # Save detailed JSON for local hosted dashboard
    from dataclasses import asdict
    details_path = out_path.parent / "cache" / "top_100_details.json"
    details_path.parent.mkdir(parents=True, exist_ok=True)
    details = [asdict(row) for row in rows]
    with details_path.open("w", encoding="utf-8") as f:
        json.dump(details, f)
    print(f"[stage 12] wrote top 100 details JSON to {details_path}.", flush=True)


if __name__ == "__main__":
    main()
