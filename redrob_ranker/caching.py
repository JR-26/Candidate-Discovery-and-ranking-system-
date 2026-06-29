"""Caching and indexing utilities for candidate profiles and embeddings using streaming."""

from __future__ import annotations

import os
import sys
import json
import time
from pathlib import Path
from typing import Any

# Ensure prefix and tf mock are set
sys.exec_prefix = 'F:\\'
sys.base_exec_prefix = 'F:\\'
sys.modules['tensorflow'] = None
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import torch

from .config import CONFIG, Config
from .text import normalize_text


def normalize_company(company: str) -> str:
    """Normalize common service company names to prevent keyword mismatch."""
    c = normalize_text(company)
    if any(x in c for x in ["tcs", "tata consultancy"]):
        return "tcs"
    if "infosys" in c:
        return "infosys"
    if "wipro" in c:
        return "wipro"
    if "accenture" in c:
        return "accenture"
    if "cognizant" in c:
        return "cognizant"
    if "capgemini" in c:
        return "capgemini"
    if "hcl" in c:
        return "hcl"
    if "tech mahindra" in c:
        return "tech mahindra"
    return c


def normalize_location(location: str) -> str:
    """Normalize common locations to standard forms."""
    loc = normalize_text(location)
    if "bangalore" in loc or "bengaluru" in loc:
        return "bengaluru"
    if "gurgaon" in loc or "gurugram" in loc:
        return "gurugram"
    if "ncr" in loc or "delhi" in loc or "noida" in loc:
        return "noida"
    if "hyderabad" in loc:
        return "hyderabad"
    if "mumbai" in loc:
        return "mumbai"
    if "pune" in loc:
        return "pune"
    return loc


def preprocess_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    """Normalize candidate profile fields and build normalized candidate text."""
    profile = candidate.get("profile") or {}
    career = candidate.get("career_history") or []
    education = candidate.get("education") or []
    skills = candidate.get("skills") or []
    certs = candidate.get("certifications") or []

    # Normalize company and location
    current_company = normalize_company(profile.get("current_company") or "")
    loc = normalize_location(profile.get("location") or "")

    # De-duplicate skills
    seen_skills = set()
    cleaned_skills = []
    for s in skills:
        name = normalize_text(s.get("name") or "")
        if name and name not in seen_skills:
            seen_skills.add(name)
            s_copy = dict(s)
            s_copy["name"] = name
            cleaned_skills.append(s_copy)

    # Build text block
    parts = [
        normalize_text(profile.get("headline") or ""),
        normalize_text(profile.get("summary") or ""),
        normalize_text(profile.get("current_title") or ""),
        current_company,
        normalize_text(profile.get("current_industry") or ""),
        loc,
        normalize_text(profile.get("country") or ""),
    ]

    for job in career[:8]:
        parts.extend([
            normalize_text(job.get("title") or ""),
            normalize_company(job.get("company") or ""),
            normalize_text(job.get("description") or "")[:120],
        ])

    for skill in cleaned_skills:
        parts.append(skill["name"])

    for edu in education:
        parts.extend([
            normalize_text(edu.get("degree") or ""),
            normalize_text(edu.get("field_of_study") or ""),
            normalize_text(edu.get("institution") or ""),
        ])

    for cert in certs:
        parts.append(normalize_text(cert.get("name") or ""))

    candidate_text = " ".join(str(p) for p in parts if p)

    metadata = {
        "candidate_id": str(candidate.get("candidate_id", "")),
        "years": float(profile.get("years_of_experience") or 0.0),
        "title": str(profile.get("current_title") or profile.get("headline") or "Candidate"),
        "current_company": current_company,
        "location": loc,
        "skills": [s["name"] for s in cleaned_skills],
        "raw_skills": cleaned_skills,
        "education": education,
        "career_history": career,
        "redrob_signals": candidate.get("redrob_signals") or {}
    }

    return {
        "candidate_id": metadata["candidate_id"],
        "candidate_text": candidate_text,
        "candidate_metadata": metadata
    }


def load_retrieved_metadata(indices: list[int], config: Config = CONFIG, limit: int = 0) -> list[dict[str, Any]]:
    """Load metadata for a list of candidate indices (line numbers) from metadata cache."""
    suffix = f"_limit_{limit}" if limit else ""
    cache_meta = config.cache_dir / f"candidate_metadata{suffix}.jsonl"
    indices_set = set(indices)
    result_map = {}
    
    t0 = time.perf_counter()
    with cache_meta.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if line_idx in indices_set:
                cand_data = json.loads(line)
                result_map[line_idx] = cand_data
                if len(result_map) == len(indices_set):
                    break
                    
    # Return in the original order of indices
    return [result_map[idx] for idx in indices if idx in result_map]


def build_and_cache_all(candidates_path: Path, config: Config = CONFIG, limit: int = 0) -> tuple[None, np.ndarray, faiss.Index]:
    """Run Stage 2, 3, and 4 in streaming mode to build caches. Returns embeddings and FAISS index."""
    config.cache_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_limit_{limit}" if limit else ""
    cache_meta = config.cache_dir / f"candidate_metadata{suffix}.jsonl"
    cache_npy = config.cache_dir / f"candidate_embeddings{suffix}.npy"
    cache_index = config.cache_dir / f"candidate{suffix}.index"

    # Check if index and embeddings already exist
    if cache_npy.exists() and cache_index.exists() and cache_meta.exists():
        print(f"[cache] loading embeddings from {cache_npy} and FAISS from {cache_index}...", flush=True)
        embeddings = np.load(cache_npy)
        index = faiss.read_index(str(cache_index))
        return None, embeddings, index

    print(f"[stage] starting streaming preprocessing and indexing (limit={limit})...", flush=True)
    t_start = time.perf_counter()

    # Load local embedding model
    print("[stage] loading local embedding model...", flush=True)
    model = SentenceTransformer(str(config.model_embedding_dir))
    torch.set_num_threads(8)

    # Check for checkpoint to resume
    cache_temp_npy = cache_npy.with_name(cache_npy.stem + "_temp.npy")
    loaded_embs = None
    num_loaded = 0
    if cache_temp_npy.exists():
        try:
            loaded_embs = np.load(cache_temp_npy)
            num_loaded = len(loaded_embs)
            print(f"[stage] Resuming from checkpoint: loaded {num_loaded} embeddings.", flush=True)
        except Exception as e:
            print(f"[stage] Failed to load checkpoint: {e}. Starting from scratch.", flush=True)
            num_loaded = 0

    # Align metadata cache to checkpoint size
    if num_loaded > 0 and cache_meta.exists():
        try:
            # Keep first num_loaded lines of metadata
            meta_lines = []
            with cache_meta.open("r", encoding="utf-8") as f_meta:
                for idx, line in enumerate(f_meta):
                    if idx >= num_loaded:
                        break
                    meta_lines.append(line)
            # Rewrite metadata up to num_loaded
            with cache_meta.open("w", encoding="utf-8") as f_meta:
                f_meta.writelines(meta_lines)
            meta_mode = "a"
        except Exception as e:
            print(f"[stage] Failed to align metadata cache: {e}. Starting from scratch.", flush=True)
            num_loaded = 0
            meta_mode = "w"
    else:
        meta_mode = "w"

    if num_loaded > 0 and loaded_embs is not None:
        all_embeddings = [loaded_embs]
    else:
        all_embeddings = []

    # Process and encode in batches
    batch_texts = []
    
    # Open files for writing/appending
    with cache_meta.open(meta_mode, encoding="utf-8") as f_meta:
        with candidates_path.open("r", encoding="utf-8") as f_cand:
            for idx, line in enumerate(f_cand):
                if not line.strip():
                    continue
                if limit and idx >= limit:
                    break
                if idx < num_loaded:
                    continue

                cand_raw = json.loads(line)
                processed = preprocess_candidate(cand_raw)
                
                # Write metadata line immediately
                f_meta.write(json.dumps(processed) + "\n")
                batch_texts.append(processed["candidate_text"])
                
                if len(batch_texts) == 1000:
                    print(f"[stage] encoding batch of {len(batch_texts)} candidates (idx={idx+1})...", flush=True)
                    with torch.inference_mode():
                        batch_embs = model.encode(
                            batch_texts,
                            batch_size=128,
                            max_length=64,
                            truncation=True,
                            convert_to_numpy=True
                        )
                    all_embeddings.append(batch_embs)
                    batch_texts = []
                    
                    # Save checkpoint
                    temp_embeddings = np.vstack(all_embeddings).astype("float32")
                    np.save(cache_temp_npy, temp_embeddings)

            # Process remaining items in last batch
            if batch_texts:
                print(f"[stage] encoding final batch of {len(batch_texts)} candidates...", flush=True)
                with torch.inference_mode():
                    batch_embs = model.encode(
                        batch_texts,
                        batch_size=128,
                        max_length=64,
                        truncation=True,
                        convert_to_numpy=True
                    )
                all_embeddings.append(batch_embs)

    # Concatenate all embeddings
    embeddings = np.vstack(all_embeddings).astype("float32")
    np.save(cache_npy, embeddings)
    
    # Remove checkpoint file upon success
    if cache_temp_npy.exists():
        try:
            cache_temp_npy.unlink()
        except Exception:
            pass

    print(f"[stage] generated and cached embeddings in {time.perf_counter() - t_start:.1f}s", flush=True)

    # Build FAISS index
    print("[stage] building FAISS index...", flush=True)
    t0 = time.perf_counter()
    embeddings_norm = embeddings.copy()
    faiss.normalize_L2(embeddings_norm)
    
    dim = embeddings_norm.shape[1]
    index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
    index.add(embeddings_norm)
    
    faiss.write_index(index, str(cache_index))
    print(f"[stage] built and cached FAISS index in {time.perf_counter() - t0:.1f}s", flush=True)

    return None, embeddings, index
