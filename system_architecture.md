# System Architecture: High-Performance Local Candidate Discovery & Ranking System

This document describes the design, multi-stage pipeline flow, algorithmic strategies, and performance advantages of the high-performance candidate discovery and ranking system designed for the **Founding Team AI Engineer** position.

---

## 📐 System Architecture Overview

The system utilizes a multi-stage **Retrieve-and-Rank (bi-encoder + cross-encoder)** architecture optimized to run entirely offline on a local commodity CPU. It scales to handle 100,000+ candidates while incorporating strict structural business rules, platform engagement signals, and local LLM calibration.

```mermaid
graph TD
    A[Job Description DOCX] --> B[Stage 1: Job Description Parser]
    B -->|Mandatory/Preferred Skills & Titles| C[Stage 2: Concise Query Generation]
    
    D[Candidates Database JSONL] -->|Streaming Encoder| E[Stage 3: BGE Embeddings Generation]
    E -->|Index Vectors| F[Stage 4: FAISS HNSW Index]
    
    C -->|BGE Encoded Query| G[Stage 5: FAISS Semantic Retrieval]
    F -->|efSearch=256| G
    
    G -->|Top 1000 Candidates| H[Stage 6: Feature & Rule Engine]
    H -->|Title Overrides & Experience Matches| I[Stage 7: Platform Behavior Weighting]
    
    I -->|Top 10 Elite Candidates| J[Stage 8: Local LLM Cross-Encoder]
    J -->|Logit Alignment Scores| K[Stage 9: Sorting & Tie-Breaking]
    
    K -->|Deterministic Order| L[Stage 10: Submission CSV & JSON Details]
```

---

## ⚙️ Detailed Stage-by-Stage Breakdown

### 1. Job Description Parsing (Stage 1)
* **Goal**: Extract requirements cleanly while discarding irrelevant prose.
* **Process**: Extracts structured requirements from the raw document:
  * **Mandatory skills** (e.g. *FAISS, Pinecone, embeddings, ranking, evaluation*).
  * **Preferred skills** (e.g. *recruiting, distributed systems, RAG*).
  * **Target titles** (e.g. *AI Engineer, ML Engineer*).
  * **Experience metrics** (e.g. *3+ years, product companies*).

### 2. Concise Query Generation & Vector Indexing (Stage 2 & 3)
* **Goal**: Retrieve candidates based on semantic requirements without query dilution.
* **Concise Query Transformation**: The system converts the long-form JD into a dense, short-form keyword representation. This aligns with the pretraining distribution of the embedding model (`BGE-large-en-v1.5`), preventing dilution from culture and relocation prose.
* **FAISS HNSW Indexing**: Candidate profiles are encoded asynchronously and indexed in an `IndexHNSWFlat` space using normalized L2 metrics (equivalent to Cosine Similarity).

### 3. FAISS Semantic Retrieval (Stage 4)
* **Goal**: Retrieve the candidate pool with high recall.
* **HNSW Parameter Tuning**: The retrieval parameter `efSearch` is increased to `256` (from default `16`). This forces the search to explore more graph pathways, preventing negative index placeholders (`-1`) and guaranteeing that exactly **1,000 valid candidates** are retrieved from the 100,000 candidate dataset.

### 4. Feature Extraction & Rule Engine (Stage 5)
* **Goal**: Evaluate candidate backgrounds against constraints.
* **Engineered Signals**: Calculates:
  * **Experience match**: Checks if experience falls in the sweet spot (3 to 8 years) or exceeds it (seniority).
  * **Domain match**: Scans career history for product/startup indicators vs. consulting/service firm keywords.
  * **Title flag**: Matches the current title to target keywords.
* **Hard Cutoffs**: If a candidate's current title is classified as unrelated (e.g., *Mechanical Engineer, Civil Engineer, Accountant, HR Manager*), the system overrides their score to `0.05`, moving them out of the top rankings.

### 5. Platform Behavior Scoring (Stage 6)
* **Goal**: Prioritize candidates who are highly active and responsive.
* **Behavioral Integration**: Evaluates Redrob engagement signals (recruiter response rate, activity recency, profile completeness).
* **Penalty Application**: Candidates with a responsiveness under 30% or platform inactivity exceeding 90 days receive rule penalties.
* **Combining Logic**: The behavioral score contributes **50% of the final pre-LLM score**, prioritizing highly engaged profiles.

### 6. CPU-Optimized Local LLM Re-Ranking (Stage 7)
* **Goal**: Re-rank the top 10 candidates using a local LLM.
* **Model**: A CPU-calibrated `Qwen2.5-0.5B-Instruct` model.
* **Logit Calibration**: The model evaluates the candidate profile against the JD requirements and extracts the logit probability of the token `yes` vs. `no` to score the candidate.
* **CPU Tuning**: Prompts are restricted to structured profiles (~140 tokens) to keep generation fast, and PyTorch threading overrides are removed to let the OS schedule threads efficiently, resulting in an execution time of **~35 seconds** for all 10 candidates.

### 7. Sorting & Tie-Breaking (Stage 8)
* **Goal**: Generate a sorted output compliant with the submission schema.
* **Tie-Breaking**: Candidates are sorted by `(final_score descending, candidate_id ascending)`. This guarantees that if two candidates have the same score, they are ordered deterministically by ID, passing the validator's rules.

---

## 🏆 Comparison: How This Solution Beats the Baselines

| Feature | Baseline Approach (Simple Vector Search) | API-Based LLM Pipeline | Our Hybrid System |
| :--- | :--- | :--- | :--- |
| **Trap Profiles (Keyword Stuffing)** | ❌ **High Risk**. Unrelated titles (e.g. Civil Engineer) with stuffed keywords rank top. | ⚠️ **Medium Risk**. Models can be fooled by context if not hard-coded. |  **Zero Risk**. Hard-coded title exclusions override scores. |
| **Retrieval Recall** | ❌ **Poor**. Diluted queries and low `efSearch` miss actual ML Engineers. | ❌ **N/A**. Cannot feed 100k profiles directly to an LLM. |  **High Recall**. Focused queries and tuned HNSW retrieve 1,000 valid candidates. |
| **Privacy & Cost** |  **Good**. Local indexing. | ❌ **Poor**. High API costs and data exposure to third-party endpoints. |  **Perfect**. 100% offline, free, and secure. |
| **Platform Behavior** | ❌ **None**. Relies only on resume text. | ❌ **Difficult**. Complex prompt injections. |  **Highly Integrated**. Signals contribute 50% of the score. |
| **Speed (Per Query)** |  **Fast** (~1-2s) but inaccurate. | ❌ **Very Slow** (minutes to hours). |  **Fast** (~35-45s) and highly accurate. |
