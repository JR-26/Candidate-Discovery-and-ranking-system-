# Project Walkthrough - Candidate Discovery & Ranking System

We have successfully implemented, optimized, and verified the entire candidate discovery, ranking, and web application stack running fully offline on the local system.

## 🚀 Key Accomplishments

1. **Local ML Models & Scaling (Stage 1 & 2)**
   - Downloaded and localized `BAAI/bge-large-en-v1.5` for sentence embeddings.
   - Downloaded and localized `Qwen/Qwen2.5-0.5B-Instruct` for logit-based alignment scoring.
   - Built a high-performance streaming encoder to process candidates in batches of 1,000 and cache them alongside a FAISS HNSW index.
   - Successfully preprocessed and encoded all **100,000 candidates** from the full database!

2. **Feature Engineering & Rule Engine (Stage 3)**
   - Upgraded the feature pipeline to extract multi-dimensional parameters (experience alignment, title context matching, startup/product domain exposure).
   - Implemented a fast rule-based engine scoring candidates on mandatory skills, preferred skills, and experience constraints.

3. **Optimized Search Retrieval & Trap Prevention (Stage 4)**
   - **Concise Search Query**: Replaced raw JD text embedding search with a concise, targeted query focused on the core technical requirements and titles. This prevents query dilution from culture, vibe check, and relocation prose, avoiding keyword-stuffed trap profiles.
   - **FAISS HNSW Traversal Fix**: Configured HNSW graph search traversal depth (`efSearch = 256`), eliminating negative placeholder (-1) indices and retrieving exactly 1,000 valid candidates instead of ~300.
   - **Rigorous Title Constraint Override**: Applied a hard-cutoff score (`0.05`) for 12 unrelated non-tech titles (e.g. Mechanical Engineer, Civil Engineer, Marketing Manager, Sales Executive) to push them out of the top 100 rankings completely.
   - **Behavioral Re-weighting**: Shifted the top-level combining weights to give the Redrob platform behavioral signals (responsiveness, activity recency, assessment scores) the highest contribution weight (`0.50`), and added constraints for inactive/unresponsive candidates in the rule engine.
   - **Dynamic Reasoning Precision**: Extracted the exact intersection of candidate skills with the JD skills to generate accurate, non-hallucinated reasoning text.

4. **Fault-Tolerant execution & LLM Re-Ranking (Stage 10)**
   - Integrated an **incremental checkpointing and resume system** during embedding generation so progress is never lost on server restarts.
   - Tuned LLM re-ranking to run efficiently on CPU:
     - Prompts are restricted to structured profiles (~140 tokens) instead of raw text, avoiding quadratic attention slowdowns.
     - PyTorch CPU threading overrides were removed, letting PyTorch auto-tune its threads to avoid core-switching thrashing.
     - Reranking is focused on the Top 10 elite candidates (taking ~35s) and merges them seamlessly back into the main pool.
   - The entire pipeline executes in under 45 seconds from cache!

5. **Premium Local Web Application (Stage 5)**
   - Built a premium dashboard running at http://127.0.0.1:8000.
   - Features lightweight CSS, dark/light theme, interactive candidate selection, dynamic score breakdown charts, and live run log visualization.

6. **Format Verification & Validation (Stage 6)**
   - Verified the generated output using the official validator.
   - Handled equal-score tie-breaks by sorting strictly by `candidate_id` ascending.
   - Output format, candidate ID paddings, sorting orders, and schema pass verification checks with **zero errors**.

## 📊 Verification & Validation

```bash
F:\python.exe validate_submission.py submission.csv
# Output: Submission is valid.
```

## 🖥️ Local Dashboard Running

The dashboard server is active in the background. You can open and interact with the UI at:
👉 **[http://127.0.0.1:8000](http://127.0.0.1:8000)**
