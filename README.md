# Redrob Offline Candidate Ranker

This implementation follows the attached PDF architecture while staying fully local: no APIs, no network calls, CPU only, deterministic scoring, cached JD parsing, and validator-compatible CSV output.

## Run

```powershell
python rank.py --candidates .\candidates.jsonl --out .\submission.csv
python validate_submission.py .\submission.csv
```

For a quick smoke test:

```powershell
python rank.py --candidates .\candidates.jsonl --out .\submission_sample.csv --limit 1000
```

## Host Locally

```powershell
python local_app.py
```

Open `http://127.0.0.1:8000`. The page can run a 1000-row smoke test or the full local ranking job and displays the generated top candidates.

## Approach

The ranker streams `candidates.jsonl`, builds normalized candidate text, performs deterministic lexical retrieval, then scores the top pool using semantic match, engineered features, Redrob behavior signals, and soft rules. The rules penalize trap-like profiles such as expert skills with zero duration, future-dated jobs, service-only backgrounds, and keyword-heavy profiles without evidence.



The final CSV columns are exactly:

```csv
candidate_id,rank,score,reasoning
```

