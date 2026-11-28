# MLOps
MP199, Village Milk Collection (Kochi) Faculty


Group	G202
Problem	MP199, Village Milk Collection (Kochi)
Faculty	Dr. Saurabh Shrivastava (in Cc)
Batch	48

Members
S24CSEU1881	AdhishreeChauhan
S24CSEU1885	VishalPandey
S24CSEU1605	BhuvanVijay

## How to run

```bash
pip install -r requirements.txt
# put train.csv and later.csv (from the problem zip) into data/raw/

python -m src.milk.checks                 # stage 1: the seven data checks
python -m src.milk.train                  # stage 2: 3 MLflow runs, register v1 as @champion
python -m src.milk.retrain                # stage 4: PSI, MAE per cluster, v2, promotion, holdout
pytest                                    # tests (no CSVs needed)
```

## Stage 3: service, container, CI, Kubernetes

- `app/main.py`: FastAPI with `GET /health` and `POST /predict`. The request schema
  rejects `feed_kg > 5500` and `cows < 5` with status 422. Each prediction is logged as one JSON line to stdout
  (`src/milk/json_logging.py`).
- Run locally: `uvicorn app.main:app --port 8000`
- Docker: `docker build -t mp199-api:1.0 .` then `docker run -p 8000:8000 mp199-api:1.0`
- CI: `.github/workflows/ci.yml` runs pytest on every push.
- Kubernetes: `kubectl apply -f k8s/`. Deployment `mp199-api` has 2 replicas; Service `mp199-svc` maps port 80 to 8000.

## Stage 4: monitoring and retraining

`src/milk/monitor.py` (PSI, MAE per group) and `src/milk/retrain.py`:

1. PSI (10 equal-width bins over the train range) for every numeric column, cleaned train vs later. Most drifted column: `feed_kg`.
2. v1 MAE on later.csv per `village_cluster`. Worst-served group: Cluster B.
3. v2 = same pipeline as v1, trained on cleaned train plus the first 70% of later.csv (sorted by date), and compared on the last 30%.
4. Promotion rule: v2 must be at least 15% better. v2 was 30.6% better, so it was **promoted**: it is now registered version 2 with `@champion`.
5. `predictions/holdout_predictions.csv` holds the champion's predictions. Results are in `reports/findings.yaml`.
