# Deployment: gradient boosting as a live service

The best model on validation (gradient boosting, Guo Sheng, val PR-AUC 0.418) runs as a web API with a dashboard, in Docker, on Kubernetes.

```
Kiva CSVs ──► train_final.py ──► model.pkl ──┐
                                             ├──► Docker image ──► Kubernetes (2 copies) ──► browser / curl
results/*.json ──► make_dashboard_data.py ──► static/data.json ──┘
```

| File | What it does |
|---|---|
| `gbdt.py` | Guo Sheng's `NumpyGBDT`, copied unchanged from his notebook |
| `tune_gbdt.py` | Optional fine-tuning on validation only; checks over- and underfitting; writes `final_params.json` |
| `train_final.py` | Trains the chosen settings on train + val; saves `model.pkl` |
| `check_model.py` | Loads `model.pkl` and prints five risk scores |
| `make_dashboard_data.py` | Collects all models' scores, the tuning table and daily risk lists into `static/data.json` |
| `app.py` | FastAPI service: `/` dashboard, `/health`, `/options`, `POST /predict` |
| `static/index.html` | The dashboard (plain HTML + JavaScript) |
| `Dockerfile`, `requirements-api.txt` | Container image |
| `k8s/deployment.yaml`, `k8s/service.yaml` | Kubernetes: 2 replicas with health checks, one service |

## Run it (from the repo folder)

The Docker image copies `model.pkl` and `static/data.json`, which are not in git. Run `train_final.py` and `make_dashboard_data.py` before `docker build`, or the build fails.

```bash
export KIVA_DATA_DIR=/path/to/kiva-csvs       # folder with the Kiva CSVs

python deploy/tune_gbdt.py                     # optional, 30-60 min
python deploy/train_final.py                   # a few minutes
python deploy/check_model.py
python deploy/make_dashboard_data.py

docker build -f deploy/Dockerfile -t kiva-stall-api:1.0 .
docker run --rm -p 8000:8000 kiva-stall-api:1.0     # test: open http://localhost:8000, Ctrl+C to stop

kubectl apply -f deploy/k8s/
kubectl get pods                               # wait for 2 pods "1/1 Running"
kubectl port-forward service/kiva-stall-api 8080:80   # open http://localhost:8080
```

If `kubectl get pods` shows `ErrImageNeverPull`, the cluster cannot see the image yet. Copy it in, then restart:

```bash
docker save kiva-stall-api:1.0 | docker exec -i desktop-control-plane ctr -n k8s.io images import -
kubectl rollout restart deployment kiva-stall-api
```

## Example request

```bash
curl -X POST localhost:8080/predict -H "Content-Type: application/json" -d '{
  "loan_amount": 2000, "term_in_months": 20, "borrower_genders": ["male"],
  "sector": "Retail", "activity": "General Store", "country": "Colombia"}'
```

Returns `{"risk": ..., "flagged": true/false, "threshold": ..., ...}`. The cut-off was chosen on validation. Scores rank loans; they are not exact probabilities.

## Stop it

```bash
kubectl delete -f deploy/k8s/
```

`model.pkl` and `static/data.json` are generated files: rebuild them with the scripts above instead of committing them.
