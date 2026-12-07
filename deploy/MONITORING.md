# Monitoring plan for the stall-risk service

What we would watch if the service went live, and when to act. Only the health checks below
are built; the rest is a plan (report section 8, Table 9). Thresholds are starting suggestions,
not values measured in this project.

## Built today: health checks

| Check | Where | What happens |
|---|---|---|
| `GET /health` | `app.py` | Returns 200 once `model.pkl` is loaded, with the settings and tree count |
| Readiness probe | `k8s/deployment.yaml` | A pod gets traffic only after `/health` answers (every 10 s) |
| Liveness probe | `k8s/deployment.yaml` | Kubernetes restarts a pod that stops answering `/health` (every 20 s) |
| Docker `HEALTHCHECK` | `Dockerfile` | Marks the container unhealthy if `/health` fails |

## Reference values (what "normal" looks like)

From `results/gbdt-guosheng.json` and `results/bias-gender_mix.csv`, at the cut-off 0.8024.

| Measure | Validation (Jan–Jun 2016) | Test (Jul 2016 – May 2017) |
|---|---|---|
| Stall rate | 6.6% | 5.5% |
| Share of loans flagged | 9.4% | 11.1% |
| PR-AUC | 0.418 | 0.369 |
| Lift (PR-AUC ÷ stall rate) | 6.4x | 6.7x |
| Top-20 precision (daily) | 0.39 | 0.40 |

Flag rate and recall by gender mix (test): all women 6.8% / 0.54, no women 26.7% / 0.71,
mixed 14.0% / 0.52.

## To add

| Area | What to track | Alert idea | Action |
|---|---|---|---|
| Response speed | Latency per request (median, 95th, 99th percentile), error rate, requests per minute | 95th percentile above an agreed limit (for example 200 ms), or any rise in errors | Check pod logs and resources; add replicas |
| Data drift | Each input against the training data: loan amount, term, female share, share missing poverty score, mix of country, sector and partner, share landing in "other" | Population stability index above 0.2 on any main input, or new partners or countries appearing | Retrain on recent data; new categories need retraining to be used |
| Score drift | Distribution of risk scores and share of loans flagged each day | Flag rate far from the reference (about 9–11%) for a week | Check data drift first; then retrain or re-pick the cut-off on recent data |
| Outcome quality | Once funding windows close (a delay of weeks): lift and top-20 precision by month | Lift clearly below the validation level (6.4x) for two months in a row | Retrain; compare against the country × sector baseline |
| Fairness | Flag rate and recall by gender mix, country and partner (`report/bias_audit.py` computes them) | A group's flag rate or recall moves away from its audited level | Review with Kiva before the next retrain |

Raw PR-AUC moves with the stall rate (it ranged from about 0.5 to 0.13 by month in the test
period), so compare **lift** and **top-20 precision**, not raw PR-AUC.

## Retraining

Retrain on a rolling window every month or quarter: `deploy/train_final.py`, then rebuild the
image and roll it out (`deploy/README.md`). Keep the previous image tag so a bad model can be
rolled back with `kubectl rollout undo deployment kiva-stall-api`.
