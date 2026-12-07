# Monitoring plan for the stall-risk service

What we watch in the running service, and when to act. The health checks, request latency,
flag rate and input drift are built into the service (below); outcome quality and fairness
tracking are still a plan (report section 8, Table 7). Thresholds are starting suggestions,
not values measured on live traffic.

## Built: health checks

| Check | Where | What happens |
|---|---|---|
| `GET /health` | `app.py` | Returns 200 once `model.pkl` is loaded, with the settings and tree count |
| Readiness probe | `k8s/deployment.yaml` | A pod gets traffic only after `/health` answers (every 10 s) |
| Liveness probe | `k8s/deployment.yaml` | Kubernetes restarts a pod that stops answering `/health` (every 20 s) |
| Docker `HEALTHCHECK` | `Dockerfile` | Marks the container unhealthy if `/health` fails |

## Built: live metrics and drift (`GET /metrics`, "Live service monitoring" on the dashboard)

Each pod keeps its last 1,000 requests in memory (each Kubernetes replica reports its own).

| Measure | How it is computed | Reading it |
|---|---|---|
| Latency | Time per `/predict` and `/whatif` call, measured in `app.py` middleware; median, 95th and 99th percentile | Locally about 20 ms per `/whatif` call (about 20 re-scored loan versions); alert idea: 95th percentile above 200 ms |
| Requests and errors | Counts per endpoint; errors are responses with status 400 or more | Any rise in errors |
| Share flagged | Share of recent loans at or above the cut-off (0.8024) | Compare with the test-period share shown next to it |
| Input drift | Population stability index (PSI) of 7 inputs (loan amount, term, borrowers, gender mix, country, sector, poverty score missing) against the training data (2014–15); reference bins in `static/data.json`, made by `make_dashboard_data.py` | Under 0.1 stable, 0.1–0.2 watch, above 0.2 drift; the dashboard also names the biggest change, for example "Philippines: 24% in training → 35% now" |

Demo: `POST /monitoring/replay?period=2015` scores 300 real loans from 2015 (like the training
data: all inputs stable); `period=2017` scores 300 loans from 2017 (country and loan amount drift).
`POST /monitoring/reset` clears the window.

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

## Plan: what to act on, and what is still to add

| Area | What to track | Alert idea | Action |
|---|---|---|---|
| Response speed (built) | Latency per request (median, 95th, 99th percentile), error rate | 95th percentile above an agreed limit (for example 200 ms), or any rise in errors | Check pod logs and resources; add replicas |
| Data drift (built for 7 inputs) | Still to add: partner mix, share landing in "other", alerts sent to the team instead of only shown | Population stability index above 0.2 on any main input, or new partners or countries appearing | Retrain on recent data; new categories need retraining to be used |
| Score drift | Distribution of risk scores and share of loans flagged each day | Flag rate far from the reference (about 9–11%) for a week | Check data drift first; then retrain or re-pick the cut-off on recent data |
| Outcome quality | Once funding windows close (a delay of weeks): lift and top-20 precision by month | Monthly lift below 5x for two months in a row (test months ranged from 5.1x to 13.6x) | Retrain; compare against the country × sector baseline |
| Fairness | Flag rate and recall by gender mix, country and partner (`report/bias_audit.py` computes them) | A group's flag rate or recall moves away from its audited level | Review with Kiva before the next retrain |

Raw PR-AUC moves with the stall rate (it ranged from about 0.5 to 0.13 by month in the test
period), so compare **lift** and **top-20 precision**, not raw PR-AUC.

## Retraining

Retrain on a rolling window every month or quarter: `deploy/train_final.py`, then rebuild the
image and roll it out (`deploy/README.md`). Keep the previous image tag so a bad model can be
rolled back with `kubectl rollout undo deployment kiva-stall-api`.
