# MediTrack REST API Reference (v1.0.0)

Start the API locally:
```powershell
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive OpenAPI documentation:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

---

## Endpoints

### System & Evaluation
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service liveness check and artifact availability (`baseline_rf`, `calibrated`, `gbm`, parquet snapshot). |
| `GET` | `/model-info` | Returns `prediction_horizon`, 19-feature schema, risk thresholds (`0.20`, `0.50`), and loaded models. |
| `GET` | `/metrics` | Aggregated JSON metrics for baseline, tournament, calibration, threshold optimization, and simulation. |

### Facilities & Districts
| Method | Endpoint | Query Params | Description |
|---|---|---|---|
| `GET` | `/districts` | — | Risk summary for all 16 Sierra Leone districts sorted by high-risk alert count. |
| `GET` | `/facilities` | `district`, `limit` | Monitored clinics with GPS coordinates (`lat`, `long`), medicine counts, and risk counts. |

### Inference
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/predict` | Predicts next-month stockout probability, risk level, recommended order qty, and safety stock. Supports `model_type`: `calibrated`, `gbm`, or `baseline`. |
| `POST` | `/predict/batch` | Batch scoring for 1–500 facility-medicine feature records. |

### Prescriptive Optimization
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/reorder` | Computes daily consumption, safety stock, Order-Up-To level, and ROQ for custom lead time, review period, and service level $Z$. |
| `POST` | `/rebalance` | Single-clinic donor search (when `target_hf_pk` + `target_product_id` supplied) or greedy district/national batch transfer plan with Haversine km distance. |

### Simulation
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/simulate` | Runs custom Monte Carlo lead-time & demand surge simulation plus 4 standardized stress-test scenarios. |

### Alerting & Audit
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/alerts/generate` | Generates severity-tiered, deduplicated alerts with SMS/Email/Webhook previews; optionally logs to audit file via `dispatch_channel`. |
| `GET` | `/alerts/history` | Retrieves latest dispatched alert audit trail records. |
