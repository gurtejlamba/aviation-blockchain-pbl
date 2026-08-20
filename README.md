# Aviation Blockchain – Maintenance, Traceability & Predictive Maintenance

A permissioned blockchain prototype built with **Hyperledger Fabric**, extended with an **ML predictive-maintenance layer** (NASA C-MAPSS FD001, GRU) to predict turbofan engine Remaining Useful Life (RUL) and surface risk alerts before submitting maintenance transactions to the ledger.

---

## Overview

Aircraft maintenance records are safety-critical and must be immutable, auditable, and accessible across organizations. This project demonstrates how a permissioned blockchain can replace fragile paper trails and siloed databases — and how an ML model can make those records proactive rather than reactive.

**Key guarantees:**
- Tamper-proof maintenance logs anchored to the blockchain
- Immutable part history from registration through retirement
- Transparent lifecycle tracking across Org1MSP and Org2MSP
- ML-predicted RUL surfaced before a `logPredictiveMaintenance` transaction is submitted

---

## Features

### Blockchain Layer
- Register aircraft parts with manufacturer metadata
- Log maintenance events (inspections, repairs, replacements) with blockchain timestamps
- Query full part history from the ledger
- Web dashboard for interacting with the chain without a CLI

### ML Predictive Maintenance Layer
- **ARIMA baseline** — univariate RUL prediction on the most degradation-sensitive sensor (selected by correlation), mapped to RUL via linear regression
- **SARIMA** — seasonality-tested; skipped for FD001 (single operating condition, no periodic structure)
- **GRU model** — two-layer recurrent network over 30-cycle sliding windows of 18 sensor + operating features; MAE = 11.4 cycles, R² = 0.86 on 100 test engines
- `predict_rul(sensor_window) → dict` inference function ready for Node.js backend bridge
- Monte-Carlo dropout uncertainty estimation at inference time

---

## Tech Stack

| Layer | Technology |
|---|---|
| Blockchain | Hyperledger Fabric (Test Network) |
| Smart Contract | Node.js (fabric-contract-api) |
| Backend / API | Node.js + Express |
| Frontend | HTML/CSS/JS (single-page dashboard) |
| Transport | gRPC (Fabric Gateway) |
| Infrastructure | Docker + Docker Compose |
| ML Framework | PyTorch 2.x |
| ML Libraries | pandas, numpy, scikit-learn, statsmodels |
| Dataset | NASA C-MAPSS FD001 (turbofan degradation) |

---

## ML Model Results

Evaluated on the standard FD001 protocol: **one prediction per test engine** at its trajectory cut point (100 predictions total), compared against ground-truth RUL from `RUL_FD001.txt`.

| Model | MAE (cycles) | RMSE (cycles) | R² |
|---|---|---|---|
| ARIMA | 20.4 | 24.6 | 0.62 |
| SARIMA | — | — | — (skipped) |
| **GRU** | **11.4** | **15.0** | **0.86** |

SARIMA was omitted: ACF of the differenced sensor series across all 100 training engines showed no significant periodic structure at any lag 5–50. FD001 operates under a single fixed operating condition with one fault mode, so forcing a seasonal order would add parameters without signal justification.

---

## Smart Contract API

Defined in `fabric-samples/chaincode/aviation/lib/aviation.js`:

| Function | Parameters | Description |
|---|---|---|
| `registerPart` | `partID`, `manufacturer` | Registers a new part on the ledger |
| `logMaintenance` | `partID`, `eventType`, `description` | Appends a timestamped maintenance event |
| `getPartHistory` | `partID` | Returns the full on-chain record for a part |

---

## ML Inference API

Defined in `ml/inference.py`:

```python
from ml.inference import predict_rul

result = predict_rul(sensor_window)   # shape (30, 18) — raw sensor values
# Returns:
# {
#   "predicted_rul":  int,    # cycles remaining, clipped to [0, 125]
#   "failure_risk":   float,  # 0.0 (healthy) → 1.0 (imminent failure)
#   "confidence":     float,  # MC-dropout uncertainty proxy
#   "model":          "GRU",
#   "timestamp":      str     # ISO-8601 UTC
# }
```

Column order for `sensor_window`: `op1, op2, op3, sensor_2, sensor_3, sensor_4, sensor_6, sensor_7, sensor_8, sensor_9, sensor_11, sensor_12, sensor_13, sensor_14, sensor_15, sensor_17, sensor_20, sensor_21`

For Node.js bridge (stdin/stdout JSON):
```bash
echo '{"sensor_window": [[...],...]}' | python3 -m ml.inference
```

---

## Project Structure

```
pbl-blockchain/
├── index.html                          # Standalone demo UI (blockchain + ML views)
├── data/
│   ├── FD001_train_clean.csv           # 20,631 rows, 100 training engines
│   ├── FD001_test_clean.csv            # 13,096 rows, 100 test engines
│   └── FD001_manifest.txt              # Cleaning steps and column documentation
├── ml/
│   ├── train.py                        # Entry point: python -m ml.train
│   ├── inference.py                    # predict_rul() — Node.js bridge endpoint
│   ├── config.py                       # Hyperparameters and paths
│   ├── data_loader.py                  # Global scaler + sliding-window builder
│   ├── arima_model.py                  # ARIMA baseline
│   ├── sarima_model.py                 # SARIMA with seasonal check
│   ├── gru_model.py                    # GRUNet definition + training loop
│   ├── evaluate.py                     # MAE / RMSE / R²
│   ├── requirements.txt
│   ├── models/
│   │   ├── gru_rul_model.pt            # Trained GRU weights (PyTorch)
│   │   └── scaler.pkl                  # Fitted global StandardScaler
│   └── results/
│       ├── model_comparison.csv        # ARIMA vs SARIMA vs GRU metrics
│       └── predicted_vs_true_rul.png   # Scatter plot for report
└── fabric-samples/
    ├── test-network/                   # Hyperledger Fabric test network
    ├── chaincode/
    │   └── aviation/
    │       ├── index.js
    │       ├── package.json
    │       ├── Dockerfile              # CCaaS container
    │       └── lib/
    │           └── aviation.js         # Smart contract logic
    └── web/
        ├── server.js                   # Express API + Fabric Gateway connection
        ├── index.html                  # Web dashboard
        └── package.json
```

---

## Running Locally

### Prerequisites

- Docker Desktop
- Node.js v18+
- Python 3.11+
- Hyperledger Fabric binaries (`curl -sSL https://bit.ly/2ysbOFE | bash -s`)

### 1. Start the Fabric Test Network

```bash
cd fabric-samples/test-network
./network.sh up createChannel -c mychannel -ca
```

### 2. Deploy the Chaincode

```bash
./network.sh deployCC -ccn aviation -ccp ../chaincode/aviation -ccl javascript
```

### 3. Start the Web Server

```bash
cd ../web
npm install
node server.js
```

Open `http://localhost:3000` in your browser.

### 4. Install ML Dependencies and Train

```bash
pip install -r ml/requirements.txt
python -m ml.train
```

Training takes ~2 minutes on CPU. Outputs:
- `ml/models/gru_rul_model.pt` — trained GRU weights
- `ml/models/scaler.pkl` — global StandardScaler
- `ml/results/model_comparison.csv` — metrics table
- `ml/results/predicted_vs_true_rul.png` — scatter plot

---

## Web Dashboard

### Blockchain views
- **Dashboard** — network status, parts tracked, maintenance events, active ML model
- **Add Maintenance Record** — submit a simulated blockchain transaction
- **Traceability** — search part history by ID

### ML / AI views
- **ML Model Overview** — model comparison table, GRU architecture, dataset specs, SARIMA rationale
- **RUL Predictor** — simulated `predict_rul()` output with failure risk bar, risk classification (Low / Moderate / High), recommended blockchain action, and session prediction log

---

## Hosting

Hyperledger Fabric requires Docker with multiple containers (peers, orderers, CAs) and a minimum of 4 GB RAM. A dedicated VM is required — container-as-a-service platforms are not supported.

The static frontend (`index.html`) can be served independently via any static hosting provider.

---

## Status

Blockchain layer complete. ML predictive-maintenance layer complete (ARIMA + GRU trained, inference function ready for Node.js integration). Node.js ↔ Python bridge not yet wired.
