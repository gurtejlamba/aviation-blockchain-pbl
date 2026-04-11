# Aviation Blockchain – Maintenance & Parts Traceability

A permissioned blockchain prototype built with **Hyperledger Fabric** to manage aircraft maintenance records and parts lifecycle. Designed as a tamper-proof, auditable system for aviation compliance.

---

## Overview

Aircraft maintenance records are safety-critical and must be immutable, auditable, and accessible across organizations. This project demonstrates how a permissioned blockchain can replace fragile paper trails and siloed databases.

**Key guarantees:**
- Tamper-proof maintenance logs anchored to the blockchain
- Immutable part history from registration through retirement
- Transparent lifecycle tracking across organizations

---

## Features

- Register aircraft parts with manufacturer metadata
- Log maintenance events (inspections, repairs, replacements) with blockchain timestamps
- Query full part history from the ledger
- Web dashboard for interacting with the chain without a CLI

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

---

## Smart Contract API

Defined in `fabric-samples/chaincode/aviation/lib/aviation.js`:

| Function | Parameters | Description |
|---|---|---|
| `registerPart` | `partID`, `manufacturer` | Registers a new part on the ledger |
| `logMaintenance` | `partID`, `eventType`, `description` | Appends a timestamped maintenance event |
| `getPartHistory` | `partID` | Returns the full record for a part |

---

## Project Structure

```
pbl-blockchain/
├── index.html                          # Standalone demo UI
└── fabric-samples/
    ├── test-network/                   # Hyperledger Fabric test network
    ├── chaincode/
    │   └── aviation/
    │       ├── index.js                # Chaincode entry point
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

---

## Web Dashboard

The dashboard lets you interact with the blockchain directly from the browser:

- **Register Part** — add a new part by ID and manufacturer
- **Log Maintenance** — record an inspection or repair event
- **Get Part History** — retrieve the full on-chain record for any part

---

## Hosting

Hyperledger Fabric requires Docker with multiple containers (peers, orderers, CAs) and a minimum of 4 GB RAM. A dedicated VM is required — container-as-a-service platforms are not supported.

The static frontend (`index.html`) can be served independently via any static hosting provider.

---

## Status

Prototype implementation complete. Runs on a single-org Fabric test network.
