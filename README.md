# Aviation Blockchain – PBL Project

## Overview
This project implements a permissioned blockchain prototype using Hyperledger Fabric to manage aircraft maintenance records and parts traceability.

The system ensures:
- Tamper-proof maintenance logs
- Immutable part history
- Transparent lifecycle tracking

## Implemented Modules

1. Blockchain Network Setup (Hyperledger Fabric Test Network)
2. Smart Contract (Node.js Chaincode)
3. Chaincode Lifecycle Execution
4. Aircraft Part Registration
5. Maintenance Event Logging
6. Ledger Query for Full History

## Smart Contract Functions

- registerPart(partID, manufacturer)
- logMaintenance(partID, eventType, description)
- getPartHistory(partID)

## Technology Stack

- Hyperledger Fabric
- Node.js
- Docker
- GitHub

## Project Structure

fabric-samples/
 └── chaincode/
      └── aviation/
           ├── index.js
           ├── package.json
           └── lib/aviation.js

## Status

Prototype implementation complete.
