'use strict';

const express = require('express');
const grpc = require('@grpc/grpc-js');
const { connect, hash, signers } = require('@hyperledger/fabric-gateway');
const crypto = require('node:crypto');
const fs = require('node:fs/promises');
const path = require('node:path');
const { TextDecoder } = require('node:util');

const app = express();
app.use(express.json());
app.use(express.static(__dirname));

// Fabric connection config
const CHANNEL     = 'mychannel';
const CHAINCODE   = 'aviation';
const MSP_ID      = 'Org1MSP';
const PEER        = 'localhost:7051';
const PEER_ALIAS  = 'peer0.org1.example.com';

const CRYPTO_BASE = path.resolve(__dirname, '..', 'test-network', 'organizations',
                                 'peerOrganizations', 'org1.example.com');
const KEY_DIR     = path.join(CRYPTO_BASE, 'users', 'Admin@org1.example.com', 'msp', 'keystore');
const CERT_DIR    = path.join(CRYPTO_BASE, 'users', 'Admin@org1.example.com', 'msp', 'signcerts');
const TLS_CERT    = path.join(CRYPTO_BASE, 'peers', 'peer0.org1.example.com', 'tls', 'ca.crt');

const utf8 = new TextDecoder();

async function firstFile(dir) {
    const files = await fs.readdir(dir);
    if (!files.length) throw new Error(`No files in ${dir}`);
    return path.join(dir, files[0]);
}

async function buildGateway() {
    const tlsRoot = await fs.readFile(TLS_CERT);
    const client  = new grpc.Client(PEER, grpc.credentials.createSsl(tlsRoot), {
        'grpc.ssl_target_name_override': PEER_ALIAS,
    });

    const certPath = await firstFile(CERT_DIR);
    const keyPath  = await firstFile(KEY_DIR);
    const credentials  = await fs.readFile(certPath);
    const privateKeyPem = await fs.readFile(keyPath);
    const privateKey   = crypto.createPrivateKey(privateKeyPem);

    return connect({
        client,
        identity: { mspId: MSP_ID, credentials },
        signer: signers.newPrivateKeySigner(privateKey),
        hash: hash.sha256,
        evaluateOptions:     () => ({ deadline: Date.now() + 5000 }),
        endorseOptions:      () => ({ deadline: Date.now() + 15000 }),
        submitOptions:       () => ({ deadline: Date.now() + 5000 }),
        commitStatusOptions: () => ({ deadline: Date.now() + 60000 }),
    });
}

let gateway, contract;

// POST /api/register  { partID, manufacturer }
app.post('/api/register', async (req, res) => {
    const { partID, manufacturer } = req.body;
    if (!partID || !manufacturer)
        return res.status(400).json({ error: 'partID and manufacturer are required' });
    try {
        await contract.submitTransaction('registerPart', partID, manufacturer);
        res.json({ success: true, message: `Part ${partID} registered on ledger` });
    } catch (e) {
        res.status(500).json({ error: e.message });
    }
});

// POST /api/maintenance  { partID, eventType, description }
app.post('/api/maintenance', async (req, res) => {
    const { partID, eventType, description } = req.body;
    if (!partID || !eventType || !description)
        return res.status(400).json({ error: 'partID, eventType, and description are required' });
    try {
        await contract.submitTransaction('logMaintenance', partID, eventType, description);
        res.json({ success: true, message: `Maintenance logged for ${partID}` });
    } catch (e) {
        res.status(500).json({ error: e.message });
    }
});

// GET /api/history/:partID
app.get('/api/history/:partID', async (req, res) => {
    try {
        const bytes = await contract.evaluateTransaction('getPartHistory', req.params.partID);
        res.json(JSON.parse(utf8.decode(bytes)));
    } catch (e) {
        res.status(500).json({ error: e.message });
    }
});

async function main() {
    console.log('Connecting to Fabric network...');
    gateway = await buildGateway();
    const network = gateway.getNetwork(CHANNEL);
    contract = network.getContract(CHAINCODE);
    console.log('Connected.');

    app.listen(3000, () => console.log('Server running at http://localhost:3000'));
}

main().catch(err => { console.error(err); process.exit(1); });
