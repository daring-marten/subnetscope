# SubnetScope

**Bittensor subnet health monitoring, a Yuma-consensus incentive simulator, and consensus-anomaly alerts — in one dependency-free Python tool.**

SubnetScope is a developer tool for Bittensor subnet owners, validators and researchers. It answers three questions that existing explorers don't:

1. **What is my subnet's health right now?** — live chain status, the full subnet registry, and per-subnet hyperparameters (tempo, kappa, bonds moving average) read directly from Subtensor storage via a public RPC endpoint. No API key.
2. **What happens if I change a hyperparameter?** — a faithful local re-implementation of the Yuma Consensus epoch math (stake-weighted median clipping at κ, bonds, incentive/dividend split) that replays epochs on a metagraph snapshot, so owners can stress-test parameter changes *before* touching the chain — including a **cabal-capture analysis**: how much emission a colluding minority of validators can steal under a given parameter set.
3. **Is anything anomalous?** — detectors for weight copying (a validator mirroring another's scores), sudden rank/incentive shifts, validator downtime, and extreme incentive concentration, run over metagraph snapshot history with evidence attached to every alert.

Built for the **2026 Bittensor Global Hackathon, Track 2 (Developer Tools & Infrastructure)**.

![Dashboard](docs/screenshots/dashboard.png)

## Quick start

Requires Python 3.10+. **No third-party dependencies** — standard library only.

```bash
git clone https://github.com/daring-marten/subnetscope.git
cd subnetscope

# Live chain status (keyless public RPC)
python3 -m subnetscope status

# Subnet registry (keyless)
python3 -m subnetscope subnets --limit 10

# Live hyperparameters of subnet 1, read from chain storage
python3 -m subnetscope watch 1

# Run the Yuma simulator on the bundled sample snapshot
python3 -m subnetscope simulate --epochs 20

# Stress-test kappa, and measure cabal capture
python3 -m subnetscope simulate --sweep kappa --sweep-values 0.3,0.5,0.7,0.9
python3 -m subnetscope simulate --cabal-validators 6,7 --cabal-miners 10,11

# Anomaly detection over snapshot history
python3 -m subnetscope anomalies

# Dashboard (http://127.0.0.1:8787/)
python3 -m subnetscope serve
```

Run the tests (stdlib only, or under pytest if you have it):

```bash
python3 run_tests.py
# or: python3 -m pytest tests/ -q
```

## Data sources & honesty policy

Every payload in the CLI and dashboard carries a `source` label:

| Source | What | Key needed |
|---|---|---|
| `live-rpc` | Block height, node health, subnet count, per-subnet Tempo/Kappa/BondsMovingAverage from Subtensor storage via the public OnFinality endpoint (`state_getStorage` with locally built storage keys) | none |
| `live-metagraphed` | Subnet registry + health probes from [api.metagraph.sh](https://api.metagraph.sh) | none |
| `sample` | Bundled synthetic metagraph snapshots (seeded, generated locally) used for simulator/anomaly demos and tests | — |
| taostats (optional) | Full live metagraph fetch when `TAOSTATS_API_KEY` is set (free tier) | free key |

**Sample data is always labeled `sample`** — in snapshot files, CLI output, API payloads and the dashboard UI. It is never presented as live chain state. The sample generator (`subnetscope/sampledata.py`) builds a realistic subnet (Zipf miner quality, whale validators) with three planted anomalies — a weight-copying pair, a silent validator, an incentive jumper — which the detectors are tested against.

## The Yuma simulator

`subnetscope/yuma.py` re-implements the Subtensor epoch math following the [Bittensor consensus spec](https://www.bittensor.com/docs/internals/consensus):

1. Normalize each validator's weight row.
2. `prerank_j = Σ_i S_i·W_ij`.
3. `consensus_j` = maximum weight supported by ≥ κ of total stake (stake-weighted median; κ ≈ 0.5 on-chain, stored as 32767/65535).
4. Clip: `W'_ij = min(W_ij, kappa_high · consensus_j)`.
5. `rank_j = Σ_i S_i·W'_ij`, `trust_j = rank_j / prerank_j`.
6. Bonds move toward clipped weights with moving average α (`bonds_moving_average`); clipped validators are penalized by β (`bonds_penalty`).
7. `incentive_j ∝ Σ_i S_i·B_ij` pays miners; `dividends_i ∝ Σ_j B_ij·incentive_j` pays validators.
8. Epoch emission splits by `miner_emission_ratio` (the 18% subnet-owner cut is applied at presentation).

Correctness is pinned by hand-computed known-answer vectors in `tests/test_yuma.py`, plus property tests: emission conservation, and the core Yuma guarantee — a cabal with minority stake (< κ) cannot capture meaningful emission, while a majority cabal can (it *is* the consensus).

### Cabal-capture analysis

```bash
python3 -m subnetscope simulate --cabal-validators 6,7 --cabal-miners 10,11
# cabal stake share: 2.3%  honest share: 41.7%  cabal share: 42.6%  capture premium: +0.9%
```

The **capture premium** is the extra emission share cabal miners earn when cabal validators vote selfishly, versus everyone voting honestly. Subnet owners can sweep κ/β and pick parameters that keep the premium near zero for plausible cabal sizes.

## Anomaly detectors

`subnetscope/anomalies.py`:

- **Weight copying** — pairwise Pearson correlation + exact-match ratio between validator weight vectors (thresholds configurable).
- **Rank shifts** — incentive-share deltas between consecutive snapshots.
- **Validator downtime** — stale `last_update` (in tempos), missing weights, byte-identical frozen weight vectors.
- **Concentration** — incentive Gini above threshold, with the top miner identified.

Every alert includes the evidence numbers (correlation, deltas, block ages) so a human can judge it.

## Dashboard

`python3 -m subnetscope serve` starts a local dashboard (stdlib `http.server`, no build step, works offline):

- live chain status strip + subnet registry with filter,
- per-subnet live hyperparameters (click a registry row),
- interactive simulator: sliders for κ / kappa_high / α / β / epochs, cabal controls, emission bar chart, per-epoch trajectory chart, kappa sweep table,
- anomaly feed and sample metagraph table.

![Simulator](docs/screenshots/simulator.png)
![Anomalies](docs/screenshots/anomalies.png)

## Project layout

```
subnetscope/
├── subnetscope/
│   ├── yuma.py        # Yuma consensus simulator core
│   ├── anomalies.py   # consensus-anomaly detectors
│   ├── chain.py       # Subtensor RPC + metagraphed + taostats clients, xxhash, storage keys
│   ├── snapshot.py    # metagraph snapshot model (JSON)
│   ├── sampledata.py  # seeded SAMPLE snapshot generator (labeled)
│   ├── cli.py         # command-line interface
│   └── server.py      # dashboard HTTP server + JSON API
├── dashboard/index.html
├── data/sample_history.json
├── tests/             # 34 tests: known-answer vectors, properties, detectors, CLI
└── run_tests.py       # stdlib test runner
```

## Roadmap

- Full live metagraph ingestion via `subnetInfo_getMetagraph` SCALE decoding (currently: live hyperparameters + registry; metagraph-level simulation runs on snapshots, importable as JSON).
- Snapshot archiver (`watch --record`) for long-horizon anomaly history on real subnets.
- Hosted alert tier (webhooks on weight-copying / downtime) as the go-to-market path; the open-source CLI stays free.

## License

MIT — see [LICENSE](LICENSE).
