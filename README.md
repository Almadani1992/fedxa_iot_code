# FedXA: exporter-agnostic federated intrusion detection for IoT networks

Code and logged results for the paper

> A. M. Al-madani, X. Ying. *FedXA: Exporter-Agnostic Federated Intrusion Detection for IoT Networks with Heterogeneous Flow Exporters.* Submitted to the Journal of Network and Computer Applications, 2026.

IoT sites summarise their traffic with different flow exporters (nProbe NetFlow, CICFlowMeter, Zeek, Argus).
FedXA turns every exported column into one token: an embedding of a structured descriptor of what the column
measures (quantity, direction, statistic, unit) and of its name words, added to a fixed, unit-aware encoding of
its value. A permutation-invariant Transformer reads the variable-size token set, so sites with any exporter
train one model by federated averaging, and a new site joins by parsing its column names.

## Repository layout

| Path | Content |
|---|---|
| `code/descriptors.py` | Column-name parser: maps any exporter column to (quantity, direction, statistic, unit, name words) |
| `code/fedxa.py` | Tokeniser, set Transformer, FedAvg training, baselines (local, canonical schema, descriptor-only, name-only, anonymous tokens, scratch) |
| `code/run_fedxa.py` | Experiment runner (federated, leave-one-site-out onboarding, differential privacy); one JSON line per run |
| `code/prep_sites.py` | Builds one site file per (traffic source, exporter) from the public releases |
| `code/align_clocks.py` | Estimates clock offsets so time-block splits put the same traffic in the same split for every exporter |
| `code/explain_fedxa.py` | Concept-level attributions and their agreement across exporters, deletion test |
| `code/analyze_fedxa.py` | Summary statistics of a results file |
| `code/inspect_raw.py`, `code/fetch_public.py` | Inspection and download helpers for the raw releases |
| `results/main.jsonl` | Every run reported in the paper (1,722 runs: federated, onboarding, ablation, DP) |
| `results/dpdev.jsonl` | Development runs used to choose the DP settings |
| `results/explain_explfed_s*.json` | Explanation results, three seeds |
| `sites_meta/*.json` | Per-site metadata: source files, columns, family counts, clock offsets |
| `paper/make_results.py` | Builds every table, figure and number of the paper from `results/` |

## Data

The seven-site testbed is built from public releases; the raw files are not redistributed here.

* NetFlow-v3 (nProbe) and CICFlowMeter versions of ToN-IoT, BoT-IoT and UNSW-NB15 - University of Queensland NIDS datasets
* ToN-IoT Zeek network logs and UNSW-NB15 Argus CSV files - UNSW Canberra Cyber

Place the downloaded archives under `data/raw/` (see `sites_meta/*.json` for the exact file names).

## Reproduce

```bash
pip install -r requirements.txt
# 1) build the sites (one call per source/exporter, see the usage text in prep_sites.py)
python code/prep_sites.py --source toniot --exporter netflow --out data/sites --inputs "data/raw/uq/<zip>::NF-ToN-IoT-v3.csv" --cap 30000
python code/align_clocks.py data/sites
# 2) run the experiments (example: federated training on all seven sites, 5 seeds)
python code/run_fedxa.py --sites toniot_netflow toniot_cicflowmeter toniot_zeek botiot_netflow botiot_cicflowmeter unsw_netflow unsw_argus \
       --methods fedxa local canon_tf --seeds 0 1 2 3 4 --setting fed --tag main_fed_full
# 3) rebuild the tables and figures from the logged runs
python paper/make_results.py
```

Everything runs on a CPU. Every number in the paper is computed by `paper/make_results.py` from the JSON lines in `results/`.

## License

MIT, see `LICENSE`.
