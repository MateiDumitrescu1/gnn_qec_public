# DEM-Informed GNN Decoder Experiments

Work-in-progress code for graph-neural-network decoders for rotated surface-code
memory experiments. The current benchmark uses Stim-generated
`surface_code:rotated_memory_z` circuits at distance `d = 3`, physical error
probability `p = 0.001`, and rounds `[1, 5, 9, 13, 17]`.

The main model is an edge-feature GNN whose graph combines detector-error-model
(DEM) fault adjacency with local radius edges. It is compared against PyMatching
and a paper-style LSTM neural decoder inspired by "Neural network decoder for
near-term surface-code experiments".

This public repository is an active research snapshot, not a polished release. The
headline numbers below are from the current working draft and should be treated
as single-run validation results from this codebase's Stim pipeline, not as a
multi-seed independent benchmark.

## Headline Results

On the 2M-sample mixed-round `d = 3`, `p = 0.001` benchmark, the best current
configuration is:

- Graph: DEM+radius detector graph.
- Readout: active-defect pooling over fired detectors.
- Loss: focal BCE with `gamma = 2`.
- Config: `configs/gnn_dem_plus_radius_active_focal2_d3_2m_5rounds.yaml`.

The working draft reports:

| Decoder / configuration | Default-threshold `p_L` | Relative to PyMatching |
| --- | ---: | ---: |
| Paper-style LSTM | 0.00284 | 32.6% worse |
| PyMatching reference | 0.002142 | baseline |
| Radius GNN | 0.00220 | 2.7% worse |
| DEM-only GNN | 0.00244 | 13.9% worse |
| DEM+radius GNN | 0.00200 | 6.6% better |
| DEM+radius + active pooling + focal `gamma = 2` | 0.001745 | 18.5% better |

The main scientific takeaway is the ablation, not just the best number:
DEM-only edges underperform the radius-only graph, while DEM+radius improves on
both. In this setting, detector-error-model structure and local geometric
locality appear complementary.

Important caveats:

- Results are currently single-run validation numbers.
- Confidence intervals, multiple seeds, and an independent held-out evaluation
  pass are still TODOs.
- Everything here is for `d = 3`, `p = 0.001`; distance scaling and physical
  error-rate sweeps are future work.
- The GNN is not model-free: it uses DEM structure, similar in spirit to the
  physical fault information used by matching decoders.

## Repository Structure

- `configs/` contains version-controlled experiment configurations.
- `scripts/` contains smoke checks, graph inspection, and visualization helpers.
- `src/` contains data generation, graph construction, models, training,
  evaluation, metrics, and artifact utilities.
- `tests/` contains lightweight regression tests.

Generated datasets, checkpoints, logs, and aggregate result CSVs are intentionally
not committed. Running the commands below will create local `data/` and
`results/` directories.

## Quick Start

Use a virtual environment if possible:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run a basic smoke check:

```bash
python scripts/smoke_test_stim.py
pytest
```

Generate a small local dataset for development:

```bash
python -m src.data.generate_stim_data \
  --distance 3 \
  --p 0.001 \
  --rounds 1 5 9 13 17 \
  --shots-per-round 10000 \
  --out-dir data/processed/d3_50k_5rounds
```

Evaluate PyMatching on that generated dataset:

```bash
python -m src.eval.eval_pymatching_data \
  --data-dir data/processed/d3_50k_5rounds
```

Train a small GNN config:

```bash
python -m src.train.train_gnn \
  --config configs/gnn_dem_plus_radius_active_d3_smoke.yaml
```

Training and evaluation commands write run artifacts under
`results/runs/{run_id}/`.

## Reproducing The Headline 2M Run

The headline config expects 400k shots for each of five round counts, for 2M
total generated samples:

```bash
python -m src.data.generate_stim_data \
  --distance 3 \
  --p 0.001 \
  --rounds 1 5 9 13 17 \
  --shots-per-round 400000 \
  --out-dir data/processed/d3_2m_5rounds
```

Run the PyMatching reference on the same generated data:

```bash
python -m src.eval.eval_pymatching_data \
  --data-dir data/processed/d3_2m_5rounds
```

Train the best current GNN configuration:

```bash
python -m src.train.train_gnn \
  --config configs/gnn_dem_plus_radius_active_focal2_d3_2m_5rounds.yaml
```

After training, choose the relevant checkpoint from the new run directory, for
example `results/runs/<run_id>/checkpoints/best_p_L.pt`, and evaluate it on
fresh Stim samples:

```bash
python -m src.eval.eval_neural \
  --model edge_feature_gnn \
  --checkpoint results/runs/<run_id>/checkpoints/best_p_L.pt \
  --distance 3 \
  --p 0.001 \
  --rounds 1 5 9 13 17 \
  --shots 100000
```

For lower-variance estimates, increase `--shots`. GPU training is strongly
recommended for the 2M configuration; the smoke config is intended for quick CPU
or laptop checks.

## Metric Notes

The main metric is logical failure probability, `p_L`: the fraction of shots on
which the decoder's predicted logical observable disagrees with Stim's sampled
observable bit. Accuracy is misleading for this task because logical failures are
rare.

Use `p_L(r)` for logical failure probability after `r` QEC rounds. Only call a
fitted quantity `epsilon_L` after fitting logical fidelity decay across enough
round counts.
