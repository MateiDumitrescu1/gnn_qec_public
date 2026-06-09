# Model Architectures

This folder contains the neural decoders used by the project. The main
submission path is the DEM-informed edge-feature GNN in `edge_feature_gnn.py`.
The older fixed graph GNN and LSTM are kept as baselines and regression checks.

## Files

- `paper_lstm.py`: paper-style two-layer LSTM decoder with an auxiliary head.
- `fixed_graph_gnn.py`: older radius-only fixed-topology GraphSAGE-style GNN.
- `edge_feature_gnn.py`: current DEM/radius edge-feature GNN used for the best
  2M result and follow-up architecture variants.
- `detector_mlp.py`: simple detector-vector MLP baseline.

## Most Important Knowledge

`EdgeFeatureGNN` is the main currently implemented GNN model class. It is the
neural network architecture, not the full experiment pipeline. It defines the
input projection, repeated message-passing layers, graph readout, active-defect
pooling, aggregation variant, and final prediction head.

The full GNN decoder is assembled from several pieces:

```text
Stim detector data + DEM/radius graph
  -> EdgeFeatureGNN model
  -> train_gnn.py training loop
  -> eval_neural.py / metrics.py evaluation
```

`EdgeFeatureGNN` does not generate data, build graphs, run training, or compute
PyMatching baselines. Those responsibilities live elsewhere:

- graph construction: `src/data/graph_builder.py`
- training loop: `src/train/train_gnn.py`
- evaluation: `src/eval/eval_neural.py`
- metrics: `src/eval/metrics.py`
- experiment choices: `configs/*.yaml`

`EdgeMessageLayer` is one message-passing block inside `EdgeFeatureGNN`. The
best model uses six of these blocks. Each block performs one round of graph
communication:

```text
for each edge src -> dst:
  message = MLP([h_src, edge_attr])

for each destination node:
  aggregate incoming messages
  combine with transformed self node
  apply ReLU, dropout, residual connection, and LayerNorm
```

So `EdgeFeatureGNN` is the whole model, while `EdgeMessageLayer` is the repeated
layer that updates node embeddings using neighboring nodes and edge features.
With six layers, information can propagate through six rounds of graph
neighborhoods.

The best completed model used `aggregation: mean`. That means messages are
edge-aware when they are created, but all incoming messages are averaged equally
at the destination node. The newer variants keep the same outer model but change
how incoming messages are weighted:

- `aggregation: mean`: original behavior and compatibility path.
- `aggregation: dem_weighted_mean`: gives DEM, high-probability, boundary, and
  logical-boundary edges more aggregation weight without adding parameters.
- `aggregation: learned_gate`: learns a scalar gate from `edge_attr` for each
  edge and uses it as the aggregation weight.

Old configs remain compatible because missing `aggregation` defaults to
`mean`. To recreate the previous model architecture, use `aggregation: mean`
with the same data, seed, graph type, active pooling, and loss settings.

## Current Best GNN

The current best completed 2M run used:

```yaml
model: edge_feature_gnn
graph_type: dem_plus_radius
hidden_dim: 128
num_layers: 6
dropout: 0.10
use_active_pooling: true
aggregation: mean
loss: focal_bce
focal_gamma: 2.0
```

The matching config is
`configs/gnn_dem_plus_radius_active_focal2_d3_2m_5rounds.yaml`.

`aggregation: mean` is the compatibility path. It preserves the original
message aggregation behavior from the best run: every incoming edge message is
averaged equally after the message MLP has seen the edge features.

## EdgeFeatureGNN Data Flow

For each shot and round-specific graph:

```text
detector_bits + static_node_features
  -> input linear layer
  -> N edge-aware message-passing layers
  -> graph readout pools
  -> MLP head
  -> one logical-observable logit
```

Node input is the runtime detector bit concatenated with static graph features:

```text
detector_bit
normalized_x, normalized_y, normalized_t
normalized_detector_index
is_final_layer
is_detector_node
is_boundary_node
boundary_type
```

Edges carry DEM/geometric features produced by `src/data/graph_builder.py`:

```text
dx, dy, dt
abs_dx, abs_dy, abs_dt
euclidean_distance
probability
dem_weight_norm
is_dem_edge
is_radius_edge
is_boundary_edge
is_logical_boundary_edge
is_self_loop
causes_observable
num_detectors_in_error_norm
num_mechanisms_norm
```

The message MLP consumes `[h_src, edge_attr]`, so all aggregation variants still
condition messages on the edge type, geometry, probability, and boundary flags.

## Aggregation Variants

`EdgeMessageLayer` supports three aggregation modes. Select them with the
`aggregation` config key.

### `mean`

Plain weighted-by-count mean:

```text
message_e = MLP([h_src, edge_attr])
agg_dst = sum(message_e) / num_incoming_edges
```

This is the original behavior and remains the default when `aggregation` is
missing from a config. Use it to reproduce the previous model architecture.

### `dem_weighted_mean`

Hand-coded DEM-aware weighted mean:

```text
message_e = MLP([h_src, edge_attr])
weight_e = 1
           + is_dem_edge * (0.5 + probability_norm)
           + 0.5 * is_boundary_edge
           + 0.5 * is_logical_boundary_edge
agg_dst = sum(weight_e * message_e) / sum(weight_e)
```

This tests whether DEM, high-probability, and boundary/logical-boundary edges
should contribute more strongly at aggregation time. It adds no trainable
parameters relative to `mean`.

Launch-ready config:

`configs/gnn_dem_plus_radius_active_focal2_d3_2m_5rounds_dem_weighted_mean.yaml`

### `learned_gate`

Trainable edge gate:

```text
message_e = MLP([h_src, edge_attr])
weight_e = sigmoid(GateMLP(edge_attr))
agg_dst = sum(weight_e * message_e) / sum(weight_e)
```

This lets the model learn which edge features should control message strength.
Unlike `dem_weighted_mean`, this variant adds parameters through `GateMLP`, so
its checkpoints are not architecture-compatible with `mean` checkpoints.

Launch-ready config:

`configs/gnn_dem_plus_radius_active_focal2_d3_2m_5rounds_learned_gate.yaml`

## Readout

All `EdgeFeatureGNN` variants use the same base readout:

```text
mean over detector nodes
mean over final-layer detector nodes
mean over boundary nodes
```

When `use_active_pooling: true`, the readout additionally includes:

```text
mean over active detector nodes
sum over active detector nodes
mean over active final-layer detector nodes
sum over active final-layer detector nodes
active_detector_fraction
active_final_detector_fraction
```

This is the readout used by the best 2M model. It helps avoid washing out sparse
detector defects by averaging over many inactive detector nodes.

## Compatibility Rules

- Existing configs without `aggregation` default to `mean`.
- `aggregation: mean` has no extra trainable parameters and is the old
  architecture path.
- `aggregation: dem_weighted_mean` changes aggregation math but adds no
  parameters.
- `aggregation: learned_gate` adds trainable gate parameters and therefore
  requires newly trained checkpoints.
- Evaluation reconstructs the model from checkpoint config, so checkpoints
  should keep the `aggregation` value in their saved config metadata.

## Recommended Experiment Order

On a GPU machine, compare variants on the same 2M mixed-round benchmark before
scaling:

```text
1. mean              # previous best architecture
2. dem_weighted_mean # deterministic DEM-aware aggregation
3. learned_gate      # learned aggregation weights
```

Promote only a clear 2M winner to 5M.
