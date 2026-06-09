import torch

from src.data.data_utils import build_surface_code_circuit
from src.eval.eval_neural import checkpoint_threshold, load_gnn
from src.models.edge_feature_gnn import EdgeFeatureGNN
from src.train.train_gnn import build_graph_for_config, forward_model


def test_eval_loader_supports_edge_feature_gnn():
    cfg = {
        "model": "edge_feature_gnn",
        "graph_type": "dem_plus_radius",
        "graph_radius": 0.6,
        "add_self_loops": True,
        "hidden_dim": 16,
        "num_layers": 2,
        "dropout": 0.0,
        "use_active_pooling": True,
    }
    circuit = build_surface_code_circuit(distance=3, rounds=1, p=0.001, basis="z")
    graph = build_graph_for_config(circuit, cfg)
    model = EdgeFeatureGNN(
        node_feature_dim=1 + graph.static_node_features.shape[1],
        edge_feature_dim=graph.edge_attr.shape[1],
        hidden_dim=16,
        num_layers=2,
        dropout=0.0,
        use_active_pooling=True,
    )
    payload = {"config": cfg, "model_state_dict": model.state_dict()}

    loaded, use_edge_features = load_gnn(payload, graph, torch.device("cpu"))
    logits = forward_model(
        loaded,
        torch.zeros((3, circuit.num_detectors), dtype=torch.float32),
        graph,
        torch.device("cpu"),
        use_edge_features,
    )

    assert use_edge_features
    assert logits.shape == (3,)


def test_checkpoint_threshold_prefers_cli_then_round_metadata():
    payload = {
        "calibrated_threshold": 0.4,
        "calibrated_threshold_by_round": {"1": 0.25, "5": 0.35},
    }

    assert checkpoint_threshold(payload, 1, None) == 0.25
    assert checkpoint_threshold(payload, 9, None) == 0.4
    assert checkpoint_threshold(payload, 1, 0.5) == 0.5
