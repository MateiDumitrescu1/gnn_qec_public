import torch

from src.data.data_utils import build_surface_code_circuit
from src.data.graph_builder import EDGE_FEATURE_NAMES, build_dem_graph, build_detector_graph
from src.models.edge_feature_gnn import EdgeFeatureGNN, EdgeMessageLayer


def test_radius_graph_has_contract_fields():
    circuit = build_surface_code_circuit(distance=3, rounds=1, p=0.001, basis="z")
    graph = build_detector_graph(circuit, radius=0.6, print_stats=False)

    assert graph.static_node_features.shape[0] == circuit.num_detectors
    assert graph.edge_attr.shape[0] == graph.edge_index.shape[1]
    assert graph.edge_attr.shape[1] == len(EDGE_FEATURE_NAMES)
    assert graph.detector_mask.all()
    assert not graph.boundary_mask.any()
    assert graph.stats["graph_type"] == "radius"


def test_dem_graph_adds_boundary_nodes_and_attrs():
    circuit = build_surface_code_circuit(distance=3, rounds=5, p=0.001, basis="z")
    graph = build_dem_graph(circuit, include_radius=False, print_stats=False)

    assert graph.static_node_features.shape[0] == circuit.num_detectors + 2
    assert graph.coords.shape == (circuit.num_detectors + 2, 3)
    assert graph.detector_mask.sum().item() == circuit.num_detectors
    assert graph.boundary_mask.sum().item() == 2
    assert graph.edge_attr.shape == (graph.edge_index.shape[1], len(EDGE_FEATURE_NAMES))
    assert graph.stats["num_dem_edges"] > 0
    assert graph.stats["num_boundary_edges"] > 0
    assert graph.stats["num_logical_errors"] > 0


def test_edge_feature_gnn_forward_shape():
    circuit = build_surface_code_circuit(distance=3, rounds=1, p=0.001, basis="z")
    graph = build_dem_graph(circuit, include_radius=True, radius=0.6, print_stats=False)
    model = EdgeFeatureGNN(
        node_feature_dim=1 + graph.static_node_features.shape[1],
        edge_feature_dim=graph.edge_attr.shape[1],
        hidden_dim=16,
        num_layers=2,
        dropout=0.0,
    )
    detector_bits = torch.zeros((4, circuit.num_detectors), dtype=torch.float32)

    logits = model(
        detector_bits,
        graph.static_node_features,
        graph.edge_index,
        graph.edge_attr,
        graph.final_node_mask,
        graph.detector_mask,
        graph.boundary_mask,
    )

    assert logits.shape == (4,)


def test_edge_feature_gnn_active_pooling_forward_shape():
    circuit = build_surface_code_circuit(distance=3, rounds=1, p=0.001, basis="z")
    graph = build_dem_graph(circuit, include_radius=True, radius=0.6, print_stats=False)
    model = EdgeFeatureGNN(
        node_feature_dim=1 + graph.static_node_features.shape[1],
        edge_feature_dim=graph.edge_attr.shape[1],
        hidden_dim=16,
        num_layers=2,
        dropout=0.0,
        use_active_pooling=True,
    )
    detector_bits = torch.zeros((4, circuit.num_detectors), dtype=torch.float32)
    detector_bits[0, 0] = 1.0
    detector_bits[1, -1] = 1.0

    logits = model(
        detector_bits,
        graph.static_node_features,
        graph.edge_index,
        graph.edge_attr,
        graph.final_node_mask,
        graph.detector_mask,
        graph.boundary_mask,
    )

    assert logits.shape == (4,)


def test_edge_feature_gnn_aggregation_variants_forward_shape():
    circuit = build_surface_code_circuit(distance=3, rounds=1, p=0.001, basis="z")
    graph = build_dem_graph(circuit, include_radius=True, radius=0.6, print_stats=False)
    detector_bits = torch.zeros((4, circuit.num_detectors), dtype=torch.float32)

    for aggregation in ("mean", "dem_weighted_mean", "learned_gate"):
        model = EdgeFeatureGNN(
            node_feature_dim=1 + graph.static_node_features.shape[1],
            edge_feature_dim=graph.edge_attr.shape[1],
            hidden_dim=16,
            num_layers=2,
            dropout=0.0,
            use_active_pooling=True,
            aggregation=aggregation,
        )
        logits = model(
            detector_bits,
            graph.static_node_features,
            graph.edge_index,
            graph.edge_attr,
            graph.final_node_mask,
            graph.detector_mask,
            graph.boundary_mask,
        )

        assert logits.shape == (4,)


def test_edge_message_layer_rejects_unknown_aggregation():
    try:
        EdgeMessageLayer(hidden_dim=16, edge_dim=len(EDGE_FEATURE_NAMES), aggregation="bad")
    except ValueError as exc:
        assert "Unknown aggregation" in str(exc)
    else:
        raise AssertionError("Expected unknown aggregation to fail")
