import numpy as np

from src.data.data_utils import build_surface_code_circuit, detector_coordinates_array
from src.data.stim_dataset import make_detector_partition_from_coords, partition_detector_vector


def test_partition_assigns_every_detector_once():
    circuit = build_surface_code_circuit(distance=3, rounds=5, p=0.001, basis="z")
    coords = detector_coordinates_array(circuit)
    partition = make_detector_partition_from_coords(coords)
    assigned = np.concatenate([*partition.recurrent_layers, partition.final_ids])
    assert sorted(assigned.tolist()) == list(range(circuit.num_detectors))
    assert len(np.unique(assigned)) == circuit.num_detectors


def test_final_layer_is_max_time_only():
    circuit = build_surface_code_circuit(distance=3, rounds=9, p=0.001, basis="z")
    coords = detector_coordinates_array(circuit)
    partition = make_detector_partition_from_coords(coords)
    times = coords[:, 2]
    max_time = times.max()
    assert np.all(times[partition.final_ids] == max_time)
    for layer in partition.recurrent_layers:
        assert np.all(times[layer] < max_time)


def test_partition_reconstruction_preserves_detector_order():
    circuit = build_surface_code_circuit(distance=3, rounds=5, p=0.001, basis="z")
    coords = detector_coordinates_array(circuit)
    partition = make_detector_partition_from_coords(coords)
    detector = np.arange(circuit.num_detectors, dtype=np.float32)
    x_seq, x_final = partition_detector_vector(detector, partition)
    reconstructed = np.zeros_like(detector)
    for t, ids in enumerate(partition.recurrent_layers):
        reconstructed[ids] = x_seq[t, : len(ids)]
    reconstructed[partition.final_ids] = x_final
    np.testing.assert_array_equal(reconstructed, detector)


def test_coordinate_summaries_for_planned_rounds():
    for rounds in [1, 5, 9]:
        circuit = build_surface_code_circuit(distance=3, rounds=rounds, p=0.001, basis="z")
        coords = detector_coordinates_array(circuit)
        partition = make_detector_partition_from_coords(coords)
        assert partition.final_ids.size > 0
        assert len(partition.times) >= 1
