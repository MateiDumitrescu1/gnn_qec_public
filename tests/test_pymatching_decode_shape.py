import numpy as np

from src.eval.metrics import logical_failure_probability, normalize_prediction_array


def test_prediction_shape_vector():
    pred = np.array([0, 1, 1], dtype=np.uint8)
    obs = np.array([[0], [0], [1]], dtype=np.uint8)
    assert normalize_prediction_array(pred).shape == (3,)
    assert logical_failure_probability(pred, obs) == 1 / 3


def test_prediction_shape_matrix():
    pred = np.array([[0], [1], [1]], dtype=np.uint8)
    obs = np.array([[0], [0], [1]], dtype=np.uint8)
    assert normalize_prediction_array(pred).shape == (3,)
    assert logical_failure_probability(pred, obs) == 1 / 3
