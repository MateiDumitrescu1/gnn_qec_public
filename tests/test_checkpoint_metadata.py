from src.train.train_gnn import calibrated_thresholds_by_round, checkpoint_metadata


def test_calibrated_thresholds_by_round_uses_round_keys():
    vals = [
        {"rounds": 1, "best_threshold": 0.25},
        {"rounds": 5, "best_threshold": 0.35},
    ]

    assert calibrated_thresholds_by_round(vals) == {"1": 0.25, "5": 0.35}


def test_checkpoint_metadata_records_selection_metric_and_thresholds():
    metrics = {
        "val_p_L": 0.01,
        "val_loss": 0.02,
        "val_round_metrics": [{"rounds": 1, "best_threshold": 0.25}],
    }

    metadata = checkpoint_metadata(
        epoch=3,
        cfg={"model": "edge_feature_gnn"},
        metrics=metrics,
        selection_metric="val_p_L",
    )

    assert metadata["epoch"] == 3
    assert metadata["selection_metric"] == "val_p_L"
    assert metadata["metrics"] == metrics
    assert metadata["calibrated_threshold_by_round"] == {"1": 0.25}
    assert metadata["calibrated_threshold"] == 0.25
