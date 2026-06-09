import torch
import torch.nn.functional as F

from src.train.train_gnn import binary_loss_with_logits


def test_bce_loss_matches_torch():
    logits = torch.tensor([-1.0, 0.0, 2.0])
    targets = torch.tensor([0.0, 1.0, 1.0])

    loss = binary_loss_with_logits(logits, targets, loss_name="bce", focal_gamma=2.0)

    assert torch.allclose(loss, F.binary_cross_entropy_with_logits(logits, targets))


def test_focal_loss_downweights_easy_examples():
    logits = torch.tensor([-4.0, 0.0, 4.0])
    targets = torch.tensor([0.0, 1.0, 1.0])

    bce = binary_loss_with_logits(logits, targets, loss_name="bce", focal_gamma=2.0)
    focal = binary_loss_with_logits(logits, targets, loss_name="focal_bce", focal_gamma=2.0)

    assert focal < bce
