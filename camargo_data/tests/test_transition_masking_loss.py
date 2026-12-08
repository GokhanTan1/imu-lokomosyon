from __future__ import annotations

import torch

from training.engine import _transition_loss


def test_transition_loss_ignores_masked_labels() -> None:
    logits = torch.tensor([[2.0] * 10, [1.0] * 10], dtype=torch.float32)
    targets = torch.tensor([-100, 3], dtype=torch.long)
    near_boundary = torch.tensor([1.0, 0.0], dtype=torch.float32)
    loss = _transition_loss(
        logits=logits,
        targets=targets,
        class_weights=None,
        focal_gamma=0.0,
        near_boundary=near_boundary,
        boundary_weight=2.0,
    )
    assert torch.isfinite(loss)
    assert float(loss.item()) >= 0.0


def test_transition_loss_mask_equivalence_to_unmasked_subset() -> None:
    logits = torch.tensor(
        [
            [0.1] * 10,
            [0.2] * 10,
            [0.3] * 10,
        ],
        dtype=torch.float32,
    )
    targets = torch.tensor([-100, 4, -100], dtype=torch.long)
    near_boundary = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32)

    masked_loss = _transition_loss(
        logits=logits,
        targets=targets,
        class_weights=None,
        focal_gamma=0.0,
        near_boundary=near_boundary,
        boundary_weight=1.0,
    )
    ref_loss = torch.nn.functional.cross_entropy(logits[1:2], torch.tensor([4], dtype=torch.long))
    assert torch.allclose(masked_loss, ref_loss, atol=1e-7)
