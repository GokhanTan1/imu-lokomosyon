from __future__ import annotations

import pytest

from models.zoo import build_model


def test_removed_models_are_rejected() -> None:
    for name in ["transformer", "patch_gru", "mlp", "lnn"]:
        with pytest.raises(ValueError):
            build_model(name, win_size=100)


def test_curated_models_are_still_available() -> None:
    for name in ["lstm", "cnn_lstm", "tcn", "wavenet"]:
        model = build_model(name, win_size=100)
        assert model is not None
