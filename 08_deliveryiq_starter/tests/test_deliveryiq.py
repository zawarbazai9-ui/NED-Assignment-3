"""Unit tests for the DeliveryIQ 4-file starter."""

import sys
from pathlib import Path
import numpy as np
import pytest
from pydantic import ValidationError

STARTER_DIR = Path(__file__).resolve().parent.parent
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

import predict
import train


def test_train_and_fresh_predict():
    """Verify train.py saves deliveryiq_v1.joblib and predict.py scores valid rows."""
    scoreboard = train.train_and_save()
    assert train.ARTIFACT_PATH.exists()
    assert len(scoreboard) == 6

    res = predict.score_order(
        {"distance_km": 6.8, "item_count": 3, "estimated_prep_mins": 11, "is_rainy": 1, "is_peak_hour": 1},
        threshold=0.35,
    )
    assert 0.0 <= res["prob_late"] <= 1.0


def test_invalid_order_rejected():
    """Verify Pydantic rejects negative distance before reaching the model."""
    with pytest.raises(ValidationError):
        predict.score_order(
            {"distance_km": -5.0, "item_count": 2, "estimated_prep_mins": 10, "is_rainy": 0, "is_peak_hour": 0}
        )


def test_warning_uses_selected_cutoff():
    """Keep live scoring decisions tied to the configured operating cutoff."""
    class FixedProbabilityModel:
        def predict_proba(self, _features):
            return np.array([[0.6, 0.4]])

    order = {
        "distance_km": 4.0,
        "item_count": 2,
        "estimated_prep_mins": 10,
        "is_rainy": 0,
        "is_peak_hour": 1,
    }

    assert predict.score_order(order, model=FixedProbabilityModel())["warn_late"]
    assert not predict.score_order(
        order, threshold=0.45, model=FixedProbabilityModel()
    )["warn_late"]
