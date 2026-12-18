
import pytest

from backend.fertilizer import recommend_fertilizer


def test_fertilizer_returns_recommendation():
    result = recommend_fertilizer(
        100, 30, 40, 6.5, "tillering"
    )

    assert result["module"] == "sugarcane_fertilizer_advisor"
    assert result["crop_stage"] == "tillering"
    assert "recommendation" in result
    assert "disclaimer" in result


def test_acidic_soil_observation():
    result = recommend_fertilizer(
        100, 30, 40, 5.0, "tillering"
    )

    assert "acidic" in result["ph_observation"].lower()


def test_alkaline_soil_observation():
    result = recommend_fertilizer(
        100, 30, 40, 8.0, "tillering"
    )

    assert "alkaline" in result["ph_observation"].lower()


def test_negative_nitrogen_is_rejected():
    with pytest.raises(ValueError):
        recommend_fertilizer(
            -1, 30, 40, 6.5, "tillering"
        )


def test_invalid_ph_is_rejected():
    with pytest.raises(ValueError):
        recommend_fertilizer(
            100, 30, 40, 15, "tillering"
        )


def test_invalid_crop_stage_is_rejected():
    with pytest.raises(ValueError):
        recommend_fertilizer(
            100, 30, 40, 6.5, "flowering"
        )

