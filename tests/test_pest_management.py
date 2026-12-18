
import pytest

from backend.pest_management import recommend_pest_management


def test_valid_pest_recommendation():
    result = recommend_pest_management(
        "early_shoot_borer", "tillering", "moderate"
    )

    assert result["module"] == "sugarcane_pest_management"
    assert result["pest_name"] == "Early Shoot Borer"
    assert result["management_actions"]
    assert result["disclaimer"]


def test_high_severity_recommends_prompt_assessment():
    result = recommend_pest_management(
        "internode_borer", "grand_growth", "high"
    )

    assert "Prompt field assessment" in result["urgency"]


def test_unknown_pest_is_supported():
    result = recommend_pest_management(
        "unknown", "establishment", "low"
    )

    assert result["pest_name"] == "Unknown or Unconfirmed Pest"


def test_invalid_pest_is_rejected():
    with pytest.raises(ValueError):
        recommend_pest_management(
            "invalid_pest", "tillering", "low"
        )


def test_invalid_stage_is_rejected():
    with pytest.raises(ValueError):
        recommend_pest_management(
            "early_shoot_borer", "flowering", "low"
        )


def test_invalid_severity_is_rejected():
    with pytest.raises(ValueError):
        recommend_pest_management(
            "early_shoot_borer", "tillering", "severe"
        )
