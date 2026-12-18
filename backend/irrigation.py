
"""
Sugarcane Irrigation Recommendation Module.

Provides preliminary decision support from farmer-supplied field data.
It does not use live sensors or weather data.
"""

from typing import Any, Dict


def recommend_irrigation(
    soil_moisture: float,
    crop_stage: str,
    rainfall_forecast_mm: float = 0.0,
    waterlogging: bool = False,
) -> Dict[str, Any]:
    """
    soil_moisture: percentage from 0 to 100.
    crop_stage: establishment, tillering, grand_growth, or maturity.
    rainfall_forecast_mm: expected rainfall in mm.
    waterlogging: whether standing water is observed.
    """

    if not 0 <= soil_moisture <= 100:
        raise ValueError("soil_moisture must be between 0 and 100.")

    if rainfall_forecast_mm < 0:
        raise ValueError("rainfall_forecast_mm cannot be negative.")

    valid_stages = {
        "establishment",
        "tillering",
        "grand_growth",
        "maturity",
    }

    stage = crop_stage.strip().lower()

    if stage not in valid_stages:
        raise ValueError(
            "crop_stage must be establishment, tillering, "
            "grand_growth, or maturity."
        )

    if waterlogging:
        action = "Avoid additional irrigation"
        reason = (
            "Standing water is reported. Check drainage and "
            "soil conditions before considering irrigation."
        )
    elif soil_moisture < 25 and rainfall_forecast_mm < 5:
        action = "Inspect the field for irrigation need"
        reason = (
            "The reported soil-moisture value is low and little "
            "rainfall is forecast. Confirm the sensor reading, "
            "soil type, and local irrigation guidance first."
        )
    elif rainfall_forecast_mm >= 20:
        action = "Reassess irrigation after expected rainfall"
        reason = (
            "Substantial rainfall is forecast. Check actual rainfall "
            "and soil moisture before applying more water."
        )
    else:
        action = "Monitor soil moisture"
        reason = (
            "The supplied information does not establish an urgent "
            "need for irrigation. Recheck field conditions."
        )

    return {
        "module": "sugarcane_irrigation_advisor",
        "crop_stage": stage,
        "soil_moisture_percent": soil_moisture,
        "rainfall_forecast_mm": rainfall_forecast_mm,
        "waterlogging_reported": waterlogging,
        "recommendation": action,
        "reason": reason,
        "disclaimer": (
            "Preliminary guidance only. Soil-moisture thresholds are "
            "illustrative, not validated irrigation thresholds for "
            "every sugarcane soil or growth stage. Confirm local "
            "agricultural recommendations before acting."
        ),
    }
