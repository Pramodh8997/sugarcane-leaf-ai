
from typing import Any, Dict


def recommend_fertilizer(
    nitrogen: float,
    phosphorus: float,
    potassium: float,
    soil_ph: float,
    crop_stage: str,
) -> Dict[str, Any]:

    if nitrogen < 0 or phosphorus < 0 or potassium < 0:
        raise ValueError("NPK values cannot be negative.")

    if not 0 <= soil_ph <= 14:
        raise ValueError("Soil pH must be between 0 and 14.")

    valid_stages = {
        "establishment",
        "tillering",
        "grand_growth",
        "maturity",
    }

    stage = crop_stage.strip().lower()

    if stage not in valid_stages:
        raise ValueError("Invalid sugarcane growth stage.")

    if soil_ph < 5.5:
        ph_observation = (
            "Soil is acidic. Consider soil testing and local advice."
        )
    elif soil_ph > 7.5:
        ph_observation = (
            "Soil is alkaline. Confirm nutrient availability through testing."
        )
    else:
        ph_observation = (
            "Soil pH is within the illustrative range of 5.5–7.5."
        )

    return {
        "module": "sugarcane_fertilizer_advisor",
        "crop_stage": stage,
        "soil_nitrogen": nitrogen,
        "soil_phosphorus": phosphorus,
        "soil_potassium": potassium,
        "soil_ph": soil_ph,
        "ph_observation": ph_observation,
        "recommendation": (
            "Use soil test results and crop stage to obtain "
            "a locally validated fertilizer recommendation."
        ),
        "disclaimer": (
            "This module does not calculate fertilizer dosage. "
            "Confirm soil test units and consult local agricultural "
            "recommendations before applying fertilizer."
        ),
    }
