
from typing import Any, Dict


PEST_GUIDANCE = {
    "early_shoot_borer": {
        "name": "Early Shoot Borer",
        "symptoms": [
            "Dead heart in young sugarcane shoots",
            "Straw-coloured central shoot that may pull out easily",
            "Bore holes near the base of the shoot",
        ],
        "actions": [
            "Inspect young shoots and the base of affected plants.",
            "Record the number of affected shoots during field scouting.",
            "Remove and manage affected plant material according to local guidance.",
            "Consult a local agricultural expert if damage is increasing.",
        ],
    },
    "internode_borer": {
        "name": "Internode Borer",
        "symptoms": [
            "Bore holes near stem nodes",
            "Shortened or constricted internodes",
            "Frass or fresh excreta near bore holes",
        ],
        "actions": [
            "Inspect stem nodes and record the extent of damage.",
            "Check for bore holes and frass on affected canes.",
            "Follow locally recommended crop sanitation and monitoring practices.",
            "Consult an agricultural expert if infestation is suspected.",
        ],
    },
    "top_shoot_borer": {
        "name": "Top Shoot Borer",
        "symptoms": [
            "Rows of shot holes on emerging leaves",
            "Red tunnels or markings in leaf midribs",
            "A damaged central shoot or bunchy-top growth",
        ],
        "actions": [
            "Inspect emerging leaves and the central shoot.",
            "Record affected plants and photograph visible symptoms.",
            "Seek expert confirmation before selecting a control method.",
            "Follow local integrated pest-management guidance.",
        ],
    },
    "unknown": {
        "name": "Unknown or Unconfirmed Pest",
        "symptoms": [
            "The observed symptoms do not identify a specific pest."
        ],
        "actions": [
            "Photograph the affected plant and visible insects or damage.",
            "Inspect nearby plants for similar symptoms.",
            "Record the affected area and severity.",
            "Request identification from a local agricultural expert.",
        ],
    },
}


def recommend_pest_management(
    pest_type: str,
    crop_stage: str,
    severity: str,
) -> Dict[str, Any]:

    valid_stages = {
        "establishment",
        "tillering",
        "grand_growth",
        "maturity",
    }

    valid_severity = {"low", "moderate", "high"}

    pest_key = pest_type.strip().lower()
    stage = crop_stage.strip().lower()
    severity_key = severity.strip().lower()

    if pest_key not in PEST_GUIDANCE:
        raise ValueError("Invalid pest type.")

    if stage not in valid_stages:
        raise ValueError("Invalid sugarcane growth stage.")

    if severity_key not in valid_severity:
        raise ValueError(
            "Severity must be low, moderate, or high."
        )

    pest = PEST_GUIDANCE[pest_key]

    if severity_key == "high":
        urgency = (
            "Prompt field assessment is recommended. "
            "Seek advice from a qualified local agricultural expert."
        )
    elif severity_key == "moderate":
        urgency = (
            "Increase field monitoring and confirm the pest identity."
        )
    else:
        urgency = (
            "Continue regular field scouting and record any changes."
        )

    return {
        "module": "sugarcane_pest_management",
        "pest_type": pest_key,
        "pest_name": pest["name"],
        "crop_stage": stage,
        "reported_severity": severity_key,
        "possible_symptoms": pest["symptoms"],
        "management_actions": pest["actions"],
        "urgency": urgency,
        "disclaimer": (
            "This is preliminary rule-based guidance, not a "
            "confirmed pest diagnosis. Severity is farmer-reported. "
            "Confirm the pest and follow current local agricultural "
            "recommendations before taking control measures."
        ),
    }
