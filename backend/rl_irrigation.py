
"""
Experimental Q-learning simulation for sugarcane irrigation.

This is a toy simulation for learning and demonstration.
Its thresholds and transitions are not field-validated.
"""

import random
from typing import Any, Dict


ACTIONS = {
    0: "Wait and reassess",
    1: "Apply simulated irrigation",
}


def moisture_bucket(moisture: int) -> int:
    """Convert moisture into a discrete state."""
    if moisture < 30:
        return 0  # Low
    if moisture < 60:
        return 1  # Medium
    return 2      # High


def get_state(moisture: int, rain_expected: bool) -> tuple:
    return moisture_bucket(moisture), int(rain_expected)


def train_q_learning(
    episodes: int = 3000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train a small tabular Q-learning agent."""

    if episodes < 1:
        raise ValueError("episodes must be at least 1.")

    random.seed(seed)

    # 3 moisture buckets x 2 rainfall states; 2 actions
    q_table = {
        (moisture, rain): [0.0, 0.0]
        for moisture in range(3)
        for rain in range(2)
    }

    learning_rate = 0.1
    discount_factor = 0.9
    epsilon = 0.2

    for _ in range(episodes):
        moisture = random.randint(15, 75)

        for _step in range(20):
            rain_expected = random.choice([False, True])
            state = get_state(moisture, rain_expected)

            # Epsilon-greedy action selection
            if random.random() < epsilon:
                action = random.choice([0, 1])
            else:
                action = max(
                    range(2),
                    key=lambda a: q_table[state][a],
                )

            # Simulated environment transition
            rain_amount = 10 if rain_expected else 0
            irrigation_amount = 15 if action == 1 else 0

            next_moisture = max(
                0,
                min(100, moisture - 8 + rain_amount
                    + irrigation_amount),
            )

            # Reward: favour moderate moisture and conserve water
            if 40 <= next_moisture <= 70:
                reward = 2.0
            elif next_moisture < 25:
                reward = -2.0
            elif next_moisture > 80:
                reward = -2.0
            else:
                reward = 0.0

            if action == 1:
                reward -= 0.5

            next_state = get_state(
                next_moisture, rain_expected
            )

            best_future_value = max(q_table[next_state])

            old_value = q_table[state][action]
            q_table[state][action] = old_value + learning_rate * (
                reward
                + discount_factor * best_future_value
                - old_value
            )

            moisture = next_moisture

    # Produce one recommendation from the learned Q-table
    recommendations = []

    for moisture_state in range(3):
        for rain_state in range(2):
            state = (moisture_state, rain_state)
            best_action = max(
                range(2),
                key=lambda a: q_table[state][a],
            )

            recommendations.append({
                "soil_moisture_state": [
                    "low", "medium", "high"
                ][moisture_state],
                "rain_expected": bool(rain_state),
                "recommended_action": ACTIONS[best_action],
                "q_values": {
                    ACTIONS[a]: round(q_table[state][a], 3)
                    for a in range(2)
                },
            })

    return {
        "module": "experimental_q_learning_irrigation",
        "algorithm": "Q-learning",
        "episodes": episodes,
        "state_count": 6,
        "action_count": 2,
        "learned_policy": recommendations,
        "disclaimer": (
            "Simulation only. Environment transitions, moisture "
            "ranges, and rewards are illustrative assumptions, "
            "not validated agricultural recommendations. Do not "
            "use this policy to control real irrigation equipment."
        ),
    }
