
import pytest

from backend.rl_irrigation import train_q_learning


def test_q_learning_returns_expected_structure():
    result = train_q_learning(episodes=100)

    assert result["algorithm"] == "Q-learning"
    assert result["episodes"] == 100
    assert result["state_count"] == 6
    assert result["action_count"] == 2
    assert len(result["learned_policy"]) == 6


def test_policy_contains_all_moisture_states():
    result = train_q_learning(episodes=100)

    states = {
        item["soil_moisture_state"]
        for item in result["learned_policy"]
    }

    assert states == {"low", "medium", "high"}


def test_policy_actions_are_valid():
    result = train_q_learning(episodes=100)

    valid_actions = {
        "Wait and reassess",
        "Apply simulated irrigation",
    }

    for item in result["learned_policy"]:
        assert item["recommended_action"] in valid_actions


def test_q_learning_is_reproducible():
    first = train_q_learning(episodes=100, seed=42)
    second = train_q_learning(episodes=100, seed=42)

    assert first["learned_policy"] == second["learned_policy"]


def test_invalid_episode_count_is_rejected():
    with pytest.raises(ValueError):
        train_q_learning(episodes=0)
