import numpy as np
import pandas as pd


COSTS = {
    "approve": {
        "good": 20000,     # profit if customer repays
        "bad": -100000    # loss if customer defaults
    },
    "review": {
        "good": 5000,
        "bad": -20000
    },
    "reject": {
        "good": 0,
        "bad": 0
    }
}

ACTIONS = ["approve", "review", "reject"]


def expected_value(default_prob: float, action: str) -> float:
    """
    Computes expected profit for a given action
    """
    good_prob = 1 - default_prob
    bad_prob = default_prob

    return (
        good_prob * COSTS[action]["good"]
        + bad_prob * COSTS[action]["bad"]
    )


def decide_action(default_prob: float) -> str:
    """
    Chooses the action with maximum expected value
    """
    values = {
        action: expected_value(default_prob, action)
        for action in ACTIONS
    }
    return max(values, key=values.get)


def learn_policy_thresholds(
    probs: np.ndarray,
    labels: np.ndarray,
    grid_size: int = 200
):
    """
    Learns APPROVE / REVIEW / REJECT thresholds
    by maximizing total profit
    """

    thresholds = np.linspace(0.01, 0.99, grid_size)
    best_profit = -np.inf
    best_pair = None

    for t1 in thresholds:
        for t2 in thresholds:
            if t2 <= t1:
                continue

            profit = 0
            for p, y in zip(probs, labels):
                if p < t1:
                    action = "approve"
                elif p < t2:
                    action = "review"
                else:
                    action = "reject"

                if y == 1:
                    profit += COSTS[action]["bad"]
                else:
                    profit += COSTS[action]["good"]

            if profit > best_profit:
                best_profit = profit
                best_pair = (t1, t2)

    return {
        "approve_threshold": best_pair[0],
        "review_threshold": best_pair[1],
        "expected_profit": best_profit
    }