"""CGPR reward function for verl (reference-free execution reward, Section 4.3 of the paper).

Usage:
    reward.custom_reward_function.path=custom_reward.py
    reward.custom_reward_function.name=compute_score

Optional overrides of CodeExecutionReward arguments:
    +reward.custom_reward_function.reward_kwargs.timeout=10
    +reward.custom_reward_function.reward_kwargs.max_tests=20
"""

import threading

from verl.experimental.cgpr.reward import CodeExecutionReward

_REWARDS: dict[tuple, CodeExecutionReward] = {}
_LOCK = threading.Lock()


def _get_reward(**reward_kwargs) -> CodeExecutionReward:
    key = tuple(sorted(reward_kwargs.items()))
    with _LOCK:
        if key not in _REWARDS:
            _REWARDS[key] = CodeExecutionReward(**reward_kwargs)
        return _REWARDS[key]


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **reward_kwargs):
    return _get_reward(**reward_kwargs)(solution_str, ground_truth)
