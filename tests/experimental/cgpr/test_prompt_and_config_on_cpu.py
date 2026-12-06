# Copyright 2025 Individual Contributor: CGPR authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

import pytest
from omegaconf import OmegaConf

from verl.experimental.cgpr.config import CGPRConfig
from verl.experimental.cgpr.prompt import build_refinement_messages, truncate_middle


def test_refinement_messages_extend_the_original_prompt():
    raw_prompt = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Add two numbers."}]

    messages = build_refinement_messages(raw_prompt, code="print(1)", feedback="Test 1: wrong answer.")

    assert messages[:2] == raw_prompt
    assert messages[2] == {"role": "assistant", "content": "```python\nprint(1)\n```"}
    assert messages[3]["role"] == "user"
    assert "Test 1: wrong answer." in messages[3]["content"]
    # The caller's prompt is not mutated.
    assert len(raw_prompt) == 2


def test_refinement_messages_truncate_code_and_feedback():
    messages = build_refinement_messages(
        [{"role": "user", "content": "q"}],
        code="x" * 1000,
        feedback="y" * 1000,
        max_code_chars=100,
        max_feedback_chars=50,
    )
    assert messages[1]["content"].count("x") < 100
    assert messages[2]["content"].count("y") < 50


def test_truncate_middle_keeps_head_and_tail():
    text = "HEAD" + "-" * 100 + "TAIL"
    out = truncate_middle(text, 40)
    assert len(out) <= 40
    assert out.startswith("HEAD") and out.endswith("TAIL")
    assert truncate_middle("short", 40) == "short"
    assert truncate_middle("abc", 0) == ""


def test_config_defaults_follow_the_paper():
    config = CGPRConfig()
    assert config.refinement_budget == 16
    assert config.max_depth == 5
    assert config.branching_factor == 4
    assert config.tau_group == 1e-4
    assert config.tau_var == 1e-3
    assert config.exploration_c == 2.0
    assert config.ucb_eps == 1e-6
    assert config.allocation == "ucb"
    assert config.mode == "cgpr"


def test_config_from_dict():
    assert CGPRConfig.from_dict(None) == CGPRConfig()
    assert CGPRConfig.from_dict({"refinement_budget": 8}).refinement_budget == 8
    with pytest.raises(ValueError):
        CGPRConfig.from_dict({"budget": 8})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"refinement_budget": -1},
        {"max_depth": 0},
        {"branching_factor": 0},
        {"expansions_per_round": 0},
        {"tau_var": -1.0},
        {"allocation": "greedy"},
        {"mode": "dapo"},
        {"resample_max_rounds": -1},
    ],
)
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        CGPRConfig(**kwargs)


def test_trainer_yaml_cgpr_section_matches_dataclass():
    import verl.experimental.cgpr as cgpr_pkg

    path = os.path.join(os.path.dirname(cgpr_pkg.__file__), "config", "cgpr_trainer.yaml")
    yaml_config = OmegaConf.load(path)
    config = CGPRConfig.from_dict(OmegaConf.to_container(yaml_config.cgpr, resolve=True))
    assert config == CGPRConfig()
    assert yaml_config.trainer.use_v1 is False
    assert yaml_config.actor_rollout_ref.rollout.agent.agent_loop_manager_class.endswith("CGPRAgentLoopManager")
