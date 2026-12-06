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

import importlib.util
import json
from pathlib import Path

import pytest

from verl.experimental.cgpr.reward import CodeExecutionReward, extract_code, outputs_match, parse_tests

STDIO_TESTS = json.dumps({"inputs": ["1 2\n", "5 7\n"], "outputs": ["3\n", "12\n"]})
CALL_TESTS = json.dumps({"fn_name": "add", "inputs": [[1, 2], [5, 7]], "outputs": [[3], [12]]})
ASSERT_TESTS = json.dumps({"asserts": ["assert add(1, 2) == 3", "assert add(5, 7) == 12"]})

STDIO_OK = "a, b = map(int, input().split())\nprint(a + b)\n"
FUNC_OK = "def add(a, b):\n    return a + b\n"


def wrap(code):
    return f"Here is my solution.\n```python\n{code}```\nDone."


@pytest.fixture
def reward():
    # Static analysis disabled: r_static is 1 for every parsable program, which makes scores deterministic.
    return CodeExecutionReward(use_mypy=False, use_linter=False, timeout=2.0)


# ---------------------------------------------------------------- parsing helpers


def test_extract_code_takes_last_block():
    text = "```python\nx = 1\n```\ntext\n```py\ny = 2\n```"
    assert extract_code(text) == "y = 2"


def test_extract_code_handles_unterminated_block_and_plain_code():
    assert extract_code("```python\nprint(1)\n") == "print(1)"
    assert extract_code("print(2)") == "print(2)"


def test_outputs_match():
    assert outputs_match("3\n", "3")
    assert outputs_match("1 2\n3 4", "1 2  \n3 4\n")
    assert outputs_match(["1", "2"], "1\n2\n")
    assert outputs_match("0.3333333", "0.33333334")
    assert not outputs_match("3", "4")
    assert not outputs_match("1 2", "1 2 3")


def test_parse_tests_formats():
    assert parse_tests(STDIO_TESTS).kind == "stdio"
    call = parse_tests(json.loads(CALL_TESTS))
    assert call.kind == "call" and call.fn_name == "add" and len(call) == 2
    asserts = parse_tests(json.dumps({"test_list": ["assert True"], "setup": "import math"}))
    assert asserts.kind == "assert" and asserts.setup == "import math"
    assert len(parse_tests(STDIO_TESTS, max_tests=1)) == 1


@pytest.mark.parametrize(
    "ground_truth",
    [json.dumps({"foo": 1}), json.dumps({"inputs": ["1"], "outputs": []}), json.dumps({"asserts": []})],
)
def test_parse_tests_rejects_invalid_specs(ground_truth):
    with pytest.raises(ValueError):
        parse_tests(ground_truth)


# ---------------------------------------------------------------- execution reward


def test_correct_stdio_program_gets_full_reward(reward):
    result = reward(wrap(STDIO_OK), STDIO_TESTS)
    assert result["score"] == pytest.approx(1.0)
    assert result["r_exec"] == 1.0 and result["r_test"] == 1.0 and result["acc"] == 1.0
    assert result["valid"] is True
    assert result["num_passed"] == result["num_tests"] == 2
    assert result["code"] == STDIO_OK.rstrip("\n")
    assert "Passed 2/2" in result["feedback"]


def test_wrong_answer_keeps_exec_and_static_reward(reward):
    result = reward(wrap("a, b = map(int, input().split())\nprint(a - b)\n"), STDIO_TESTS)
    assert result["r_exec"] == 1.0
    assert result["r_test"] == 0.0
    assert result["score"] == pytest.approx(0.1 + 0.1)
    assert "wrong answer" in result["feedback"]
    assert "Expected output" in result["feedback"]


def test_partial_pass_fraction(reward):
    code = "a, b = map(int, input().split())\nprint(3 if a == 1 else 0)\n"
    result = reward(wrap(code), STDIO_TESTS)
    assert result["r_test"] == pytest.approx(0.5)
    assert result["score"] == pytest.approx(0.1 + 0.8 * 0.5 + 0.1)


def test_runtime_error_zeroes_exec_reward(reward):
    result = reward(wrap("x = 1 / 0\n"), STDIO_TESTS)
    assert result["r_exec"] == 0.0
    assert result["r_test"] == 0.0
    assert result["valid"] is True
    assert result["score"] == pytest.approx(0.1)
    assert "ZeroDivisionError" in result["feedback"]


def test_timeout_is_reported():
    reward = CodeExecutionReward(use_mypy=False, use_linter=False, timeout=1.0)
    result = reward(wrap("while True:\n    pass\n"), STDIO_TESTS)
    assert result["r_exec"] == 0.0
    assert result["r_test"] == 0.0
    assert "time limit" in result["feedback"]


def test_hidden_expected_output():
    reward = CodeExecutionReward(use_mypy=False, use_linter=False, feedback_reveals_expected=False)
    result = reward(wrap("print(0)\n"), STDIO_TESTS)
    assert "Expected" not in result["feedback"]


def test_call_based_tests(reward):
    assert reward(wrap(FUNC_OK), CALL_TESTS)["score"] == pytest.approx(1.0)
    wrong = reward(wrap("def add(a, b):\n    return a * b\n"), CALL_TESTS)
    assert wrong["r_test"] == 0.0
    assert "wrong answer for add" in wrong["feedback"]


def test_call_based_tests_with_solution_class(reward):
    code = "class Solution:\n    def add(self, a, b):\n        return a + b\n"
    assert reward(wrap(code), CALL_TESTS)["r_test"] == 1.0


def test_missing_function_fails_to_load(reward):
    result = reward(wrap("def plus(a, b):\n    return a + b\n"), CALL_TESTS)
    assert result["r_exec"] == 0.0 and result["r_test"] == 0.0
    assert "not defined" in result["feedback"]


def test_assert_based_tests(reward):
    assert reward(wrap(FUNC_OK), ASSERT_TESTS)["score"] == pytest.approx(1.0)
    wrong = reward(wrap("def add(a, b):\n    return 3\n"), ASSERT_TESTS)
    assert wrong["r_test"] == pytest.approx(0.5)
    # A failed assertion is a wrong answer, not a runtime error.
    assert wrong["r_exec"] == 1.0


def test_humaneval_style_prelude_and_check(reward):
    ground_truth = json.dumps(
        {
            "prelude": "from typing import List",
            "setup": "def check(candidate):\n    assert candidate([1], [2]) == [1, 2]\n",
            "asserts": ["check(concat)"],
        }
    )
    # The program relies on the prompt's import of List.
    code = "def concat(a: List[int], b: List[int]) -> List[int]:\n    return a + b\n"
    assert reward(wrap(code), ground_truth)["score"] == pytest.approx(1.0)


def test_program_output_does_not_break_the_harness(reward):
    code = "print('noise')\ndef add(a, b):\n    print('more noise')\n    return a + b\n"
    assert reward(wrap(code), ASSERT_TESTS)["r_test"] == 1.0


def test_syntax_error_is_invalid(reward):
    result = reward(wrap("def add(a, b)\n    return a + b\n"), ASSERT_TESTS)
    assert result["score"] == 0.0
    assert result["valid"] is False
    assert result["r_static"] == 0.0
    assert "SyntaxError" in result["feedback"]


def test_empty_response_is_invalid(reward):
    result = reward("", STDIO_TESTS)
    assert result["score"] == 0.0 and result["valid"] is False
    assert "No Python code" in result["feedback"]


def test_invalid_ground_truth_gives_zero_reward(reward):
    result = reward(wrap(FUNC_OK), json.dumps({"foo": 1}))
    assert result["score"] == 0.0 and result["valid"] is False


def test_result_keys_are_stable(reward):
    keys = {frozenset(reward(text, STDIO_TESTS)) for text in ["", wrap("def f(:\n"), wrap(STDIO_OK)]}
    assert len(keys) == 1


# ---------------------------------------------------------------- static analysis


def test_static_score_counts_issues(monkeypatch, reward):
    monkeypatch.setattr(reward, "_run_mypy", lambda path, workdir: ["e1", "e2"])
    monkeypatch.setattr(reward, "_run_linter", lambda path, workdir: [])
    score, messages = reward.static_analysis("x = 1\n")
    # mean(1 / (1 + 2), 1 / (1 + 0))
    assert score == pytest.approx((1 / 3 + 1) / 2)
    assert messages == ["e1", "e2"]


def test_static_score_without_tools_is_one(reward):
    assert reward.static_analysis("x = 1\n") == (1.0, [])


def test_static_score_of_unparsable_code_is_zero(reward):
    score, _ = reward.static_analysis("def f(:\n")
    assert score == 0.0


def test_static_results_are_cached(monkeypatch, reward):
    calls = []
    monkeypatch.setattr(reward, "_run_mypy", lambda path, workdir: calls.append(path) or [])
    reward.static_analysis("y = 2\n")
    reward.static_analysis("y = 2\n")
    assert len(calls) == 1


def test_static_tools_lower_the_score_of_sloppy_code():
    reward = CodeExecutionReward(timeout=2.0)
    if not (reward.use_mypy or reward.ruff_path or reward.use_pyflakes):
        pytest.skip("no static analysis tool installed")
    clean, _ = reward.static_analysis("def add(a: int, b: int) -> int:\n    return a + b\n")
    sloppy_code = "import os\nimport sys\ndef add(a: int, b: int) -> int:\n    return 'x'\n"
    sloppy, messages = reward.static_analysis(sloppy_code)
    assert sloppy < clean
    assert messages


def test_invalid_weights():
    with pytest.raises(ValueError):
        CodeExecutionReward(w_exec=-0.1)


# ---------------------------------------------------------------- verl entry point


def test_custom_reward_entry_point():
    path = Path(__file__).resolve().parents[3] / "custom_reward.py"
    spec = importlib.util.spec_from_file_location("cgpr_custom_reward", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    result = module.compute_score(
        data_source="apps",
        solution_str=wrap(STDIO_OK),
        ground_truth=STDIO_TESTS,
        extra_info={},
        use_mypy=False,
        use_linter=False,
    )
    assert result["score"] == pytest.approx(1.0)
    assert {"code", "feedback", "valid"} <= set(result)
